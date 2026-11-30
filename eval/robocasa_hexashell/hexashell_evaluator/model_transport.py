"""Expose error-only transient SSE failures as HTTP 503 to native pi's retry policy.

Some gateways send HTTP 200 followed only by an error event. Pi recognizes
HTTP 503, but not the gateway's 'connection interrupted' wording. This shim
does no retries itself and never restarts an episode or a tool. Successful
request/response bytes pass unchanged. Malformed SSE JSON is retained and
reported as a retryable provider error, including after partial generation.
Native pi discards that failed generation before executing any tool call.
The exact upstream error/preamble is retained outside the agent workspace.
"""
import hashlib
import http.client
import io
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import threading
import time
from urllib.parse import urlsplit
import uuid

from .flashnext_summary import _VerifiedResponse


def load_summary_config():
    """Load optional summary-model routing from HEXA_SUMMARY_POLICY or env vars."""
    policy_path = os.environ.get("HEXA_SUMMARY_POLICY", "").strip()
    if policy_path:
        cfg = json.loads(Path(policy_path).read_text())
        url = (cfg.get("url") or cfg.get("summary_url") or "").rstrip("/")
        if url.endswith("/v1"):
            url = url[:-3]
        model = cfg.get("model") or cfg.get("summary_model")
        allowed = cfg.get("allowed_response_models") or ([model] if model else [])
        if url and model:
            return {"url": url, "model": model, "allowed_models": allowed, "fallback": None}
    url = os.environ.get("HEXA_SUMMARY_URL", "").strip().rstrip("/")
    if url.endswith("/v1"):
        url = url[:-3]
    model = os.environ.get("HEXA_SUMMARY_MODEL", "").strip()
    if url and model:
        allowed_raw = os.environ.get("HEXA_SUMMARY_ALLOWED_MODELS", "").strip()
        allowed = [m.strip() for m in allowed_raw.split(",") if m.strip()] if allowed_raw else [model]
        if model not in allowed:
            allowed.append(model)
        return {"url": url, "model": model, "allowed_models": allowed, "fallback": None}
    return None


def transient(error):
    if not isinstance(error, dict):
        return False
    code = error.get('code', error.get('status'))
    if str(code) in {'400', '401', '402', '403', '404', '422'}:
        return False
    message = str(error.get('message', '')).lower()
    if any(s in message for s in ('billing', 'quota', 'out of budget', 'context length',
                                  'context window', 'processor', 'invalid request')):
        return False
    return str(code) in {'429', '500', '502', '503', '504'} or any(
        s in message for s in ('connection interrupted', 'connection reset',
                                  'temporarily unavailable', 'upstream unavailable',
                                  'enginecore encountered an issue',
                              'upstream connect', 'socket hang up'))


def has_output(chunk):
    for choice in chunk.get('choices') or []:
        delta = choice.get('delta') or choice.get('message') or {}
        if (choice.get('token_ids') or choice.get('finish_reason') or
                any(delta.get(k) for k in ('content', 'reasoning', 'reasoning_content',
                                           'tool_calls', 'function_call'))):
            return True
    return False


def events(response):
    """Read complete SSE events; preserve bytes, including multi-line data."""
    event = bytearray()
    while line := response.readline():
        event.extend(line)
        if not line.strip():
            yield bytes(event)
            event.clear()
    if event:
        yield bytes(event)


def decode_event(raw):
    lines = []
    for line in raw.splitlines():
        if line == b'data' or line.startswith(b'data:'):
            value = line.partition(b':')[2]
            lines.append(value[1:] if value.startswith(b' ') else value)
    if not lines:
        return None
    data = b'\n'.join(lines)
    if data == b'[DONE]':
        return None
    return json.loads(data)


def is_done_event(raw):
    """Match an SSE data marker, never a substring in content or comments."""
    data = []
    for line in raw.splitlines():
        if line == b'data' or line.startswith(b'data:'):
            value = line.partition(b':')[2]
            data.append(value[1:] if value.startswith(b' ') else value)
    return b'\n'.join(data) == b'[DONE]'


def has_done_event(raw):
    return any(is_done_event(event) for event in events(io.BytesIO(raw)))


def malformed_error():
    return {'code': 503, 'type': 'malformed_upstream_sse',
            'message': '503 malformed upstream SSE JSON; discard this generation and retry the model request'}


def inspect_preamble(response, max_bytes=65536):
    """Hold only leading comments/empty metadata until output or an error.

    Once any reasoning, content or tool-call delta appears, callers stream the
    rest unchanged. We never classify/replay a partially delivered generation.
    """
    prefix = bytearray()
    for raw in events(response):
        prefix.extend(raw)
        try:
            chunk = decode_event(raw)
        except (ValueError, UnicodeError):
            return bytes(prefix), malformed_error()
        if chunk is None:
            if is_done_event(raw) or len(prefix) >= max_bytes:
                break
            continue
        if not isinstance(chunk, dict):
            break
        error = chunk.get('error')
        if error is not None:
            if (isinstance(error, str) and error.strip() ==
                    'Upstream transport failed after submission; request was not replayed'):
                # The gateway's error-only SSE can carry a string instead of
                # an OpenAI error object. No generated output has been sent.
                # Expose its transport failure to pi's ordinary retry policy;
                # neither this shim nor the gateway replays a request/tool.
                error = {'code': 502, 'type': 'upstream_transport_failure',
                         'message': error, 'original_error': chunk['error']}
            return bytes(prefix), error if transient(error) else None
        if has_output(chunk) or len(prefix) >= max_bytes:
            break
    return bytes(prefix), None


def start(upstream, directory, timeout=7200, *, session_id=None, policy_model=None):
    origin = urlsplit(upstream.rstrip('/'))
    summary_cfg = load_summary_config()
    summary = summary_cfg is not None
    summary_url = summary_cfg["url"] if summary else None
    summary_model = summary_cfg["model"] if summary else None
    summary_allowed = summary_cfg["allowed_models"] if summary else []
    summary_origin = urlsplit(summary_url) if summary_url else None
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    request_records = directory.parent / 'model_requests'
    if session_id:
        request_records.mkdir(parents=True, exist_ok=True)

    class Handler(BaseHTTPRequestHandler):
        protocol_version = 'HTTP/1.0'

        def log_message(self, *args):
            pass

        def forward(self):
            body = self.rfile.read(int(self.headers.get('Content-Length', 0)))
            request_record = {'started_unix': time.time(), 'session_id': session_id,
                              'router_session_key': 'hexashell:' + session_id if session_id else None,
                              'upstream': upstream, 'path': self.path, 'request_replayed': False}
            record_name = str(time.time_ns()) + '-' + uuid.uuid4().hex + '.json'
            recorded = False

            def commit_request():
                nonlocal recorded
                if not session_id or recorded:
                    return
                request_record['ended_unix'] = time.time()
                target = request_records / record_name
                temporary = target.with_suffix('.tmp')
                with temporary.open('w') as stream:
                    stream.write(json.dumps(request_record, indent=2) + '\n')
                    stream.flush()
                    os.fsync(stream.fileno())
                temporary.replace(target)
                recorded = True

            target = origin
            conn = None
            sent = False
            try:
                is_summary = False
                if summary and self.command == "POST" and self.path.rstrip("/").endswith("/chat/completions"):
                    request = json.loads(body)
                    if policy_model and request.get("model") != policy_model:
                        raise ValueError("Unexpected native Pi request model")
                    is_summary = not request.get("tools")
                    request_record.update(route="summary" if is_summary else "policy",
                        requested_model=summary_model if is_summary else policy_model,
                        tools=len(request.get("tools") or []))
                    if is_summary:
                        target = summary_origin
                        request_record.update(upstream=summary_url, summary_model_fallback=None)
                        request["model"] = summary_model
                        request.pop("tools", None)
                        if request.get("tool_choice") not in (None, "none", "auto"):
                            raise ValueError("Unexpected tool choice on a native summary request")
                        request.pop("tool_choice", None)
                        body = json.dumps(request, ensure_ascii=False, separators=(",", ":")).encode()
                        request_record["request_sha256"] = hashlib.sha256(body).hexdigest()
                conn_type = http.client.HTTPSConnection if target.scheme == 'https' else http.client.HTTPConnection
                conn = conn_type(target.hostname, target.port, timeout=timeout)
                headers = {k: v for k, v in self.headers.items()
                           if k.lower() not in {'host', 'connection', 'content-length', 'transfer-encoding'}}
                if session_id:
                    headers['X-Behavior-Session-Id'] = 'hexashell:' + session_id
                conn.request(self.command, target.path.rstrip('/') + self.path, body or None, headers)
                response = conn.getresponse()
                request_record.update(upstream_status=response.status,
                    initial_backend_header=response.getheader('X-Behavior-Backend'),
                    precision_source='authoritative router journal, joined by router_session_key; initial header may precede a queued transfer')
                content_type = response.getheader('Content-Type', 'application/json')
                if is_summary and response.status == 200:
                    response = _VerifiedResponse(response, "text/event-stream" in content_type, summary_allowed)
                    request_record.update(response_model=response.model, summary_identity_verified=True,
                        upstream_request_id=response.getheader("X-Behavior-Request-Id") or response.getheader("X-Request-Id"),
                        response_precision="NVFP4" if response.model.endswith("NVFP4") else "FP8")
                prefix, error = b'', None
                if (self.command == 'POST' and self.path.rstrip('/').endswith('/chat/completions')
                        and response.status == 200 and 'text/event-stream' in content_type):
                    prefix, error = inspect_preamble(response)
                if error is not None:
                    # Keep original event bytes, not just a normalized message.
                    key = str(time.time_ns()) + '-' + uuid.uuid4().hex
                    (directory / (key + '.sse')).write_bytes(prefix)
                    (directory / (key + '.json')).write_text(json.dumps({
                        'time': time.time(), 'upstream_status': 200, 'client_status': 503,
                        'error': error, 'raw_prefix': key + '.sse',
                        'sha256': hashlib.sha256(prefix).hexdigest(),
                        'request_retried_by_shim': False, 'generated_output_forwarded': False,
                    }, ensure_ascii=False, indent=2) + '\n')
                    data = json.dumps({'error': {
                        'message': '503 upstream transient transport error: ' + str(error.get('message', '')),
                        'type': 'service_unavailable', 'upstream_error': error}}, ensure_ascii=False).encode()
                    self.send_response(503)
                    self.send_header('Content-Type', 'application/json')
                    self.send_header('Content-Length', str(len(data)))
                    self.end_headers()
                    sent = True
                    commit_request()
                    self.wfile.write(data)
                    return
                self.send_response(response.status)
                self.send_header('Content-Type', content_type)
                self.send_header('Cache-Control', 'no-cache')
                self.end_headers()
                sent = True
                if prefix:
                    if has_done_event(prefix):
                        request_record['terminal_event'] = 'sse_done'
                        commit_request()
                        self.wfile.write(prefix)
                        self.wfile.flush()
                        return
                    self.wfile.write(prefix)
                    self.wfile.flush()
                if 'text/event-stream' in content_type:
                    for raw in events(response):
                        try:
                            decode_event(raw)
                        except (ValueError, UnicodeError):
                            key = str(time.time_ns()) + '-' + uuid.uuid4().hex
                            (directory / (key + '.sse')).write_bytes(raw)
                            error = malformed_error()
                            (directory / (key + '.json')).write_text(json.dumps({
                                'time': time.time(), 'upstream_status': response.status,
                                'client_status': response.status, 'error': error,
                                'raw_event': key + '.sse', 'sha256': hashlib.sha256(raw).hexdigest(),
                                'request_retried_by_shim': False,
                                'prior_output_may_have_been_forwarded': bool(prefix),
                                'tool_execution_owned_by': 'native pi; failed generation discarded',
                            }, indent=2) + '\n')
                            self.wfile.write(b'data: ' + json.dumps({'error': error}).encode() + b'\n\n')
                            self.wfile.flush()
                            break
                        if is_done_event(raw):
                            request_record['terminal_event'] = 'sse_done'
                            commit_request()
                            self.wfile.write(raw)
                            self.wfile.flush()
                            return
                        self.wfile.write(raw)
                        self.wfile.flush()
                else:
                    while data := response.read(65536):
                        self.wfile.write(data)
            except (OSError, ValueError, http.client.HTTPException) as exc:
                request_record["transport_error"] = str(exc)[:360]
                if not sent:
                    self.send_response(502)
                    self.send_header('Content-Type', 'application/json')
                    self.end_headers()
                    self.wfile.write(json.dumps({'error': {'message': '502 transport error: ' + str(exc)}}).encode())
                # After output, close the interrupted stream unchanged. Native pi
                # owns recovery; no tool or motion is dispatched from here.
            finally:
                if conn is not None:
                    conn.close()
                commit_request()

        do_POST = forward
        do_GET = forward

    server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, f'http://127.0.0.1:{server.server_port}'
