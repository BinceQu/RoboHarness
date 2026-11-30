"""Loopback proxy between pi and one vLLM OpenAI endpoint, recording every request.

Each chat request is forwarded unchanged except ``return_token_ids``. The trace
stores each request as a message delta against the previous request (images
once, by sha256), the request parameters, the streamed completion, the exact
upstream route and the served-model identity checked against /v1/models.
A request whose upstream does not serve the expected weights is refused (503)
instead of silently running on another checkpoint.
"""
from __future__ import annotations

import base64
import hashlib
import http.client
import json
from pathlib import Path
import re
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit

STRIP_TOP = ('prompt_token_ids', 'prompt_text', 'prompt_logprobs', 'kv_transfer_params')
DATA_URL = re.compile(r'data:(image/[a-z0-9.+-]+);base64,(.*)', re.S)


def common_prefix(a, b):
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n


class Identity:
    """Served-model contract for one upstream: id must map to the expected weight root."""

    def __init__(self, upstream, model, root, min_context=262144, ttl=30.0, enforce=True):
        self.upstream, self.model, self.root, self.min_context, self.ttl = upstream, model, root, min_context, ttl
        # enforce=False (router routes): the listing is recorded per request but cannot prove the backend.
        self.enforce = enforce
        self.lock = threading.Lock()
        self.cached = None

    def check(self):
        with self.lock:
            if self.cached and time.time() - self.cached['checked_at'] < self.ttl:
                return self.cached
            origin = urlsplit(self.upstream)
            try:
                conn = http.client.HTTPConnection(origin.hostname, origin.port or 80, timeout=10)
                conn.request('GET', (origin.path or '').rstrip('/') + '/v1/models')
                data = json.loads(conn.getresponse().read())
            except (OSError, http.client.HTTPException, ValueError) as exc:
                # Enforced routes fail closed; record-only routes keep serving and log the gap.
                return {'checked_at': time.time(), 'ok': not self.enforce, 'served': None,
                        'expected_root': self.root, 'root_matches': False, 'enforced': self.enforce,
                        'listing_error': f'{type(exc).__name__}: {exc}'}
            row = next((m for m in data.get('data', []) if m.get('id') == self.model), None)
            matches = bool(row and row.get('root') == self.root and (row.get('max_model_len') or 0) >= self.min_context)
            ok = matches if self.enforce else bool(row and (row.get('max_model_len') or 0) >= self.min_context)
            self.cached = {'checked_at': time.time(), 'ok': ok, 'served': row, 'expected_root': self.root,
                           'root_matches': matches, 'enforced': self.enforce}
            return self.cached


class Trace:
    def __init__(self, directory, role, route):
        self.dir = Path(directory)
        self.role, self.route = role, route
        (self.dir / 'images').mkdir(parents=True, exist_ok=True)
        (self.dir / 'tools').mkdir(exist_ok=True)
        self.lock = threading.Lock()
        self.log = (self.dir / 'requests.jsonl').open('a', buffering=1)
        self.seq = 0
        self.prev_messages, self.prev_prompt, self.prev_full = [], [], []
        self.summary = {'role': role, 'route': route, 'requests': 0, 'errors': 0, 'prompt_tokens': 0,
                        'completion_tokens': 0, 'images_sent': 0, 'identity_refusals': 0}

    def image_ref(self, url):
        match = DATA_URL.fullmatch(url)
        if not match:
            return {'url': url[:200]}
        raw = base64.b64decode(match[2])
        digest = hashlib.sha256(raw).hexdigest()
        ext = match[1].split('/')[1].replace('jpeg', 'jpg')
        path = self.dir / 'images' / f'{digest}.{ext}'
        if not path.exists():
            tmp = path.with_suffix(path.suffix + '.tmp')
            tmp.write_bytes(raw)
            tmp.replace(path)
        return {'sha256': digest, 'mime': match[1], 'bytes': len(raw), 'file': f'images/{path.name}'}

    def canonical(self, message):
        content = message.get('content')
        if isinstance(content, list):
            parts = []
            for part in content:
                if isinstance(part, dict) and part.get('type') == 'image_url':
                    part = {**part, 'image_url': self.image_ref(part['image_url'].get('url', ''))}
                parts.append(part)
            message = {**message, 'content': parts}
        return message

    def begin(self, body):
        messages = [self.canonical(m) for m in body.get('messages', [])]
        keys = [json.dumps(m, sort_keys=True, ensure_ascii=False) for m in messages]
        tools = body.get('tools')
        tools_sha = None
        if tools is not None:
            raw = json.dumps(tools, sort_keys=True, ensure_ascii=False).encode()
            tools_sha = hashlib.sha256(raw).hexdigest()
            path = self.dir / 'tools' / f'{tools_sha}.json'
            if not path.exists():
                path.write_bytes(raw)
        params = {k: v for k, v in body.items() if k not in ('messages', 'tools')}
        return {'messages': messages, 'keys': keys, 'tools_sha256': tools_sha, 'params': params}

    def finish(self, started, req, status, response, identity, error=None):
        if response.get('upstream_errors'):
            extra = 'Upstream response error: ' + json.dumps(response['upstream_errors'], ensure_ascii=False)
            error = f'{error}; {extra}' if error else extra
        with self.lock:
            self.seq += 1
            k = 0
            for old, new in zip(self.prev_messages, req['keys']):
                if old != new:
                    break
                k += 1
            prompt = response.get('prompt_token_ids') or []
            completion = response.get('completion_token_ids') or []
            new_messages = req['messages'][k:]
            images = [p['image_url'] for m in new_messages if isinstance(m.get('content'), list)
                      for p in m['content'] if isinstance(p, dict) and p.get('type') == 'image_url']
            record = {
                'seq': self.seq, 'role': self.role, 'route': self.route, 'started_at': started,
                'finished_at': time.time(), 'status': status, 'error': error, 'identity': identity,
                'request': {'params': req['params'], 'tools_sha256': req['tools_sha256'],
                            'messages_total': len(req['messages']), 'messages_reused': k,
                            'append_only': k == len(self.prev_messages), 'new_messages': new_messages,
                            'new_images': images},
                'prompt': {'n_tokens': len(prompt), 'from_prev_prompt': common_prefix(self.prev_prompt, prompt),
                           'reusable_prefix_tokens': common_prefix(self.prev_full, prompt)},
                'response': {k2: v for k2, v in response.items() if k2 != 'prompt_token_ids'},
            }
            self.log.write(json.dumps(record, ensure_ascii=False) + '\n')
            s = self.summary
            s['requests'] += 1
            s['errors'] += bool(error) or status != 200
            s['identity_refusals'] += bool(identity and not identity.get('ok'))
            usage = response.get('usage') or {}
            s['prompt_tokens'] += usage.get('prompt_tokens') or len(prompt)
            s['completion_tokens'] += usage.get('completion_tokens') or len(completion)
            s['images_sent'] += len(images)
            s['updated_at'] = time.time()
            tmp = self.dir / 'summary.json.tmp'
            tmp.write_text(json.dumps(s, indent=1) + '\n')
            tmp.replace(self.dir / 'summary.json')
            if status == 200 and not error and prompt:
                self.prev_messages, self.prev_prompt, self.prev_full = req['keys'], prompt, prompt + completion


class Collector:
    """Assemble choice 0 of a streamed or plain chat completion."""

    def __init__(self, started):
        self.started = started
        self.out = {'id': None, 'model': None, 'reasoning': '', 'content': '', 'tool_calls': [],
                    'finish_reason': None, 'stop_reason': None, 'completion_token_ids': [],
                    'usage': None, 'prompt_token_ids': None, 'ttft_s': None}

    def add(self, chunk):
        out = self.out
        if chunk.get('error') is not None:
            out.setdefault('upstream_errors', []).append(chunk['error'])
        out['id'] = out['id'] or chunk.get('id')
        out['model'] = chunk.get('model') or out['model']
        if chunk.get('prompt_token_ids') is not None:
            out['prompt_token_ids'] = chunk['prompt_token_ids']
        if chunk.get('usage'):
            out['usage'] = chunk['usage']
        for choice in chunk.get('choices') or []:
            if choice.get('index', 0) != 0:
                continue
            delta = choice.get('delta') or choice.get('message') or {}
            if choice.get('token_ids'):
                if out['ttft_s'] is None:
                    out['ttft_s'] = round(time.time() - self.started, 3)
                out['completion_token_ids'].extend(choice['token_ids'])
            for field in ('reasoning', 'reasoning_content'):
                if delta.get(field):
                    out['reasoning'] += delta[field]
                    break
            if delta.get('content'):
                out['content'] += delta['content']
            for call in delta.get('tool_calls') or []:
                index = call.get('index', len(out['tool_calls']))
                while len(out['tool_calls']) <= index:
                    out['tool_calls'].append({'id': None, 'name': '', 'arguments': ''})
                slot = out['tool_calls'][index]
                slot['id'] = call.get('id') or slot['id']
                function = call.get('function') or {}
                slot['name'] += function.get('name') or ''
                slot['arguments'] += function.get('arguments') or ''
            if choice.get('finish_reason'):
                out['finish_reason'] = choice['finish_reason']
                out['stop_reason'] = choice.get('stop_reason')


def strip(chunk):
    for key in STRIP_TOP:
        chunk.pop(key, None)
    for choice in chunk.get('choices') or []:
        choice.pop('token_ids', None)
    return chunk


def make_handler(upstream, trace, identity, expect_tools, allowed_models, session_key=None, use_session_buffer=False):
    origin = urlsplit(upstream)

    class Handler(BaseHTTPRequestHandler):
        protocol_version = 'HTTP/1.0'

        def log_message(self, *args):
            pass

        def connect(self):
            return http.client.HTTPConnection(origin.hostname, origin.port or 80, timeout=7200)

        def upstream_path(self):
            return (origin.path or '').rstrip('/') + (self.path if self.path.startswith('/') else '/' + self.path)

        def reply(self, status, payload):
            data = json.dumps(payload).encode()
            self.send_response(status)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            conn = self.connect()
            conn.request('GET', self.upstream_path())
            resp = conn.getresponse()
            data = resp.read()
            self.send_response(resp.status)
            self.send_header('Content-Type', resp.getheader('Content-Type', 'application/json'))
            self.send_header('Content-Length', str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_POST(self):
            raw = self.rfile.read(int(self.headers.get('Content-Length', 0)))
            if not self.path.rstrip('/').endswith('/chat/completions'):
                return self.reply(404, {'error': {'message': 'only chat completions are routed'}})
            started = time.time()
            body = json.loads(raw)
            dropped_empty_tools = body.get('tools') == [] and not expect_tools
            if dropped_empty_tools:
                # pi-ai sends an empty tools array when the history contains tool calls; vLLM rejects
                # it with 400. Omitting an empty array is semantically identical; the record keeps a flag.
                del body['tools']
            if bool(body.get('tools')) != expect_tools or body.get('model') not in allowed_models:
                with (trace.dir / 'route-rejections.jsonl').open('a') as audit:
                    audit.write(json.dumps({'at': started, 'model': body.get('model'), 'tools': bool(body.get('tools'))}) + '\n')
                return self.reply(400, {'error': {'message': f'{trace.role} route contract rejected this request', 'type': 'route_contract'}})
            body['return_token_ids'] = True
            if session_key:
                body['user'] = session_key  # router session binding (KV affinity); recorded in params
            req = trace.begin(body)
            req['params']['dropped_empty_tools'] = dropped_empty_tools
            collector = Collector(started)
            status, error, ident = 0, None, None
            conn = None
            try:
                ident = identity.check()
                if not ident['ok']:
                    status, error = 503, 'served-model identity mismatch; request refused'
                    self.reply(503, {'error': {'message': error, 'type': 'identity'}})
                    return
                conn = self.connect()
                headers = {'Content-Type': 'application/json',
                           'Authorization': self.headers.get('Authorization', 'Bearer local')}
                if use_session_buffer:
                    headers['X-Behavior-Session-Id'] = session_key
                    conn.connect()
                    conn.sock.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
                    conn.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_KEEPIDLE, 30)
                    conn.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_KEEPINTVL, 10)
                    conn.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_KEEPCNT, 6)
                conn.request('POST', self.upstream_path(), json.dumps(body).encode(), headers)
                if use_session_buffer:
                    # The router can hold the session without sending HTTP headers.
                    conn.sock.settimeout(None)
                resp = conn.getresponse()
                status = resp.status
                self.send_response(status)
                self.send_header('Content-Type', resp.getheader('Content-Type', 'text/event-stream'))
                self.send_header('Cache-Control', 'no-cache')
                self.end_headers()
                if status != 200:
                    data = resp.read()
                    error = data.decode(errors='replace')[:4000]
                    self.wfile.write(data)
                elif not body.get('stream'):
                    data = json.loads(resp.read())
                    collector.add(data)
                    for choice in data.get('choices') or []:
                        if choice.get('index', 0) == 0 and choice.get('token_ids'):
                            collector.out['completion_token_ids'] = choice['token_ids']
                    self.wfile.write(json.dumps(strip(data)).encode())
                else:
                    while True:
                        line = resp.readline()
                        if not line:
                            break
                        if line.startswith(b'data: ') and not line.startswith(b'data: [DONE]'):
                            try:
                                chunk = json.loads(line[6:])
                            except ValueError:
                                pass
                            else:
                                collector.add(chunk)
                                line = b'data: ' + json.dumps(strip(chunk), ensure_ascii=False).encode() + b'\n'
                        self.wfile.write(line)
                        if line.strip() == b'' or line.startswith(b'data: [DONE]'):
                            self.wfile.flush()
            except (OSError, http.client.HTTPException, ValueError) as exc:
                error = f'{type(exc).__name__}: {exc}'
                if not status:
                    status = 502
                    try:
                        self.reply(502, {'error': {'message': error}})
                    except OSError:
                        pass
            finally:
                if conn is not None:
                    conn.close()
                trace.finish(started, req, status, collector.out, ident, error)

    return Handler


def start(upstream, trace_dir, *, role, model, root, expect_tools, allowed_models, enforce=True,
          session_key=None, use_session_buffer=False):
    if use_session_buffer and not session_key:
        raise ValueError('session buffering requires a session key')
    trace = Trace(trace_dir, role, upstream)
    identity = Identity(upstream, model, root, enforce=enforce)
    server = ThreadingHTTPServer(('127.0.0.1', 0), make_handler(
        upstream.rstrip('/'), trace, identity, expect_tools, set(allowed_models), session_key, use_session_buffer))
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, server.server_address[1], identity
