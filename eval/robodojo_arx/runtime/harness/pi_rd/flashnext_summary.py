"""Strict summary-model routing for native Pi compaction, scoped by evaluator launcher.

Tool-bearing policy requests retain the evaluator's original connection path.
Every tool-free chat request, including native compaction retries, uses the
configured summary model endpoint. An unavailable or mismatched summary service
fails explicitly; it never falls back to the policy model.
"""
from __future__ import annotations

import hashlib
import http.client
import io
import json
import os
from pathlib import Path
import sys
import threading
import time
from urllib.parse import urlsplit

MODEL = 'Qwen3.8-Flash-Next-FP8'
POLICY_ID = 'robodojo_summary_flashnext_only_v1'
POLICY_FILE = Path(os.environ['ROBOT_SUMMARY_POLICY_FILE']) if os.environ.get('ROBOT_SUMMARY_POLICY_FILE') else None
_AUDIT_LOCK = threading.Lock()


def _read_policy(path, host):
    if path is None:
        raise ValueError('Summary policy path is required')
    raw = Path(path).read_bytes()
    cfg = json.loads(raw)
    if cfg.get('id') != POLICY_ID or cfg.get('fallback') != 'none':
        raise ValueError('Summary policy must require explicit summary routing with no model fallback')
    configured_model = cfg.get('model') or MODEL
    if MODEL and configured_model != MODEL:
        raise ValueError(f'Summary policy model {configured_model!r} does not match expected {MODEL!r}')
    response_models = cfg.get('allowed_response_models', [configured_model])
    if not isinstance(response_models, list) or not response_models or configured_model not in response_models:
        raise ValueError('Summary policy allowed_response_models must include the configured model')
    endpoints = cfg.get('endpoints') or {}
    endpoint = endpoints.get(host) or endpoints.get('default')
    if not endpoint:
        raise ValueError(f'No summary endpoint configured for host {host!r}')
    origin = urlsplit(endpoint)
    if origin.scheme not in ('http', 'https') or not origin.hostname or origin.username or origin.password:
        raise ValueError('Invalid summary endpoint URL')
    return cfg, origin, hashlib.sha256(raw).hexdigest(), endpoint


def _host():
    campaign = os.environ.get('RDLIVE_CAMPAIGN', '')
    host = Path(campaign).name if campaign else ''
    if host and host not in ('.', '..'):
        return host
    for arg in sys.argv[1:]:
        parts = Path(arg).parts
        if 'campaigns' in parts:
            i = parts.index('campaigns')
            if i + 1 < len(parts) and parts[i + 1] not in ('.', '..'):
                return parts[i + 1]
    raise ValueError('Cannot identify this evaluator host for summary routing')


def _start_ticks():
    try:
        return int(Path('/proc/self/stat').read_text().rsplit(')', 1)[1].split()[19])
    except OSError:
        return None


def _write(path, value):
    path = Path(path)
    tmp = path.with_name(path.name + f'.{os.getpid()}.{time.monotonic_ns()}.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2))
    tmp.replace(path)


def _audit(trace, value):
    with _AUDIT_LOCK, (trace.dir / 'summary-routing-audit.jsonl').open('a') as out:
        out.write(json.dumps({'at': time.time(), 'policy_id': POLICY_ID, **value}) + '\n')


class _VerifiedResponse:
    """Validate the actual response model before forwarding any summary bytes."""
    def __init__(self, response, stream, allowed_models=None):
        self.response = response
        self.lines = []
        self.payload = None
        self.model = None
        if stream:
            size = 0
            while self.model is None:
                line = response.readline()
                if not line:
                    raise ValueError('Summary response ended before its model identity')
                self.lines.append(line)
                size += len(line)
                if size > 16 * 1024 * 1024:
                    raise ValueError('Summary identity prefix exceeded limit')
                if not line.startswith(b'data:'):
                    continue
                data = line[5:].strip()
                if data == b'[DONE]':
                    raise ValueError('Summary response ended without model identity')
                event = json.loads(data)
                if event.get('error'):
                    raise ValueError('Summary response returned an embedded error')
                if event.get('model'):
                    self.model = event['model']
        else:
            raw = response.read()
            event = json.loads(raw)
            self.model = event.get('model')
            self.payload = io.BytesIO(raw)
        if self.model not in (allowed_models or [MODEL]):
            raise ValueError(f'Summary response model mismatch: {self.model!r}')
        self.lines = iter(self.lines)

    def __getattr__(self, name):
        return getattr(self.response, name)

    def readline(self, *args):
        return next(self.lines, None) or self.response.readline(*args)

    def read(self, *args):
        return self.payload.read(*args) if self.payload is not None else self.response.read(*args)


def install(trace_proxy, policy_file=POLICY_FILE, host=None):
    if trace_proxy.__dict__.get('_flashnext_summary_installed'):
        return
    host = host or _host()
    _read_policy(policy_file, host)
    original_make = trace_proxy.make_handler

    def make_handler(upstream, trace, *args, **kwargs):
        handler = original_make(upstream, trace, *args, **kwargs)
        post, open_upstream = handler.do_POST, handler.open_upstream
        cfg, origin, digest, endpoint = _read_policy(policy_file, host)
        _write(trace.dir / 'summary-routing.json', {
            'id': POLICY_ID, 'at': time.time(), 'pid': os.getpid(),
            'start_ticks': _start_ticks(), 'host': host, 'model': MODEL,
            'summary_endpoint': endpoint, 'policy_upstream': upstream,
            'fallback': 'none', 'policy_sha256': digest,
        })

        def do_POST(self):
            if not self.path.rstrip('/').endswith('/chat/completions'):
                return post(self)
            raw = self.rfile.read(int(self.headers.get('Content-Length', 0)))
            body = json.loads(raw)
            if not body.get('tools'):
                _read_policy(policy_file, host)
                accounting = trace.dir / 'summary-queue-accounting.json'
                try:
                    previous = json.loads(accounting.read_text())
                except (OSError, ValueError):
                    previous = {}
                _write(accounting, {**previous, 'accounting_ready': False,
                    'since': previous.get('since', time.time()), 'at': time.time(),
                    'reason': 'summary_per_session_queue_telemetry_unavailable',
                    'summary_model': MODEL, 'same_session': True})
                body['model'] = MODEL
                raw = json.dumps(body).encode()
            self.rfile = io.BytesIO(raw)
            self.headers.replace_header('Content-Length', str(len(raw)))
            return post(self)

        def routed_upstream(self, payload, auth):
            body = json.loads(payload)
            if body.get('tools'):
                return open_upstream(self, payload, auth)
            cfg, origin, digest, endpoint = _read_policy(policy_file, host)
            if body.get('model') != MODEL:
                raise ValueError('A summary request bypassed the configured summary model pin')
            conn = None
            response = None
            started = time.time()
            try:
                conn_cls = http.client.HTTPSConnection if origin.scheme == 'https' else http.client.HTTPConnection
                default_port = 443 if origin.scheme == 'https' else 80
                conn = conn_cls(origin.hostname, origin.port or default_port, timeout=7200)
                path = origin.path.rstrip('/') + self.path
                conn.request('POST', path, payload,
                             {'Content-Type': 'application/json', 'Authorization': 'Bearer local'})
                response = conn.getresponse()
                if response.status != 200:
                    _audit(trace, {'event': 'summary_upstream_error', 'started_at': started,
                                  'status': response.status, 'endpoint': endpoint,
                                  'model': MODEL, 'fallback': False, 'user': body.get('user')})
                    return response
                verified = _VerifiedResponse(response, bool(body.get('stream')), cfg.get('allowed_response_models', [MODEL]))
                _audit(trace, {'event': 'summary_model_verified', 'started_at': started,
                              'response_model': verified.model, 'requested_model': body['model'],
                              'endpoint': endpoint, 'policy_sha256': digest,
                              'fallback': False, 'user': body.get('user')})
                return verified
            except Exception as exc:
                if response is not None:
                    response.close()
                if conn is not None:
                    conn.close()
                _audit(trace, {'event': 'summary_route_error', 'started_at': started,
                              'model': MODEL, 'error': str(exc), 'fallback': False,
                              'endpoint': endpoint, 'user': body.get('user')})
                raise

        handler.do_POST = do_POST
        handler.open_upstream = routed_upstream
        return handler

    trace_proxy.make_handler = make_handler
    trace_proxy._flashnext_summary_installed = True
