"""Pinned native pi trace proxy with durable terminal-event ordering.

Derived from official_eval_harness/pi_agent/trace_proxy.py; the exact source
receipt is retained with this candidate's qualification. Persist a completion
before exposing its terminal marker so pi exit cannot race the trace writer.

Every chat request is forwarded unchanged except for ``return_token_ids``,
so vLLM reports the exact prompt and completion token ids. The trace keeps
each request as a delta against the previous one (messages, prompt token ids)
plus the full streamed completion, which reconstructs every token of the
trajectory without storing quadratic prompt copies. Images are stored once
by sha256. Prefix reuse against the previous prompt+completion is measured
per request, which is the upper bound of the server's prefix-cache hit rate.

With a segment limit, an agent request (one that offers tools) never makes
prompt + completion exceed it: the stream is aborted just before the token
that would pass the limit and pi receives finish_reason "length". pi treats
a length stop below its max_tokens as a truncated response: it omits that
attempt from the session (a context_edit), compacts, and retries the turn in
the next segment. The aborted attempt stays in the trace with
``segment_cut`` set; it is not part of any sub-trajectory. pi gives up
after one failed compact-and-retry, so the agent request after a cut is
never cut; if it passes the limit it is marked ``segment_over`` instead.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import http.client
import json
import os
from pathlib import Path
import re
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit

STRIP_TOP = ('prompt_token_ids', 'prompt_text', 'prompt_logprobs', 'kv_transfer_params')
DATA_URL = re.compile(r'data:(image/[a-z0-9.+-]+);base64,(.*)', re.S)


def common_prefix(a, b):
    n = min(len(a), len(b))
    i = 0
    # Compare in large slices first; prompts share long prefixes.
    step = 4096
    while i + step <= n and a[i:i + step] == b[i:i + step]:
        i += step
    while i < n and a[i] == b[i]:
        i += 1
    return i


class Trace:
    def __init__(self, directory):
        self.dir = Path(directory)
        (self.dir / 'images').mkdir(parents=True, exist_ok=True)
        (self.dir / 'tools').mkdir(exist_ok=True)
        self.lock = threading.Lock()
        self.log = (self.dir / 'requests.jsonl').open('a', buffering=1)
        # Only these RD deployments opt in; other experiments retain their trace behavior.
        parts = self.dir.parts
        self.rd_run = next((parts[i+3] for i in range(len(parts)-5)
                            if parts[i] == 'deployment' and parts[i+1].startswith('live')
                            and parts[i+2] == 'agents' and parts[i+4:i+6] == ('pi', 'llm_trace')), None)
        self.rd_pending = {}
        self.rd_start = None
        if self.rd_run is not None:
            try:
                self.rd_start = Path('/proc/self/stat').read_text().rsplit(')', 1)[1].split()[19]
            except (OSError, IndexError):
                pass
            self._rd_activity_publish()
        self.seq = 0
        self.prev_messages = []
        self.prev_prompt = []
        self.prev_full = []
        self.restore()
        self.summary = self.load_summary()

    def _rd_activity_publish(self):
        if self.rd_run is None:
            return
        record = {'schema': 'rd-request-activity-v1', 'run_id': self.rd_run,
                  'pid': os.getpid(), 'start_ticks': self.rd_start,
                  'at': time.time(), 'pending': list(self.rd_pending.values())}
        target = self.dir / 'request_activity.json'
        tmp = target.with_name(target.name + '.' + str(os.getpid()) + '.tmp')
        try:
            with tmp.open('w') as stream:
                json.dump(record, stream)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(tmp, target)
        except OSError as exc:
            # Optional liveness evidence must never interrupt the model or its trace.
            print('[rd-request-activity]', type(exc).__name__, flush=True)

    def _rd_activity_begin(self, body):
        if self.rd_run is None:
            return None
        token = str(os.getpid()) + '-' + str(time.monotonic_ns())
        with self.lock:
            self.rd_pending[token] = {'id': token, 'started_at': time.time(),
                                      'router_user': body.get('user')}
            self._rd_activity_publish()
        return token

    def _rd_activity_end(self, req):
        token = req.get('_rd_activity_id')
        if token is not None:
            with self.lock:
                self.rd_pending.pop(token, None)
                self._rd_activity_publish()

    def restore(self):
        """A resumed pi process continues the same delta chain."""
        prompt = []
        with (self.dir / 'requests.jsonl').open() as stream:
            for line in stream:
                try:
                    record = json.loads(line)
                except ValueError:
                    continue  # A torn final line from a killed process.
                self.seq = max(self.seq, record['seq'])
                if record['status'] != 200 or record.get('error') or not record['prompt']['n_tokens']:
                    continue
                prompt = prompt[:record['prompt']['from_prev_prompt']] + record['prompt']['tail_ids']
                request = record['request']
                new = [json.dumps(m, sort_keys=True, ensure_ascii=False) for m in request['new_messages']]
                self.prev_messages = self.prev_messages[:request['messages_reused']] + new
                self.prev_prompt = prompt
                self.prev_full = prompt + record['response'].get('completion_token_ids', [])

    def load_summary(self):
        try:
            return json.loads((self.dir / 'summary.json').read_text())
        except (FileNotFoundError, ValueError):
            return {'requests': 0, 'errors': 0, 'prompt_tokens': 0, 'completion_tokens': 0,
                    'reusable_prefix_tokens': 0, 'append_only_violations': 0,
                    'processes': 0}

    def image_ref(self, url):
        match = DATA_URL.fullmatch(url)
        if not match:
            return {'url': url}
        raw = base64.b64decode(match[2])
        digest = hashlib.sha256(raw).hexdigest()
        ext = match[1].split('/')[1].replace('jpeg', 'jpg')
        path = self.dir / 'images' / f'{digest}.{ext}'
        if not path.exists():
            tmp = path.with_suffix(path.suffix + '.tmp')
            tmp.write_bytes(raw)
            tmp.replace(path)
        return {'sha256': digest, 'mime': match[1], 'file': f'images/{path.name}'}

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
        return {'messages': messages, 'keys': keys, 'tools_sha256': tools_sha, 'params': params,
                '_rd_activity_id': self._rd_activity_begin(body)}

    def finish(self, started, req, status, response, error=None):
        self._rd_activity_end(req)
        if response.get('upstream_errors'):
            # A provider may send an error-only SSE event after HTTP 200. Keep
            # the exact error objects in the response, and count the request as
            # failed without changing the HTTP status or anything sent to pi.
            upstream_error = 'Upstream response error: ' + json.dumps(
                response['upstream_errors'], ensure_ascii=False)
            error = f'{error}; {upstream_error}' if error else upstream_error
        with self.lock:
            self.seq += 1
            k = 0
            for old, new in zip(self.prev_messages, req['keys']):
                if old != new:
                    break
                k += 1
            append_only = k == len(self.prev_messages)
            prompt = response.get('prompt_token_ids') or []
            completion = response.get('completion_token_ids') or []
            from_prev = common_prefix(self.prev_prompt, prompt)
            reusable = common_prefix(self.prev_full, prompt)
            record = {
                'seq': self.seq, 'pid': os.getpid(), 'started_at': started, 'finished_at': time.time(),
                'ttft_s': response.get('ttft_s'), 'status': status, 'error': error,
                'request': {'params': req['params'], 'tools_sha256': req['tools_sha256'],
                            'messages_total': len(req['messages']), 'messages_reused': k,
                            'append_only': append_only, 'new_messages': req['messages'][k:]},
                'prompt': {'n_tokens': len(prompt), 'from_prev_prompt': from_prev,
                           'tail_ids': prompt[from_prev:]},
                'reuse': {'reusable_prefix_tokens': reusable,
                          'ratio': round(reusable / len(prompt), 4) if prompt else None},
                'response': {k2: v for k2, v in response.items()
                             if k2 not in ('prompt_token_ids', 'ttft_s')},
            }
            self.log.write(json.dumps(record, ensure_ascii=False) + '\n')
            self.log.flush()
            os.fsync(self.log.fileno())
            s = self.summary
            s['requests'] += 1
            s['errors'] += bool(error) or status != 200
            usage = response.get('usage') or {}
            s['prompt_tokens'] += usage.get('prompt_tokens') or len(prompt)
            s['completion_tokens'] += usage.get('completion_tokens') or len(completion)
            s['reusable_prefix_tokens'] += reusable
            s['append_only_violations'] += 0 if append_only or not self.prev_messages else 1
            s['reuse_ratio'] = round(s['reusable_prefix_tokens'] / s['prompt_tokens'], 4) if s['prompt_tokens'] else None
            s['updated_at'] = time.time()
            tmp = self.dir / 'summary.json.tmp'
            tmp.write_text(json.dumps(s, indent=1) + '\n')
            tmp.replace(self.dir / 'summary.json')
            if status == 200 and not error and prompt:
                self.prev_messages = req['keys']
                self.prev_prompt = prompt
                self.prev_full = prompt + completion


class Collector:
    """Assemble one streamed chat completion, choice 0."""

    def __init__(self, started):
        self.started = started
        self.out = {'id': None, 'reasoning': '', 'content': '', 'tool_calls': [],
                    'finish_reason': None, 'stop_reason': None, 'completion_token_ids': [],
                    'usage': None, 'prompt_token_ids': None, 'ttft_s': None}

    def add(self, chunk):
        out = self.out
        if chunk.get('error') is not None:
            out.setdefault('upstream_errors', []).append(chunk['error'])
        out['id'] = out['id'] or chunk.get('id')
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


def passes_limit(chunk, out, limit):
    """Whether forwarding ``chunk`` would make prompt + completion exceed ``limit``."""
    prompt = chunk.get('prompt_token_ids') or out['prompt_token_ids']
    if prompt is None:
        return False
    new = sum(len(c.get('token_ids') or []) for c in chunk.get('choices') or [] if c.get('index', 0) == 0)
    return len(prompt) + len(out['completion_token_ids']) + new > limit


def has_tool_call(chunk):
    return any((c.get('delta') or {}).get('tool_calls') for c in chunk.get('choices') or [])


def finishes(chunk):
    return any(c.get('finish_reason') for c in chunk.get('choices') or [])


def cut_chunks(out, limit, model):
    """The finish and usage chunks vLLM would send for a length stop at the current token."""
    out['prompt_token_ids'] = out['prompt_token_ids'] or []
    n_prompt, n_out = len(out['prompt_token_ids']), len(out['completion_token_ids'])
    out.update(finish_reason='length', segment_cut=limit,
               usage={'prompt_tokens': n_prompt, 'completion_tokens': n_out, 'total_tokens': n_prompt + n_out})
    base = {'id': out['id'], 'object': 'chat.completion.chunk', 'created': int(time.time()), 'model': model}
    return [{**base, 'choices': [{'index': 0, 'delta': {}, 'finish_reason': 'length'}]},
            {**base, 'choices': [], 'usage': out['usage']}]


def strip(chunk):
    for key in STRIP_TOP:
        chunk.pop(key, None)
    for choice in chunk.get('choices') or []:
        choice.pop('token_ids', None)
    return chunk


FAILOVER_STATUS = {401, 402, 403, 408, 409, 425, 429, 500, 502, 503, 504}


def make_handler(upstream, trace, segment_tokens=None, authorization=None, fallback_authorizations=None):
    origin = urlsplit(upstream)
    # Whether pi is retrying a cut response (its one compact-and-retry).
    state = {'after_cut': False}

    class Handler(BaseHTTPRequestHandler):
        protocol_version = 'HTTP/1.0'

        def log_message(self, *args):
            pass

        def connect(self):
            port = origin.port or (443 if origin.scheme == 'https' else 80)
            if origin.scheme == 'https':
                return http.client.HTTPSConnection(origin.hostname, port, timeout=7200)
            return http.client.HTTPConnection(origin.hostname, port, timeout=7200)

        def upstream_path(self):
            prefix = (origin.path or '').rstrip('/')
            path = self.path or '/'
            if not path.startswith('/'):
                path = '/' + path
            return prefix + path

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

        def open_upstream(self, payload, auth):
            conn = self.connect()
            conn.request('POST', self.upstream_path(), payload,
                         {'Content-Type': 'application/json', 'Authorization': auth})
            return conn.getresponse()

        def do_POST(self):
            raw = self.rfile.read(int(self.headers.get('Content-Length', 0)))
            if not self.path.rstrip('/').endswith('/chat/completions'):
                return self.passthrough(raw)
            started = time.time()
            body = json.loads(raw)
            if os.environ.get('HEXA_BACKEND_OUTPUT_BUDGET') == '1':
                body.pop('max_tokens', None)
                body.pop('max_completion_tokens', None)
            body['return_token_ids'] = True
            req = trace.begin(body)
            collector = Collector(started)
            status, error = 0, None
            trace_attempted = False
            agent = bool(body.get('tools'))

            def commit_trace():
                nonlocal trace_attempted
                if trace_attempted:
                    return
                # A failed write must not be retried as another trace sequence.
                trace_attempted = True
                out = collector.out
                if agent and segment_tokens and not out.get('segment_cut') and out['finish_reason']:
                    state['after_cut'] = False
                    total = len(out['prompt_token_ids'] or []) + len(out['completion_token_ids'])
                    if total > segment_tokens:
                        out['segment_over'] = segment_tokens
                trace.finish(started, req, status, out, error)

            try:
                auths = [authorization] if authorization else []
                auths.extend(fallback_authorizations or [])
                if not auths:
                    auths = [self.headers.get('Authorization', 'Bearer local')]
                payload = json.dumps(body).encode()
                resp = None
                for index, auth in enumerate(auths):
                    resp = self.open_upstream(payload, auth)
                    if resp.status == 200 or resp.status not in FAILOVER_STATUS or index == len(auths) - 1:
                        break
                    resp.read()
                    resp.close()
                status = resp.status
                self.send_response(status)
                self.send_header('Content-Type', resp.getheader('Content-Type', 'text/event-stream'))
                self.send_header('Cache-Control', 'no-cache')
                self.end_headers()
                if status != 200:
                    data = resp.read()
                    error = data.decode(errors='replace')[:4000]
                    commit_trace()
                    self.wfile.write(data)
                elif not body.get('stream'):
                    data = json.loads(resp.read())
                    collector.add(data)
                    for choice in data.get('choices') or []:
                        if choice.get('index', 0) == 0 and choice.get('token_ids'):
                            collector.out['completion_token_ids'] = choice['token_ids']
                    commit_trace()
                    self.wfile.write(json.dumps(strip(data)).encode())
                else:
                    # Summary requests (no tools) are bounded by pi itself.
                    limit = segment_tokens if agent and not state['after_cut'] else None
                    # Under a limit, tool-call deltas (and all that follows) are
                    # held until the finish chunk: a cut response then carries no
                    # partial tool call, so pi ends the turn and recovers instead
                    # of failing the call and continuing past the limit.
                    held = []
                    terminal = []
                    saw_finish = False

                    def forward_line(value):
                        # Some clients stop at finish_reason before [DONE]. Keep
                        # this tail until its full response/usage is committed.
                        if saw_finish:
                            terminal.append(value)
                        else:
                            self.wfile.write(value)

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
                                if limit and passes_limit(chunk, collector.out, limit):
                                    if chunk.get('prompt_token_ids') is not None:
                                        collector.out['prompt_token_ids'] = chunk['prompt_token_ids']
                                    collector.out['id'] = collector.out['id'] or chunk.get('id')
                                    final_chunks = cut_chunks(collector.out, limit, body.get('model'))
                                    state['after_cut'] = True
                                    commit_trace()
                                    for final in final_chunks:
                                        self.wfile.write(b'data: ' + json.dumps(final).encode() + b'\n\n')
                                    self.wfile.write(b'data: [DONE]\n\n')
                                    self.wfile.flush()
                                    resp.close()  # Drops the upstream socket; vLLM aborts the request on disconnect.
                                    held = []
                                    break
                                collector.add(chunk)
                                if finishes(chunk):
                                    saw_finish = True
                                line = b'data: ' + json.dumps(strip(chunk), ensure_ascii=False).encode() + b'\n'
                                if limit and (held or has_tool_call(chunk)) and not finishes(chunk):
                                    held.append(line)
                                    continue
                        if held and line.startswith(b'data: '):
                            forward_line(b'\n'.join(held) + b'\n')
                            held = []
                        if line.strip() == b'data: [DONE]':
                            commit_trace()
                            self.wfile.write(b''.join(terminal))
                            terminal = []
                            # Preserve the complete SSE terminator while closing
                            # promptly even when an upstream keeps its socket open.
                            self.wfile.write(b'data: [DONE]\n\n')
                            self.wfile.flush()
                            resp.close()
                            break
                        forward_line(line)
                        if not saw_finish and line.strip() == b'':
                            self.wfile.flush()
                    if held:  # A stream that ended without a finish chunk.
                        forward_line(b'\n'.join(held) + b'\n')
                    if terminal:
                        commit_trace()
                        self.wfile.write(b''.join(terminal))
            except (OSError, http.client.HTTPException) as exc:
                error = f'{type(exc).__name__}: {exc}'
                if not status:
                    status = 502
                    try:
                        self.send_response(502)
                        self.send_header('Content-Type', 'application/json')
                        self.end_headers()
                        self.wfile.write(json.dumps({'error': {'message': error}}).encode())
                    except OSError:
                        pass
            finally:
                commit_trace()

        def passthrough(self, raw):
            conn = self.connect()
            conn.request('POST', self.upstream_path(), raw, {'Content-Type': self.headers.get('Content-Type', 'application/json')})
            resp = conn.getresponse()
            data = resp.read()
            self.send_response(resp.status)
            self.send_header('Content-Type', resp.getheader('Content-Type', 'application/json'))
            self.send_header('Content-Length', str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    return Handler


def start(upstream, trace_dir, port=0, segment_tokens=None, authorization=None,
          fallback_authorizations=None):
    """Serve in a daemon thread; return (server, base_url)."""
    trace = Trace(trace_dir)
    trace.summary['processes'] += 1
    server = ThreadingHTTPServer(('127.0.0.1', port),
                                 make_handler(upstream.rstrip('/'), trace, segment_tokens,
                                              authorization, fallback_authorizations))
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, f'http://127.0.0.1:{server.server_address[1]}'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--upstream', required=True)
    parser.add_argument('--trace-dir', type=Path, required=True)
    parser.add_argument('--port', type=int, default=0)
    parser.add_argument('--segment-tokens', type=int)
    args = parser.parse_args()
    server, url = start(args.upstream, args.trace_dir, args.port, args.segment_tokens)
    print(url, flush=True)
    try:
        threading.Event().wait()
    except KeyboardInterrupt:
        server.shutdown()


if __name__ == '__main__':
    main()
