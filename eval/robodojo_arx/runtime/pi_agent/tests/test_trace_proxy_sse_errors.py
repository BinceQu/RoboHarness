"""Trace HTTP-200 provider failures without changing the forwarded completion."""
from copy import deepcopy
import http.client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import importlib.util
import json
from pathlib import Path
import tempfile
import threading
import time
import unittest


source = Path(__file__).resolve().parents[1] / 'trace_proxy.py'
spec = importlib.util.spec_from_file_location('trace_proxy_sse_under_test', source)
proxy = importlib.util.module_from_spec(spec)
spec.loader.exec_module(proxy)


class TraceSSEErrors(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.trace = proxy.Trace(self.root)
        self.addCleanup(self.trace.log.close)

    def body(self, text='session'):
        return {'model': 'fixture', 'stream': True,
                'messages': [{'role': 'user', 'content': text}]}

    def round_trip(self, chunks):
        """Use the production handler against a real local streaming origin."""
        upstream_body = b''.join(b'data: ' + json.dumps(c, ensure_ascii=False).encode()
                                 + b'\n\n' for c in chunks) + b'data: [DONE]\n\n'

        class Origin(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                self.rfile.read(int(self.headers.get('Content-Length', 0)))
                self.send_response(200)
                self.send_header('Content-Type', 'text/event-stream')
                self.send_header('Content-Length', str(len(upstream_body)))
                self.end_headers()
                self.wfile.write(upstream_body)

        origin = ThreadingHTTPServer(('127.0.0.1', 0), Origin)
        handler = proxy.make_handler(f'http://127.0.0.1:{origin.server_port}', self.trace)
        server = ThreadingHTTPServer(('127.0.0.1', 0), handler)
        for service in (origin, server):
            threading.Thread(target=service.serve_forever, daemon=True).start()
        connection = http.client.HTTPConnection('127.0.0.1', server.server_port, timeout=5)
        try:
            connection.request('POST', '/v1/chat/completions', json.dumps(self.body()),
                               {'Content-Type': 'application/json'})
            response = connection.getresponse()
            status, forwarded = response.status, response.read()
        finally:
            connection.close()
            for service in (server, origin):
                service.shutdown()
                service.server_close()
        records = [json.loads(line) for line in (self.root/'requests.jsonl').read_text().splitlines()]
        return status, forwarded, records[-1], json.loads((self.root/'summary.json').read_text())

    def test_successful_stream_retains_forwarding_and_trace_contract(self):
        chunks = [
            {'id': 'good', 'prompt_token_ids': [10, 11], 'choices': [
                {'index': 0, 'delta': {'reasoning_content': 'check'}, 'token_ids': [20]}]},
            {'id': 'good', 'choices': [{'index': 0, 'delta': {'content': 'done'},
                                      'token_ids': [21], 'finish_reason': 'stop'}],
             'usage': {'prompt_tokens': 2, 'completion_tokens': 2}},
        ]
        original = deepcopy(chunks)
        status, forwarded, record, summary = self.round_trip(chunks)
        expected_chunks = [
            {'id': 'good', 'choices': [{'index': 0, 'delta': {'reasoning_content': 'check'}}]},
            {'id': 'good', 'choices': [{'index': 0, 'delta': {'content': 'done'}, 'finish_reason': 'stop'}],
             'usage': {'prompt_tokens': 2, 'completion_tokens': 2}},
        ]
        expected = b''.join(b'data: ' + json.dumps(c, ensure_ascii=False).encode() + b'\n\n'
                            for c in expected_chunks) + b'data: [DONE]\n\n'
        self.assertEqual(status, 200)
        self.assertEqual(forwarded, expected)
        self.assertEqual(chunks, original)
        self.assertIsNone(record['error'])
        self.assertNotIn('upstream_errors', record['response'])
        self.assertEqual(record['response']['completion_token_ids'], [20, 21])
        self.assertEqual(record['response']['reasoning'], 'check')
        self.assertEqual(record['response']['content'], 'done')
        self.assertEqual(record['response']['finish_reason'], 'stop')
        self.assertEqual(summary['errors'], 0)
        self.assertEqual(summary['prompt_tokens'], 2)
        self.assertEqual(summary['completion_tokens'], 2)

    def test_http_200_sse_errors_are_forwarded_preserved_and_counted_once(self):
        errors = [{'message': 'Failed to apply Qwen3VLProcessor: 图片 360x1',
                   'type': 'BadRequestError', 'code': 400, 'param': 'images'},
                  {'message': 'processor aborted'}]
        chunks = [{'error': error} for error in errors]
        status, forwarded, record, summary = self.round_trip(chunks)
        expected = b''.join(b'data: ' + json.dumps(c, ensure_ascii=False).encode() + b'\n\n'
                            for c in chunks) + b'data: [DONE]\n\n'
        self.assertEqual((status, record['status']), (200, 200))
        self.assertEqual(forwarded, expected)
        self.assertEqual(record['response']['upstream_errors'], errors)
        self.assertIn(errors[0]['message'], record['error'])
        self.assertEqual(record['response']['tool_calls'], [])
        self.assertEqual(record['response']['content'], '')
        self.assertIsNone(record['response']['finish_reason'])
        self.assertEqual(summary['errors'], 1)
        self.assertEqual(summary['requests'], 1)
        self.assertNotIn('score', record)

    def test_partial_failed_stream_does_not_replace_successful_reuse_baseline(self):
        good_req = self.trace.begin(self.body('good'))
        good = proxy.Collector(time.time())
        good.add({'id': 'good', 'prompt_token_ids': [1, 2], 'choices': [
            {'index': 0, 'delta': {'content': 'done'}, 'token_ids': [3], 'finish_reason': 'stop'}]})
        self.trace.finish(time.time(), good_req, 200, good.out)
        baseline = deepcopy((self.trace.prev_messages, self.trace.prev_prompt, self.trace.prev_full))
        bad_req = self.trace.begin(self.body('different'))
        failed = proxy.Collector(time.time())
        failed.add({'id': 'partial', 'prompt_token_ids': [4, 5], 'choices': [
            {'index': 0, 'delta': {'content': 'unfinished'}, 'token_ids': [6]}]})
        failed.add({'error': {'message': 'stream failed after prefill'}})
        self.trace.finish(time.time(), bad_req, 200, failed.out)
        self.assertEqual((self.trace.prev_messages, self.trace.prev_prompt, self.trace.prev_full), baseline)
        resumed = proxy.Trace(self.root)
        try:
            self.assertEqual((resumed.prev_messages, resumed.prev_prompt, resumed.prev_full), baseline)
            self.assertEqual(resumed.summary['requests'], 2)
            self.assertEqual(resumed.summary['errors'], 1)
        finally:
            resumed.log.close()

    def test_original_transport_error_and_provider_error_both_survive(self):
        collector = proxy.Collector(time.time())
        collector.add({'error': {'message': 'provider failure', 'code': 'original'}})
        self.trace.finish(time.time(), self.trace.begin(self.body()), 200, collector.out,
                          'OSError: socket closed')
        record = json.loads((self.root/'requests.jsonl').read_text())
        self.assertIn('OSError: socket closed', record['error'])
        self.assertIn('provider failure', record['error'])
        self.assertEqual(record['response']['upstream_errors'][0]['code'], 'original')
        self.assertEqual(self.trace.summary['errors'], 1)


if __name__ == '__main__':
    unittest.main()
