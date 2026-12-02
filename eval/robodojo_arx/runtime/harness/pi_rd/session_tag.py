"""Tag every chat request of one episode with a stable session id for the instance router.

An OpenAI-compatible session router can schedule and count sessions; untagged requests are anonymous, stay on A and lose
KV locality. OpenAI format: body.user = "robodojo_session_<id>" (letters, digits, _ and - only). The id is the
run id (ROBOT_RUN_ID), unchanged across turns, compaction, 64k segments and resumes of the same episode.
"""
import io
import json
import os
import re


def session_user(run_id: str) -> str:
    return 'robodojo_session_' + re.sub(r'[^A-Za-z0-9_-]', '_', run_id)


def install(trace_proxy):
    run_id = os.environ.get('ROBOT_RUN_ID', '')
    if not run_id or trace_proxy.__dict__.get('_session_tag_installed'):
        return
    trace_proxy._session_tag_installed = True
    user = session_user(run_id)
    original_make = trace_proxy.make_handler

    def make_handler(upstream, trace, *args, **kwargs):
        handler = original_make(upstream, trace, *args, **kwargs)
        post = handler.do_POST

        def do_POST(self):
            if not self.path.rstrip('/').endswith('/chat/completions'):
                return post(self)
            body = json.loads(self.rfile.read(int(self.headers.get('Content-Length', 0))))
            body['user'] = user
            data = json.dumps(body).encode()
            self.rfile = io.BytesIO(data)
            self.headers.replace_header('Content-Length', str(len(data)))
            return post(self)

        handler.do_POST = do_POST
        return handler
    trace_proxy.make_handler = make_handler
