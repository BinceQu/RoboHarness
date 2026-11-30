import hashlib
import json
import socket
import threading
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from tools.util import cli


@contextmanager
def delayed_worker(workspace, delay_seconds, response):
    """Exercise the real socket deadline with seconds scaled to milliseconds."""
    address = "\0arx-x5-" + hashlib.sha256(str(workspace.resolve()).encode()).hexdigest()
    listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    listener.bind(address)
    listener.listen(1)
    listener.settimeout(10)
    stop = threading.Event()
    requests = []
    errors = []

    def serve():
        try:
            with listener.accept()[0] as connection:
                connection.settimeout(10)
                with connection.makefile("rb") as stream:
                    requests.append(json.loads(stream.readline()))
                if not stop.wait(delay_seconds / 1000):
                    connection.sendall(response)
        except Exception as exc:
            errors.append(exc)

    class ScaledSocket:
        def __init__(self, *args):
            self.connection = socket.socket(*args)

        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.connection.close()

        def settimeout(self, seconds):
            self.connection.settimeout(seconds / 1000)

        def __getattr__(self, name):
            return getattr(self.connection, name)

    thread = threading.Thread(target=serve, daemon=True)
    thread.start()
    try:
        with patch.object(cli, "settings", return_value={"workspace": str(workspace)}), patch.object(
            cli, "socket", SimpleNamespace(socket=ScaledSocket, AF_UNIX=socket.AF_UNIX,
                                           SOCK_STREAM=socket.SOCK_STREAM)
        ):
            yield requests
    finally:
        stop.set()
        thread.join(10)
        listener.close()
        assert not thread.is_alive()
        assert not errors


def test_shared_wait_longer_than_legacy_cli_deadline_receives_worker_result(tmp_path):
    payload = {"method": "call", "tool": "wait_steps", "arguments": {"steps": 1}}
    with delayed_worker(tmp_path, 4200, b'{"ok":true,"actions":1}\n') as requests:
        assert cli.request(payload) == {"actions": 1}
    assert requests == [payload]


def test_explicit_short_deadline_is_still_honored(tmp_path):
    with delayed_worker(tmp_path, 4200, b'{"state":"ready"}\n'):
        with pytest.raises(TimeoutError):
            cli.request({"method": "status"}, timeout=50)


def test_incomplete_response_still_fails(tmp_path):
    with delayed_worker(tmp_path, 0, b'{"state":"ready"}'):
        with pytest.raises(RuntimeError, match="Incomplete workspace worker response"):
            cli.request({"method": "status"})
