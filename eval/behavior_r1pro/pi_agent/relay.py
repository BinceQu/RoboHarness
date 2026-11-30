"""Byte relays for the network-less agent sandbox.

inside:  listen on 127.0.0.1:PORT (sandbox loopback), forward to a bound unix socket
outside: listen on a unix socket, forward to 127.0.0.1:PORT on the host (trace proxy)

    python relay.py inside  PORT:SOCKET [PORT:SOCKET ...]
    python relay.py outside SOCKET:PORT [SOCKET:PORT ...]
"""
from __future__ import annotations

import os
import socket
import sys
import threading


def pump(src, dst):
    try:
        while True:
            data = src.recv(1 << 16)
            if not data:
                break
            dst.sendall(data)
    except OSError:
        pass
    finally:
        for s in (src, dst):
            try:
                s.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass


def serve(listener, connect):
    while True:
        client, _ = listener.accept()
        try:
            upstream = connect()
        except OSError:
            client.close()
            continue
        for a, b in ((client, upstream), (upstream, client)):
            threading.Thread(target=pump, args=(a, b), daemon=True).start()


def inside(spec):
    port, path = spec.split(":", 1)
    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    listener.bind(("127.0.0.1", int(port)))
    listener.listen(64)

    def connect():
        s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        s.connect(path)
        return s
    return listener, connect


def outside(spec):
    path, port = spec.rsplit(":", 1)
    if os.path.exists(path):
        os.unlink(path)
    listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    listener.bind(path)
    os.chmod(path, 0o600)
    listener.listen(64)
    return listener, lambda: socket.create_connection(("127.0.0.1", int(port)))


def start(mode, specs):
    make = inside if mode == "inside" else outside
    threads = []
    for spec in specs:
        listener, connect = make(spec)
        t = threading.Thread(target=serve, args=(listener, connect), daemon=True)
        t.start()
        threads.append(t)
    return threads


if __name__ == "__main__":
    start(sys.argv[1], sys.argv[2:])
    print("relay ready", flush=True)
    threading.Event().wait()
