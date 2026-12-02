"""Atomic JSON file writer with transient network-filesystem retry."""

import errno
import json
from pathlib import Path
import tempfile
import time


def write(path, value, *, allow_nan=False):
    path = Path(path)
    payload = json.dumps(value, indent=2, allow_nan=allow_nan) + '\n'
    delays = (0, 0.1, 0.3, 1, 2, 4)
    for attempt, delay in enumerate(delays):
        if delay:
            time.sleep(delay)
        temp = None
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=path.parent,
                                             prefix='.' + path.name + '.', delete=False) as stream:
                temp = Path(stream.name)
                stream.write(payload)
            temp.replace(path)
            return
        except OSError as error:
            if temp is not None:
                try:
                    temp.unlink(missing_ok=True)
                except OSError:
                    pass
            if error.errno not in (errno.EPERM, errno.EACCES, errno.ESTALE) or attempt == len(delays) - 1:
                raise
