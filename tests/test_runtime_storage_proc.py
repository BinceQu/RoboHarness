from __future__ import annotations

import builtins
import io
import sys
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[1]
BEHAVIOR_ROOT = REPO_ROOT / "eval" / "behavior"
if str(BEHAVIOR_ROOT) not in sys.path:
    sys.path.insert(0, str(BEHAVIOR_ROOT))

from behavior_interface import runtime_storage


def _fake_proc_open(stat_text: str, cmdline_bytes: bytes):
    real_open = builtins.open

    def _open(path, mode="r", *args, **kwargs):
        path_str = str(path)
        if path_str == "/proc/424242/stat":
            return io.StringIO(stat_text)
        if path_str == "/proc/424242/cmdline":
            return io.BytesIO(cmdline_bytes)
        return real_open(path, mode, *args, **kwargs)

    return _open


def test_process_may_use_appdata_exempts_openssh_session_helpers() -> None:
    stat = "424242 (sftp-server) S 1 1 1 0 -1 0 0 0 0 0 0 0 0 0 20 0 1 0 100 0 0"
    for cmdline in (
        b"/usr/lib/openssh/sftp-server\x00",
        b"/usr/bin/ssh-agent\x00-s\x00",
        b"sshd: user@pts/0\x00",
        b"(sd-pam)\x00",
    ):
        with mock.patch("builtins.open", side_effect=_fake_proc_open(stat, cmdline)):
            assert runtime_storage._process_may_use_appdata(424242) is False


def test_process_may_use_appdata_keeps_python_fail_closed() -> None:
    stat = "424242 (python3) S 1 1 1 0 -1 0 0 0 0 0 0 0 0 0 20 0 1 0 100 0 0"
    cmdline = b"/usr/bin/python3\x00-m\x00behavior_interface_eval_test.official_evaluator_entrypoint\x00"
    with mock.patch("builtins.open", side_effect=_fake_proc_open(stat, cmdline)):
        assert runtime_storage._process_may_use_appdata(424242) is True
