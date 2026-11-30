"""PID reuse-safe identity for the local CLI which owns a tool request."""
from pathlib import Path


def caller_identity(pid):
    try:
        fields = Path(f'/proc/{int(pid)}/stat').read_text().rsplit(')', 1)[1].split()
        if fields[0] in ('Z', 'X'):
            return None
        parent = int(fields[1])
        parent_fields = Path(f'/proc/{parent}/stat').read_text().rsplit(')', 1)[1].split()
        if parent_fields[0] in ('Z', 'X'):
            return None
        return {'pid': int(pid), 'start_ticks': fields[19],
                'parent_pid': parent, 'parent_start_ticks': parent_fields[19]}
    except (OSError, ValueError, TypeError, IndexError):
        return None


def caller_is_alive(caller):
    return caller is not None and caller_identity(caller['pid']) == caller
