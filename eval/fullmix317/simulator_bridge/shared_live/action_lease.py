"""Cross-process, revocable action leases for the complete physics cohort."""
from contextlib import ExitStack, contextmanager
import fcntl
import hashlib
import json
from pathlib import Path
import time
import uuid


def process_identity(pid):
    try:
        fields = Path(f'/proc/{int(pid)}/stat').read_text().rsplit(')', 1)[1].split()
        return None if fields[0] in ('Z', 'X') else fields[19]
    except (OSError, ValueError, TypeError, IndexError):
        return None


class ActionLease:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    @contextmanager
    def locked(self):
        with self.path.with_suffix('.lock').open('a+') as stream:
            fcntl.flock(stream, fcntl.LOCK_EX)
            yield

    def read(self):
        try:
            return json.loads(self.path.read_text())
        except FileNotFoundError:
            return {}

    def write(self, data):
        temporary = self.path.with_suffix('.tmp')
        temporary.write_text(json.dumps(data) + '\n')
        temporary.replace(self.path)

    def stage(self, request_id, action, caller, cancelled):
        with self.locked():
            if cancelled.is_set() or not caller_alive(caller):
                raise RuntimeError('Action caller is no longer alive')
            token = uuid.uuid4().hex
            self.write({'token': token, 'request_id': request_id, 'state': 'ready',
                        'caller': caller, 'action_sha256': action_digest(action),
                        'staged_at': time.monotonic()})
            return token

    def cancel(self, request_id):
        with self.locked():
            state = self.read()
            if state.get('request_id') == request_id and state.get('state') == 'ready':
                self.write({**state, 'state': 'cancelled'})


def action_digest(action):
    return hashlib.sha256(json.dumps(action, sort_keys=True, allow_nan=False).encode()).hexdigest()


def caller_alive(caller):
    if not caller or not caller.get('start_ticks') or process_identity(caller.get('pid')) != caller['start_ticks']:
        return False
    # A timed-out shell can leave its Python child orphaned. Its former parent
    # must still be the same live process when a queued action is claimed.
    return ('parent_pid' not in caller or
            process_identity(caller['parent_pid']) == caller.get('parent_start_ticks'))


def valid_state(state, envelope):
    caller = state.get('caller') or {}
    return (state.get('token') == envelope.lease_token and state.get('state') == 'ready'
            and state.get('action_sha256') == action_digest(envelope.action)
            and caller_alive(caller))


def discard_cancelled(leases, ready):
    rejected = []
    for slot, envelope in list(ready.items()):
        if envelope.lease_token is None:
            continue
        lease = leases[slot]
        with lease.locked():
            state = lease.read()
            if not valid_state(state, envelope):
                lease.write({**state, 'state': 'cancelled'})
                del ready[slot]
                rejected.append(slot)
    return rejected


@contextmanager
def claim_cohort(leases, envelopes):
    """Claim all or none; cancellation cannot race the physics step itself.

    A caller exiting after the claim is an in-flight action, not a queued one.
    Rejected tokens never advance physics or consume an action budget.
    """
    with ExitStack() as locks:
        states = {}
        invalid = []
        for envelope in sorted(envelopes, key=lambda value: value.slot_id):
            if envelope.lease_token is None:  # operator scoring hold, not an agent command
                continue
            lease = leases[envelope.slot_id]
            locks.enter_context(lease.locked())
            state = lease.read()
            if not valid_state(state, envelope):
                invalid.append(envelope.slot_id)
            states[envelope.slot_id] = state
        if not invalid:
            for slot, state in states.items():
                leases[slot].write({**state, 'state': 'committed', 'committed_at': time.monotonic()})
        else:
            for slot in invalid:
                leases[slot].write({**states[slot], 'state': 'cancelled'})
        yield invalid
