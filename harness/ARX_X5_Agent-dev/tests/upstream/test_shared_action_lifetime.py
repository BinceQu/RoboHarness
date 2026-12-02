from pathlib import Path
import os
import sys
import threading
from types import SimpleNamespace
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / 'eval/robodojo_arx/simulator_bridge/shared_live'))
from action_lease import ActionLease, claim_cohort, discard_cancelled
from tools.util.scheduler import ToolScheduler, ToolJob
from tools.util.control_clock import ControlClock, wall_deadline
from tools.util.request_lifetime import caller_identity
import pytest


def scheduler(tmp_path):
    adapter = SimpleNamespace(connected=lambda: True, status=lambda: {'sequence': 1}, ingest=Mock())
    world = SimpleNamespace(mark_action_dispatched=Mock())
    obj = ToolScheduler(adapter=adapter, world=world, tracker=SimpleNamespace(update=Mock()),
                        plans=None, snapshots=None)
    obj.action_lease = ActionLease(tmp_path/'action.json')
    job = ToolJob('r1', 'joint_command', {}, caller=caller_identity(os.getpid()))
    obj._current = job
    obj._jobs[job.request_id] = job
    action = {'left_arm_joint_state': [0.0]*6, 'left_ee_joint_state': [1.0],
              'right_arm_joint_state': [0.0]*6, 'right_ee_joint_state': [1.0]}
    token = obj.action_lease.stage(job.request_id, action, job.caller, job.cancelled)
    obj.pending_action = (job, action, token)
    obj._awaiting_observation_sequence = 1
    obj.control_clock.pause()
    envelope = SimpleNamespace(slot_id=0, action=action, lease_token=token)
    return obj, job, envelope


@pytest.mark.parametrize('wrist', [3.140000581741333, 0])
def test_wire_validation_preserves_action_lease_and_recorded_command(tmp_path, wrist):
    from tools.util.runtime import Runtime
    from tools.joint_command import validate_command
    adapter = SimpleNamespace(connected=lambda: True, status=lambda: {'sequence': 1}, touch=Mock())
    world = SimpleNamespace(mark_action_dispatched=Mock())
    obj = ToolScheduler(adapter=adapter, world=world, tracker=None, plans=None, snapshots=None)
    obj.action_lease = ActionLease(tmp_path / 'lease.json')
    # The first value is the measured wrist after xylophone-o002/s06 action 43.
    # Integer commands also normalize to floats at the public Runtime boundary.
    raw = {'left_arm_joint_state': [0, 0, 0, 0, 0, wrist], 'left_ee_joint_state': [1],
           'right_arm_joint_state': [0]*6, 'right_ee_joint_state': [1]}
    job = ToolJob('raw-motion', 'wait_steps', {}, caller=caller_identity(os.getpid()))
    job.generator = iter([raw])
    obj._current = job
    runtime = Runtime.__new__(Runtime)
    runtime.adapter, runtime.scheduler = adapter, obj
    wire_action, = runtime.get_action()
    envelope = SimpleNamespace(slot_id=0, action=wire_action, lease_token=obj.pending_action[2])
    with claim_cohort({0: obj.action_lease}, [envelope]) as invalid:
        assert invalid == []
    obj.reconcile_pending_action()
    assert job.evaluator_actions_dispatched == 1
    world.mark_action_dispatched.assert_called_once_with(validate_command(raw), tool_name='wait_steps')


def test_cancel_ready_action_does_not_count_or_wait_for_observation(tmp_path):
    obj, job, envelope = scheduler(tmp_path)
    obj.cancel(job.request_id)
    ready = {0: envelope}
    assert discard_cancelled({0: obj.action_lease}, ready) == [0]
    obj.reconcile_pending_action()
    assert obj.pending_action is None
    assert obj._awaiting_observation_sequence is None
    assert job.evaluator_actions_dispatched == 0
    obj.world.mark_action_dispatched.assert_not_called()


def test_commit_records_once_before_new_observation(tmp_path):
    obj, job, envelope = scheduler(tmp_path)
    with claim_cohort({0: obj.action_lease}, [envelope]) as invalid:
        assert invalid == []
    obj.ingest({'new': True})
    obj.reconcile_pending_action()
    assert job.evaluator_actions_dispatched == 1
    obj.world.mark_action_dispatched.assert_called_once()
    assert obj.pending_action is None


def test_disconnect_during_wait_revokes_pending_request(tmp_path):
    obj, job, envelope = scheduler(tmp_path)
    result = []
    cancelled = threading.Event()
    cancel = obj.cancel
    def cancel_and_signal(request_id):
        answer = cancel(request_id)
        cancelled.set()
        return answer
    obj.cancel = cancel_and_signal
    thread = threading.Thread(target=lambda: result.append(obj.wait('r1', 2, caller_alive=lambda: False)))
    thread.start()
    assert cancelled.wait(1)
    assert obj.action_lease.read()['state'] == 'cancelled'
    obj.reconcile_pending_action()
    job.result = {'code': 'cancelled'}
    job.done.set()
    thread.join(2)
    assert result == [{'code': 'cancelled'}]


def test_clock_excludes_arbitrary_cohort_wait_not_computation():
    now = [100.0]
    clock = ControlClock(lambda: now[0])
    start = clock()
    now[0] += 2
    clock.pause()
    now[0] += 1200
    assert clock() - start == 2
    clock.resume()
    now[0] += 3
    assert clock() - start == 5


def test_pid_reuse_or_dead_caller_cannot_stage(tmp_path):
    obj, job, _ = scheduler(tmp_path)
    job.caller['start_ticks'] = 'different'
    import pytest
    with pytest.raises(RuntimeError):
        obj.action_lease.stage('other', {}, job.caller, threading.Event())


def test_orphaned_caller_cannot_commit(tmp_path):
    obj, job, envelope = scheduler(tmp_path)
    from action_lease import process_identity
    real_identity = process_identity
    with patch('action_lease.process_identity', side_effect=lambda pid:
               None if pid == job.caller['parent_pid'] else real_identity(pid)):
        with claim_cohort({0: obj.action_lease}, [envelope]) as invalid:
            assert invalid == [0]
    assert obj.action_lease.read()['state'] == 'cancelled'


def test_worker_receives_remaining_budget_after_long_cohort_wait():
    now = [100.0]
    clock = ControlClock(lambda: now[0])
    world = SimpleNamespace(control_time=clock)
    deadline = clock() + 90
    now[0] += 5
    clock.pause()
    now[0] += 1200
    clock.resume()
    with patch('tools.util.control_clock.time.monotonic', lambda: now[0]):
        assert wall_deadline(world, deadline) - now[0] == 85


def test_runtime_deadline_revokes_ready_lease(tmp_path):
    obj, job, _ = scheduler(tmp_path)
    import pytest
    with pytest.raises(TimeoutError):
        obj.wait(job.request_id, timeout_s=0)
    assert obj.action_lease.read()['state'] == 'cancelled'


def test_deadline_records_commit_before_runtime_releases_history(tmp_path):
    obj, job, envelope = scheduler(tmp_path)
    history_owned = [True]
    def record(*args, **kwargs):
        assert history_owned[0], 'No active tool owns this action'
    obj.world.mark_action_dispatched.side_effect = record
    with claim_cohort({0: obj.action_lease}, [envelope]) as invalid:
        assert invalid == []
    import pytest
    with pytest.raises(TimeoutError):
        obj.wait(job.request_id, timeout_s=0)
    history_owned[0] = False
    obj.ingest({'new': True})
    assert job.evaluator_actions_dispatched == 1
    obj.world.mark_action_dispatched.assert_called_once()
    assert obj.pending_action is None


def test_concurrent_commit_reconciliation_records_only_once(tmp_path):
    obj, job, envelope = scheduler(tmp_path)
    with claim_cohort({0: obj.action_lease}, [envelope]) as invalid:
        assert invalid == []
    entered, release = threading.Event(), threading.Event()
    def record(*args, **kwargs):
        entered.set()
        assert release.wait(2)
    obj.world.mark_action_dispatched.side_effect = record
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(obj.reconcile_pending_action)
        assert entered.wait(1)
        second = pool.submit(obj.cancel, job.request_id)
        release.set()
        first.result(2)
        assert second.result(2)
    assert job.evaluator_actions_dispatched == 1
    obj.world.mark_action_dispatched.assert_called_once()


def test_runtime_deadline_excludes_long_shared_cohort_wait(tmp_path):
    obj, job, _ = scheduler(tmp_path)
    now = [100.0]
    obj.control_clock = ControlClock(lambda: now[0])
    obj.control_clock.pause()
    polls = []
    def wait(timeout):
        polls.append(timeout)
        now[0] += 1800
        return len(polls) == 4
    job.done = SimpleNamespace(wait=wait, is_set=lambda: len(polls) == 4)
    job.result = {'ok': True}
    assert obj.wait(job.request_id, timeout_s=1) == {'ok': True}
    assert len(polls) == 4
    assert not job.cancelled.is_set()


def test_runtime_deadline_still_bounds_active_computation(tmp_path):
    obj, job, _ = scheduler(tmp_path)
    now = [100.0]
    obj.control_clock = ControlClock(lambda: now[0])
    def wait(timeout):
        now[0] += 1
        return False
    job.done = SimpleNamespace(wait=wait, is_set=lambda: False)
    import pytest
    with pytest.raises(TimeoutError):
        obj.wait(job.request_id, timeout_s=2)
    assert job.cancelled.is_set()
    assert obj.pending_action is None


def test_runtime_receipt_survives_commit_at_timeout_boundary(tmp_path):
    import json
    from tools.util.runtime import Runtime
    (tmp_path / '.session.json').write_text(json.dumps({'session_id': 'lease-test', 'action_budget': 100}))
    with patch('tools.util.action_world.RoboDojoActionWorld.mark_action_dispatched'):
        runtime = Runtime(tmp_path)
    runtime.adapter.connected = lambda: True
    runtime.adapter.status = lambda: {'sequence': 1, 'episode_id': 'episode'}
    original_wait = runtime.scheduler.wait
    runtime.scheduler.action_lease = ActionLease(tmp_path / 'lease.json')
    action = {'left_arm_joint_state': [0.0]*6, 'left_ee_joint_state': [1.0],
              'right_arm_joint_state': [0.0]*6, 'right_ee_joint_state': [1.0]}
    def wait_with_commit(request_id, **kwargs):
        job = runtime.scheduler._jobs[request_id]
        runtime.scheduler._current = job
        token = runtime.scheduler.action_lease.stage(request_id, action, job.caller, job.cancelled)
        runtime.scheduler.pending_action = (job, action, token)
        envelope = SimpleNamespace(slot_id=0, action=action, lease_token=token)
        with claim_cohort({0: runtime.scheduler.action_lease}, [envelope]) as invalid:
            assert invalid == []
        return original_wait(request_id, timeout_s=0)
    runtime.scheduler.wait = wait_with_commit
    result = runtime.call('joint_command', {'action': action}, caller=caller_identity(os.getpid()))
    assert 'TimeoutError' in result['error']
    assert result['steps_used'] == result['evaluator_action_count'] == 1
    assert result['steps_left'] == 99
    assert runtime.history is None
    runtime.scheduler.reconcile_pending_action()
    assert runtime.episode_actions == 1
    history = Path(result['history'])
    assert len((history / 'joint_commands.jsonl').read_text().splitlines()) == 1
    assert json.loads((history / 'result.json').read_text())['evaluator_action_count'] == 1


def test_real_unix_socket_disconnect_cancels_lease_even_if_caller_pid_lives(tmp_path):
    import json
    import socket
    from tools.util.runtime import Runtime, socket_address

    obj, job, _ = scheduler(tmp_path)
    runtime = Runtime.__new__(Runtime)
    runtime.root = tmp_path
    entered = threading.Event()
    revoked = threading.Event()
    observed = {}
    original_cancel = obj.cancel

    def cancel(request_id):
        answer = original_cancel(request_id)
        revoked.set()
        return answer

    obj.cancel = cancel

    def call(name, arguments, *, caller=None, caller_alive=None):
        observed.update(caller)
        entered.set()
        return obj.wait(job.request_id, timeout_s=3, caller_alive=caller_alive)

    runtime.call = call
    runtime.start()
    try:
        with socket.socket(socket.AF_UNIX) as client:
            client.connect(socket_address(tmp_path))
            client.sendall(json.dumps({'method': 'call', 'tool': 'joint_command'}).encode()+b'\n')
            assert entered.wait(1)
        assert revoked.wait(1)
        assert observed == caller_identity(os.getpid())
        assert obj.action_lease.read()['state'] == 'cancelled'
        job.result = {'code': 'cancelled'}
        job.done.set()
    finally:
        job.done.set()
        runtime.server.shutdown()
        runtime.server.server_close()
