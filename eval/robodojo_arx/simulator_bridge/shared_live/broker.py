"""One immutable tools codebase; a separate Runtime process, Unix socket and WS endpoint per slot.

Tools such as plan_grasp_point_filter_rgbd_lite are pure-Python heavy (median 93 s alone);
ten Runtimes in one process serialised them on one GIL (10+ min per call). Each slot now runs in
its own forked process; the parent only supervises and exits when any slot process exits.
"""
import argparse
import asyncio
import os
import signal
import sys
import traceback
from pathlib import Path
from common import *

p = argparse.ArgumentParser()
p.add_argument('batch', type=Path)
args = p.parse_args()
manifest = read(args.batch / 'manifest.json')
sys.path[:0] = [str(TEMPLATE), str(HARNESS), str(ROOT), str(ROOT / 'XPolicyLab')]
if manifest.get('action_lease_policy') == 'request_lease_v1':
    sys.path.insert(0, manifest['cases'][0]['workspace'])
os.chdir(TEMPLATE)
# Replay compression threads per camera manager (default 4 -> 120 threads per host).
os.environ.setdefault('BEHAVIOR_OFFICIAL_REPLAY_COMPRESSION_WORKERS', '1')
import cv2
cv2.setNumThreads(1)
import tools.util.tracked_object_distance as tracked
# The tracker replay archive is sized for 30 Hz x 10 min (640 MiB RAM + 24 GiB /tmp per camera manager,
# three managers per slot). Slots here observe at ~1 Hz; 150 slots at those sizes thrashed RAM and
# grew deleted /tmp files without bound. 192 MiB keeps a couple of minutes of frames per camera.
tracked.TrackedObjectDistanceMemory.__init__.__kwdefaults__.update(
    replay_max_bytes=192 << 20, replay_memory_max_bytes=64 << 20)
from tools.util.runtime import Runtime
from lifecycle import BenchmarkControl
from client_server.ws.model_server import PolicyServer, PolicyServerConfig

class SlotRuntime(BenchmarkControl, Runtime):
    def get_action(self):
        actions = super().get_action()
        if self.scheduler.action_lease is None:
            return actions
        pending = self.scheduler.pending_action
        return [{'action': action, 'lease_token': pending[2]} for action in actions]

async def serve(row):
    runtime = SlotRuntime(Path(row['workspace']))
    if manifest.get('action_lease_policy') == 'request_lease_v1':
        from action_lease import ActionLease
        runtime.scheduler.action_lease = ActionLease(args.batch / 'leases' / f'slot-{row["slot"]}.json')
        runtime.world.control_time = runtime.scheduler.control_clock
    try:
        runtime.start()
        if runtime.session_id != row['run_id']:
            raise ValueError(f"Workspace session {runtime.session_id} != {row['run_id']}")
        server = PolicyServer(runtime, PolicyServerConfig(host='127.0.0.1', port=row['port']))
        await server.serve_forever()
    finally:
        runtime.close()

def slot_process(row):
    code = 1
    try:
        signal.signal(signal.SIGTERM, signal.SIG_DFL)
        asyncio.run(serve(row))
        code = 0
    except BaseException:
        traceback.print_exc()
    finally:
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(code)

rows = manifest['cases']
if len({r['run_id'] for r in rows}) != len(rows) or len({r['workspace'] for r in rows}) != len(rows):
    raise ValueError('Duplicate session IDs or workspaces')
children = {}   # pid -> slot
slot_pid = {}
def stop(*_):
    for pid in children:
        try:
            os.kill(pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
    os._exit(1)
signal.signal(signal.SIGTERM, stop)
signal.signal(signal.SIGINT, stop)

def spawn(row):
    pid = os.fork()
    if pid == 0:
        slot_process(row)
    children[pid] = row['slot']
    slot_pid[row['slot']] = pid

def retire(slot):
    """Remove a deliberately retired child before waitpid can treat it as a crash."""
    import time
    old = slot_pid.pop(slot, None)
    if old is not None:
        children.pop(old, None)
        try:
            os.kill(old, signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            for _ in range(100):
                if os.waitpid(old, os.WNOHANG) != (0, 0):
                    break
                time.sleep(.1)
            else:
                os.kill(old, signal.SIGKILL)
                os.waitpid(old, 0)
        except (ChildProcessError, ProcessLookupError):
            pass

def respawn(row):
    """Hot refill (launch.py): replace one slot's Runtime, on the same port."""
    retire(row['slot'])
    spawn(row)

for row in rows:
    spawn(row)
# Separate processes cannot share adapter/world/tracker/scheduler/snapshot/plan/operation state.
write(args.batch / 'broker.json', {'pid': os.getpid(), 'at': now(), 'slots': len(rows), 'isolated_state_verified': True,
      'process_per_slot': {str(slot): pid for pid, slot in children.items()},
      'workspaces': [r['workspace'] for r in rows]})
import time
refill_dir = args.batch / 'refill'
done = {}
next_retire = 0
while True:
    for req in sorted(refill_dir.glob('broker-slot-*.json')) if refill_dir.is_dir() else []:
        if req.name.endswith('.ack.json'):
            continue
        r = read(req)
        slot, seq = r['row']['slot'], r['seq']
        if done.get(slot) == seq:
            continue
        respawn(r['row'])
        done[slot] = seq
        write(refill_dir / f'broker-slot-{slot}.ack.json', {'seq': seq, 'pid': slot_pid[slot], 'at': now()})
        print(f'slot {slot} refill {seq}: runtime {slot_pid[slot]} for {r["row"]["run_id"]}', flush=True)
    if time.monotonic() >= next_retire:
        next_retire = time.monotonic() + 30
        from retire_cache import sealed_slot
        for slot in list(slot_pid):
            selected = sealed_slot(args.batch, slot)
            if selected is None:
                continue
            row, result_path, receipt = selected
            result_hash = digest(result_path)
            pid = slot_pid[slot]
            retire(slot)
            if digest(result_path) != result_hash:
                raise RuntimeError('Official result changed while retiring sealed Runtime')
            write(receipt, {'at': now(), 'slot': slot, 'run_id': row['run_id'],
                            'released': True, 'old_runtime_pid': pid,
                            'result_sha256': result_hash,
                            'operation': 'broker retired sealed non-refillable Runtime'})
            info = read(args.batch / 'broker.json')
            info['process_per_slot'] = {str(s): p for s, p in slot_pid.items()}
            info.setdefault('retired_slots', []).append(slot)
            write(args.batch / 'broker.json', info)
            print(f'slot {slot}: retired sealed Runtime {pid}', flush=True)
    try:
        pid, status = os.waitpid(-1, os.WNOHANG)
    except ChildProcessError:
        pid, status = 0, 0
    if pid and pid in children:
        print(f'slot {children.pop(pid)} process {pid} exited with status {status}; stopping the broker', flush=True)
        stop()
    time.sleep(.5)
