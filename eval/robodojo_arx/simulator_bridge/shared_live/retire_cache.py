"""Release only in-memory Runtime caches of sealed, non-refillable slots.

The simulator, official results, images and traces are not modified. A running
slot or any slot that can be hot-refilled is never eligible.
"""
import argparse
from datetime import datetime
import sys
import time
from pathlib import Path

from common import CAMPAIGN, ROOT, digest, now, read, write


def sealed_slot(batch, slot, current_time=None):
    current_time = time.time() if current_time is None else current_time
    manifest = read(batch / 'manifest.json')
    row = next((r for r in manifest.get('cases', []) if r['slot'] == slot), None)
    if not row or row.get('refillable') is not False:
        return None
    event = read(batch / 'events' / f'slot-{slot}.json')
    control = read(batch / 'controls' / f'slot-{slot}.json')
    result_path = batch / 'results' / (row.get('result_file') or f'slot-{slot}.json')
    result = read(result_path)
    if (event.get('state') != 'ended' or control.get('state') != 'closed'
            or not event.get('event_id') or control.get('event_id') != event['event_id']
            or result.get('state') != 'complete' or result.get('score') is None
            or result.get('case_id') != row['case_id'] or event.get('case_id') != row['case_id']):
        return None
    if any((batch / 'refill' / f'{name}-slot-{slot}.json').exists()
           for name in ('request', 'broker', 'ready')):
        return None
    phase = read(batch / 'phase.json')
    if (phase.get('phase') != 'active'
            or slot in phase.get('waiting_slots', []) or slot in phase.get('action_ready_slots', [])):
        return None
    try:
        closed_at = datetime.fromisoformat(control['at']).timestamp()
        # A result is written BEFORE final update_obs / video finalization.
        # A newer simulator-loop heartbeat proves that finalization returned.
        if (current_time - closed_at < 120
                or datetime.fromisoformat(phase['at']).timestamp() <= closed_at):
            return None
    except (KeyError, ValueError, TypeError):
        return None
    receipt = batch / 'cache-retired' / f'slot-{slot}.json'
    if read(receipt).get('run_id') == row['run_id']:
        return None
    return row, result_path, receipt


def release(batch, slot, client_factory):
    selected = sealed_slot(batch, slot)
    if selected is None:
        return {'slot': slot, 'released': False}
    row, result_path, receipt = selected
    before = digest(result_path)
    client = client_factory(row, batch.name)
    try:
        # Recheck after connecting, before the only mutating RPC. Identity must
        # still match the sealed episode; never reset a replacement Runtime.
        identity = client.call(func_name='benchmark_control', obs={'command': 'identity'})
        event = read(batch / 'events' / f'slot-{slot}.json')
        latest = sealed_slot(batch, slot)
        if (latest is None or latest[0] != row or digest(result_path) != before
                or not event.get('episode_id') or identity.get('episode_id') != event['episode_id']):
            raise RuntimeError('Sealed slot changed before cache release')
        client.call(func_name='reset')
    finally:
        client.close()
    if digest(result_path) != before:
        raise RuntimeError('Official result changed during cache release')
    record = {'at': now(), 'slot': slot, 'run_id': row['run_id'], 'released': True,
              'result_sha256': before, 'operation': 'Runtime.reset; no simulator action'}
    write(receipt, record)
    return record


def ws_client(row, batch_id):
    sys.path[:0] = [str(ROOT), str(ROOT / 'XPolicyLab')]
    from client_server.ws.model_client import WsModelClient
    return WsModelClient(url=f"ws://127.0.0.1:{row['port']}", evaluation_id=batch_id,
                         trial_id=row['run_id'], action_case_id=row['case_id'],
                         request_timeout_s=60, max_connect_attempts=1, max_connect_seconds=10)


def process_identity(pid):
    try:
        fields = Path(f'/proc/{int(pid)}/stat').read_text().rsplit(')', 1)[1].split()
        if fields[0] in ('Z', 'X'):
            return None
        return {'pid': int(pid), 'start_ticks': int(fields[19]), 'ppid': int(fields[1])}
    except (OSError, ValueError, IndexError, TypeError):
        return None


def release_process(batch, slot, notify=write, sleep=time.sleep):
    """Use the existing broker respawn protocol, keeping the same sealed identity.

    No new case, simulator reset or agent start is requested. The replacement
    Runtime is empty; allocator pages of the finished process return to the OS.
    """
    selected = sealed_slot(batch, slot)
    if selected is None:
        return {'slot': slot, 'released': False}
    row, result_path, receipt = selected
    broker = read(batch / 'children.json').get('broker', {})
    live = process_identity(broker.get('pid'))
    if not live or any(live[k] != broker.get(k) for k in ('pid', 'start_ticks', 'ppid')):
        raise RuntimeError('Broker identity is not live')
    old_pid = read(batch / 'broker.json').get('process_per_slot', {}).get(str(slot))
    old_identity = process_identity(old_pid)
    if not old_identity or old_identity['ppid'] != broker['pid']:
        raise RuntimeError('Original sealed Runtime is not a child of this broker')
    before = digest(result_path)
    sequence = -time.time_ns()
    request = batch / 'refill' / f'broker-slot-{slot}.json'
    acknowledgement = batch / 'refill' / f'broker-slot-{slot}.ack.json'
    if sealed_slot(batch, slot) is None:
        raise RuntimeError('Slot no longer sealed')
    notify(request, {'seq': sequence, 'row': row, 'at': now(),
                     'reason': 'retire_sealed_runtime; same workspace, no new episode'})
    for _ in range(120):
        answer = read(acknowledgement)
        if answer.get('seq') == sequence:
            replacement = process_identity(answer.get('pid'))
            if replacement and replacement['ppid'] == broker['pid'] and process_identity(old_pid) != old_identity:
                break
        sleep(0.5)
    else:
        raise TimeoutError('Broker did not acknowledge sealed Runtime retirement')
    if digest(result_path) != before or read(batch / 'controls' / f'slot-{slot}.json').get('state') != 'closed':
        raise RuntimeError('Sealed slot changed during Runtime retirement')
    record = {'at': now(), 'slot': slot, 'run_id': row['run_id'], 'released': True,
              'result_sha256': before, 'old_runtime': old_identity, 'new_runtime': replacement,
              'operation': 'broker respawn of sealed identity; no new case, agent or simulator action'}
    write(receipt, record)
    return record


if __name__ == '__main__':
    import json
    parser = argparse.ArgumentParser()
    parser.add_argument('batch')
    parser.add_argument('--slot', type=int, required=True)
    parser.add_argument('--apply', action='store_true')
    parser.add_argument('--release-process', action='store_true')
    args = parser.parse_args()
    if '/' in args.batch or args.batch in ('.', '..'):
        parser.error('batch must be a campaign batch name')
    batch = CAMPAIGN / 'batches' / args.batch
    if args.apply:
        print(json.dumps(release_process(batch, args.slot) if args.release_process
                         else release(batch, args.slot, ws_client)))
    else:
        print(json.dumps({'batch': args.batch, 'slot': args.slot,
                          'eligible': sealed_slot(batch, args.slot) is not None}))
