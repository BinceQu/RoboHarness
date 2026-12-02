"""Shared physics: complete action cohorts, or ready slots with frozen idle envs.

cohort_barrier_v1: physics advances only when every live slot has an action.
ready_freeze_v1: physics advances with the slots that have an action; every other
live env is snapshotted before and restored after that action (env_freeze), so
no env receives physics time without its own action. No mid-episode resets.
"""
import json
import threading


PHYSICS_POLICY = 'cohort_barrier_v1'
FREEZE_POLICY = 'ready_freeze_v1'
POLICIES = (PHYSICS_POLICY, FREEZE_POLICY)


def enforce_physics_policy(manifest):
    policy = manifest.get('physics_policy', PHYSICS_POLICY)
    if policy not in POLICIES:
        raise ValueError('Unsupported shared physics policy')
    if manifest.get('hot_refill', False):
        raise ValueError('Hot refill advances neighboring episodes without actions')
    manifest.update(physics_policy=policy, hot_refill=False)


def step_when_ready(host, ready, audit):
    """Wait without touching physics; reject the entire cohort before stepping.

    Without a freezer every live slot must be ready; with one, any ready subset steps.
    """
    live = set(host.active)
    if set(ready) - live:
        raise ValueError('An ended slot has a pending action')
    audit.assert_idle()
    if not live or not ready or (audit.freezer is None and set(ready) != live):
        audit.waiting(ready, live)
        return None
    acting = sorted(ready)
    observations = audit.step([ready[slot] for slot in acting])
    for slot in acting:
        del ready[slot]
    return observations


class PhysicsStepAudit:
    """Reject physics outside a cohort; verify every action's ticks and budgets.

    Install after the official initial reset. This checks scheduling, not
    numerical equivalence of PhysX contact/particle solutions across runs.
    """
    def __init__(self, host, path):
        self.host = host
        self.backend = getattr(host.env.sim, 'unwrapped', host.env.sim)
        self.context = self.backend.sim
        self.owner = threading.get_ident()
        self.expected_ticks = (max(1, int(host.env.obs_manager.collect_interval))
                               * int(self.backend.cfg.decimation))
        if self.expected_ticks <= 0:
            raise ValueError('Invalid official physics timestep configuration')
        self.original_step = self.context.step
        self.allowed = False
        self.calls = self.steps = self.idle_checks = self.partial_ready_waits = self.violations = 0
        self.freezer = None  # env_freeze.EnvFreezer under ready_freeze_v1
        self.partial_steps = 0
        self.last_clock = self.clock()
        self.stream = path.open('a', buffering=1)
        self.context.step = self._physics_step

    def clock(self):
        return (int(self.backend._sim_step_counter),
                int(self.context.current_time_step_index))

    def _fail(self, reason):
        self.violations += 1
        self.stream.write(json.dumps({'event': 'violation', 'reason': reason,
                                     'step': self.steps, 'clock': self.clock()}) + '\n')
        raise RuntimeError('Shared physics audit: ' + reason)

    def _physics_step(self, *args, **kwargs):
        if not self.allowed or threading.get_ident() != self.owner:
            self._fail('physics step outside a complete action cohort')
        if self.calls >= self.expected_ticks:
            self._fail('extra physics substep beyond the official action interval')
        self.calls += 1
        return self.original_step(*args, **kwargs)

    def assert_idle(self):
        if self.clock() != self.last_clock:
            self._fail('physics clock advanced while no action cohort was executing')
        self.idle_checks += 1

    def waiting(self, ready, live):
        if ready and set(ready) != live:
            self.partial_ready_waits += 1

    def step(self, envelopes):
        self.assert_idle()
        before = list(self.host.env.take_action_cnt)
        tick_before = self.clock()
        live = set(self.host.active)
        acting = {m.slot_id for m in envelopes}
        held = sorted(live - acting)
        if held and self.freezer is None:
            self._fail('partial cohort without an environment freezer')
        if self.freezer is not None:
            self.freezer.capture(held)
            self.freezer.last_report = None
        self.calls = 0
        self.allowed = True
        try:
            observations = (self.host.step_ready(envelopes) if self.freezer is not None
                            else self.host.step(envelopes))
        finally:
            self.allowed = False
            unrestored = self.freezer is not None and self.freezer.snapshot is not None
            if unrestored:
                self.freezer.restore()
        if unrestored and self.calls:
            self._fail('held environments advanced without being restored before rewards')
        after = list(self.host.env.take_action_cnt)
        tick_after = self.clock()
        delta = [end - start for start, end in zip(tick_before, tick_after)]
        if self.calls != self.expected_ticks or delta != [self.expected_ticks] * 2:
            self._fail(f'official action requires {self.expected_ticks} ticks; '
                       f'got calls={self.calls}, clock_delta={delta}')
        if any(after[i] - before[i] != int(i in acting) for i in range(len(before))):
            self._fail('action counters do not match the acting slots')
        if any(not self.host.env.robot_manager.control_manager.control_queue[i].is_empty()
               for i in live):
            self._fail('official interpolation did not drain every live control queue')
        self.steps += 1
        self.partial_steps += bool(held)
        self.last_clock = tick_after
        record = {'event': 'action', 'step': self.steps,
            'slots': sorted(acting), 'held': held, 'before_tick': tick_before, 'after_tick': tick_after,
            'physics_ticks': self.calls, 'before_actions': before, 'after_actions': after,
            'slot_sequences': {m.slot_id: m.observation_seq for m in envelopes},
            'action_lease_tokens': {m.slot_id: getattr(m, 'lease_token', None) for m in envelopes},
            'physics_policy': self.policy}
        if held:
            record['freeze'] = self.freezer.last_report
        self.stream.write(json.dumps(record) + '\n')
        return observations

    @property
    def policy(self):
        return FREEZE_POLICY if self.freezer is not None else PHYSICS_POLICY

    def summary(self):
        out = {'physics_policy': self.policy, 'verified_action_batches': self.steps,
               'ticks_per_action': self.expected_ticks, 'idle_checks': self.idle_checks,
               'partial_ready_waits': self.partial_ready_waits,
               'violations': self.violations, 'last_clock': self.last_clock}
        if self.freezer is not None:
            out['partial_steps'] = self.partial_steps
            out['freeze'] = self.freezer.summary()
        return out

    def close(self):
        self.context.step = self.original_step
        self.stream.close()
