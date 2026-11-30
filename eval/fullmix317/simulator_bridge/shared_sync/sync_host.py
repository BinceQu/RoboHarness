"""Main-thread synchronous batch controller; no simulator dependencies at import."""
from dataclasses import dataclass
from concurrent.futures import ThreadPoolExecutor, wait
import threading
import time


@dataclass(frozen=True)
class ActionEnvelope:
    slot_id: int
    generation: int
    observation_seq: int
    action: dict
    lease_token: str | None = None


class LocalLifecycle:
    """The external batch controller owns policy reset, not EvalEnv's single client."""
    def call(self, func_name=None, **kwargs):
        if func_name != 'reset':
            raise ValueError(f'Unexpected single-client operation: {func_name}')

    def close(self):
        pass


class SyncTaskHost:
    """One atomic action per live slot; waiting never calls sim.step().

    Only the owner thread may reset/read/step the simulator. Remote agents can
    prepare actions concurrently, but submission is a complete, versioned batch.
    First version loads one batch per process. It does not claim per-slot pause
    or hot layout replacement; native articulation reload does not preserve IDs.
    """
    def __init__(self, env):
        self.env = env
        self.owner = threading.get_ident()
        self.generation = 0
        self.observation_seq = 0
        self.slot_seq = {}
        self.layout_ids = []

    def _owner(self):
        if threading.get_ident() != self.owner:
            raise RuntimeError('Simulation API called outside the owner thread')

    @property
    def active(self):
        return [i for i in range(self.env.num_envs) if not self.env.end_flag[i]]

    def reset(self, layout_ids, allow_unstable=False):
        self._owner()
        if len(layout_ids) != self.env.num_envs or len(set(layout_ids)) != len(layout_ids):
            raise ValueError('This v1 requires one distinct layout ID for each slot; no implicit padding')
        if self.generation:
            raise RuntimeError('v1 requires a fresh simulator process for the next batch; hot reset is not supported')
        self.generation += 1
        self.observation_seq = 0
        self.slot_seq = {i: 0 for i in range(self.env.num_envs)}
        self.layout_ids = list(layout_ids)
        self.env.reset(seed=self.layout_ids)
        # Official layouts are stable by construction; rebuilt demo scenes are not always, so their
        # batches drop the unstable slots (the caller ends them) instead of failing the whole host.
        if len(self.active) != self.env.num_envs and not (allow_unstable and self.active):
            raise RuntimeError(f'Batch contains invalid/unstable slots: active={self.active}')
        # Match EvalEnv.run_eval's episode preparation before its policy loop.
        self.env.run_reward()
        if hasattr(self.env, 'get_score'):
            self.env.get_score()
        if getattr(self.env, 'interact', False) and hasattr(self.env, 'query_support_arm_traj'):
            for slot in self.active:
                self.env.query_support_arm_traj(env_idx=slot)
        return self.observe()

    def rebuild(self, layout_ids, allow_unstable=False):
        """Close the whole scene and load a new layout set: the official between-batch path (EvalEnv.close, then
        reset relaunches the sim), so object sets may change. Only before any agent has acted."""
        self._owner()
        if any(self.env.take_action_cnt):
            raise RuntimeError('rebuild after actions would discard episodes')
        self.env.close()
        self.generation = 0
        return self.reset(layout_ids, allow_unstable=allow_unstable)

    def observe(self, ids=None):
        self._owner()
        live = set(self.active)
        ids = self.active if ids is None else [i for i in ids if i in live]
        return dict(zip(ids, self.env.get_obs_batch(env_idx_list=ids))) if ids else {}

    def step(self, envelopes):
        """Strict barrier: every live slot submits exactly one action."""
        submitted = [m.slot_id for m in envelopes]
        if len(submitted) != len(set(submitted)) or set(submitted) != set(self.active):
            raise ValueError(f'Complete live-slot barrier required: expected={self.active}, got={submitted}')
        return self.step_ready(envelopes)

    def step_ready(self, envelopes, observe_ids=None):
        """Advance physics with the slots that have an action; the others hold.

        A slot without an envelope gets no new control, so its articulation keeps
        its last position target (velocity target 0) and its official action
        count does not change. Each envelope must answer that slot's own latest
        observation; observe_ids adds held slots whose observation is refreshed.
        """
        self._owner()
        live = set(self.active)
        ids = [m.slot_id for m in envelopes]
        if not ids or len(ids) != len(set(ids)) or not set(ids) <= live:
            raise ValueError(f'Action slots must be distinct live slots: live={sorted(live)}, got={ids}')
        for m in envelopes:
            if m.generation != self.generation or m.observation_seq != self.slot_seq[m.slot_id]:
                raise ValueError('Stale generation / observation: action rejected before physics')
            self.env.validate_action_dict(m.action)
        ids = sorted(ids)
        controls = self.env.robot_manager.control_manager
        if any(not controls.control_queue[i].is_empty() for i in ids):
            raise RuntimeError('Previous atomic action is still in flight')
        by_id = {m.slot_id: m.action for m in envelopes}
        self.env.take_action_batch([by_id[i] for i in ids], env_idx_list=ids)
        self.observation_seq += 1
        for i in ids:
            self.slot_seq[i] += 1
        return self.observe(sorted(set(ids) | set(observe_ids or ())))


class WebSocketSlots:
    """Optional one existing RoboHarness policy server per slot.

    The caller starts/owns the independent workers. This adapter is not the
    official fleet lifecycle. It uses each server's existing single-world API.
    """
    def __init__(self, urls, run_id, timeout=120.0):
        from client_server.ws.model_client import WsModelClient
        if len(set(urls)) != len(urls):
            raise ValueError('Each slot needs its own policy endpoint')
        self.clients = []
        self.timeout = timeout
        self.pool = ThreadPoolExecutor(max_workers=len(urls), thread_name_prefix='rd-slot')
        try:
            for i, url in enumerate(urls):
                self.clients.append(WsModelClient(url=url, evaluation_id=run_id,
                    trial_id=f'{run_id}-slot-{i}', action_case_id=f'{run_id}-slot-{i}',
                    request_timeout_s=timeout, max_connect_attempts=2, max_connect_seconds=timeout))
        except BaseException:
            self.close()
            raise

    def reset(self):
        for client in self.clients:
            client.call(func_name='reset')

    def actions(self, host, observations):
        generation, sequence = host.generation, host.observation_seq

        def one(slot, observation):
            client = self.clients[slot]
            client.call(func_name='update_obs', obs=observation)
            deadline = time.monotonic() + self.timeout
            while time.monotonic() < deadline:
                actions = client.call(func_name='get_action')
                if actions:
                    # Current Runtime responds with a single atomic joint action.
                    # Reject longer chunks instead of silently discarding controls.
                    if len(actions) != 1:
                        raise ValueError('v1 requires one atomic action per response')
                    return ActionEnvelope(slot, generation, sequence, actions[0])
                time.sleep(0.01)
            raise TimeoutError(f'slot {slot}: no action within timeout')

        futures = [self.pool.submit(one, i, obs) for i, obs in observations.items()]
        done, pending = wait(futures, timeout=self.timeout + 5)
        if pending:
            raise TimeoutError('Batch barrier timed out; physics was not advanced')
        return [f.result() for f in futures]

    def close(self):
        self.pool.shutdown(wait=True, cancel_futures=True)
        for client in self.clients:
            client.close()
