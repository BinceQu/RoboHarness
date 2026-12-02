"""Submit RoboDojo episodes on verified success or tick exhaustion."""
import time


def install(policy_module):
    # Keep the shared simulator's official termination and recovery paths.
    policy_id = 'full_score_or_max_ticks'
    policy_module.POLICY_IDS = (*policy_module.POLICY_IDS, policy_id)

    def clock(row, policy, used=0, budget=0, full_success=False, now=None):
        reason = None
        if full_success:
            reason = 'full_score'
        elif budget > 0 and used >= budget:
            reason = 'max_ticks'
        return {
            'id': policy_id,
            'run_id': row['run_id'],
            'at': time.time() if now is None else now,
            'steps_used': int(used),
            'official_budget': int(budget),
            'steps_left': max(0, int(budget) - int(used)),
            'full_success': bool(full_success),
            'terminal_reason': reason,
        }

    policy_module.clock = clock

    workspace_clock = policy_module.publish_clock

    def publish_clock(row, value):
        from fleet_common import LOCAL, write

        write(LOCAL / 'evaluation-clocks' / row['run_id'] / 'clock.json', value)
        workspace_clock(row, value)

    policy_module.publish_clock = publish_clock
