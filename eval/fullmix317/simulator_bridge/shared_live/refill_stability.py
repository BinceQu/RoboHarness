"""Limit initial-layout validation to the slot being replaced."""


def check_refill_layout_stability(env, idx):
    """Run the official checker without changing any existing episode flags.

    The checker uses success as its active mask and writes end_flag even for
    masked slots. Give it private flags with only the replacement enabled;
    that slot may still carry the previous episode's failure state. Shared
    physics still advances: this guard does not freeze neighboring objects.
    """
    if isinstance(idx, bool) or not isinstance(idx, int) or not 0 <= idx < env.num_envs:
        raise ValueError("refill slot must be a valid integer environment index")
    previous_success, previous_end = env.success, env.end_flag
    env.success = [index == idx for index in range(env.num_envs)]
    env.end_flag = list(previous_end)
    env.end_flag[idx] = False
    try:
        _, unstable = env.scene_manager.layout_manager.check_layout_stability(env)
        failed = idx in unstable or not env.success[idx]
        return not failed, [idx] if failed else []
    finally:
        env.success, env.end_flag = previous_success, previous_end
