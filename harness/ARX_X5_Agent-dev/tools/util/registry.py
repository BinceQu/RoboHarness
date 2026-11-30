"""Tool dispatch inside this workspace; no HTTP tools or MCP server."""

from importlib import import_module
from tools.util.capabilities import (
    PUBLIC_TOOLS,
    validate_submission as validate_original,
)


class Functions(dict):
    def __getitem__(self, name):
        if name not in (*PUBLIC_TOOLS, "joint_command"):
            raise KeyError(name)
        return getattr(import_module("tools." + name), name)


PUBLIC_TOOL_FUNCTIONS = Functions()


HELP_KEYS = {"help", "h", "schema", "usage", "describe"}
ALWAYS_ALLOWED = {"session_id", "timeout_s"}
_ALLOWED_CACHE: dict = {}


def _kwargs_keys() -> set:
    """Every name a tool module reads out of **kwargs (kwargs.get("x"), kwargs["x"], kwargs.pop("x"))."""
    if "_global" not in _ALLOWED_CACHE:
        import pathlib
        import re
        keys = set()
        for path in pathlib.Path(__file__).resolve().parents[1].rglob("*.py"):
            keys |= set(re.findall(r"kwargs(?:\.get|\.pop|\[)\(?[\"']([A-Za-z_][A-Za-z0-9_]*)[\"']",
                                   path.read_text(errors="ignore")))
        _ALLOWED_CACHE["_global"] = keys
    return _ALLOWED_CACHE["_global"]


def _own(name):
    import inspect
    return {n for n, p in inspect.signature(PUBLIC_TOOL_FUNCTIONS[name]).parameters.items()
            if p.kind is not inspect.Parameter.VAR_KEYWORD}


def allowed_arguments(name):
    """Argument names a tool accepts, or None when it cannot be told (no **kwargs: Python checks itself)."""
    if name in _ALLOWED_CACHE:
        return _ALLOWED_CACHE[name]
    import inspect
    import re
    try:
        function = PUBLIC_TOOL_FUNCTIONS[name]
        params = inspect.signature(function).parameters
    except (KeyError, ImportError, AttributeError, TypeError, ValueError):
        _ALLOWED_CACHE[name] = None
        return None
    if not any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()):
        _ALLOWED_CACHE[name] = None
        return None
    allowed = {n for n, p in params.items() if p.kind is not inspect.Parameter.VAR_KEYWORD}
    if not allowed - {"ctx"}:  # (ctx, **kwargs) wrappers forward everything to helpers: cannot tell
        _ALLOWED_CACHE[name] = None
        return None
    allowed |= _kwargs_keys() | ALWAYS_ALLOWED
    # Tools that hand **kwargs on to another public tool (return_arm_to_start -> set_arm_to_grasp_position).
    source = inspect.getsource(import_module("tools." + name))
    for callee in set(re.findall(r"(\w+)\(ctx[^()]*\*\*kwargs\)", source)) & set(PUBLIC_TOOLS):
        if callee != name:
            allowed |= set(inspect.signature(PUBLIC_TOOL_FUNCTIONS[callee]).parameters) - {"kwargs"}
    _ALLOWED_CACHE[name] = allowed
    return allowed


def _nonzero(value) -> bool:
    if value is None or isinstance(value, bool) and not value:
        return False
    if isinstance(value, str):
        return bool(value.strip())
    try:
        import numpy as np
        return bool(np.any(np.asarray(value, dtype=float) != 0))
    except (TypeError, ValueError):
        return True


def validate_submission(name, arguments):
    # Tools that take **kwargs ignored {"help": 1} and moved the arm (Qwen play_stacking_toy-2 11-03:
    # set_arm_to_grasp_position ran 3 steps when asked for its help).
    asked = HELP_KEYS & set(arguments or {})
    if asked:
        raise ValueError(f"{name} has no argument {sorted(asked)[0]!r}; nothing was done. For its arguments run "
                         f".venv/bin/python tools/{name}.py --schema or read tools/README.md")
    # Calls without arguments to learn the usage moved the arm (Qwen deposit_coin-5 11-03: two zero-length adjusts
    # for 3 steps each, set_arm_to_grasp_position homed the arm for 23 steps).
    given = {k: v for k, v in (arguments or {}).items() if k not in ALWAYS_ALLOWED}
    if name.startswith("adjust_") and name.endswith("_frame") and not any(_nonzero(v) for v in given.values()):
        raise ValueError(f"{name} got no motion (all of x/y/z/roll/pitch/yaw/... zero or missing); nothing was done. "
                         f"For its arguments run .venv/bin/python tools/{name}.py --schema")
    if name == "set_arm_to_grasp_position" and "arm" not in given:
        raise ValueError("set_arm_to_grasp_position moves the arm(s) back to the START pose (same as "
                         "return_arm_to_start), not to a planned grasp; pass arm explicitly if that is what you want. "
                         "Nothing was done.")
    # Tools taking **kwargs swallowed unknown names: set_arm_to_grasp_position(point_world=...) just homed the
    # arm for 28 steps while the agent thought it went to that point (Qwen put_bottles-4 11-03).
    allowed = allowed_arguments(name)
    unknown = sorted(set(arguments or {}) - allowed) if allowed is not None else []
    if unknown:
        raise ValueError(f"{name} has no argument(s) {unknown}; nothing was done. Its arguments: "
                         f"{sorted(_own(name) - {'ctx'})}. "
                         f"See .venv/bin/python tools/{name}.py --schema")
    if name == "joint_command":
        from tools.joint_command import validate_command

        validate_command(arguments.get("action"))
        if set(arguments) - {"action", "session_id"}:
            raise ValueError("joint_command accepts only action")
        return dict(arguments)
    return validate_original(name, arguments)


def strip_context_arguments(name, arguments):
    result = dict(arguments)
    # Runtime checks ownership and the scheduler retains capture_session_id
    # before removing transport metadata from these strict function signatures.
    if name in {
        "move_tracked_point",
        "adjust_left_eef_pose_in_head_frame",
        "adjust_right_eef_pose_in_head_frame",
        "adjust_left_eef_pose_in_wrist_frame",
        "adjust_right_eef_pose_in_wrist_frame",
    }:
        result.pop("session_id", None)
    return result
