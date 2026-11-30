"""Common CLI; tool algorithms and schemas remain readable in this workspace."""
import inspect
import json
from pathlib import Path
import sys

from hexashell.benches.robocasa.proxy import Robot
from hexashell.kernel.host import Stop
from tools.runtime import connect, finish
from tools.feedback import plain


def schema(name):
    if name == "finish":
        return {"name": name, "required": ["reason"], "parameters": {"reason": {"type": "string"}}}
    function = getattr(Robot, name)
    if isinstance(function, property):
        return {"name": name, "required": [], "parameters": {},
                "description": inspect.getdoc(function),
                "feedback": "native typed fields plus computed ok/steps_left; full_feedback_file retains full data"}
    signature = inspect.signature(function)
    params, required = {}, []
    for key, value in signature.parameters.items():
        if key == "self":
            continue
        params[key] = {}
        if value.default is inspect.Parameter.empty:
            required.append(key)
        else:
            params[key]["default"] = value.default
    return {"name": name, "signature": str(signature).replace("self, ", "").replace("self", ""),
            "description": inspect.getdoc(function), "required": required, "parameters": params,
            "units": "metres, degrees; fixed start frame x forward/y left/z up; pixels (x,y)",
            "feedback": "result_type, result (including ok/steps_left), budget, state, review_reasons, full_feedback_file",
            "errors": "NotFound, NotExecuted, Blocked, Dropped, ValueError, TypeError, RobotError; pending ACK forbids replay"}


def main(name):
    if sys.argv[1:] == ["--schema"]:
        print(json.dumps(schema(name), indent=2))
        return
    root = Path(__file__).resolve().parents[1]
    workspace = None
    validated = False
    try:
        if len(sys.argv) > 2:
            raise ValueError("pass one JSON argument object, or --schema")
        params = json.loads(sys.argv[1]) if len(sys.argv) == 2 else {}
        if not isinstance(params, dict):
            raise ValueError("tool arguments must be a JSON object")
        attribute = getattr(Robot, name, None)
        if name == "finish":
            if set(params) != {"reason"} or not isinstance(params["reason"], str):
                raise ValueError("finish requires a string reason")
        elif not isinstance(attribute, property):
            inspect.signature(getattr(Robot, name)).bind(None, **params)
        elif params:
            raise ValueError(f"{name} takes no arguments")
        validated = True
        with connect(root, feedback=False) as robot:
            workspace = robot._workspace
            if name == "finish":
                finish(robot, params["reason"])
                result = {"ended": True, "reason": params["reason"]}
            else:
                result = getattr(robot, name) if isinstance(attribute, property) else getattr(robot, name)(**params)
            value = workspace.last_feedback if name != "finish" else None
            print(json.dumps(value or {"result_type": type(result).__name__, "result": plain(result)}, ensure_ascii=False))
    except Stop as exc:
        value = workspace.last_feedback if workspace is not None else None
        print(json.dumps({**(value or {}), "episode_ended": True,
                          "reason": str(exc)}, ensure_ascii=False))
    except Exception as exc:
        value = workspace.last_feedback if workspace is not None else None
        print(json.dumps({**(value or {}), "tool": name,
                          "error": {"type": type(exc).__name__, "message": str(exc)[:1600] + (" [full error in full_feedback_file]" if len(str(exc)) > 1600 else "")},
                          "arguments_validated": validated,
                          "schema_command": f"python tools/{name}.py --schema"}, ensure_ascii=False))
        raise SystemExit(1) from None


if __name__ == "__main__":
    main(sys.argv.pop(1))
