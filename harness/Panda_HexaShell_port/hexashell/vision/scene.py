import numpy as np
from ..errors import Refused
from ..robot.results import Thing, Mask

def _describe(target) -> str:
    if isinstance(target, str):
        return repr(target)
    if isinstance(target, Thing):
        return f"Thing#{target.id}"
    if isinstance(target, Mask):
        return f"Mask#{target.id}"
    if isinstance(target, (list, tuple)) and target and all(isinstance(m, Mask) for m in target):
        return "[" + ", ".join(f"Mask#{m.id}" for m in target) + "]"
    return repr(target)[:80]

def _prompt(text, at, points, labels, box) -> tuple[dict, str]:
    """SAM3 prompt arguments and a short label for the outlines they give."""
    if text is not None and any(v is not None for v in (at, points, box)):
        raise Refused("find: give text, or at= / points= / box= (not text together with them)")
    if at is not None:
        if points is not None:
            raise Refused("find: give at= or points=, not both")
        points, labels = [at], [1]
    if text is not None:
        if not isinstance(text, str) or not text.strip():
            raise Refused("find: text is a short noun phrase, e.g. 'red cup'")
        return {"text": text.strip()}, text.strip()
    if points is None and box is None:
        raise Refused("find: give text, at=(x, y), points=[(x, y), ...] or box=(x0, y0, x1, y1)")
    out: dict = {}
    parts_ = []
    if points is not None:
        pts = np.asarray(points, float).reshape(-1, 2) if np.size(points) else np.zeros((0, 2))
        if not len(pts) or not np.all(np.isfinite(pts)):
            raise Refused("find: points are [(x, y), ...] pixels")
        labs = [1] * len(pts) if labels is None else [int(v) for v in labels]
        if len(labs) != len(pts) or any(v not in (0, 1) for v in labs):
            raise Refused("find: labels are one 1 (on the object) or 0 (not on it) per point")
        out["points"] = [(float(x), float(y)) for x, y in pts]
        out["labels"] = labs
        on = [p for p, v in zip(out["points"], labs) if v == 1]
        parts_.append(f"at ({on[0][0]:.0f}, {on[0][1]:.0f})" if len(pts) == 1 else
                      f"{len(on)}+/{len(pts) - len(on)}- points")
    if box is not None:
        b = np.asarray(box, float).reshape(-1)
        if b.size != 4 or not np.all(np.isfinite(b)) or b[2] <= b[0] or b[3] <= b[1]:
            raise Refused("find: box is (x0, y0, x1, y1) with x1 > x0 and y1 > y0")
        out["box"] = tuple(int(round(v)) for v in b)
        parts_.append("box ({}, {})-({}, {})".format(*out["box"]))
    return out, " + ".join(parts_)
