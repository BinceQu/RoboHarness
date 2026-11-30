"""Fixed official target kitchen initialization for the v51 backend."""

import json
from pathlib import Path

from . import legacy_target_initializer as target


def make_sim(case_file, source, frozen, task, seed, size):
    case = json.loads(Path(case_file).read_text())
    pair = (case["layout_id"], case["style_id"])
    selection = case["selection_kwargs"]
    if (case["task"] != task or case["rng_seed"] != seed or case["split"] != "target"
            or selection != {"obj_instance_split": "target", "layout_ids": None,
                             "style_ids": None, "layout_and_style_ids": [list(pair)]}):
        raise ValueError("The target task, RNG and singleton kitchen selector must match the case")

    def initialize(_task, make_env, base_kwargs):
        kwargs = {**base_kwargs, **selection, "env_name": task, "seed": seed}
        kwargs["layout_and_style_ids"] = [pair]
        environment = make_env(**kwargs)
        try:
            observation = None
            for _ in range(case["post_constructor_reset_calls"]):
                observation = environment.reset()
                actual = (int(environment.layout_id), int(environment.style_id))
                if actual != pair or environment.obj_instance_split != "target":
                    raise RuntimeError(f"Requested {pair}/target and initialized {actual}/{environment.obj_instance_split}")
        except BaseException:
            environment.close()
            raise
        return environment, observation, {
            "case_id": case["case_id"], "selected_kitchen": list(pair), "rng_seed": seed,
            "post_constructor_reset_calls": case["post_constructor_reset_calls"],
            "checked_after_each_reset": True, "demo_restored": False,
        }

    original = target.initialize_target_seed0
    target.initialize_target_seed0 = initialize
    try:
        sim = target.make_hex_casa_sim(task, source, frozen, size)
    finally:
        target.initialize_target_seed0 = original
    if sim.horizon != case["official_horizon"]:
        sim.close()
        raise RuntimeError("The initial simulator horizon differs from the formal manifest")
    sim.facts.update(seed=seed, case_id=case["case_id"], selection_order=case["selection_order"])
    return sim
