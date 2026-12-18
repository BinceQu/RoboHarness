"""Unit + live AF_UNIX E2E verification for minimal ShadowHand & SharpaWave harnesses."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import threading
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval.dex.tasks import FLAGSHIP_TASKS, resolve_robocoder_root

EXPECTED_TOOLS = [
    "capture_cameras",
    "read_proprioception",
    "measure_points",
    "zoom_image",
    "joint_command",
    "execute_trajectory",
]


def _has_live_backend() -> bool:
    try:
        resolve_robocoder_root()
        import mujoco  # noqa: F401
        return True
    except Exception:
        return False


def test_no_legacy_dexhand_leftovers():
    assert not (ROOT / "harness" / "DexHand_Agent-dev").exists()
    assert not (ROOT / "prompt" / "DexHand_Agent-dev").exists()
    assert not (ROOT / "tests" / "test_dexhand_harness.py").exists()
    for rel in ("README.md", "harness/README.md", "eval/README.md"):
        assert "DexHand_Agent-dev" not in (ROOT / rel).read_text(encoding="utf-8")


def test_exact_five_flagship_tasks_and_split():
    assert set(FLAGSHIP_TASKS.keys()) == {
        "robopianist_fur_elise",
        "calligraphy_brush_yong",
        "table_edge_card_slide_pinch",
        "single_hand_bottle_unscrew",
        "inhand_baoding_walnuts",
    }
    shadow_tasks = {k for k, v in FLAGSHIP_TASKS.items() if v.harness == "ShadowHand"}
    sharpa_tasks = {k for k, v in FLAGSHIP_TASKS.items() if v.harness == "SharpaWave"}
    assert shadow_tasks == {
        "robopianist_fur_elise",
        "calligraphy_brush_yong",
        "table_edge_card_slide_pinch",
    }
    assert sharpa_tasks == {
        "single_hand_bottle_unscrew",
        "inhand_baoding_walnuts",
    }


@pytest.mark.parametrize(
    "harness,expected_body,expected_tasks,forbidden_other_hand",
    [
        (
            "ShadowHand",
            "shadow_hand",
            ["robopianist_fur_elise", "calligraphy_brush_yong", "table_edge_card_slide_pinch"],
            "Sharpa",
        ),
        (
            "SharpaWave",
            "sharpa_wave",
            ["single_hand_bottle_unscrew", "inhand_baoding_walnuts"],
            "Shadow",
        ),
    ],
)
def test_minimal_harness_layout_isolation_and_schemas(
    harness: str, expected_body: str, expected_tasks: list[str], forbidden_other_hand: str
):
    hdir = ROOT / "harness" / harness
    assert hdir.is_dir()
    wj = json.loads((hdir / "workspace.json").read_text(encoding="utf-8"))
    assert wj["body"] == expected_body
    assert wj["tasks"] == expected_tasks
    assert wj["tools"] == EXPECTED_TOOLS

    # Strict embodiment isolation (no cross-hand instructions)
    agents_txt = (hdir / "AGENTS.md").read_text(encoding="utf-8")
    assert forbidden_other_hand not in agents_txt
    assert len(agents_txt.splitlines()) <= 30

    # Strict minimal encapsulation: exactly 6 CLI tools and 1 baseline skill
    tool_files = sorted(p.stem for p in (hdir / "tools").glob("*.py") if p.name != "__init__.py")
    assert set(tool_files) == set(EXPECTED_TOOLS)
    skill_files = [p.name for p in (hdir / "skills").iterdir() if p.is_file()]
    assert skill_files == ["baseline.md"]

    # Relative dependency links
    deps = hdir / "dependencies"
    assert (deps / "dex-evaluator").is_symlink()
    assert (deps / "dex-evaluator").exists()

    # Zero machine-specific hardcoded paths
    for p in hdir.rglob("*"):
        if p.is_file() and not p.is_symlink() and p.suffix in {".py", ".md", ".json", ".sh", ".txt"}:
            txt = p.read_text(encoding="utf-8")
            assert "/mnt/" not in txt, f"Hardcoded /mnt/ path in {p}"
            assert "/home/" not in txt, f"Hardcoded /home/ path in {p}"

    # Offline --schema works for every tool
    for tname in EXPECTED_TOOLS:
        proc = subprocess.run(
            [sys.executable, str(hdir / "tools" / f"{tname}.py"), "--schema"],
            capture_output=True,
            text=True,
            check=True,
        )
        schema = json.loads(proc.stdout)
        assert schema["name"] == tname

    # Prompt manifest integrity
    manifest = json.loads((ROOT / "prompt" / harness / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["task_count"] == len(expected_tasks)
    assert [r["task_id"] for r in manifest["tasks"]] == expected_tasks
    for row in manifest["tasks"]:
        p = ROOT / row["prompt_file"]
        assert p.is_file()
        assert hashlib.sha256(p.read_bytes()).hexdigest() == row["sha256"]


@pytest.mark.parametrize("harness", ["ShadowHand", "SharpaWave"])
def test_session_clone_is_isolated(harness: str, tmp_path: Path):
    session_py = ROOT / "harness" / harness / "session.py"
    spec = importlib.util.spec_from_file_location(f"{harness}_sess_test", session_py)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    dst = tmp_path / f"ws_{harness}"
    out = mod.create(dst, session_id=f"test_{harness}", task="unit_test")
    assert out == dst
    assert (dst / ".session.json").is_file()
    assert (dst / "AGENTS.md").is_file()
    assert (dst / "tools" / "capture_cameras.py").is_file()
    assert not (dst / "dependencies").exists()


def test_eval_dex_has_no_hardcoded_paths():
    for p in (ROOT / "eval" / "dex").glob("*.py"):
        txt = p.read_text(encoding="utf-8")
        assert "/mnt/" not in txt, f"Hardcoded /mnt/ path in {p}"
        assert "/home/" not in txt, f"Hardcoded /home/ path in {p}"


@pytest.mark.skipif(not _has_live_backend(), reason="MuJoCo + ROBOCODER_ROOT backend not available")
@pytest.mark.parametrize(
    "task_id,expected_dim",
    [
        ("robopianist_fur_elise", 52),
        ("calligraphy_brush_yong", 26),
        ("table_edge_card_slide_pinch", 26),
        ("single_hand_bottle_unscrew", 28),
        ("inhand_baoding_walnuts", 22),
    ],
)
def test_live_af_unix_episode_and_cli_tools(task_id: str, expected_dim: int, tmp_path: Path):
    """End-to-end live MuJoCo + AF_UNIX test for all 5 flagship tasks:
    1) Zero-oracle workspace audit passes (`robot_only.xml` + `state.json` have zero scene leaks)
    2) Minimal CLI tools (`read_proprioception`, `capture_cameras`, `measure_points`, `zoom_image`,
       `joint_command`, `execute_trajectory`) work over AF_UNIX against the live evaluator
    3) Strict verifier rejects No-Op (`reward == 0.0`, `success == False`)
    """
    from eval.dex.server import DexFlagshipServer, audit_zero_oracle_workspace

    ws = tmp_path / f"live_{task_id}"
    srv = DexFlagshipServer(task_id, ws)
    srv.start()

    audit = audit_zero_oracle_workspace(ws)
    assert audit["clean"], f"Zero-oracle audit failed for {task_id}: {audit}"

    results: dict = {}

    def _run_agent_cli() -> None:
        env = dict(os.environ)
        env["PYTHONPATH"] = str(ws)
        try:
            # 1. read_proprioception
            r_prop = subprocess.run(
                [sys.executable, str(ws / "tools" / "read_proprioception.py")],
                cwd=str(ws), env=env, capture_output=True, text=True, check=True,
            )
            prop = json.loads(r_prop.stdout)
            results["prop"] = prop

            # 2. capture_cameras
            r_cam = subprocess.run(
                [sys.executable, str(ws / "tools" / "capture_cameras.py"), "{}"],
                cwd=str(ws), env=env, capture_output=True, text=True, check=True,
            )
            cam = json.loads(r_cam.stdout)
            results["cam"] = cam
            first_cam = next(iter(cam["cameras"].keys()))

            # 3. measure_points
            r_mp = subprocess.run(
                [sys.executable, str(ws / "tools" / "measure_points.py"),
                 json.dumps({"camera": first_cam, "points": [[192, 144]]})],
                cwd=str(ws), env=env, capture_output=True, text=True, check=True,
            )
            results["mp"] = json.loads(r_mp.stdout)

            # 4. zoom_image
            r_zoom = subprocess.run(
                [sys.executable, str(ws / "tools" / "zoom_image.py"),
                 json.dumps({"camera": first_cam, "bbox": [120, 80, 260, 210], "scale": 2.0})],
                cwd=str(ws), env=env, capture_output=True, text=True, check=True,
            )
            results["zoom"] = json.loads(r_zoom.stdout)

            # 5. joint_command (1 hold step)
            ctrl0 = prop["proprio"]["ctrl"]
            r_jc = subprocess.run(
                [sys.executable, str(ws / "tools" / "joint_command.py"),
                 json.dumps({"action": ctrl0, "capture": False})],
                cwd=str(ws), env=env, capture_output=True, text=True, check=True,
            )
            results["jc"] = json.loads(r_jc.stdout)

            # 6. execute_trajectory (2 hold steps) + RobotClient.finish()
            r_tr = subprocess.run(
                [sys.executable, str(ws / "tools" / "execute_trajectory.py"),
                 json.dumps({"actions": [ctrl0, ctrl0], "capture": False})],
                cwd=str(ws), env=env, capture_output=True, text=True, check=True,
            )
            results["tr"] = json.loads(r_tr.stdout)

            # Finish episode cleanly via RobotClient
            sys.path.insert(0, str(ws))
            from robot_config.robot_sdk import RobotClient

            with RobotClient(ws) as robot:
                results["finish"] = robot.finish("smoke_noop")
        except Exception as exc:
            results["error"] = f"{type(exc).__name__}: {exc}"

    th = threading.Thread(target=_run_agent_cli, daemon=True)
    th.start()
    while th.is_alive():
        srv.serve_once()
    th.join()

    ep_res = srv.result_dict()
    srv.close()

    assert "error" not in results, results.get("error")
    assert results["prop"]["action_dim"] == expected_dim
    assert results["mp"]["ok"] is True
    assert Path(results["zoom"]["crop_path"]).is_file()
    assert results["jc"]["step_index"] == 1
    assert results["tr"]["step_index"] == 3
    assert results["finish"]["accepted"] is True
    assert ep_res["success"] is False
    assert ep_res["reward"] == 0.0
