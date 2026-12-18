from pathlib import Path
import hashlib
import json
import os
import re

ROOT = Path(__file__).resolve().parents[1]


def test_flat_workspace_catalog_and_dependency_links():
    harness = ROOT / "harness"
    expected = {
        "R1_pro",
        "ARX_X5_Agent-dev",
        "Panda_HexaShell_port",
        "ShadowHand",
        "SharpaWave",
    }
    actual = {p.name for p in harness.iterdir() if p.is_dir()}
    assert actual == expected
    assert not (harness / "v1").exists()
    assert not (harness / "v2").exists()
    assert not (ROOT / "reproduction").exists()
    assert not (ROOT / "legacy").exists()
    for removed_doc in (
        "docs/validation.md",
        "docs/validation-history.md",
        "docs/runtime_postmortem.md",
        "docs/http-transport.md",
        "docs/native-asset-reload.md",
        "docs/provenance.md",
        "docs/case-prompts.md",
        "docs/assets/sources.json",
        "harness/ARX_X5_Agent-dev/CHANGES.md",
        "eval/behavior/behavior_interface/challenge_robot_config.py.current-20260913",
        "eval/behavior/behavior_interface/coordinate_contract.py.admin600.current-20260913",
        "eval/behavior/behavior_interface/robot_variant.py.current-20260913",
        "eval/robodojo/robodojo_evaluator/validation/trajectory-viewer/all-tools.png",
    ):
        assert not (ROOT / removed_doc).exists(), f"stale audit/log file present: {removed_doc}"

    for name in expected:
        dep_dir = harness / name / "dependencies"
        assert dep_dir.is_dir(), f"missing dependencies dir in {name}"
        for link in dep_dir.iterdir():
            if link.is_symlink():
                target = os.readlink(link)
                assert not os.path.isabs(target), f"absolute symlink {link} -> {target}"
                assert link.exists(), f"broken symlink {link} -> {target}"


def test_finaltest_prompt_manifest_is_complete():
    manifest = json.loads((ROOT / "prompt/ARX_X5_Agent-dev/manifest.json").read_text())
    assert manifest["task_count"] == 42
    assert len(manifest["tasks"]) == 42
    for item in manifest["tasks"]:
        prompt_path = ROOT / item["prompt_file"]
        assert prompt_path.is_file(), f"missing prompt {prompt_path}"
        assert hashlib.sha256(prompt_path.read_bytes()).hexdigest() == item["sha256"]


def test_robodojo_arx_has_no_external_symlinks():
    assert not (ROOT / "eval/fullmix317").exists()
    for base in (ROOT / "harness/ARX_X5_Agent-dev", ROOT / "eval/robodojo_arx"):
        for p in base.rglob("*"):
            if p.is_symlink():
                target = os.readlink(p)
                assert not os.path.isabs(target), f"absolute symlink: {p} -> {target}"


def test_panda_hexashell_port_manifest_and_ood_cases():
    ws = ROOT / "harness/Panda_HexaShell_port"
    assert (ws / "requirements.lock").is_file()
    assert not (ws / "tools/finish.py").exists()
    assert not (ws / "evaluator").exists()
    op_sha = hashlib.sha256((ws / "tools/OPERATING.md").read_bytes()).hexdigest()
    assert op_sha == "7ac38cada7db77ad478707c6b1357ab1936bf0947c51d346b353f58650a2e4d3"

    pm = json.loads((ROOT / "prompt/Panda_HexaShell_port/manifest.json").read_text())
    assert len(pm["tasks"]) == 50
    for item in pm["tasks"]:
        p = ROOT / item["skill_file"] if (ROOT / item["skill_file"]).exists() else ws / item["skill_file"]
        assert p.is_file()
        assert hashlib.sha256(p.read_bytes()).hexdigest() == item["skill_sha256"]

    cases = json.loads((ROOT / "eval/robocasa_hexashell/data/ood_cases_100.json").read_text())["cases"]
    assert len(cases) == 100
    assert len({c["case_id"] for c in cases}) == 100
    assert len({c["initial_state_sha256"] for c in cases}) == 100


def test_r1_pro_manifest_and_prompts():
    r1 = ROOT / "harness/R1_pro"
    skills = {p.parent.name for p in (r1 / "skills").glob("*/SKILL.md")}
    assert skills == {
        "behavior-v2-baseline",
        "close-box",
        "cut-object",
        "navigate-to-target",
        "open-doors-and-drawers",
        "pick-up-object",
        "place-object-in-container",
        "traverse-narrow-passages",
    }
    assert "robot_state.json" in (r1 / "tools/util/perception.py").read_text()
    tool_py = (r1 / "tools/util/tool.py").read_text()
    assert "NO_IMAGE_TOOLS" in tool_py and "HEAD_EXIT_CAPTURE_TOOLS" in tool_py

    pr = ROOT / "prompt/R1_pro"
    manifest = json.loads((pr / "manifest.json").read_text())
    preamble = manifest["workspace_instructions"]
    port_re = re.compile(r"\b1506\d\b")

    flash_cases = manifest["cases_qwen3_8_flashnext"]
    rc_cases = manifest["cases_robocoder_27b"]
    assert len(flash_cases) == 45
    assert len(rc_cases) == 45
    assert manifest["benchmarks"]["qwen3.8-flashnext_behavior"]["action_model"] == "Qwen3.8-Flash-Next-FP8"
    assert manifest["benchmarks"]["qwen3.8-flashnext_behavior"]["summary_xhigh"] is True
    assert manifest["benchmarks"]["robocoder-27b_behavior"]["action_model"] == "BinceQu/robocoder-27b"
    assert manifest["benchmarks"]["robocoder-27b_behavior"]["summary_xhigh"] is False

    for c in (*flash_cases, *rc_cases):
        pf = pr / c["prompt_file"]
        assert pf.is_file(), f"Missing prompt file: {pf}"
        raw = pf.read_bytes()
        assert hashlib.sha256(raw).hexdigest() == c["source_sha256"]
        rendered = preamble + port_re.sub(str(c["prompt_port"]), raw.decode())
        assert hashlib.sha256(rendered.encode()).hexdigest() == c["rendered_user_message_sha256"]

    for base in (r1, ROOT / "eval/behavior_r1pro"):
        for p in base.rglob("*"):
            if p.is_symlink():
                assert not os.path.isabs(os.readlink(p)), f"Absolute symlink: {p}"


def test_open_source_hygiene_no_lab_leaks():
    pat = re.compile(
        r"/mnt/[a-z0-9_]*nfs|nas[_-]nfs|/home/(?!user\b|ubuntu\b|runner\b)[a-z][a-z0-9_-]{1,24}/|"
        r"/share/project|/var/tmp/(?:q38|fullmix|robocasa|hexashell)|user-1002|gpu5-2026|"
        r"11-0[1-9] user|11-0[1-9] incident|robogeo/|RoboUI|experimental_gpu|"
        r"admin ?600|admin-only|robodojo_demo_align|validation_results/gpu5|"
        r"""\bor\s+['"]bince['"]|"""
        r"[A-Za-z]:\\Users\\|100\.(?:6[4-9]|[7-9]\d|1[01]\d|12[0-7])\.\d+\.\d+|"
        r"10\.\d+\.\d+\.\d+:\d+|192\.168\.\d+\.\d+:\d+"
    )
    skip_dirs = {".git", "runs", "__pycache__", ".pytest_cache", "3rd_party"}
    hits = []
    for root, dirs, files in os.walk(ROOT):
        dirs[:] = [d for d in dirs if d not in skip_dirs and not (Path(root) / d).is_symlink()]
        for fn in files:
            if fn in (".git", ".mailmap") or fn.startswith(("profile.lab", "profile.local")):
                continue
            if root == str(ROOT / "tests") and fn == "test_workspace_catalog.py":
                continue
            p = Path(root) / fn
            if p.is_symlink() or p.stat().st_size > 2_000_000:
                continue
            rel = str(p.relative_to(ROOT))
            if rel.startswith("harness/R1_pro/robot_config/meshes/"):
                continue
            try:
                txt = p.read_text(encoding="utf-8")
            except (UnicodeDecodeError, OSError):
                continue
            if pat.search(txt):
                hits.append(rel)
    assert not hits, f"Found lab/machine path leaks in: {hits}"

    lock = json.loads((ROOT / "assets.lock.json").read_text())
    lock_groups = {row["group"] for row in lock["files"]}
    assert "validation" not in lock_groups and "reference" not in lock_groups, f"Legacy lock groups present: {lock_groups}"


def test_third_party_submodules_layout_and_no_hexashell_submodule():
    third_party = ROOT / "3rd_party"
    expected_submodules = {"BEHAVIOR", "RoboDojo", "robocasa"}
    actual = {p.name for p in third_party.iterdir() if p.is_dir()}
    assert actual == expected_submodules
    for legacy_root in ("BEHAVIOR", "RoboDojo", "robocasa", "HexaShell"):
        assert not (ROOT / legacy_root).exists(), f"unexpected top-level submodule dir: {legacy_root}"
    gitmodules = (ROOT / ".gitmodules").read_text()
    assert "HexaShell" not in gitmodules
    for name in expected_submodules:
        assert f"path = 3rd_party/{name}" in gitmodules
    # Bundled minimal RoboCasa simulator bridge matches pinned native_sources.json
    ns = json.loads((ROOT / "eval/robocasa_hexashell/hexashell_evaluator/native_sources.json").read_text())
    vendor = ROOT / "eval/robocasa_hexashell/hexashell_evaluator/native_vendor"
    for rel, expected_sha in ns["files"].items():
        if rel.startswith("hexashell/"):
            f = vendor / rel
            assert f.is_file() and not f.is_symlink(), f"missing vendored file {f}"
            assert hashlib.sha256(f.read_bytes()).hexdigest() == expected_sha


def test_benchmark_launchers_and_configs_clean():
    expected_scripts = (
        "scripts/run_qwen3.8-flashnext_behavior.sh",
        "scripts/run_robocoder-27b_behavior.sh",
        "scripts/run_robocoder-27b_robodojo.sh",
        "scripts/run_robocoder-27b_robocasa.sh",
    )
    expected_configs = (
        "configs/qwen3.8-flashnext_behavior.json",
        "configs/robocoder-27b_behavior.json",
        "configs/robocoder-27b_robodojo.json",
        "configs/robocoder-27b_robocasa.json",
    )
    removed = (
        "scripts/run_behavior_v2_statefix_230k_summary.sh",
        "scripts/run_behavior_v2_ckpt317_xhigh_256k_301.sh",
        "scripts/run_robodojo_fullmix317_agentdev_pi256k_finaltest.sh",
        "scripts/run_robocasa_hexashell_fullmix5_ood_256k.sh",
        "configs/behavior-v2-statefix-230k-summary.json",
        "configs/behavior-v2-ckpt317-xhigh-256k-301.json",
        "configs/robodojo-fullmix317-agentdev-pi-256k-finaltest.json",
        "configs/robocasa-hexashell-fullmix5-matched-ood-256k.json",
    )
    for rel in expected_scripts:
        p = ROOT / rel
        assert p.is_file() and os.access(p, os.X_OK), f"missing or non-executable launcher: {rel}"
    for rel in expected_configs:
        p = ROOT / rel
        assert p.is_file(), f"missing config: {rel}"
        json.loads(p.read_text(encoding="utf-8"))
    for rel in removed:
        assert not (ROOT / rel).exists(), f"legacy launcher/config still present: {rel}"

    leak_pat = re.compile(
        r"statefix-230k-summary|ckpt317|fullmix317|FullMix5|fm317|0\.3095|0\.5533|0\.4808|46\.94%"
    )
    checked = [
        *(ROOT / rel for rel in expected_scripts),
        *(ROOT / rel for rel in expected_configs),
        ROOT / "README.md",
        ROOT / "README.zh-CN.md",
        ROOT / "docs/setup.md",
        ROOT / "3rd_party/README.md",
        ROOT / "eval/README.md",
        ROOT / "eval/behavior_r1pro/README.md",
        ROOT / "eval/robodojo_arx/README.md",
        ROOT / "eval/robocasa_hexashell/README.md",
        ROOT / "harness/README.md",
        ROOT / "harness/R1_pro/README.md",
        ROOT / "prompt/R1_pro/README.md",
        ROOT / "prompt/ARX_X5_Agent-dev/README.md",
        ROOT / "prompt/Panda_HexaShell_port/README.md",
        ROOT / "website/paper/index.html",
    ]
    leaks = [str(p.relative_to(ROOT)) for p in checked if leak_pat.search(p.read_text(encoding="utf-8"))]
    assert not leaks, f"Internal experiment codenames leaked in: {leaks}"
