"""Paired native-tool / workspace-tool trajectory alignment on real RoboCasa.

Run under host admission. Each phase uses a fresh simulator process and the
same task/seed/program. Initial model/state, EVERY action/state, per-tool RGB-D
and official first-success termination are compared. A matching final score
alone is insufficient. These are replay validations, not new LLM samples.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parents[1]
TOLERANCES = {"policy_action": 1e-12, "physical_state": 1e-9,
              "actuator_command": 1e-9, "rgb_max_code_delta": 1,
              "rgb_changed_channel_fraction": 1e-4,
              "depth_mask_calibration": "exact"}


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, default=lambda x: x.tolist() if hasattr(x, "tolist") else str(x)) + "\n")


class Recorder:
    def __init__(self, sim, directory):
        import mujoco
        self.sim, self.directory = sim, directory
        directory.mkdir(parents=True, exist_ok=True)
        self.actions, self.qpos, self.qvel, self.ctrl = [], [], [], []
        self.sub_ctrl, self.sub_qpos, self.sub_qvel = [], [], []
        self.contact_offsets, self.contact_geoms = [0], []
        self.contact_dist, self.contact_pos, self.contact_frame, self.contact_force = [], [], [], []
        self.finger_contact = []
        bodies = [mujoco.mj_id2name(sim.model, mujoco.mjtObj.mjOBJ_BODY, int(b)) or ""
                  for b in sim.model.geom_bodyid]
        write(directory / "contact_geometries.json", {"body_by_geom": bodies})
        np.savez(directory / "initial.npz", qpos=sim.data.qpos.copy(), qvel=sim.data.qvel.copy())
        mujoco.mj_saveModel(sim.model, str(directory / "initial.mjb"), None)
        original = sim.step

        def step(action):
            alive = original(action)
            self.actions.append(np.asarray(action).copy())
            self.qpos.append(sim.data.qpos.copy())
            self.qvel.append(sim.data.qvel.copy())
            self.ctrl.append(sim.data.ctrl.copy())
            return alive
        sim.step = step
        # Preserve the official step1/controller/step2 (or forward/step)
        # ordering and record the ACTUAL actuator input at every physics step.
        name = "step2" if sim.env.lite_physics else "step"
        physical_step = getattr(sim.env.sim, name)
        def substep(*args, **kwargs):
            command = sim.data.ctrl.copy()
            result = physical_step(*args, **kwargs)
            self.sub_ctrl.append(command)
            self.sub_qpos.append(sim.data.qpos.copy())
            self.sub_qvel.append(sim.data.qvel.copy())
            # Evaluator-only evidence. Reading contacts/forces does not integrate
            # physics and never exposes scene geometry to a model workspace.
            for index in range(sim.data.ncon):
                contact = sim.data.contact[index]
                pair = (int(contact.geom1), int(contact.geom2))
                force = np.zeros(6)
                mujoco.mj_contactForce(sim.model, sim.data, index, force)
                self.contact_geoms.append(pair)
                self.contact_dist.append(float(contact.dist))
                self.contact_pos.append(contact.pos.copy())
                self.contact_frame.append(contact.frame.copy())
                self.contact_force.append(force)
                self.finger_contact.append(any("finger" in bodies[g].lower() for g in pair))
            self.contact_offsets.append(len(self.contact_geoms))
            return result
        setattr(sim.env.sim, name, substep)

    def close(self):
        np.savez_compressed(self.directory / "trajectory.npz", action=self.actions,
                            qpos=self.qpos, qvel=self.qvel, ctrl=self.ctrl)
        np.savez_compressed(self.directory / "substeps.npz", ctrl=self.sub_ctrl,
                            qpos=self.sub_qpos, qvel=self.sub_qvel)
        np.savez_compressed(self.directory / "contacts.npz",
                            offsets=np.asarray(self.contact_offsets, dtype=np.int64),
                            geoms=np.asarray(self.contact_geoms, dtype=np.int32).reshape(-1, 2),
                            dist=np.asarray(self.contact_dist),
                            pos=np.asarray(self.contact_pos).reshape(-1, 3),
                            frame=np.asarray(self.contact_frame).reshape(-1, 9),
                            force=np.asarray(self.contact_force).reshape(-1, 6),
                            finger=np.asarray(self.finger_contact, dtype=bool))
        write(self.directory / "score.json", {"official_score": float(self.sim.success),
              "steps": self.sim.steps, "horizon": self.sim.horizon,
              "termination": "success" if self.sim.success else
              "horizon" if self.sim.over else "program_complete"})


def frames(host, directory, index):
    pictures = host.pictures()
    views = host.views()
    arrays = {}
    for cam in pictures:
        arrays[cam + "_rgb"] = pictures[cam]
        arrays[cam + "_depth"] = views[cam].depth
        arrays[cam + "_robot"] = views[cam].robot
        arrays[cam + "_camera"] = views[cam].camera.pose
    directory.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(directory / f"{index:03d}.npz", **arrays)


class Attachments:
    """Capture the exact annotated images emitted by the tools, in order."""
    def __init__(self, directory, forward=None):
        self.directory, self.forward = directory, forward
        self.index, self.count = 0, 0

    def __call__(self, kind, array, caption):
        from PIL import Image
        self.count += 1
        self.directory.mkdir(parents=True, exist_ok=True)
        stem = f"{self.index:03d}-{self.count:03d}"
        Image.fromarray(np.asarray(array)).save(self.directory / (stem + ".png"))
        write(self.directory / (stem + ".json"), {"kind": kind, "caption": caption})
        if self.forward:
            self.forward(kind, array, caption)


def native(args):
    from .provenance import attach_native_hexashell
    attach_native_hexashell(args.native_source)
    from hexashell.benches.robocasa.server import Server, prepare
    from hexashell.benches.robocasa.host import CasaHost
    from hexashell.kernel.host import Stop
    prepare()
    server = Server()
    opened = server.open(args.task, args.seed, split=args.split)
    recorder = Recorder(server.sim, args.run_dir)

    class Session:
        @property
        def step(self): return server.sim.steps
        @property
        def step_limit(self): return server.sim.horizon
        @property
        def over(self): return server.sim.over
        def over_reason(self): return "the official episode has ended"
        def call(self, op, **kwargs):
            return {**server.handle(op, kwargs), "status": server.sim.status()}
        def fail(self, message): raise RuntimeError(message)

    scene = None
    if args.sam3_url:
        from hexashell.vision.rgbd import DepthScene
        from hexashell.benches.armhost import camera_checker
        scene = DepthScene(args.sam3_url, cams=list(CasaHost.cams),
                           check_cam=camera_checker(CasaHost.cams, CasaHost.aliases))
    attachments = Attachments(args.run_dir / "attachments")
    host = CasaHost(Session(), opened, scene=scene, attach=attachments)
    outcomes = []
    try:
        frames(host, args.run_dir / "frames", 0)
        for index, item in enumerate(json.loads(args.program.read_text()), 1):
            attachments.index, attachments.count = index, 0
            before = server.sim.steps
            try:
                result = host.dispatch(item["tool"], tuple(item.get("args", [])), item.get("kwargs", {}))
                outcome = {"return": repr(result)}
            except Stop:
                outcome = {"ended": True}
            except Exception as exc:
                outcome = {"error_type": type(exc).__name__, "error": str(exc)}
            outcome.update(index=index, tool=item["tool"], start=before, end=server.sim.steps)
            outcomes.append(outcome)
            frames(host, args.run_dir / "frames", index)
            if server.sim.over:
                break
        write(args.run_dir / "outcomes.json", outcomes)
    finally:
        recorder.close()
        if scene:
            scene.close()
        server.sim.close()


def backend(args):
    from .backend import Backend, dump
    from .start import create_workspace, native_sim
    workspace = create_workspace(args.run_dir / "workspace")
    sim = native_sim(args.native_source, args.task, args.seed, args.split)
    recorder = Recorder(sim, args.run_dir)
    from .joint_backend import JointBackend
    service = (JointBackend if args.profile == "joint_actuator" else Backend)(sim, workspace, args.run_dir / "private")
    dump(workspace / ".session.json", {"profile": "robocasa_" + args.profile, "session_id": service.session_id,
         "token": service.token, "socket": str(args.socket), "sam3_url": args.sam3_url})
    os.chmod(workspace / ".session.json", 0o600)
    (workspace / "robot_config/model.xml").write_text(service.description["xml"])
    write(args.run_dir / "ready.json", {"pid": os.getpid()})
    try:
        service.serve(args.socket)
    finally:
        recorder.close()
        sim.close()


def client(args):
    workspace = args.run_dir / "workspace"
    sys.path.insert(0, str(workspace))
    from tools.runtime import connect, finish
    from hexashell.kernel.host import Stop
    program = json.loads(args.program.read_text())
    index = args.index
    # Every invocation is a fresh interpreter: this also tests persistent
    # controller integrals/hold targets/gripper state between CLI calls.
    with connect(workspace) as robot:
        host, session = robot._workspace.host, robot._workspace.session
        attachments = Attachments(args.run_dir / "attachments", forward=host.attach)
        attachments.index = index
        host.attach = attachments
        if index == 0:
            frames(host, args.run_dir / "frames", 0)
            return
        if index > len(program):
            finish(robot, "paired replay program completed")
            return
        item, before = program[index - 1], session.step
        try:
            result = robot._call(item["tool"], tuple(item.get("args", [])), item.get("kwargs", {}))
            outcome = {"return": repr(result)}
        except Stop:
            outcome = {"ended": True}
        except Exception as exc:
            outcome = {"error_type": type(exc).__name__, "error": str(exc)}
        outcome.update(index=index, tool=item["tool"], start=before, end=session.step)
        frames(host, args.run_dir / "frames", index)
        write(args.run_dir / "outcomes" / f"{index:03d}.json", outcome)
        write(args.run_dir / "client_status.json", {"over": session.over, "step": session.step})


def compare(root, output="alignment.json"):
    native_dir, workspace_dir = root / "native", root / "workspace"
    checks = {}
    checks["initial_model_bytes_equal"] = (native_dir / "initial.mjb").read_bytes() == (workspace_dir / "initial.mjb").read_bytes()
    checks["initial_state_exact"] = all(np.array_equal(np.load(native_dir / "initial.npz")[k],
        np.load(workspace_dir / "initial.npz")[k]) for k in ("qpos", "qvel"))
    left, right = np.load(native_dir / "trajectory.npz"), np.load(workspace_dir / "trajectory.npz")
    metrics = {}
    for field in ("action", "qpos", "qvel", "ctrl"):
        a, b = left[field], right[field]
        equal_shape = a.shape == b.shape
        maximum = float(np.max(np.abs(a - b))) if equal_shape and a.size else None
        metrics[field] = {"native_shape": list(a.shape), "workspace_shape": list(b.shape),
                          "max_abs_error": maximum, "exact": equal_shape and np.array_equal(a, b)}
        checks[field + "_aligned"] = equal_shape and (not a.size or maximum <= (1e-12 if field == "action" else 1e-9))
    # In the strict profile the evaluator never receives the Cartesian policy
    # vector. Compare its local log, and independently compare actual actuators.
    policies = workspace_dir / "workspace/.runtime/policy_actions.jsonl"
    spec_path = root / "spec.json"
    strict = json.loads(spec_path.read_text()).get("profile") == "joint_actuator" if spec_path.exists() else policies.exists()
    if strict:
        checks["local_policy_log_present"] = policies.exists()
    if policies.exists():
        a = left["action"]
        b = np.asarray([json.loads(line)["action"] for line in policies.read_text().splitlines()])
        equal = a.shape == b.shape
        delta = float(np.max(np.abs(a - b))) if equal and a.size else None
        metrics["action"] = {"native_shape": list(a.shape), "workspace_shape": list(b.shape),
                             "max_abs_error": delta, "exact": equal and np.array_equal(a, b)}
        checks["action_aligned"] = equal and (not a.size or delta <= 1e-12)
    substeps = {}
    if strict:
        checks["physics_substep_records_present"] = all((directory / "substeps.npz").exists()
                                                       for directory in (native_dir, workspace_dir))
    if (native_dir / "substeps.npz").exists() and (workspace_dir / "substeps.npz").exists():
        a, b = np.load(native_dir / "substeps.npz"), np.load(workspace_dir / "substeps.npz")
        checks["substep_fields_equal"] = set(a.files) == set(b.files) == {"ctrl", "qpos", "qvel"}
        if strict:
            contract_path = workspace_dir / "private/contract.json"
            period = json.loads(contract_path.read_text())["substeps_per_control"] if contract_path.exists() else 25
            checks["physics_substep_coverage_complete"] = all(
                len(record[field]) == len(left["action"]) * period
                for record in (a, b) for field in ("ctrl", "qpos", "qvel"))
        for field in a.files:
            same = a[field].shape == b[field].shape
            delta = float(np.max(np.abs(a[field] - b[field]))) if same and a[field].size else None
            substeps[field] = {"native_shape": list(a[field].shape), "workspace_shape": list(b[field].shape),
                               "max_abs_error": delta, "exact": same and np.array_equal(a[field], b[field])}
            checks["substep_" + field + "_aligned"] = same and (not a[field].size or delta <= 1e-9)
    contacts = {}
    contact_paths = [directory / "contacts.npz" for directory in (native_dir, workspace_dir)]
    required = json.loads(spec_path.read_text()).get("contact_evidence_required", False) if spec_path.exists() else False
    if required or any(p.exists() for p in contact_paths):
        checks["contact_records_present"] = all(p.exists() for p in contact_paths)
        if checks["contact_records_present"]:
            records = [np.load(p) for p in contact_paths]
            fields = {"offsets", "geoms", "dist", "pos", "frame", "force", "finger"}
            checks["contact_fields_complete"] = all(set(r.files) == fields for r in records)
            checks["contact_substep_coverage_complete"] = all(
                len(r["offsets"]) == len(left["action"]) * 25 + 1 and r["offsets"][0] == 0 and
                np.all(np.diff(r["offsets"]) >= 0) and r["offsets"][-1] == len(r["geoms"]) and
                all(len(r[f]) == len(r["geoms"]) for f in fields - {"offsets"}) for r in records)
            for field in sorted(fields):
                a, b = records[0][field], records[1][field]
                same = a.shape == b.shape
                delta = float(np.max(np.abs(a.astype(float) - b.astype(float)))) if same and a.size else 0.0 if same else None
                aligned = same and (np.array_equal(a, b) if field in {"geoms", "offsets", "finger"}
                                    else np.all(np.isfinite(a)) and np.all(np.isfinite(b)) and delta <= 1e-9)
                checks["contact_" + field + "_aligned"] = bool(aligned)
                contacts[field] = {"native_shape": list(a.shape), "workspace_shape": list(b.shape),
                                   "max_abs_error": delta, "exact": same and np.array_equal(a, b)}
            contacts["native_finger_force_rows"] = int(np.count_nonzero(
                records[0]["finger"] & (np.linalg.norm(records[0]["force"][:, :3], axis=1) > 1e-6)))
    originals = json.loads((native_dir / "outcomes.json").read_text())
    migrated = [json.loads(p.read_text()) for p in sorted((workspace_dir / "outcomes").glob("*.json"))]
    checks["per_tool_results_equal"] = originals == migrated
    checks["no_unexpected_tool_errors"] = not any("error" in outcome for outcome in originals + migrated)
    frame_metrics = []
    source_frames = sorted((native_dir / "frames").glob("*.npz"))
    checks["frame_coverage_equal"] = bool(source_frames) and len(source_frames) == len(list((workspace_dir / "frames").glob("*.npz")))
    for p in source_frames:
        other = workspace_dir / "frames" / p.name
        if not other.exists():
            frame_metrics.append({"frame": p.name, "missing": True})
            continue
        a, b = np.load(p), np.load(other)
        if set(a.files) != set(b.files):
            frame_metrics.append({"frame": p.name, "field_coverage_equal": False, "aligned": False})
        for key in a.files:
            if key not in b.files:
                frame_metrics.append({"frame": p.name, "sensor": key, "missing": True, "aligned": False})
                continue
            same = a[key].shape == b[key].shape
            exact = same and np.array_equal(a[key], b[key])
            delta = float(np.max(np.abs(a[key].astype(float) - b[key].astype(float)))) if same else None
            fraction = float(np.count_nonzero(a[key] != b[key]) / a[key].size) if same else None
            # Cross-process native/native controls show sparse +/- 1 RGB code
            # differences with bit-identical physics. Keep exactness separately;
            # never allow this bound to excuse depth, mask or calibration drift.
            aligned = (same and delta <= TOLERANCES["rgb_max_code_delta"] and
                       fraction <= TOLERANCES["rgb_changed_channel_fraction"]) if key.endswith("_rgb") else exact
            frame_metrics.append({"frame": p.name, "sensor": key, "exact": exact,
                                  "max_abs_error": delta, "changed_channel_fraction": fraction,
                                  "aligned": aligned})
    checks["rgb_depth_calibration_aligned"] = all(row.get("aligned", False) for row in frame_metrics)
    attachments = []
    source_images = sorted((native_dir / "attachments").glob("*.png"))
    destination_images = sorted((workspace_dir / "attachments").glob("*.png"))
    if source_images or destination_images:
        from PIL import Image
        checks["attachment_coverage_equal"] = [p.name for p in source_images] == [p.name for p in destination_images]
        for path in source_images:
            other = workspace_dir / "attachments" / path.name
            if not other.exists():
                attachments.append({"image": path.name, "aligned": False, "missing": True})
                continue
            a, b = np.asarray(Image.open(path)), np.asarray(Image.open(other))
            same = a.shape == b.shape
            delta = float(np.max(np.abs(a.astype(float) - b.astype(float)))) if same else None
            fraction = float(np.count_nonzero(a != b) / a.size) if same else None
            caption_equal = path.with_suffix(".json").read_bytes() == other.with_suffix(".json").read_bytes()
            attachments.append({"image": path.name, "exact": same and np.array_equal(a, b),
                "max_abs_error": delta, "changed_channel_fraction": fraction,
                "caption_equal": caption_equal,
                "aligned": same and caption_equal and delta <= TOLERANCES["rgb_max_code_delta"]
                           and fraction <= TOLERANCES["rgb_changed_channel_fraction"]})
        checks["emitted_tool_images_aligned"] = all(row["aligned"] for row in attachments)
    scores = {"native": json.loads((native_dir / "score.json").read_text()),
              "workspace": json.loads((workspace_dir / "score.json").read_text())}
    checks["official_score_and_termination_equal"] = scores["native"] == scores["workspace"]
    result = {"passed": all(checks.values()), "checks": checks, "trajectory": metrics,
              "all_observation_arrays_bit_exact": all(row.get("exact", False) for row in frame_metrics),
              "tolerances": TOLERANCES,
              "frames": frame_metrics, "attachments": attachments, "scores": scores, "substeps": substeps,
              "contacts": contacts,
              "scope": "deterministic replay alignment, not independent LLM success-rate evaluation"}
    write(root / output, result)
    return result


def command(args, phase, directory, **extra):
    parts = [sys.executable, "-m", "hexashell_evaluator.alignment", phase,
             *(["--native-source", str(args.native_source)] if args.native_source else []),
             "--run-dir", str(directory),
             "--program", str(args.program), "--task", args.task, "--seed", str(args.seed), "--split", args.split,
             "--profile", args.profile]
    if args.sam3_url:
        parts.extend(["--sam3-url", args.sam3_url])
    for key, value in extra.items():
        parts.extend(["--" + key.replace("_", "-"), str(value)])
    return parts


def paired(args):
    root = args.run_dir.resolve()
    if root.exists():
        raise FileExistsError(root)
    root.mkdir(parents=True)
    from .provenance import freeze_code
    frozen = freeze_code(root)
    # Both phases read this immutable run-local program, never a live fixture.
    frozen_program = root / "program.json"
    frozen_program.write_bytes(args.program.read_bytes())
    args.program = frozen_program
    write(root / "spec.json", {"task": args.task, "seed": args.seed, "split": args.split,
          "profile": args.profile,
          "contact_evidence_required": True,
          "sam3_url": args.sam3_url,
          "tolerances": TOLERANCES,
          "program": json.loads(args.program.read_text()),
          "program_sha256": hashlib.sha256(args.program.read_bytes()).hexdigest()})
    with (root / "native.log").open("w") as log:
        subprocess.run(command(args, "native", root / "native"), cwd=frozen, stdout=log, stderr=subprocess.STDOUT,
                       check=True, timeout=1800)
    sock = Path("/tmp") / ("hexalign-" + hashlib.sha256(str(root).encode()).hexdigest()[:16] + ".sock")
    with (root / "workspace.log").open("w") as log:
        process = subprocess.Popen(command(args, "backend", root / "workspace", socket=sock),
                                   cwd=frozen, stdout=log, stderr=subprocess.STDOUT)
        try:
            deadline = time.monotonic() + 900
            while not sock.exists():
                if process.poll() is not None or time.monotonic() >= deadline:
                    raise RuntimeError("workspace backend initialization failed")
                time.sleep(1)
            count = len(json.loads(args.program.read_text()))
            for index in range(count + 1):
                subprocess.run(command(args, "client", root / "workspace", index=index),
                               cwd=frozen, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=600)
                status_file = root / "workspace" / "client_status.json"
                if status_file.exists() and json.loads(status_file.read_text())["over"]:
                    break
            subprocess.run(command(args, "client", root / "workspace", index=count + 1),
                           cwd=frozen, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=120)
            process.wait(timeout=120)
            if process.returncode != 0:
                raise RuntimeError("workspace backend failed")
        finally:
            if process.poll() is None:
                process.terminate()
                process.wait(timeout=60)
            sock.unlink(missing_ok=True)
    result = compare(root)
    print(json.dumps({"passed": result["passed"], "checks": result["checks"], "scores": result["scores"]}))
    if not result["passed"]:
        raise SystemExit(2)


def recheck(args):
    # Explicit, new report name; preserve the original stricter report and logs.
    result = compare(args.run_dir, "alignment_calibrated_rgb_v2.json")
    print(json.dumps({k: v for k, v in result.items() if k != "frames"}))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("paired", "native", "backend", "client", "recheck"))
    p.add_argument("--native-source", type=Path, default=None)
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--program", type=Path, required=True)
    p.add_argument("--task", required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--split", default="pretrain50")
    p.add_argument("--socket", type=Path)
    p.add_argument("--index", type=int, default=0)
    p.add_argument("--profile", choices=("native12", "joint_actuator"), default="joint_actuator")
    p.add_argument("--sam3-url", help="use the same live SAM3 service for both phases")
    args = p.parse_args()
    globals()[args.phase](args)


if __name__ == "__main__":
    main()
