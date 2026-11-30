#!/usr/bin/env python3
"""Run one R1 Pro BEHAVIOR-V2 parity episode using the repo's harness/R1_pro and prompt/R1_pro.

Supports both official benchmarks:
  - statefix-230k-summary:  9 tasks x 5 instances (301/304/306/308/310),
    action=Qwen3.8-Flash-Next-FP8, summary=Qwen3.8-Flash-Next-FP8, summary_xhigh=True
  - ckpt317-xhigh-256k-301: 9 tasks x instance 301 x 5 repeats (r0..r4),
    action=Qwen3.8-27B-FullMix5-ep1, summary=Qwen3.8-Flash-Next-FP8, summary_xhigh=False
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
from pathlib import Path
import re
import resource
import shutil
import signal
import subprocess
import sys
import time
import urllib.request
import uuid

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
TEMPLATE = REPO / "harness/R1_pro"
INTERFACE = REPO / "eval/behavior"
PROFILE_DIR = INTERFACE / "behavior_interface_eval_test/robot_profiles/r1pro_8dof_hf250"
PROMPT_ROOT = REPO / "prompt/R1_pro"
PROMPT_MANIFEST = PROMPT_ROOT / "manifest.json"
PORT_RE = re.compile(r"\b1506\d\b")
RESUME_MESSAGE = "Continue."

sys.path.insert(0, str(HERE))
sys.path.insert(0, str(TEMPLATE))
sys.path.insert(0, str(INTERFACE))

from parity_handin import ARMS_NO_EARLY_HANDIN, handin_valid  # noqa: E402
from tools.util.protocol import request  # noqa: E402
from tools.util.receipt import camera_observation_ready  # noqa: E402
from tools.util.session import create  # noqa: E402


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def atomic_json(path: Path, value) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    tmp.replace(path)


def read_json(path: Path, default=None):
    try:
        return json.loads(Path(path).read_text())
    except (FileNotFoundError, ValueError):
        return default



def pick_free_port(preferred: int, exclude: set[int] | None = None) -> int:
    import socket
    exclude = exclude or set()
    import random
    start = 24000 + (os.getpid() * 37 + random.randint(0, 999)) % 4000
    for port in (preferred, *range(start, 30000), *range(24000, start)):
        if port in exclude:
            continue
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                s.bind(("127.0.0.1", port))
                return port
            except OSError:
                continue
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def raise_open_file_limit() -> None:
    try:
        soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
        target = min(hard, max(soft, 65536))
        if target > soft:
            resource.setrlimit(resource.RLIMIT_NOFILE, (target, hard))
    except (OSError, ValueError):
        pass


def resolve_arm_routes(profile: dict, arm: str) -> tuple[dict, dict]:
    arms_cfg = profile.get("arms", {})
    arm_cfg = arms_cfg.get(arm, {})
    action = {
        "upstream": arm_cfg.get("action_url") or profile["action_url"],
        "model": arm_cfg.get("action_model") or profile["action_model"],
        "root": arm_cfg.get("action_root", ""),
        "identity": arm_cfg.get("action_identity", "record"),
        "max_tokens": int(arm_cfg.get("max_tokens", 32000)),
    }
    summary = {
        "upstream": arm_cfg.get("summary_url") or profile["summary_url"],
        "model": arm_cfg.get("summary_model") or profile["summary_model"],
        "root": arm_cfg.get("summary_root", ""),
        "identity": arm_cfg.get("summary_identity", "record"),
        "max_tokens": int(arm_cfg.get("summary_max_tokens", 32000)),
    }
    return action, summary


class R1ProCase:
    def __init__(self, args: argparse.Namespace, profile: dict, manifest: dict):
        self.args = args
        self.profile = profile
        self.manifest = manifest
        self.arm = args.arm
        key = "cases_statefix_230k_summary" if self.arm == "statefix-230k-summary" else "cases_ckpt317_xhigh_256k_301"
        bench_key = f"behavior-v2-{self.arm}"
        self.bench = manifest["benchmarks"][bench_key]
        cases = manifest[key]
        c = next((x for x in cases if x["case_id"] == args.case_id), None)
        if c is None:
            raise SystemExit(f"Unknown case_id {args.case_id!r} for arm {self.arm!r}")

        self.preamble = manifest["workspace_instructions"]
        port_offset = int(args.port_offset)
        self.spec = {
            "case_id": c["case_id"],
            "task": c["task"],
            "task_name": c["task_name"],
            "instance_id": int(c["instance_id"]),
            "slot": int(c["public_test_slot"]),
            "max_ticks": int(args.max_ticks) if args.max_ticks else int(c["max_ticks"]),
            "rollout_id": int(c.get("rollout_id", 0)),
            "prompt_source": PROMPT_ROOT / c["prompt_file"],
            "monitor_port": (mp := pick_free_port(int(c["base_monitor_port"]) + port_offset)),
            "prompt_port": int(c["prompt_port"]),
            "policy_port": pick_free_port(int(c["base_policy_port"]) + port_offset, exclude={mp}),
            "expected_user_message_sha256": c["rendered_user_message_sha256"],
            "scored": args.max_ticks is None,
            "scene": c["scene"],
        }
        self.gpu = int(args.gpu)
        self.behavior_root = Path(profile["behavior_root"]).expanduser().resolve()
        self.eval_py = str(Path(profile["evaluator_python"]).expanduser())
        self.eval_deps = str(Path(profile["evaluator_deps_dir"]).expanduser()) if profile.get("evaluator_deps_dir") else ""
        self.shared_env = Path(profile.get("workspace_env") or TEMPLATE).expanduser().resolve()
        self.wpy = str(self.shared_env / ".venv/bin/python")
        self.data_root = str(Path(profile["omnigibson_data_root"]).expanduser())
        self.action_route, self.summary_route = resolve_arm_routes(profile, self.arm)

        stamp = time.strftime("%Y%m%d-%H%M%S")
        self.path = Path(args.out_dir).resolve() / self.spec["case_id"] / f"attempt-{stamp}-{uuid.uuid4().hex[:6]}"
        self.children: dict[str, subprocess.Popen] = {}
        self.rt: Path | None = None
        self.socket_dir: Path | None = None
        self.socket: Path | None = None
        self.case_dir: Path | None = None
        self.env0: dict[str, str] = {}
        self.agent_started = 0.0
        self.t_agent = 0.0
        self.resumes = 0

    def log(self, msg: str) -> None:
        line = time.strftime("%Y-%m-%d %H:%M:%S ") + msg
        print(line, flush=True)
        with (self.path / "run.log").open("a") as f:
            f.write(line + "\n")

    def spawn(self, role: str, command: list[str], env: dict[str, str], cwd: Path,
              stdin: Path | None = None, stdout: Path | None = None, stderr: Path | None = None):
        out = Path(stdout) if stdout else self.path / "logs" / f"{role}.log"
        out.parent.mkdir(parents=True, exist_ok=True)
        with contextlib.ExitStack() as st:
            o = st.enter_context(out.open("ab"))
            e = st.enter_context(Path(stderr).open("ab")) if stderr else subprocess.STDOUT
            i = st.enter_context(Path(stdin).open("rb")) if stdin else subprocess.DEVNULL
            proc = subprocess.Popen(command, cwd=cwd, env=env, stdin=i, stdout=o, stderr=e, start_new_session=True)
        self.children[role] = proc
        atomic_json(self.path / "processes.json", {k: v.pid for k, v in self.children.items()})
        self.log(f"{role} pid={proc.pid}")
        return proc

    def alive(self, *roles: str) -> None:
        for r in roles:
            code = self.children[r].poll()
            if code is not None:
                raise RuntimeError(f"{r} exited ({code}); see logs/{r}.log")

    def build_env(self) -> dict[str, str]:
        gpu = str(self.gpu)
        cache_root = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "roboharness-r1pro"
        cache = cache_root / f"gpu{gpu}"
        temp = cache_root / "rt" / self.path.name
        for sub in ("tmp", "appdata/global/cache", "runtime"):
            (temp / sub).mkdir(parents=True, exist_ok=True)
        tex_root = Path(self.profile.get("texture_cache_root") or (Path.home() / ".cache/kit-texturecache")).expanduser()
        tex = tex_root / self.spec["scene"]
        link = temp / "appdata/global/cache/texturecache"
        if tex.is_dir() and not link.exists():
            link.symlink_to(tex, target_is_directory=True)
        self.rt = temp
        for sub in ("warp", "cuda", "inductor"):
            (cache / sub).mkdir(parents=True, exist_ok=True)

        base = {
            k: v for k, v in os.environ.items()
            if not k.startswith(("BEHAVIOR_", "OMNIGIBSON_", "EMBODIED_", "CLAUDE_", "QWEN_", "ROBOHARNESS_", "ANTHROPIC_"))
            and k not in {"PYTHONPATH", "PYTHONHOME", "CUDA_VISIBLE_DEVICES", "DISPLAY"}
            and k.lower() not in ("http_proxy", "https_proxy", "all_proxy")
        }
        port, policy = self.spec["monitor_port"], self.spec["policy_port"]
        kit_gpu_map = str(self.profile.get("kit_gpu_map", "0,1,2,3,4,5"))
        base.update({
            "PYTHONPATH": os.pathsep.join([str(REPO / "eval"), str(INTERFACE)]),
            "PYTHONUNBUFFERED": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
            "ROBOHARNESS_RUN_TOKEN": self.path.name,
            "ROBOHARNESS_ROOT": str(REPO),
            "ROBOHARNESS_HTTP_PORT": str(port),
            "ROBOHARNESS_TASK_ID": str(int(self.spec["task"][4:])),
            "ROBOHARNESS_GPU": gpu,
            "ROBOHARNESS_MAX_STEPS": str(self.spec["max_ticks"]),
            "ROBOHARNESS_PROTOCOL": "behavior-v2-statefix-xhigh-256k",
            "CUDA_VISIBLE_DEVICES": gpu,
            "BEHAVIOR_EVAL_TEST_PHYSICAL_GPU": gpu,
            "BEHAVIOR_INTERFACE_PHYSICAL_GPU": gpu,
            "OMNIGIBSON_GPU_ID": "0",
            "BEHAVIOR_EVAL_TEST_PORT": str(port),
            "PORT": str(port),
            "BEHAVIOR_ROBOT_CONFIG": str(INTERFACE / "configs/r1pro_8dof_high_force.yaml"),
            "BEHAVIOR_AGENT_MAX_TICKS": str(self.spec["max_ticks"]),
            "BEHAVIOR_EVAL_TEST_POLICY_PORT": str(policy),
            "BEHAVIOR_EVAL_OPERATOR_DIR": str(self.path / "operator"),
            "BEHAVIOR_EVAL_SESSION_GUARD": str(self.path / "active_session.json"),
            "BEHAVIOR_AGENT_RUNS": str(self.path / "recordings"),
            "BEHAVIOR_AGENT_MONITOR_ROOT": str(self.path / "monitor"),
            "BEHAVIOR_INTERFACE_WORK_DIR": str(self.path / "work"),
            "BEHAVIOR_INTERFACE_RUNTIME_TMP_ROOT": str(temp / "tmp"),
            "BEHAVIOR_INTERFACE_AUTO_STORAGE_CLEANUP": "0",
            "BEHAVIOR_INTERFACE_START_MIN_FREE_GIB": "0",
            "BEHAVIOR_INTERFACE_TEXCACHE_MAX_GIB": "0",
            "BEHAVIOR_EVAL_TEST_ROBOT_PROFILE": "r1pro_8dof_hf250",
            "BEHAVIOR_EVAL_TEST_RGBD_ANNOTATOR_DEVICE": "cpu",
            "VK_ICD_FILENAMES": str(self.profile.get("vk_icd_filenames", "/etc/vulkan/icd.d/nvidia_icd.json")),
            "BEHAVIOR_EVAL_TEST_KIT_GPU_MAP": kit_gpu_map,
            "BEHAVIOR_EVAL_TEST_TASKING_THREADS": "8",
            "BEHAVIOR_EVAL_TEST_OBSERVATION_MAX_AGE_S": "86400",
            "BEHAVIOR_EVAL_TEST_ENABLE_PRIVILEGED_GRASP_ORACLE": "0",
            "BEHAVIOR_EVAL_TEST_ENABLE_WRIST_ROLL_TOOL": "0",
            "BEHAVIOR_SPATIAL_MAP": "0",
            "INTERFACE_TOOL_VERSION": "v2",
            "OFFICIAL_V2_LITE_OCCUPANCY_DEVICE": "cuda:0",
            "OMNIGIBSON_HEADLESS": "1",
            "OMNI_KIT_ACCEPT_EULA": "YES",
            "TMPDIR": str(temp / "tmp"),
            "TMP": str(temp / "tmp"),
            "TEMP": str(temp / "tmp"),
            "XDG_RUNTIME_DIR": str(temp / "runtime"),
            "WARP_CACHE_PATH": str(cache / "warp"),
            "CUDA_CACHE_PATH": str(cache / "cuda"),
            "TORCHINDUCTOR_CACHE_DIR": str(cache / "inductor"),
            "TORCHINDUCTOR_COMPILE_THREADS": "2",
            "OMP_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "NUMEXPR_NUM_THREADS": "1",
            "NO_PROXY": "localhost,127.0.0.1,::1",
            "no_proxy": "localhost,127.0.0.1,::1",
        })
        if self.profile.get("pi_root"):
            base["ROBOT_PI_ROOT"] = str(Path(self.profile["pi_root"]).expanduser())
        if self.profile.get("node_bin"):
            base["ROBOT_PI_NODE_BIN"] = str(Path(self.profile["node_bin"]).expanduser())
        if self.profile.get("native_tools_dir"):
            base["ROBOT_NATIVE_TOOLS_DIR"] = str(Path(self.profile["native_tools_dir"]).expanduser())

        # Expand checksum-pinned robot USD before installing the profile overlay
        subprocess.run(
            [sys.executable, "-c", "from runner.assets import prepare_robot_asset; prepare_robot_asset()"],
            env={**base, "PYTHONPATH": str(REPO / "eval")},
            check=True,
        )
        data = subprocess.check_output(
            [self.eval_py, str(PROFILE_DIR / "install.py"), "--data-root", self.data_root],
            env=base,
            text=True,
        ).strip().splitlines()[-1]
        base["OMNIGIBSON_DATA_PATH"] = data
        return base

    def prepare(self) -> None:
        self.path.mkdir(parents=True)
        (self.path / "operator").mkdir()
        self.env0 = self.build_env()
        self.socket_dir = Path(f"/tmp/r1pro-drv-{self.path.name}")
        self.socket_dir.mkdir(mode=0o700)
        self.socket = self.socket_dir / "control.sock"
        atomic_json(self.path / "active_session.json", {})
        atomic_json(self.path / "plan.json", {
            **{k: str(v) for k, v in self.spec.items()},
            "gpu": self.gpu,
            "arm": self.arm,
            "agent": self.args.agent,
            "action_model": self.action_route["model"],
            "summary_model": self.summary_route["model"],
            "summary_xhigh": bool(self.bench["summary_xhigh"]),
            "thinking": self.bench["thinking"],
            "data_path": self.env0["OMNIGIBSON_DATA_PATH"],
            "workspace_template": str(TEMPLATE),
        })

    def start_stack(self) -> None:
        env = dict(self.env0)
        env["PYTHONPATH"] = str(TEMPLATE)
        self.spawn(
            "driver",
            [self.wpy, "-m", "tools.util.driver", "--policy-port", str(self.spec["policy_port"]),
             "--socket", str(self.socket), "--status", str(self.path / "driver-status.json")],
            env,
            cwd=TEMPLATE,
        )
        deadline = time.monotonic() + 120
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        while True:
            self.alive("driver")
            if self.socket.exists():
                try:
                    with opener.open(f"http://127.0.0.1:{self.spec['policy_port']}/healthz", timeout=2) as health:
                        if health.status == 200:
                            break
                except (OSError, ValueError):
                    pass
            if time.monotonic() > deadline:
                raise TimeoutError("driver did not start")
            time.sleep(0.2)

        menv = dict(env)
        menv["PYTHONPATH"] = os.pathsep.join([str(TEMPLATE), str(REPO / "eval/runner")])
        self.spawn(
            "monitor",
            [self.wpy, str(REPO / "eval/runner/workspace_monitor.py"), "--run-dir", str(self.path),
             "--socket", str(self.socket), "--port", str(self.spec["monitor_port"])],
            menv,
            cwd=TEMPLATE,
        )

        eenv = dict(self.env0)
        eenv["OMNIGIBSON_APPDATA_PATH"] = str(self.rt / "appdata")
        eenv.update(CUDA_DEVICE_ORDER="PCI_BUS_ID", OMNIGIBSON_GPU_ID="0", BEHAVIOR_EVAL_TEST_UNMASK_CUDA="0")
        py_parts = [str(self.behavior_root / "OmniGibson"), str(self.behavior_root / "bddl3"), str(self.behavior_root / "joylo")]
        if self.eval_deps:
            py_parts.append(self.eval_deps)
        py_parts.append(self.env0["PYTHONPATH"])
        eenv["PYTHONPATH"] = os.pathsep.join(py_parts)
        self.spawn(
            "evaluator",
            [
                self.eval_py, "-m", "behavior_interface_eval_test.official_evaluator_entrypoint",
                "--task-name", self.spec["task_name"],
                "--robot-config", str(PROFILE_DIR / "evaluator_robot.yaml"),
                "--host", "127.0.0.1",
                "--port", str(self.spec["policy_port"]),
                "--mode", "public_test",
                "--instance-indices", str(self.spec["slot"]),
                "--num-rollouts", "1",
                "--max-steps", str(self.spec["max_ticks"]),
                "--env-wrapper", "behavior_interface_eval_test.official_rgbd_wrapper.OfficialRGBDFullResWrapper",
                "--output-dir", str(self.path / "output"),
                *(["--write-video"] if self.args.video else []),
            ],
            eenv,
            cwd=self.path,
        )

    def wait_ready(self) -> dict:
        deadline, last, stable = time.monotonic() + self.args.startup_timeout, 0.0, 0
        iid = self.spec["instance_id"]
        while time.monotonic() < deadline:
            self.alive("driver", "evaluator")
            d = request(self.socket, {"operation": "status"})
            st = read_json(self.path / "operator" / f"behavior_eval_operator_status_p{self.spec['monitor_port']}.json", {})
            ready = (
                st.get("current_instance_id") == iid
                and d["connected"]
                and d["initialization"]["ready"]
                and d["session_id"] is None
            )
            stable = stable + 1 if ready else 0
            if stable >= 2:
                atomic_json(self.path / "ready.json", {"at": time.time(), "driver": d, "operator": st})
                self.log(f"instance {iid} ready (driver ticks={d['ticks']}, sequence={d['sequence']})")
                return d
            if time.monotonic() - last > 60:
                self.log(f"waiting: instance={st.get('current_instance_id')} init={d['initialization'].get('state')} connected={d['connected']}")
                last = time.monotonic()
            time.sleep(2)
        raise TimeoutError("evaluator episode initialization did not finish")

    def sandboxed(self, cwd: Path, argv: list[str], extra_ro=()):
        sys.path.insert(0, str(HERE / "pi_agent"))
        import sandbox
        home = self.case_dir / "home"
        tmp = self.case_dir / "sandbox-tmp"
        for d in (home, tmp):
            d.mkdir(exist_ok=True)
        env = {
            "HOME": str(home),
            "TMPDIR": "/tmp",
            "LANG": "C.UTF-8",
            "PATH": f"{cwd}/.venv/bin:/usr/bin:/bin",
            "ROBOT_WORKSPACE": str(cwd),
            "PYTHONDONTWRITEBYTECODE": "1",
            "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
        }
        return sandbox.command(
            workspace=cwd,
            evidence=self.case_dir / "trajectory",
            home=home,
            tmp=tmp,
            shared_env=self.shared_env,
            readonly=[HERE, *extra_ro],
            writable=[self.socket_dir],
            env=env,
            argv=argv,
        )

    def start_agent(self, ready: dict):
        sid = f"{self.spec['task']}i{self.spec['instance_id']}-{uuid.uuid4().hex[:12]}"
        self.case_dir = self.path / f"instance_{self.spec['instance_id']}"
        self.case_dir.mkdir()
        cwd = self.case_dir / "workspace"
        (self.case_dir / "trajectory").mkdir()
        create(
            TEMPLATE, cwd, self.socket, session_id=sid,
            task_name=self.spec["task_name"], gpu=self.gpu,
            with_environment=False, trajectory_dir=self.case_dir / "trajectory",
        )
        for name in (".venv", ".python"):
            (cwd / name).mkdir(exist_ok=True)

        raw = Path(self.spec["prompt_source"]).read_text()
        user_message = self.preamble + PORT_RE.sub(str(self.spec["prompt_port"]), raw)
        if self.spec["expected_user_message_sha256"] and sha256_bytes(user_message.encode()) != self.spec["expected_user_message_sha256"]:
            raise RuntimeError("rendered user message does not match frozen prompt/R1_pro/manifest.json")
        (self.case_dir / "prompt.source.txt").write_text(raw)
        (self.case_dir / "prompt.txt").write_text(user_message)
        atomic_json(self.case_dir / "case.json", {
            **{k: str(v) for k, v in self.spec.items()},
            "session_id": sid,
            "workspace": str(cwd),
            "source_sha256": sha256_bytes(raw.encode()),
            "user_message_sha256": sha256_bytes(user_message.encode()),
            "workspace_instructions_sha256": sha256_bytes(self.preamble.encode()),
            "ready_driver": ready,
        })
        atomic_json(self.path / "active_session.json", {
            "port": self.spec["monitor_port"],
            "session_id": sid,
            "workspace": str(cwd),
            "owner_pid": os.getpid(),
            "run_id": self.path.name,
        })

        with (self.case_dir / "initial-observation.json").open("w") as out:
            subprocess.run(
                self.sandboxed(cwd, [f"{cwd}/.venv/bin/python", "tools/capture_head_camera.py"]),
                stdout=out, stderr=subprocess.STDOUT, check=True, timeout=300,
            )
        initial = read_json(self.case_dir / "initial-observation.json", {})
        if not camera_observation_ready(initial):
            raise RuntimeError(f"initial workspace observation failed: {str(initial)[:400]}")
        d = request(self.socket, {"operation": "status"})
        atomic_json(self.case_dir / "after-initial-capture.json", {"driver": d})

        self.t_agent = time.time()
        if self.args.agent == "none":
            return None

        contract = {
            "session_key": f"behavior-v2-r1pro:{self.arm}:{self.spec['case_id']}:{self.path.name}",
            "use_action_session_buffer": True,
            "thinking": self.bench["thinking"],
            "workspace": str(cwd),
            "case_dir": str(self.case_dir),
            "evidence_dir": str(self.case_dir / "trajectory"),
            "shared_env": str(self.shared_env),
            "driver_socket_dir": str(self.socket_dir),
            "limits": {
                "context_window": int(self.bench["context_window"]),
                "max_tokens": int(self.bench["max_tokens"]),
                "reserve_tokens": int(self.bench["reserve_tokens"]),
                "keep_recent_tokens": int(self.bench["keep_recent_tokens"]),
            },
            "action": self.action_route,
            "summary": self.summary_route,
            "no_early_handin": bool(self.bench["no_early_handin"]),
            "summary_xhigh": bool(self.bench["summary_xhigh"]),
        }
        atomic_json(self.case_dir / "agent_contract.json", contract)
        return self.launch_pi(resume=False)

    def launch_pi(self, resume: bool):
        n = self.resumes
        stdin = self.case_dir / "prompt.txt"
        if resume:
            stdin = self.case_dir / f"resume-{n}.txt"
            stdin.write_text(RESUME_MESSAGE)
        argv = [self.wpy, str(HERE / "pi_agent/launch.py"), "--contract", str(self.case_dir / "agent_contract.json")]
        if resume:
            argv.append("--resume")
        self.agent_started = time.time()
        env = {k: v for k, v in self.env0.items() if k.lower() not in ("http_proxy", "https_proxy", "all_proxy")}
        return self.spawn(
            "agent" if not resume else f"agent-resume-{n}",
            argv,
            env,
            cwd=self.case_dir,
            stdin=stdin,
            stdout=self.case_dir / ("agent.json" if not resume else f"agent-resume-{n}.json"),
            stderr=self.case_dir / "agent.stderr.log",
        )

    def finish_episode(self, reason: str) -> None:
        from behavior_interface_eval_test.operator_scene_control import write_finish_request
        os.environ["BEHAVIOR_EVAL_OPERATOR_DIR"] = str(self.path / "operator")
        write_finish_request(self.spec["monitor_port"], reason=reason)
        request(self.socket, {"operation": "finish"})
        self.log(f"finish requested: {reason}")

    def wait_score(self, agent) -> dict:
        # Note: single-episode official_evaluator_entrypoint always writes rollout_id=0 json
        path = self.path / "output/json" / f"{self.spec['task_name']}_{self.spec['instance_id']}_0.json"
        finished_at, last = None, 0.0
        while not path.exists():
            self.alive("driver", "evaluator")
            code = agent.poll() if agent else (0 if self.args.agent == "none" else None)
            if agent and code is not None and finished_at is None and self.arm in ARMS_NO_EARLY_HANDIN and self.args.agent == "pi":
                self.resumes += 1
                d = request(self.socket, {"operation": "status"})
                delay = min(300, 20 * self.resumes)
                with (self.path / "infrastructure_events.jsonl").open("a") as f:
                    f.write(json.dumps({
                        "at": time.time(), "event": "agent_exit_resume_no_early_handin",
                        "exit_code": code, "resume": self.resumes, "driver_ticks": d["ticks"], "delay_s": delay,
                    }) + "\n")
                self.log(f"agent exited {code} before episode ended; resuming (#{self.resumes}) at ticks={d['ticks']} after {delay}s")
                time.sleep(delay)
                agent = self.launch_pi(resume=True)
                continue
            if code is not None and finished_at is None:
                reason = "model_done" if code == 0 else f"agent_exit_{code}"
                self.finish_episode(reason)
                finished_at = time.monotonic()
            if finished_at and time.monotonic() - finished_at > 900:
                raise TimeoutError("evaluator did not write a result after finish")
            if time.monotonic() - last > 60:
                d = request(self.socket, {"operation": "status"})
                self.log(f"agent={'running' if agent and agent.poll() is None else (agent.poll() if agent else 'none')} ticks={d['ticks']}")
                last = time.monotonic()
            time.sleep(2)

        time.sleep(2)
        result = json.loads(path.read_text())
        if agent and agent.poll() is None:
            os.killpg(agent.pid, signal.SIGTERM)
            with contextlib.suppress(subprocess.TimeoutExpired):
                agent.wait(timeout=20)
            if agent.poll() is None:
                os.killpg(agent.pid, signal.SIGKILL)

        d = read_json(self.path / "driver-status.json", {})
        finish_reason = "task_success" if result.get("success") else ("max_ticks" if result.get("steps", 0) >= self.spec["max_ticks"] else "model_done")
        row = {
            "case_id": self.spec["case_id"],
            "arm": self.arm,
            "task": self.spec["task"],
            "task_name": self.spec["task_name"],
            "instance_id": self.spec["instance_id"],
            "rollout_id": self.spec["rollout_id"],
            "scored": self.spec["scored"],
            "q": result["q_score"]["final"],
            "steps": result["steps"],
            "success": bool(result["success"]),
            "max_ticks": self.spec["max_ticks"],
            "finish_reason": finish_reason,
            "driver_ticks": d.get("ticks"),
            "action_model": self.action_route["model"],
            "summary_model": self.summary_route["model"],
            "summary_xhigh": bool(self.bench["summary_xhigh"]),
            "wall_seconds": round(time.time() - self.t_agent, 2),
            "official_json": str(path),
        }
        atomic_json(self.path / "comparison.json", row)
        atomic_json(self.path / "status.json", {"status": "complete", "at": time.time()})
        if self.spec["scored"] and not handin_valid(self.arm, row, self.spec["max_ticks"]):
            raise RuntimeError(f"Episode ended without valid parity hand-in: {row}")
        self.log(f"DONE {row['case_id']}: q={row['q']} steps={row['steps']}/{row['max_ticks']} reason={row['finish_reason']}")
        return row

    def cleanup(self) -> None:
        for proc in list(self.children.values()):
            if proc.poll() is None:
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(proc.pid, signal.SIGTERM)
        time.sleep(2)
        for proc in list(self.children.values()):
            if proc.poll() is None:
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(proc.pid, signal.SIGKILL)
        if self.socket_dir and self.socket_dir.exists():
            shutil.rmtree(self.socket_dir, ignore_errors=True)
        if self.rt and self.rt.exists():
            shutil.rmtree(self.rt, ignore_errors=True)

    def run(self) -> dict:
        raise_open_file_limit()
        try:
            self.prepare()
            self.start_stack()
            ready = self.wait_ready()
            agent = self.start_agent(ready)
            return self.wait_score(agent)
        finally:
            self.cleanup()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--arm", required=True, choices=("statefix-230k-summary", "ckpt317-xhigh-256k-301"))
    ap.add_argument("--case-id", required=True)
    ap.add_argument("--profile", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--port-offset", type=int, default=0)
    ap.add_argument("--agent", choices=("pi", "none"), default="pi")
    ap.add_argument("--max-ticks", type=int, help="Optional override for non-scoring smoke tests only")
    ap.add_argument("--video", action="store_true")
    ap.add_argument("--startup-timeout", type=float, default=3600)
    args = ap.parse_args()

    profile = json.loads(args.profile.read_text())
    manifest = json.loads(PROMPT_MANIFEST.read_text())
    runner = R1ProCase(args, profile, manifest)
    row = runner.run()
    print(json.dumps(row, indent=2))


if __name__ == "__main__":
    main()
