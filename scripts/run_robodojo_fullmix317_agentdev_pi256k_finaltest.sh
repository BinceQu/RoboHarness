#!/usr/bin/env bash
set -euo pipefail

ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
BASE="$ROOT/eval/fullmix317"
mode=${1:-}
case "$mode" in
  build)
    shift
    exec python3 "$BASE/build_campaign.py" "$@"
    ;;
  workers)
    campaign=${2:?usage: workers CAMPAIGN_DIR HOST...}; shift 2
    props=(-p MemoryAccounting=yes -p MemoryHigh=8589934592 -p MemoryMax=30064771072
           -p MemorySwapMax=68719476736 -p TasksMax=2048 -p RuntimeMaxSec=infinity)
    for host in "$@"; do
      cmd="systemd-run --user --unit=robodojo-fm317repro-worker ${props[*]} /usr/bin/python3 -u $campaign/worker.py $host"
      local_host=${ROBOHARNESS_LOCAL_HOST:-$(hostname -s)}
      ssh_prefix=${ROBOHARNESS_SSH_PREFIX:-}
      if [[ "$host" == "$local_host" || "$host" == "local" ]]; then bash -c "$cmd"; else ssh "${ssh_prefix}${host}" "$cmd"; fi
    done
    exit 0
    ;;
esac
PROMPTS="$ROOT/prompt/ARX_X5_Agent-dev"
WORKSPACE="$ROOT/harness/ARX_X5_Agent-dev"
RUNNER=${ROBOHARNESS_FULLMIX_RUNNER:-}

usage() {
  cat <<'EOF'
Usage: scripts/run_robodojo_fullmix317_agentdev_pi256k_finaltest.sh \
  --task TASK --seed 0|1|2 [--instance 0] [--dry-run] [runner options]

The wrapper validates the repository prompt and workspace before dispatching
one official RoboDojo case. Set ROBOHARNESS_FULLMIX_RUNNER to the deployment
launcher used by the evaluation host. Without it, --dry-run is the safe mode.
EOF
}

task=
seed=
instance=0
dry_run=0
extra=()
while (($#)); do
  case "$1" in
    --task) task=${2:?missing task}; shift 2 ;;
    --seed) seed=${2:?missing seed}; shift 2 ;;
    --instance) instance=${2:?missing instance}; shift 2 ;;
    --dry-run) dry_run=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) extra+=("$1"); shift ;;
  esac
done

[[ -n "$task" && "$seed" =~ ^[012]$ && "$instance" == 0 ]] || {
  usage >&2
  exit 2
}
[[ -f "$PROMPTS/$task.txt" ]] || { echo "missing prompt: $PROMPTS/$task.txt" >&2; exit 1; }
[[ -f "$WORKSPACE/AGENTS.md" && -f "$WORKSPACE/tools/README.md" ]] || {
  echo "invalid ARX_X5_Agent-dev workspace: $WORKSPACE" >&2
  exit 1
}

export ROBOHARNESS_WORKSPACE="$WORKSPACE"
export ROBOHARNESS_PROMPT="$PROMPTS/$task.txt"
export ROBOHARNESS_TASK="$task"
export ROBOHARNESS_SEED="$seed"
export ROBOHARNESS_INSTANCE="$instance"

if ((dry_run)); then
  python3 - "$ROOT" "$task" "$seed" "$instance" <<'PY'
import hashlib, json, pathlib, sys
root=pathlib.Path(sys.argv[1]); task,seed,instance=sys.argv[2:]
p=root/'prompt/ARX_X5_Agent-dev'/f'{task}.txt'
print(json.dumps({
  'campaign':'robodojo-fullmix317-agentdev-pi-256k-finaltest',
  'version_label':'0.3095', 'task':task, 'seed':int(seed), 'instance':int(instance),
  'workspace':str(root/'harness/ARX_X5_Agent-dev'),
  'prompt':str(p), 'prompt_sha256':hashlib.sha256(p.read_bytes()).hexdigest(),
  'finish_policy':'full_score_or_max_ticks',
}, ensure_ascii=False, indent=2))
PY
  exit 0
fi

[[ -n "$RUNNER" ]] || {
  echo 'ROBOHARNESS_FULLMIX_RUNNER is required for a live run. Use --dry-run to inspect the case.' >&2
  exit 78
}
exec "$RUNNER" --task "$task" --seed "$seed" --instance "$instance" "${extra[@]}"
