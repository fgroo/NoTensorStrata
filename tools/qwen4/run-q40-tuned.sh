#!/usr/bin/env bash
# Launch the tuned Qwen4-35B-A3B (q4_lite, TheRock 10.4.0 hermetic) variant in generate mode.
# Usage: run-q40-tuned.sh <tokens-file> [max-new=512] [extra strata args...]
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WT="$(cd "$SCRIPT_DIR/../.." && pwd)"
CFG="$SCRIPT_DIR/q40-tuned-setup.json"
TOKENS="${1:?usage: run-q40-tuned.sh <tokens-file> [max-new] [extra args...]}"
shift
MAX_NEW="${1:-512}"
if [[ $# -gt 0 ]]; then shift; fi

exec python3 - "$CFG" "$WT" "$TOKENS" "$MAX_NEW" "$@" <<'PY'
import json, os, sys
cfg = json.load(open(sys.argv[1]))
wt, tokens, max_new, extra = sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5:]
env = dict(os.environ)
env.update({k: str(v) for k, v in cfg["env"].items()})
env.pop("STRATA_VERIFY_PROFILE", None)
args = [
    cfg["exe"],
    "--draft", "dflash2",
    "--pack", cfg["pack_dir"],
    "--native", cfg["trunk_gguf"],
    "--native-dense-gguf", cfg["trunk_gguf"],
    "--ple-gguf", cfg["engram_gguf"],
    "--ple-io", "mmap",
    "--expert-profile", cfg["expert_profile"],
    "--expert-cache", str(cfg["expert_cache"]),
    "--prefill", "auto",
    "--kv", cfg["kv_format"],
    "--pcie-frac", str(cfg["pcie_frac"]),
    "--kv-resident", str(cfg["kv_resident"]),
    "--draft-model", cfg["draft_model"],
    "--draft-tap", "block-input",
    "--draft-fallback", "none",
    "--mtp-draft-vocab", cfg["draft_vocab"],
    "--spec", str(cfg["draft_spec"]),
    "--draft-conf", str(cfg["draft_conf"]),
    "--max-context", str(cfg["context"]),
    "--tokens-file", tokens,
    "--max-new", max_new,
    "--greedy",
] + extra
os.chdir(wt)
os.execve(cfg["exe"], args, env)
PY
