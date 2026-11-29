#!/usr/bin/env bash
# Set this repository up on a machine in one command: the skills, the training environment (the in-repo
# onejev-harness) and a check for Claude Code. Safe to rerun: a step already done is skipped.
#
# Usage: bash setup.sh [--root <dir>] [--skills-dir <dir>] [--skip-env] [--bases <name,...>] [--check]
#   --root <dir>        the training environment goes below <dir>/ojh: uv, Python, the venv, caches, base models, runs,
#                       temporary files (default <repo>/.local, git-ignored; on a machine whose home disk is small, a
#                       directory on a big disk)
#   --skills-dir <dir>  where the skills are linked (default ~/.claude/skills)
#   --skip-env          leave the training environment out (a machine without GPUs that only runs the mock tests)
#   --bases <name,...>  also download these catalog bases now (e.g. joey-1,elephant-1; default none: the framework
#                       downloads each base on first use anyway)
#   --check             change nothing: print what would be done
#
# Steps:
#   1. skills: symlinks <skills-dir>/rsi-orchestrator -> skills/rsi-orchestrator, <skills-dir>/rsi-<m> -> modules/<m>
#      for data, train, deliver and judge, and <skills-dir>/<s> -> onejev-harness/skills/<s>. A link that points
#      elsewhere is replaced; a real file or directory of the same name is never touched (said and skipped).
#   2. the training environment (not with --skip-env), all below <root>/ojh:
#      - ojh-env.sh: onejev-harness/examples/env.example.sh with OJH_HOME=<root>/ojh and every variable set outright;
#      - machine.yaml: ojh's machine config (python: the in-repo venv's; model_dir, out_root, lock_dir below it).
#        Both are written once, then kept (install_env.sh edits the machine config's env on Hopper GPUs);
#      - <repo>/.local/ojh: a link to <root>/ojh when --root is not <repo>/.local. The task's resources.onejev
#        defaults look there (rsi.rules.onejev_settings);
#      - onejev-harness/setup.sh --machine <machine.yaml> with the env file sourced: uv, Python 3.11, the venv
#        (onejev-harness/.venv links to it), the pinned packages, OneJev;
#      - modules/train/install_env.sh with those files: the training extras, ③ Compare's and dgen's libraries, a test
#        on one GPU;
#      - with --bases, each named base downloaded into <root>/ojh/models (modules/common/bases.py, as on first use).
#   3. Claude Code on PATH (never run here) and python3 >= 3.9 (rsi's interpreter).
#   4. a summary: what was done, what is left by hand, the commands to start.
# Without --bases no base model is downloaded here: the framework fetches each one on first use (ojh fetch-base).
# Exit code 0: nothing failed; 1: a step failed; 2: usage.
set -uo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OJH="$REPO/onejev-harness"
LOCAL="$REPO/.local"
ROOT="$LOCAL" SKILLS="$HOME/.claude/skills" SKIP_ENV=0 CHECK=0 BASES=""
while [ $# -gt 0 ]; do
  case "$1" in
    --root) ROOT="${2:?--root needs a directory}"; shift ;;
    --skills-dir) SKILLS="${2:?--skills-dir needs a directory}"; shift ;;
    --skip-env) SKIP_ENV=1 ;;
    --bases) BASES="${2:?--bases needs names, e.g. joey-1,elephant-1}"; shift ;;
    --check) CHECK=1 ;;
    -h|--help) awk 'NR > 1 && /^#/ {sub(/^# ?/, ""); print; next} NR > 1 {exit}' "$0"; exit 0 ;;
    *) echo "unknown argument: $1 (see --help)" >&2; exit 2 ;;
  esac
  shift
done
abspath() { local p="${1%/}"; case "$p" in /*) printf '%s\n' "$p" ;; *) printf '%s\n' "$PWD/$p" ;; esac; }
ROOT="$(abspath "$ROOT")" SKILLS="$(abspath "$SKILLS")"
OJH_HOME="$ROOT/ojh"
ENV_FILE="$OJH_HOME/ojh-env.sh" MACHINE="$OJH_HOME/machine.yaml"

DONE=() WOULD=() SKIPPED=() FAILED=() LEFT=()
say() { printf '%s\n' "$*"; }
ok() { say "  ok $*"; }
did() { say "  $*"; DONE+=("$*"); }
would() { say "  would $*"; WOULD+=("$*"); }
skipped() { say "  skipped $*"; SKIPPED+=("$*"); }
failed() { say "  failed: $*"; FAILED+=("$*"); }
indent() { sed 's/^/    | /'; }

say "setup.sh ($([ "$CHECK" = 1 ] && echo 'check: nothing is changed' || echo 'setting up'))"
say "  repo        $REPO"
say "  skills dir  $SKILLS"
say "  root        $ROOT$([ "$SKIP_ENV" = 1 ] && echo ' (not used: --skip-env)')"

# ---- 1. skills ----
link() {  # link <target> <name>: <skills dir>/<name> -> <target>
  local src="$1" dst="$SKILLS/$2" old
  if [ -L "$dst" ]; then
    old="$(readlink "$dst")"
    if [ "$old" = "$src" ]; then ok "$dst -> $src"
    elif [ "$CHECK" = 1 ]; then would "link $dst -> $src (replacing the link to $old)"
    elif ln -sfn "$src" "$dst"; then did "linked $dst -> $src (replaced the link to $old)"
    else failed "cannot link $dst -> $src"; fi
  elif [ -e "$dst" ]; then
    skipped "$dst: a real $([ -d "$dst" ] && echo directory || echo file) of that name is there (move it away to link $src)"
  elif [ "$CHECK" = 1 ]; then would "link $dst -> $src"
  elif mkdir -p "$SKILLS" && ln -s "$src" "$dst"; then did "linked $dst -> $src"
  else failed "cannot link $dst -> $src"; fi
}
say "[1/4] skills"
link "$REPO/skills/rsi-orchestrator" rsi-orchestrator
for m in data train deliver judge; do link "$REPO/modules/$m" "rsi-$m"; done
for s in "$OJH"/skills/*/; do s="${s%/}"; link "$s" "$(basename "$s")"; done

# ---- 2. training environment ----
write_env() {  # env.example.sh with OJH_HOME fixed and every variable set outright (no other installation's leaks in)
  say "# The environment of this repository's in-repo onejev-harness, written once by $REPO/setup.sh and then kept."
  say "# It is onejev-harness/examples/env.example.sh with OJH_HOME fixed and every variable set outright, so the"
  say "# variables of another onejev-harness in the caller's shell do not leak in. Sourced before every ojh call."
  say ""
  printf 'export OJH_HOME=%q\n' "$OJH_HOME"
  grep -E '^(export|mkdir) ' "$OJH/examples/env.example.sh" | grep -v '^export OJH_HOME=' \
    | sed 's|^export \([A-Z_][A-Z0-9_]*\)="\${\1:-\(.*\)}"|export \1="\2"|'
}
write_machine() {
  cat <<EOF
# onejev-harness's machine config for this repository's in-repo onejev-harness, written once by $REPO/setup.sh
# and then kept (modules/train/install_env.sh adds CUDA_HOME, PATH and TILELANG_CACHE_DIR to env on Hopper GPUs).
# Every key is explained in onejev-harness/examples/machine.example.yaml. The framework passes the cards with --gpus.
python: $OJH/.venv/bin/python
model_dir: $OJH_HOME/models
out_root: $OJH_HOME/runs
lock_dir: $OJH_HOME/locks
gpu_source: explicit
gpu_exclude: []
min_free_mib: 0
order: free_desc
wait_timeout_s: 3600
forbidden_write_roots: []
env:
  HF_HUB_OFFLINE: "1"
EOF
}
write_once() {  # write_once <file> <function> <what>
  if [ -f "$1" ]; then ok "$1 (kept)"
  elif [ "$CHECK" = 1 ]; then would "write $1 ($3)"
  elif mkdir -p "$(dirname "$1")" && "$2" > "$1.tmp" && mv "$1.tmp" "$1"; then did "wrote $1 ($3)"
  else failed "cannot write $1"; return 1; fi
}
fetch_bases() {  # fetch_bases <name>...: each base ready in ojh's model directory (as the framework does on first use)
  PYTHONPATH="$REPO/modules/common:$REPO" python3 - "$@" <<'PY'
import sys
from bases import BaseError, ensure_base
from rsi.rules import onejev_settings
onejev, bad = onejev_settings({}), 0   # the task defaults: the in-repo ojh and the files written above
for name in sys.argv[1:]:
    try:
        print("base %s: ready in %s" % (name, ensure_base(onejev, name, lambda s: print(s, flush=True))), flush=True)
    except BaseError as e:
        print("failed: %s" % e, flush=True)
        bad = 1
sys.exit(bad)
PY
}
if [ "$SKIP_ENV" = 1 ]; then
  say "[2/4] training environment: skipped (--skip-env)"
  [ -z "$BASES" ] || skipped "--bases $BASES: the bases need the training environment (leave out --skip-env)"
else
  say "[2/4] training environment below $OJH_HOME"
  env_ok=1
  if [ "$OJH_HOME" != "$LOCAL/ojh" ]; then   # where the task's defaults look
    if [ -L "$LOCAL/ojh" ] && [ "$(readlink "$LOCAL/ojh")" = "$OJH_HOME" ]; then ok "$LOCAL/ojh -> $OJH_HOME"
    elif [ -e "$LOCAL/ojh" ] && [ ! -L "$LOCAL/ojh" ]; then
      env_ok=0
      failed "$LOCAL/ojh is a directory (an earlier setup with the default --root): move it away, or rerun with --root $LOCAL"
    elif [ "$CHECK" = 1 ]; then would "link $LOCAL/ojh -> $OJH_HOME (where the task's defaults look)"
    elif mkdir -p "$LOCAL" && ln -sfn "$OJH_HOME" "$LOCAL/ojh"; then did "linked $LOCAL/ojh -> $OJH_HOME"
    else env_ok=0; failed "cannot link $LOCAL/ojh -> $OJH_HOME"; fi
  fi
  if [ "$env_ok" = 1 ]; then
    write_once "$ENV_FILE" write_env "ojh's env file: every directory below $OJH_HOME" || env_ok=0
    write_once "$MACHINE" write_machine "ojh's machine config: base models in $OJH_HOME/models" || env_ok=0
  fi
  if [ "$env_ok" = 0 ]; then
    skipped "onejev-harness/setup.sh and install_env.sh (see the failure above)"
  elif [ "$CHECK" = 1 ]; then
    if [ -x "$OJH/.venv/bin/ojh" ]; then ok "$OJH/.venv exists (setup.sh and install_env.sh would only check it)"; fi
    would "run onejev-harness/setup.sh --machine $MACHINE with $ENV_FILE sourced (uv, Python 3.11, the venv, pinned packages, OneJev)"
    would "run modules/train/install_env.sh --ojh $OJH --machine $MACHINE --env-file $ENV_FILE (training extras, ③ Compare's and dgen's libraries, a GPU test)"
    for b in ${BASES//,/ }; do would "download the base $b into $OJH_HOME/models unless it is there (ojh fetch-base)"; done
  else
    say "  \$ (source $ENV_FILE && cd $OJH && bash setup.sh --machine $MACHINE)"
    (set +u; source "$ENV_FILE" && cd "$OJH" && bash setup.sh --machine "$MACHINE") 2>&1 | indent
    if [ "${PIPESTATUS[0]}" = 0 ]; then
      did "built the in-repo onejev-harness ($OJH/.venv)"
      say "  \$ bash modules/train/install_env.sh --ojh $OJH --machine $MACHINE --env-file $ENV_FILE"
      bash "$REPO/modules/train/install_env.sh" --ojh "$OJH" --machine "$MACHINE" --env-file "$ENV_FILE" 2>&1 | indent
      if [ "${PIPESTATUS[0]}" = 0 ]; then did "installed and checked the training libraries (install_env.sh)"
      else failed "modules/train/install_env.sh (its summary above; it is safe to rerun)"; fi
      if [ -n "$BASES" ]; then
        say "  bases: ${BASES//,/, }"
        fetch_bases ${BASES//,/ } 2>&1 | indent
        if [ "${PIPESTATUS[0]}" = 0 ]; then did "bases ready in $OJH_HOME/models: ${BASES//,/, }"
        else failed "downloading the bases (the lines above; rerun with the same --bases: a download still running is waited for)"; fi
      fi
    else
      failed "onejev-harness/setup.sh (its output above; rerun this script once fixed: done steps are skipped)"
    fi
  fi
fi

# ---- 3. Claude Code and Python ----
say "[3/4] Claude Code and Python"
if command -v claude >/dev/null 2>&1; then
  ok "claude: $(command -v claude) (not run here)"
else
  say "  missing: claude is not on PATH"
  LEFT+=("install Claude Code (curl -fsSL https://claude.ai/install.sh | bash, or npm install -g @anthropic-ai/claude-code)")
fi
LEFT+=("log in to Claude Code: run \`claude\` once (setup.sh never runs it)")
if command -v python3 >/dev/null 2>&1 && python3 -c 'import sys; sys.exit(sys.version_info < (3, 9))' 2>/dev/null; then
  ok "python3 $(python3 -c 'import platform; print(platform.python_version())') (rsi needs 3.9 or later, standard library only)"
else
  failed "python3 3.9 or later is not on PATH (rsi runs in it)"
fi

# ---- 4. summary ----
say ""
say "summary"
if [ ${#DONE[@]} -gt 0 ]; then say "  done: ${#DONE[@]} step(s), listed above"; fi
if [ ${#WOULD[@]} -gt 0 ]; then say "  would do: ${#WOULD[@]} step(s), listed above (rerun without --check to do them)"; fi
if [ ${#DONE[@]} -eq 0 ] && [ ${#WOULD[@]} -eq 0 ]; then say "  nothing to do: everything was already set up"; fi
if [ ${#SKIPPED[@]} -gt 0 ]; then say "  skipped:"; printf '    - %s\n' "${SKIPPED[@]}"; fi
if [ ${#FAILED[@]} -gt 0 ]; then say "  failed:"; printf '    - %s\n' "${FAILED[@]}"; fi
LEFT+=("prepare the task's data on this machine (e.g. \"Raw data\" in examples/elliptic_onejev/README.md)")
LEFT+=("write the task: its data paths and resources.gpu_ids (with /rsi-orchestrator in Claude Code, or from skills/rsi-orchestrator/templates/); leave resources.onejev's python, ojh_bin, machine and env_file out to use the in-repo onejev-harness")
say "  left to do by hand:"; printf '    - %s\n' "${LEFT[@]}"
say "  then start:"
say "    PYTHONPATH=$REPO python3 -m rsi validate task <task dir>"
say "    PYTHONPATH=$REPO python3 -m rsi init <ws> --task <task dir>"
say "    PYTHONPATH=$REPO python3 -m rsi run <ws>"
[ "$SKIP_ENV" = 1 ] || say "  base models download on first use, into $OJH_HOME/models (ojh fetch-base, before the first training or scoring that needs one; --bases <name,...> downloads them now)"
[ ${#FAILED[@]} -eq 0 ]
