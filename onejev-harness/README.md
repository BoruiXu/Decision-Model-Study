# onejev-harness

A general training repo: a pinned OneJev + agent skills + a thin compatibility layer. With only this repo, a person or an agent (Claude Code, Codex) can train a dataset into a OneJev decision model on any single GPU node and get the selected checkpoint, per-question predictions, thresholds, a comparison with baselines and a complete registry record. Design: `docs/design.md`.

Differences it handles: data formats (adapters), GPUs (card type, count, memory, shared or not), base models (`catalog/bases/`: joey-1, elephant-1, mammoth-1 and OneJev's own Qwen3.5 series), training mode (full fine-tuning or LoRA), and each person's own paths and environment (machine config).

Out of scope: multi-node training, cloud platforms, scheduler integration, data generation and labeling, hyperparameter search, changes to OneJev, inference serving.

## Environment setup

`setup.sh` builds the environment in one go with [uv](https://docs.astral.sh/uv/): uv itself, Python 3.11, `.venv`, the pinned dependencies and OneJev. The machine needs no preinstalled Python 3.11, conda or uv, and no root.

### Prerequisites

| Item | Requirement |
|---|---|
| OS | Linux x86_64 (verified on Ubuntu 22.04) |
| GPU driver | An NVIDIA driver that supports the CUDA 12.8 wheels (R570 or newer; CUDA Version ≥ 12.8 in the top right corner of `nvidia-smi`). No separate CUDA toolkit is needed |
| Tools | `git`, `tmux` (training runs in tmux), `curl` (first uv install) |
| Network | Access to astral.sh and GitHub (uv, Python, OneJev), PyPI and download.pytorch.org (dependencies), huggingface.co (patch and base weights) |
| Disk | 5.5–11 GB for the environment: about 5 GB of packages (torch, CUDA libraries and so on), plus 80 MB for Python and 100 MB for OneJev. How those 5 GB split between the uv cache and the venv depends on the file system: when both are on the same file system uv uses hard links, so there is only one copy, and `du` counts it in whichever directory it measures first (measured on the A100: cache 5.2 GB, venv 50 MB); when they are on different file systems, or the cache has been cleaned, the venv alone is about 5 GB and the cache anywhere from tens of MB (95 MB measured on another machine) to 5 GB. Reserve about 11 GB for the worst case; when the cache and the venv don't share files, `uv cache clean` (with the same `UV_CACHE_DIR`) reclaims the cache without affecting the venv. Base weights: elephant-1 about 18 GB, joey-1 about 5 GB; each run's checkpoints come on top (a full fine-tuning checkpoint is about the size of the base model, a LoRA one much smaller) |

### Steps

```bash
export OJH_HOME=/big/disk/ojh              # 1. a directory on a big disk (not under /home)
mkdir -p "$OJH_HOME" && cp examples/env.example.sh "$OJH_HOME/ojh-env.sh"
                                            #    set the OJH_HOME line in that file to the same directory
source /big/disk/ojh/ojh-env.sh             #    from then on, source it once by its full path in every shell that runs ojh
bash setup.sh --dry-run                     # 2. see the plan first: where each directory goes, free space, which steps will run (changes nothing)
bash setup.sh                               #    then run it; a rerun skips the steps already done
<repo>/.venv/bin/ojh doctor                 # 3. read-only checks: Python, torch/CUDA, GPUs, dependency versions, OneJev, tmux, directories, HF hub
<repo>/.venv/bin/ojh fetch-base joey-1      # 4. download the base weights at the pinned revision and verify them (into OJH_MODEL_DIR)
```

On an A100 node (Ubuntu 22.04, system Python 3.10, no conda) a run from scratch takes about 4 minutes and a rerun about 1 second; nothing is written under `/home`. A new shell has no `OJH_HOME` yet: `ojh-env.sh` itself sets `OJH_HOME` (and the other variables), so source the file by its full path (`/big/disk/ojh/ojh-env.sh` above), not `$OJH_HOME/…`. The files and the data all stay on the big disk, not in home.

The five steps of `setup.sh`: (1) uv at a pinned version (`UV_VERSION` in `setup.sh`, currently 0.13.9): the uv on PATH is used only when it is exactly that version, otherwise `UV_UNMANAGED_INSTALL` installs the pinned version into `$OJH_TOOLS_DIR/uv` (no shell profile changes, nothing put in `~/.local/bin`); (2) `uv python install 3.11` into `$UV_PYTHON_INSTALL_DIR`; (3) `uv venv` creates `.venv` (when `OJH_VENV` is elsewhere, `<repo>/.venv` is a symlink to it); (4) first `torch==2.8.0` and `torchvision==0.23.0` from the CUDA 12.8 wheel index, then the other pinned versions from `constraints.txt`, and finally `uv pip check`; (5) `ojh setup`: fetch OneJev at the pinned revision, apply `serve.patch`, verify every sha256. Last, the uv version, Python version and torch index are written to `.ojh-setup.json` in the venv; `ojh resolve` records it in the lock as `fingerprint.setup`, and `ojh doctor` checks the uv version. An existing Python ≥3.11 can be named explicitly with `--python <path>` (opt-in); `--machine <machine.yaml>` is passed on to `ojh setup`.

### Keeping everything on a big disk

`examples/env.example.sh` puts every location that gets written under `OJH_HOME` (every line has a comment; variables already set are not overwritten):

| Variable | Contents | When not set |
|---|---|---|
| `OJH_TOOLS_DIR` | uv itself | `<repo>/.tools` |
| `UV_CACHE_DIR` | uv's download and wheel cache | `$OJH_TOOLS_DIR/cache/uv` |
| `UV_PYTHON_INSTALL_DIR` | the uv-managed Python 3.11 | `$OJH_TOOLS_DIR/python` |
| `OJH_VENV` | the virtual environment | `<repo>/.venv` |
| `HF_HOME` | the Hugging Face cache | `$OJH_TOOLS_DIR/hf` during setup, `~/.cache/huggingface` afterwards |
| `TMPDIR` | temporary files | `$OJH_TOOLS_DIR/tmp` during setup, the system default afterwards |
| `OJH_OUT_ROOT` | run outputs and the registry (without a machine config) | `~/ojh_runs` |
| `OJH_MODEL_DIR` | base weights (without a machine config) | `~/.cache/onejev-harness/models` |
| `OJH_WORK_ROOT` | experiment workspaces (one directory per experiment: `exp.yaml`, adapter, `splits.json`); the skills put them here by default | `$OJH_HOME/work`, or `~/onejev-work` without `OJH_HOME` |

When `/home` is nearly full, always `source` this file before running `setup.sh`: the entries in the table whose "when not set" value is under `~` would otherwise write to home. `OJH_OUT_ROOT` and `OJH_MODEL_DIR` cannot be inside the repo.

### Offline or slow network

- `setup.sh` needs the network; a rerun uses the cache in `UV_CACHE_DIR` and skips the steps already done, so after an interruption just rerun it.
- On a slow network, run it once with the same `OJH_HOME` layout on a machine with good access, then copy `OJH_HOME` (with the uv cache) and the repo over and rerun `setup.sh`.
- Training itself needs no network: the runner sets `HF_HUB_OFFLINE=1`. Base weights can be fetched elsewhere with `ojh fetch-base` and copied to `OJH_MODEL_DIR/<base name>`; `ojh doctor --no-network` skips the network checks.

### Troubleshooting

| Symptom | Fix |
|---|---|
| No Python 3.11 (the system has only 3.10, no conda) | Nothing to do: `setup.sh` installs Python 3.11 with uv and needs no system Python |
| `/home` is full | `source examples/env.example.sh` (with `OJH_HOME` pointing at the big disk) and rerun `setup.sh`; `ojh doctor` lists the free space of each directory. A `~/.cache/uv` left over from an earlier run without the variables can be deleted |
| CUDA and driver don't match (`ojh doctor`'s cuda item is FAIL, `torch.cuda.is_available()` is False) | Check the driver version in `nvidia-smi`: the CUDA 12.8 wheels need R570 or newer. A driver that is too old must be upgraded by an administrator; also check whether `CUDA_VISIBLE_DEVICES` is set to empty |
| flash-linear-attention fails to import or compile | `ojh doctor` checks that the version is the pinned 0.5.2; if it isn't, rerun `setup.sh`. For an FLA kernel error during training, add the `--disable-fla-kernels` override as the skill's troubleshooting table says (ask the user). The Triton compile cache lives in `TRITON_CACHE_DIR` |
| Dependency resolution conflict (`uv pip install` or `uv pip check` fails) | Don't change versions by hand: make sure `constraints.txt` and `pyproject.toml` are unchanged, delete `$OJH_VENV` (or `<repo>/.venv`) and rerun `setup.sh` |
| No tmux | `ojh launch`/`ojh run` need it: `apt install tmux`, or ask an administrator to install it |
| uv was installed into `~/.local/bin` or changed `.bashrc` | That comes from running uv's official install script directly; `setup.sh` uses `UV_UNMANAGED_INSTALL` and doesn't do this. `~/.local/bin/uv`, `uvx` and the line added to the profile can be deleted |

### Conventions

`setup.sh` doesn't activate `.venv`, so commands use the full path `<repo>/.venv/bin/ojh` (or `source <repo>/.venv/bin/activate` first); `ojh` below is short for it. When the agent is not on the GPU machine, call it as `ssh <host> 'source /big/disk/ojh/ojh-env.sh && <repo>/.venv/bin/ojh …'`: a non-interactive ssh doesn't read your shell profile, so the env file has to be sourced in the same command; records and the registry stay under `out_root` on the GPU machine. Many servers refuse ssh connections opened repeatedly within a short time, so reuse one: `ssh -o ControlMaster=auto -o ControlPath=~/.ssh/cm-%r@%h:%p -o ControlPersist=2h <host> 'source /big/disk/ojh/ojh-env.sh && <repo>/.venv/bin/ojh …'` (or put these options in `~/.ssh/config`).

The machine config is optional (see "Configuration" below): without one, `ojh` uses `<repo>/.venv/bin/python`, the output directory `$OJH_OUT_ROOT` (`~/ojh_runs` when not set) and `$OJH_MODEL_DIR` (`~/.cache/onejev-harness/models` when not set), and the GPUs come from `--gpus`. The output and model directories cannot be inside the repo (that raises `ConfigError`); to put them elsewhere, set `OJH_OUT_ROOT`/`OJH_MODEL_DIR` or pass `--machine`. On a shared machine where you need locks, excluded GPUs or directories that must not be written, copy `examples/machine.example.yaml` (with its `python` set to `<repo>/.venv/bin/python`).

## Workflow (one-shot)

The user gives three things: **data location, GPUs, base model**. Reading the data and writing the config is the agent's (the skill's) job, and the scripts only do the mechanical work; the code neither detects formats nor picks a base model.

```bash
ojh inspect <data location> [--json]      # 1. read-only facts: files, row counts, field types and fill rates, values, split columns, samples, whether the rows are already OneJev rows
# 2. the agent decides the format and fields, writes an adapter when needed (adapters/template.py or a .py file),
#    and copies examples/exp.template.yaml to <workspace>/exp.yaml (the workspace is outside the repo);
#    when a split is needed: ojh make-split --out <workspace>/splits.json --group <group field> <val file>
ojh check <workspace>/exp.yaml --base joey-1 --gpus 0 # optional: every check except the GPUs (prepare, config, adapter, plan-only, environment fingerprint); can check the experiment while the GPUs are busy
ojh run <workspace>/exp.yaml --base joey-1 --gpus 0   # 3. prepare → resolve → launch, returns JSON at once (run_dir, tmux session, log, DONE, base model, recipe, GPUs, data sha256)
ojh status <RUN>                          # 4. progress; once finished, prints the path of RESULT.md
# 5. read <RUN>/RESULT.md (machine-readable: result.json): data, setup, training curve, selected checkpoint, metric tables with 95% confidence intervals, thresholds, gate and reasons, warnings, next commands
```

- `--base` and `--gpus` override or fill in `base` and `gpus` in `exp.yaml`; without a base model it fails and lists the catalog. The recipe comes from `--recipe`, else the `recipe` in `exp.yaml`, else the base model's `default_recipes` (joey-1 1 GPU, elephant-1 2–8 GPUs, mammoth-1 2–8 GPUs); when there is no default for that GPU count it fails and lists the options.
- Every GPU in `--gpus` is checked: it exists, it has enough free memory (the larger of resolve's per-GPU estimate and `min_free_mib`) and it has no other compute process; otherwise the reason is given per GPU, with the pid, user and memory of the processes on it. A GPU that already has processes on it (often someone else's) is refused by default; once sharing it is confirmed to be fine, add `--allow-shared`, which is recorded in the lock. `ojh finalize` and `ojh eval-report` follow the lock's choice (earlier locks don't have this key and still allow sharing); when someone else takes the GPU after the run, these two commands can also take `--allow-shared` once the user agrees. They run in the foreground, check the GPUs once and never block: when a GPU doesn't qualify they report each GPU's problem at once, along with the next command that can be run directly; to wait for GPUs, add `--wait` explicitly (checks every 30 seconds, for at most `wait_timeout_s`). Only the runner in tmux (including the finalize it calls itself) waits for GPUs. When resolve finds the run infeasible it exits with code 2 and lists alternatives; it never changes the base model or the recipe on its own.
- `ojh make-split`: `--mode select-report` (the default) splits each eval set by group into select/report and writes the result as a `data.split_file`; `--mode holdout` cuts val out of one training file by group and writes `train.jsonl`, `val.jsonl` and `manifest.json` under the directory `--out`. Deterministic (default `--seed 20261115`); `--frac` is the fraction of select (or val); select-report reads each row's id with `--id <dotted field>` (default `id`) and writes it as text, and the adapter must produce the same text as the row id, so raw csv/jsonl can be split directly; the formats are in `ojh make-split --help` and section 15 of `docs/design.md`.

`<RUN>` is the run directory (it holds `run.lock.yaml`). When training ends (success or failure) the runner writes `<RUN>/DONE`: `exit_code`, `stage` (`verify`, `acquire`, `train`, `finalize`) and, on failure, an `error` line; the command each seed actually ran is in `<RUN>/command-s<seed>.json`. After that:

- `ojh note <RUN> "<one-sentence conclusion and its basis>"`: fills in the conclusion in the registry; `ojh table`: renders the registry as a comparison table.
- `ojh eval-report <RUN> --allow-report`: evaluates the report part with the locked checkpoint and thresholds; the flag must be given explicitly; test is read only with `--allow-test` (both need user approval).
- `ojh cleanup <RUN>`: lists the unselected checkpoints and their sizes; deletes only with `--confirm` (needs user approval).

### Step-by-step commands

`ojh run` is the three steps below; run them separately when you need to edit the lock's `overrides` in between or to debug one step on its own:

```bash
ojh prepare <exp.yaml> [--machine <machine.yaml>]   # convert the data, validate, compute sha256, write to <out_root>/<name>/prepared/
ojh resolve <exp.yaml> [--machine <machine.yaml>]   # create <out_root>/<name>/<run_id>/run.lock.yaml (exp.yaml needs base, recipe, gpus)
ojh launch <RUN>/run.lock.yaml                      # train in tmux; returns the session name, log and done marker at once
ojh finalize <RUN>                                  # select the checkpoint, rescore, baselines, thresholds, gate, register, write RESULT.md (called automatically when launch finishes)
```

## Configuration

- **Machine config** (optional): taken from `--machine`, `$OJH_MACHINE`, `~/.config/onejev-harness/machine.yaml` in that order, and inferred when there is none (see above). Template: `examples/machine.example.yaml` (every key explained). `gpu_source`: `scan` (scan and lock, waiting until GPUs meet `min_free_mib` and have no one else's processes, for at most `wait_timeout_s`; sharing a GPU needs `--allow-shared`), `preassigned` (use `CUDA_VISIBLE_DEVICES`), `explicit` (use `--gpus`; the default when inferred). The settings actually used and their source are recorded in the lock. Directories in `forbidden_write_roots` are never written: `prepare` (the prepared directory), `resolve` (the run directory, the registry, `lock_dir`), `fetch-base` (the base model directory) and GPU locking all check first, and a path to be written below one of them (including through a symlink) raises `ConfigError`.
- **Paths**: paths in configs may use `~` and `$VAR`. Relative paths resolve against the directory of the config file they are in: those in a machine config against the machine config file, those in an experiment config (data, eval sets, `split_file`, adapter file, recipe, evaluator plugin) against the experiment config file; a recipe that isn't found there but exists under the repo root (such as `examples/recipes/…`) is taken from the repo root. After resolution all paths are absolute, whatever directory `ojh` runs in.
- **Experiment name**: `name` determines `<out_root>/<name>/prepared/`. When another experiment file has used the same name, prepare (and `ojh run`, `ojh check`) refuses to overwrite its prepared data (`prepared.json` records the experiment file path); pick another name, or add `--force` after confirming.
- **Experiment config**: template `examples/exp.template.yaml` (every key commented); a complete example reproducing the DynamicServe v1 elephant run is `examples/dynamicserve_v1_repro.yaml` (placeholder paths; section 7 of `docs/design.md` goes through it key by key). `data.split_file` (optional) splits the rows of the eval sets into select and report: without it every row counts as select; with it every eval set must be in it, a missing one is an error, and ids in a set that are not assigned are dropped and recorded. Each eval set can have two label files: `train_labels` (NLL for checkpoint selection) and `reference` (thresholds, AUC, gate). `evaluator.bootstrap_reps` (default 1000, 0 turns it off) and `bootstrap_seed` control the confidence intervals.
- **Adapter**: `data.adapter` is a module name in `adapters/` or the path of a `.py` file (relative to the experiment config). `data.adapter_args`, `data.train_adapter_args` and `data.eval.<set>.adapter_args` are passed as `adapt(path, **args)`, so one file with a split column can be both the training and the eval source. The adapter file's sha256 is recorded in the lock and on the result page, and the file is copied to `<RUN>/adapter/`.
- **Recipe**: `examples/recipes/*.yaml` (`elephant_full_fsdp`, `joey_full_1gpu`, `joey_lora_1gpu`, `mammoth_lora_ddp`); each must state `mode: full` or `mode: lora` explicitly. A base model's `default_recipes` point to some of them; the hyperparameters of the LoRA recipes have not been tested.
- **Baselines**: the baseline registry in `harness/baselines` has `tfidf`, `group_prior` and `length` (a logistic regression on text length only); a baseline whose fields are missing is skipped; the gate requires the model to beat the best available baseline on every eval set.
- **lock**: `run.lock.yaml` records every setting (training mode, the full command-line arguments, recipe path and sha256, data sha256, adapter sha256 and args, the sha256 of the eval labels and of the split file, base model and OneJev revisions, environment fingerprint, machine settings and their source, GPUs, evaluator config, `overrides` and their reasons, whether test was read), and execution reads only the lock. The runner (before acquiring GPUs) and finalize (before evaluating) both check the sha256 of the prepared files; when `prepare` has run again after `resolve`, the run fails at once (`DONE`'s `stage` is `verify`) and has to be resolved again. A departure from the recipe can only be written as `overrides: {key: {value: ..., reason: ...}}`, each entry with a reason.

## Principles

- The training mode is set only by the recipe or by an override with a reason; when it doesn't fit, `resolve` reports the run as infeasible and lists alternatives, and never changes it on its own.
- The test part and the report part are not read by default (`--allow-test`, `--allow-report`). Rows in the train file whose split starts with `test` also need `--allow-test`. `prepare --allow-test` is recorded in `prepared.json` and in the lock, finalize and `eval-report` follow it, and both `RUN_CARD.md` and the registry record state that test was read.
- Checkpoints are never deleted automatically; ask the user before `ojh cleanup --confirm`.
- `ojh launch` returns at once and doesn't block; check later with `ojh status`.

## Other tasks (not binary)

Name an evaluator plugin with `evaluator.type: plugin` and `evaluator.path`; the interface is in `plugins/README.md`.

## Agent use

`skills/training-with-onejev` (the whole training flow, decision points, approval rules, troubleshooting table) and `skills/adapting-data-for-onejev` (writing adapters). `AGENTS.md` and `CLAUDE.md` point to them; `.claude/skills/` holds symlinks.

## Development

```bash
.venv/bin/python -m pytest -q        # CPU tests, no torch needed
```
