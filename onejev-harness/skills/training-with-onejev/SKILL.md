---
name: training-with-onejev
description: Use when a user wants a OneJev decision model, router or predictor trained on their data on a GPU node — they give a data location, GPU ids or a base (joey-1, elephant-1, mammoth-1, onejev-qwen3.5-*) — or asks about a run's progress, RESULT.md, OOM, an infeasible resolve, a DONE error, report/test evaluation or checkpoint cleanup. Training a OneJev decision model, full fine-tuning or LoRA, checking progress, reading results, cleaning up checkpoints.
---

# Training a decision model with OneJev

## Overview

The user gives only three things: **data location, GPUs, base model**. The agent reads the data and writes the experiment config (and an adapter when needed); the `ojh` script does the mechanical work (converting the data, resolving, launching, checkpoint selection, evaluation, registering); at the end the agent reads `RESULT.md` and reports.

**The base model, GPUs, training mode and label meaning are all decided by the user.** The agent can list options and make suggestions, but can't choose for the user, nor switch quietly.

## Where to run

- `ojh` runs on the GPU machine, by its full path `<repo>/.venv/bin/ojh` (`ojh` below for short). When not on the GPU machine, use `ssh <host> 'source /big/disk/ojh/ojh-env.sh && <repo>/.venv/bin/ojh …'`: a non-interactive ssh doesn't read the shell profile, so the user's env file (README "Environment setup"; use the user's own path) has to be sourced by its full path in the same command, or outputs, weights and caches land back in home.
- When remote, open one ssh connection and reuse it: when new connections are opened in quick succession, the server may refuse them (`Connection refused`, `kex_exchange_identification`). Use ControlMaster: `ssh -o ControlMaster=auto -o ControlPath=~/.ssh/cm-%r@%h:%p -o ControlPersist=2h <host> 'source /big/disk/ojh/ojh-env.sh && <repo>/.venv/bin/ojh …'` (the first command opens the connection, later commands reuse it), or run the commands one after another in one persistent ssh/tmux session. Don't poll in a loop.
- The data must be readable on the GPU machine; when it's unclear which machine the user's path is on, ask in step 1 together with the rest.
- First use: follow the "Environment setup" section of `README.md` (`source` the env file → `bash setup.sh` → `ojh doctor` → `ojh fetch-base <base>`; downloading weights needs no approval). On a machine with a small `/home`, point `OJH_HOME` at a big disk first.
- When the environment has a problem (import error, CUDA unavailable, wrong version, unwritable directory, no tmux), run `ojh doctor` first and act on its hints and the README's troubleshooting table; when system software must be installed or the driver upgraded, tell the user; don't change the environment yourself.
- The machine config is optional, taken in priority order: `--machine` > `$OJH_MACHINE` > `~/.config/onejev-harness/machine.yaml` > inferred.

## Main flow

1. **Confirm the three inputs**; ask for whatever is missing, all in one go:
   - Data location (file or directory).
   - GPU ids (e.g. `0` or `2,3`). If not given, ask; don't pick GPUs yourself.
   - Base model. If not given, list the base models in `<repo>/catalog/bases/` with their parameter counts (`params_b`) and ask the user to choose; **don't choose for the user**.
   - Output location: runs are written to the machine config's `out_root`; without a machine config it is `$OJH_OUT_ROOT`, or `~/ojh_runs` when that is not set. If the user wants them elsewhere (a big disk, a shared disk), set `OJH_OUT_ROOT=<dir>` or pass `--machine <machine.yaml>`. It can't be inside this repo (`ojh` refuses).
   - Also tell the user where the experiment workspace is: by default `$OJH_WORK_ROOT/<experiment name>/` (`$OJH_HOME/work` when `OJH_WORK_ROOT` is not set, and `~/onejev-work` only when neither is set; on a machine whose `/home` is small or nearly full, first ask the user to set `OJH_HOME` as in README "Environment setup"), where `<experiment name>` = data name-base model-training mode-GPU count (for a file the data name is the file name without its extension, for a directory the directory name; the training mode is the `mode` of the recipe that will be used: the base model's `default_recipes` or the user's `--recipe`; e.g. `/data/qa.csv` + joey-1 + full + 1 GPU → `qa-joey-1-full-1g`, elephant-1 LoRA 4 GPUs → `qa-elephant-1-lora-4g`). It is also the `name` in `exp.yaml`, and the user may change it. Two experiments with the same name share `<out_root>/<experiment name>/prepared/`: when another `exp.yaml` has already used the name, prepare/`ojh run` refuses, so change the name; use `--force` only when the user confirms the overwrite. The workspace is **not inside this repo**; when the machine config's `forbidden_write_roots` covers it, pick another location and tell the user.
2. **Read the data, write `exp.yaml`**. **REQUIRED SUB-SKILL:** `adapting-data-for-onejev`. The output is `exp.yaml` in the workspace, plus `adapter.py` and `splits.json` when needed. The user's confirmation of the label meaning and of the decision question is obtained in this step.
3. **Launch**:
   ```bash
   ojh run <workspace>/exp.yaml --base <base> --gpus <i,j,...>
   ```
   - It runs prepare → resolve → launch and **returns at once** with JSON: `run_dir`, `session`, `log`, `done` (the DONE path), `result` (where `RESULT.md` will appear), and the `base`, `recipe`, `gpus` and `machine` actually used.
   - The recipe is taken as `--recipe` > the `recipe` in `exp.yaml` > the base catalog's `default_recipes` (by GPU count); the agent doesn't pick. Current defaults: joey-1 1 GPU full; elephant-1 2–8 GPUs full FSDP; mammoth-1 2–8 GPUs **LoRA** (DDP). Other base models (the Qwen3.5 series and so on) and GPU counts outside these ranges have no default, and `ojh run` fails and lists the example recipes: give them to the user, and add `--recipe` only after the user has chosen.
   - When mammoth-1 is chosen, tell the user the default is LoRA; its results can't be compared side by side with full fine-tuning ones.
   - Non-zero exit: tell the user the error and the listed alternatives as they are, and **ask the user which one to take**. Don't change the base model, recipe, GPUs or training mode yourself and rerun.
4. **Hand back, don't poll** (next section).
5. **When it finishes, read `<run_dir>/RESULT.md`** (machine-readable: `result.json`) and report in the format below.
6. Once the user accepts the conclusion, write it to the registry with `ojh note <run_dir> "<one-sentence conclusion and its basis>"`. `ojh table` hides records without a conclusion by default.

## After launch: hand back, don't poll

- **As an orchestrated subagent**: hand the JSON from `ojh run` back to the caller as it is, and end the turn at once.
- **Running on your own**: tell the user the `session`, `log`, `done` and `result` paths, then stop. Run `ojh status <run_dir>` once only when the user asks later.
- When the user explicitly asks you to watch it, still check only occasionally: at least 30 minutes between two `ojh status` calls, timing the next one by the remaining time it reports.
- In no case write a `sleep`/`while`/`watch` loop or check every few seconds.
- When `DONE` exists, the run is over: if `exit_code` is 0, read `RESULT.md`; otherwise look at `stage` and `error` and check the troubleshooting table.

## Report format (after reading RESULT.md)

1. The selected step and checkpoint; whether the rescored NLL matches.
2. The metric comparison table: router vs baselines (TF-IDF, group prior, length) and oracle, each with its bootstrap confidence interval, per eval set. When the confidence intervals largely overlap, say "no significant difference", not "better".
3. Thresholds: the threshold at each budget with its actual inconsistency rate and share; the best-Jaccard threshold.
4. The gate verdict (passed/failed) and the reason per item: each eval set's gate entry carries `best`, the strongest baseline on each metric; say which baseline the model was compared with and by how much.
5. Every warning in `RESULT.md`, listed as it is.
6. A suggested next step (e.g. whether running report is worthwhile). Ask the user before running report/test.

## Approval points (ask first; act only after an explicit "yes")

| Action | Note |
|---|---|
| `ojh eval-report <RUN> --allow-report` | reads the report part |
| Any command with `--allow-test` | reads test; recorded in the lock, `RESULT.md` and the registry |
| `ojh run … --allow-shared` | shares GPUs with processes already on them (often someone else's); recorded in the lock. Show the user the process list (pid, user, memory) first |
| `ojh cleanup <RUN> --confirm` | first run it without `--confirm` and show the user the candidates and their sizes |
| Any override (including changing the GPU count or the batch) | see the next section |
| Changing the base model, the recipe (`--recipe`) or the GPUs | these are the user's inputs; only the user can change them |
| `git push` of this repo | |

## Changing settings: only through an override, with a reason

```yaml
overrides:
  onejev.batch_tokens: {value: 8192, reason: "OOM at step 3, see runner.log"}
```

- Keys can only be `mode`, `gpus`, `fsdp`, `onejev.<flag>`, `lora.<field>`; flags the harness derives itself (`full_finetune`, `fsdp`, `attention`, `readout`, `eval_every`, `save_every`, `seed`, `model` and so on) can't be written under `onejev.`.
- Smoke run: `onejev.max_steps` (the eval interval is still computed from the full epoch, so it evaluates only once midway).
- After writing it, rerun `ojh run` to get a new lock. **Don't edit `run.lock.yaml`**; execution only reads it.
- When full fine-tuning doesn't fit, the alternatives from `ojh run` include a LoRA one with its full command (`ojh run … --recipe <LoRA recipe>`); propose it to the user, and once the user agrees, rerun with `--recipe` set to that LoRA recipe. Don't change the training mode with an override: other settings in the recipe (such as elephant's `fsdp: true`) are incompatible with LoRA. Compare full fine-tuning and LoRA results separately, never mixed in one comparison.

## Troubleshooting

First look at `DONE` (`exit_code`, `stage`, `error`), `<run_dir>/runner.log` and `ojh status <run_dir>`.

| Symptom | What to do |
|---|---|
| `ojh run` reports a GPU check failure (not enough free memory, or compute processes already on the GPU: refused by default, with pid, user and memory listed) | Tell the user the reason and the process list as they are, and ask: which other GPUs, wait a while, fewer GPUs, or share this GPU. Add `--allow-shared` and rerun only when the user explicitly agrees to share. Don't touch other people's processes |
| `ojh run` reports Infeasible and lists alternatives | List them for the user to choose from (other free GPUs, more GPUs, a smaller base model, a LoRA recipe; "wait for the processes to finish" appears only when the GPUs could fit the run). Don't choose yourself |
| The GPUs are all busy for now, but you want to confirm the experiment itself is fine | `ojh check <workspace>/exp.yaml --base <base> --gpus <i,j>`: runs prepare, config, adapter, plan-only and environment fingerprint, without looking at the GPUs or launching |
| OOM during training, or another user took the GPU midway (someone else's process in `nvidia-smi`) | GPU taken: tell the user and ask whether to switch GPUs or wait. Real OOM: propose the override `onejev.batch_tokens` halved (if that isn't enough, `onejev.max_rows`), and rerun once the user agrees |
| plan-only fails | Most likely a data or adapter problem: go back to the `adapting-data-for-onejev` self-test, fix it and rerun |
| prepare reports a `data.train_sha256` mismatch | The data file changed. Tell the user and ask whether it is a new data version; update `train_sha256` only after confirmation |
| `DONE` has `stage: verify`: the prepared sha256 doesn't match the lock | Someone prepared an experiment with the same name after launch. Rerun `ojh run`; don't edit the lock |
| `DONE` has `stage: acquire` (GPU locked by someone else, not enough memory on the recheck, or GPU wait timed out) | Tell the user the reason and ask whether to wait or switch GPUs |
| `ojh run` reports no default recipe | Give the user the listed example recipes to choose from; once chosen, `--recipe` |
| `DONE` has `stage: train` | Look at the end of `runner.log`: OOM / FLA kernel (propose the override `onejev.disable_fla_kernels: true`) / NCCL timeout (check for other people's processes, or propose fewer GPUs) |
| `DONE` has `stage: finalize`; the rescored NLL doesn't match | Don't edit any number by hand; report it as it is; `ojh finalize <run_dir>` can rerun the final step |
| Gate failed | The record is written as usual. Say plainly which baseline the router didn't beat (the gate entry's `best`); don't change the evaluation config to make it pass |
| Base weights don't exist | `ojh fetch-base <base>`, then rerun |
| `ojh finalize` / `ojh eval-report` reports GPUs unavailable (foreground commands check only once and don't wait) | Tell the user each GPU's reason and ask: not run it now, add `--wait` to wait for GPUs (for at most `wait_timeout_s`, holding this foreground session), or add `--allow-shared` once the user agrees to share |
| `ojh` has no `run`/`inspect`/`make-split` subcommand, or `examples/exp.template.yaml` can't be found | The repo on the GPU machine is an old version. Tell the user to update and reinstall; don't patch in code yourself, and don't fall back to stitching the flow together from the step-by-step commands |

## Common mistakes

| Mistake | Correct way |
|---|---|
| The user didn't name a base model and the agent picked a "suitable" one | List the catalog and ask the user to choose |
| After a GPU check failure, switching to other GPUs or reducing the GPU count on your own | Report the reason, ask the user |
| Switching to LoRA on your own when infeasible | Propose it; once the user agrees, rerun with `--recipe <LoRA recipe>` (the alternatives give the full command) |
| `sleep 600` after `ojh run` and then checking, or checking `status` in a loop | Hand back the JSON or tell the user the paths, and stop |
| Reporting only the router's AUC, without baselines and confidence intervals | Follow the report format: compare with the baselines and oracle, with CIs |
| Editing `run.lock.yaml` directly after an OOM | Write an override with a reason, ask the user, rerun |
| Running `eval-report` or `--allow-test` just to see how it does | Ask first |
| Putting the workspace, `exp.yaml` or the adapter inside this repo | Put them in the workspace (outside the repo) |
| Running `cleanup --confirm` straight away to free disk space | List the candidates first, ask the user |

## Advanced: step-by-step commands

`ojh run` wraps `prepare`, `resolve` and `launch`; use them to redo a single step on its own (`ojh <cmd> --help`). `finalize` can be rerun on its own; `ojh table` renders the registry comparison.
