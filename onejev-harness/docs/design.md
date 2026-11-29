# OneJev Training Harness Design

> - Version: v1 design (2026-11-17); section 15, the one-shot flow (2026-11-18).
> - This file describes the design of the harness; the implementation is in `harness/`, the acceptance results in `docs/acceptance.md`.

## 1. Why

Decision models are currently trained with OneJev. The flow around it: for every experiment, the agent writes a new set of shell scripts on the spot. v1 had 4 `command_*.sh` and 4 `score_select*.sh`, plus `gate.py` and `make_splits.py`. These scripts hard-coded paths under one personal account, so:

- each experiment may have been done differently;
- only one account can run them;
- experiment records depend on a person or an agent remembering to write them;
- only one seed was ever run, and GPU time was not recorded.

Training is the most fixed part of the decision-model loop and suits a general component: anyone can open this repo with their own agent (Claude Code or Codex), give it a dataset, and get reproducible training results and a complete record. Other decision models (Agent Safety, finance, Kernel and so on) will later train with this repo too.

## 2. Goals, non-goals, anti-goals

**Goals**
1. A standalone, general repo made of three parts: OneJev (pinned), agent skills, and a thin compatibility layer. With only this repo, an agent can train a dataset into:
   - a selected checkpoint;
   - per-question predictions;
   - thresholds;
   - a comparison with baselines;
   - a complete record.
2. Handle differences in:
   - data: formats and fields;
   - GPUs: card type, count and memory, and whether they are shared with others;
   - base models: joey-1, elephant-1, mammoth-1, and OneJev's own Qwen3.5 series;
   - training mode: full fine-tuning or LoRA;
   - people: everyone has their own paths and environment.
3. Rerunning the same locked config gives the same settings and comparable results. Every run produces a complete registry record automatically.
4. Checkpoint selection, threshold calibration, the baseline comparison and the gate all happen on the training side, without other tools.
5. Reproduce the v1 elephant results (section 13, A1), showing equivalence with the old flow.

**Non-goals (not in v1)**
- Multi-node training; cloud platforms such as Modal; integration with schedulers such as Slurm or K8s;
- data generation, labeling, re-splitting eval sets (only existing data versions are read; training subsets can be derived by config);
- hyperparameter search; only "one experiment config expanded into several seeds" is supported;
- changes to OneJev itself; inference serving.

**Anti-goals (failures even if it runs)**
- The agent changed a parameter outside the lock, and the record doesn't show it;
- reading the test or report part by default;
- deleting checkpoints automatically;
- changing full fine-tuning to LoRA automatically when it doesn't fit, or the reverse; the training mode can only be set by the recipe or by an override with a reason;
- hard-coding someone's paths, a machine's rules or a project's values in the code;
- blocking until training ends, leaving the agent waiting and wasting tokens.

## 3. Constraints

- **OneJev version**: `github.com/OmniJev/OneJev@81ce62f1597c91e46767d4d02d6ac2e18534fe94`, with the `serve.patch` published by baselabs applied on top (section 5).
- **Environment**: Python 3.11, torch 2.8.0+cu128, transformers 5.19.0, peft 0.21.2, flash-linear-attention 0.5.2. Taken from the existing `training/{setup.sh,constraints.txt,recorded_environment.json}`. `setup.sh` installs with uv (no dependence on the system Python, conda or root), every location can be put on one disk with environment variables, and `ojh doctor` checks it (README "Environment setup").
- **All machine rules are configurable, and the repo holds no concrete values**. The configurable items include:
  - the list of usable GPUs, or an exclude list;
  - the minimum free memory;
  - the lock directory (optional);
  - the GPU order and the GPU wait timeout;
  - the output root;
  - directories that must not be written;
  - the Python environment and the model directory.

  For DynamicServe's shared A100, for example, the values are: locks `<lock_dir>/<UUID>.lock`, GPU 3 excluded, free memory ≥ 48 GB, outputs written to shared storage, the home directory never written. The user keeps this config and passes it in at call time.
- **Rules that hold on every machine** (written into the code):
  - use only GPUs you hold a lock on or were assigned;
  - never touch other users' processes.
- **Code location**: code is written only in the new repo; no file of an existing project is changed.

## 4. Approach

| | How | Trade-off |
|---|---|---|
| A. The script does everything | One driver runs from start to finish; the skill only navigates | Strongest reproducibility; but every new card type or dataset means changing the driver's code, and the agent can't adapt; the most code up front |
| B. Skill first | The skill describes the decision process, and scripts only provide atomic tools for the agent to combine | Most flexible and fastest to build; but each run may be done differently, which is hard to reproduce and audit |
| **C. Resolve first, then execute (chosen)** | Scripts deterministically resolve the data, machine, base model and recipe into `run.lock.yaml`; the agent can intervene only at a few fixed points (below); execution reads only the lock | Balances reproducibility and adaptability: the lock is both the reproduction record and the only place where the agent can change parameters; the cost is writing the profile tables first |

The three points in C where the agent can intervene:
- edit the `overrides` in the lock, stating a reason;
- write an adapter for a new data format;
- handle errors by the troubleshooting table.

## 5. OneJev version

**What the patch does**: `serve.patch` changes 6 files, adding 486 lines and deleting 47, and adds three things:
- `--attention noncausal`: in the full-attention layers, the prefix block and the question block each attend bidirectionally within themselves. The prefix block can't see the question block, so the prefix can still share a cache. The GatedDeltaNet layers stay causal.
- `--readout head`: an optional slot + pointer readout head.
- The readout and attention settings are saved with the weights (`readout.json`, and `modeling_overrides` in `config.json`), and inference runs with the same settings.

Without these two flags (default `causal` + `slot_lm`), the behavior is the same as upstream.

**Why this version is required**:
- The model cards of joey-1, elephant-1 and mammoth-1 all state that they used a within-block bidirectional attention mask; their `readout.json` files are all `slot_lm`, and none uses the readout head.
- The `setup.sh` in each of the three model repos pins "OneJev @81ce62f + serve.patch", with the original comment "pinned as in our runs". No public page states the version of the training code; this is the version available that matches these models.
- Upstream main still lacks these features as of 2026-11-16 (`874a8a5`).

**How**:
- The repo holds only an `onejev.lock` that states OneJev's repo and revision, the patch source (a pinned revision of HF `baselabs/joey-1` and the sha256 of `serve.patch`), and the sha256 of each file after patching.
- `ojh setup` clones, checks out, patches and verifies item by item, the same way as the existing `training/fetch.py`.
- OneJev's code is not committed to the repo and doesn't follow upstream updates.

**To verify during implementation**: whether the `serve.patch` in the elephant-1 and mammoth-1 repos is identical to joey-1's (the file sizes are the same; the contents have not been compared yet). If they differ, the one for the base model being trained wins, and it is recorded in the lock.

## 6. Repo layout

The repo is a standalone git repository and doesn't depend on DynamicServe's code.

```
onejev-harness/
  README.md  AGENTS.md  CLAUDE.md        # the last two point to skills/, so both Codex and Claude Code find them
  skills/
    training-with-onejev/SKILL.md        # main skill: flow, decision points, troubleshooting table, approval rules
    adapting-data-for-onejev/SKILL.md    # how to write an adapter for a new data format
  .claude/skills/ -> ../skills/*         # symlinks
  onejev.lock                            # section 5
  setup.sh  constraints.txt              # setup.sh builds the environment with uv (README "Environment setup")
  catalog/bases/                         # facts about the public models: repo, revision, sha256, size, attention and readout settings
    joey-1.yaml  elephant-1.yaml  mammoth-1.yaml  onejev-qwen3.5-{0.8b,4b,9b,27b}.yaml
  examples/
    machine.example.yaml                 # machine config template, every key commented (optional)
    env.example.sh                       # environment variables: put uv, Python, the venv, caches, outputs and weights under one OJH_HOME
    exp.template.yaml                    # experiment config template, every key commented (section 15)
    recipes/elephant_full_fsdp.yaml      # example recipes, not defaults
    recipes/joey_full_1gpu.yaml
    recipes/joey_lora_1gpu.yaml
    recipes/mammoth_lora_ddp.yaml
    dynamicserve_v1_repro.yaml           # experiment config reproducing v1, placeholder paths
  harness/                               # Python package, command-line entry point ojh
    cli  prepare  resolve  gpu  launch  train_entry  status  finalize  score  result
    inspect_data  make_split  heldout  oneshot  doctor
    evaluator/{binary_decision,bootstrap}  baselines/{tfidf,length}  registry  cleanup
  adapters/  onejev_rows.py (pass-through plus validation)  template.py
  plugins/README.md                      # plugin interface for other tasks
  tests/
  docs/design.md
```

The repo holds no project's machine config, data paths or task rules; users provide all of these.

## 7. Where it runs, commands and experiment config

**Where it runs**:
- `ojh` is installed on the machine with the GPUs and runs there.
- When the agent is not on the GPU machine, it calls `ssh <host> 'source <env file> && <repo>/.venv/bin/ojh …'` (a non-interactive ssh doesn't read the shell profile, so the source is in the same command; the connection is reused with ControlMaster); the skill and the README document this usage. v1 has no remote mode.
- The output of `status` is short, so checking it over ssh is cheap.
- Records and the registry stay under `out_root` on the GPU machine. The registry path is configurable, by default `<out_root>/registry.jsonl`; when several people share one, point it at a directory everyone can write.

**Commands**

| Command | What it does | Who decides |
|---|---|---|
| `ojh inspect PATH` | Read-only: lists the facts of the data files (section 15) | Deterministic, decides nothing |
| `ojh make-split …` | Deterministically splits select/report by group, or cuts val out of train (section 15) | Deterministic |
| `ojh run EXP --base B --gpus i,j` | prepare → resolve → launch in one go, returns at once (section 15) | Deterministic; the base model and GPUs come from the user |
| `ojh check EXP …` | The same checks as `ojh run`, but without looking at the GPUs, writing a lock or launching (section 15) | Deterministic |
| `bash setup.sh` | Installs Python 3.11 with uv, creates `.venv`, installs the pinned dependencies, then runs `ojh setup`; `--dry-run` only prints the plan | Deterministic |
| `ojh setup [--machine M]` | Fetches OneJev and applies the patch, verifying each sha256 | Deterministic |
| `ojh doctor` | Read-only environment checks: Python, torch/CUDA, GPUs, dependency versions, OneJev, tmux, the writability and free space of each directory, HF hub; exits with code 1 and gives hints when something blocks | Deterministic |
| `ojh fetch-base NAME --machine M` | Downloads the base weights at the pinned revision from the catalog and verifies their sha256 | Deterministic |
| `ojh prepare EXP` | Converts the data into OneJev rows with the adapter; validates the schema, id uniqueness, target distribution and split field; derives training subsets by config; computes the sha256 and compares it with the value written in EXP, stopping on a mismatch | Deterministic; for a new format the agent writes the adapter |
| `ojh resolve EXP --machine M` | Detects the GPUs; resolves the data, machine, base model and recipe into `run.lock.yaml` (section 8); runs plan-only on the target machine to get the steps per epoch, and sets the eval and save intervals at 1/8 epoch; when infeasible, fails with suggestions | Deterministic |
| (agent) | When needed, edits the `overrides` in the lock, each with a reason | **Agent decision point**, recorded |
| `ojh launch LOCK` | Runs in tmux, in order: acquire and lock GPUs → train each seed in turn → finalize automatically → write the done marker (with the exit code). **Returns right after starting** with the session name, log path and done marker | Deterministic |
| `ojh status RUN` | Reads the log and reports the current step / total steps, the latest evaluation, the estimated time left and the GPUs in use; the output is short | Deterministic |
| `ojh finalize RUN` | Select the checkpoint → reload and score question by question → train the baselines → set thresholds → comparison table and gate → write the run card and register (sections 9–11). Called automatically when launch finishes, and can also be rerun on its own | Deterministic |
| `ojh eval-report RUN --allow-report` | Evaluates on the report part with the locked checkpoint and thresholds; **the flag must be given explicitly** | Deterministic |
| `ojh table` | Renders the registry as an experiment comparison table | Deterministic |
| `ojh cleanup RUN` | Lists the unselected checkpoints and their sizes; deletes only with `--confirm`, and the skill requires the agent to ask the user first | User approval |

**Example experiment config** (the v1 reproduction, matching `examples/dynamicserve_v1_repro.yaml`; the paths are filled in by the user):
```yaml
name: elephant_majority75_repro
base: elephant-1
recipe: examples/recipes/elephant_full_fsdp.yaml   # or the user's own recipe file
data:
  adapter: onejev_rows
  train: <DATA>/export_majority75/binary/train.jsonl
  train_sha256: fe83846076cb6c72…                    # write the full value
  eval:                                              # eval sets are listed explicitly by the user; files not listed are never read
    val_id:
      train_labels: <DATA>/export_majority75/binary/val_id.jsonl
    val_catood:
      train_labels: <DATA>/export_majority75/binary/val_catood.jsonl
  split_file: <RUN>/train/splits.json                # optional; read as it is, never re-split
fields:
  label: target.yes                                  # the key of the positive class in target
  group: meta.category                               # optional: group (category)
  consistency: meta.f                                # optional: per-question consistency, for the share at budget
  text: messages                                     # baseline text: state.messages joined as "role: content"
evaluator:
  type: binary_decision
  budgets: [0.10, 0.15]
  gate: true
seeds: [42]
gpus: 4
overrides: {}
```
The machine config is optional (section 15); when there is one, add `--machine <the user's machine config>`.

**Training subsets**: ablations (e.g. using only some question types, or sampling by count for scale comparisons) often need a subset of the same data version. `prepare` supports declaring it in the experiment config:
```yaml
subset:
  where: {meta.pair_design: full}   # filter by field values
  n: 1000                           # optional: number of rows to sample
  seed: 7
```
The derived subset file, its rule and its sha256 all go into the lock, so the data lineage is never broken.

**Training labels and reference labels are separate**: v1's soft-label ablation trained on soft labels and selected checkpoints by soft-label NLL, but its thresholds and gate were computed on the majority75 hard labels and `meta.f`. So each eval set can have two label files:
- `train_labels`: for the NLL during checkpoint selection; must be the same label version as the one trained on;
- `reference`: for thresholds, AUC, the gate and the consistency; when not set, the same as `train_labels`.

The two are joined by id, and only ids present in both are used; dropped ids go into the run card. The registry records both the training label version and the reference label version.

## 8. Profiles and resolution rules

**The machine config** is provided by the user (one per person per machine). The repo ships only `examples/machine.example.yaml` as a template. Configurable keys:
- the Python environment path, the base model directory, `out_root`, the registry path;
- GPU rules:
  - a list of usable GPUs, or an exclude list;
  - the minimum free memory;
  - the lock directory (optional; no locks when not set);
  - the GPU order (by default the most free memory first);
  - the GPU wait timeout (default 1 hour);
  - `gpu_source`: `scan` (default) or `preassigned`.
- Directories that must not be written; environment variables (e.g. `HF_HUB_OFFLINE=1`).

No personal path or machine value appears in the code.

**GPU source**:
- `scan`: scans `nvidia-smi`, filters GPUs by the config and locks them: checks every 30 seconds, for at most `wait_timeout_s`, until enough GPUs at once have free memory ≥ `min_free_mib` and no other compute process (a process list that can't be read also counts as not meeting this; sharing is allowed only with `ojh run --allow-shared`, recorded in the lock); on timeout the error states, per GPU, the reason at the last check (not enough memory, someone else's process, locked). resolve judges whether the run fits only from the memory estimate and the current free memory, and leaves `min_free_mib` and the processes for the runner to wait on. When several people share one machine, the lock directory must be configured as a shared path everyone can write; under a personal home it excludes no one.
- `preassigned`: `CUDA_VISIBLE_DEVICES` was set before launch (e.g. GPUs assigned by a scheduler); those GPUs are used directly, skipping the scan and the locks.
- `explicit`: the GPUs named by `ojh run --gpus i,j` (section 15). It is the default without a machine config, and it also applies whenever `--gpus` gives GPU ids.

**Base model catalog**:

| Base model | Source | Architecture | Attention / readout | Recipe at release |
|---|---|---|---|---|
| joey-1 | `baselabs/joey-1@9efbe48` | Qwen3.5-2B (about 3B per the HF metadata) | noncausal / slot_lm | lr 1e-5, 1 epoch, 16×H100 |
| elephant-1 | `baselabs/elephant-1@b3f8a93` | Qwen3.5-9B | noncausal / slot_lm | lr 3.5e-6, 1 epoch, 128×H100, FSDP |
| mammoth-1 | `baselabs/mammoth-1` (revision pinned at implementation) | Qwen3.5-27B | noncausal / slot_lm | lr 2.7e-6, 1 epoch, 72×GB300, FSDP |

Each entry also states:
- the sha256 of the weights;
- whether it is multimodal; multimodal ones get `--multimodal`;
- that the vision tower is frozen, i.e. `--full-finetune` is given and `--train-vision` is not.

**Example recipes** (taken from DynamicServe v1; examples only, not defaults):

| Example recipe | Settings |
|---|---|
| `elephant_full_fsdp` | 4-GPU FSDP, lr 3.5e-6, 1 epoch, brier 1, warmup 0.03, weight decay 0, max-grad-norm 1, max-len 16384, batch-tokens 16384, max-rows 8, accum-rows 32, bf16, noncausal, slot_lm |
| `joey_full_1gpu` | 1 GPU, lr 1e-5, brier 0, max-rows 1, accum-rows 32, otherwise as above; trains 1 epoch only (in practice it overfits after 1 epoch) |
| `joey_lora_1gpu` | 1-GPU LoRA, r 32, alpha 64, dropout 0.05, OneJev's default target modules (all linear projections), otherwise as `joey_full_1gpu`; the learning rate and the other hyperparameters are untested, a starting point rather than a recommendation |
| `mammoth_lora_ddp` | mammoth-1 multi-GPU LoRA (DDP), LoRA parameters as above, with `--lora-autocast`; the hyperparameters are likewise untested |

**Resolution rules** (initial values, calibrated with plan-only and the reproduction experiments):
- **Training mode: full fine-tuning or LoRA, set by the recipe**. OneJev's command line defaults to LoRA, and only `--full-finetune` makes it full; so every recipe must state `mode: full` or `mode: lora` explicitly, and the harness doesn't rely on OneJev's default.
  - **Full fine-tuning**:
    - `--full-finetune` without `--train-vision`, the vision tower frozen;
    - fp32 master weights with a bf16 autocast forward pass;
    - only full fine-tuning can use FSDP.
  - **LoRA**:
    - the parameters are r, alpha, dropout, the target modules, and optionally `--lora-autocast`;
    - OneJev's `--fsdp` supports only full fine-tuning (the code fails outright with "--fsdp shards a full fine-tune"), so multi-GPU LoRA can only use DDP, with a full bf16 copy of the base weights on every GPU.
- **GPU count and parallelism**:
  - The GPU count comes from the recipe or the experiment config; when not enough GPUs are available it fails and lists alternatives (wait for GPUs, fewer GPUs, another recipe).
  - Full fine-tuning: FSDP for base models ≥ 9B; a single process on one GPU; DDP on several GPUs without FSDP.
  - LoRA: a single process on one GPU, DDP on several.
- **Whether it fits**: a rough estimate by the rules below, compared with the actual free memory of the candidate GPUs. plan-only and a trial run are what count; the coefficients of the rough estimate are calibrated once A1, A4 and A7 have run.
  - Full fine-tuning needs about 16 bytes/parameter. With FSDP it is spread over the GPUs; without FSDP every GPU must hold all of it.
  - LoRA needs about 2 bytes/parameter for the bf16 base model, plus the adapter and the activations, on every GPU.
- **When it doesn't fit**: `resolve` reports "infeasible", lists the feasible alternatives (more GPUs, a smaller base model, the other training mode), and **doesn't switch automatically**. Every alternative is an `ojh run` command that can be run directly and passes the same checks; to change the training mode, once the user agrees, use `--recipe` to move to a recipe of the other training mode.
  - E.g. mammoth-1 full fine-tuning needs about 430 GB and doesn't fit on 4×A100-80GB; with LoRA each GPU needs about 54 GB for the weights plus the activations, so GPUs with enough free memory are required. On DynamicServe's shared A100s the "free ≥ 48 GB" GPU filter is not enough; configure a higher threshold or use dedicated GPUs.
- **Eval and save intervals**: the steps per epoch are the actual plan-only result (with `PLAN_WORLD=GPU count`), and the interval is ceil(steps ÷ 8).
- **FLA kernel errors**: the troubleshooting table gives `--disable-fla-kernels`, but it must go into the lock as an override, never be added silently.

**The lock file** records everything, and execution reads only it:
- the training mode (full fine-tuning or LoRA) and its parameters;
- OneJev's full command line, the GPU count, the list of seeds;
- data paths and sha256 (including the rules of derived subsets);
- the base model's revision and sha256; OneJev's revision and the patch's sha256;
- the environment fingerprint: the hash and count of the training python's installed packages (from `importlib.metadata`, so a venv built by uv without pip works too), the driver version, and the record `setup.sh` wrote into the venv (uv version and so on);
- the evaluator config;
- the `overrides` and each one's reason.

## 9. Training, checkpoint selection and scoring

- **Training entry point**: the harness has its own training entry point, `train_entry`. It replaces only OneJev's `sft.run_evals`; the training loop, loss, optimizer and saving are untouched, the same way as v1's `publisher_native_train.py`. The replacement evaluation:
  - at each evaluation, scores question by question with 1 row per batch, and writes the option probabilities of every question in each eval set to `<set>-step<N>.jsonl`;
  - writes an eval event to `log.jsonl` whose content is the NLL on `train_labels`.
  
  The reasons:
  - v1 elephant's select NLL of 0.457 was computed exactly this way; OneJev's own evaluation batches by `max_rows`, and in bf16 the numbers differ slightly.
  - Every step has per-question predictions, so neither checkpoint selection nor later analysis needs to rescore.
- **Optional audit**: confirm that the weights of the frozen vision tower are unchanged before and after training, and that the first step with a positive learning rate really updated the parameters (the checks of the v1 wrapper).
- **Data for the evaluations during training**: only the select part of each eval set (section 10).
- **Checkpoint selection**: the checkpoint with the lowest NLL on the pooled select set, the earlier step on a tie, step 0 excluded. A plugin can substitute another rule.
- **After selection**: save, reload, and rescore once with OneJev's scoring path (`train.common.batch_scores`, with the readout settings saved in the checkpoint, 1 row per batch). The rescored NLL should match the one from training; if it doesn't, the run is marked `failed`.
- **LoRA checkpoints**: OneJev saves an adapter each time. They are handled as follows:
  - the reload for rescoring loads "the base model at the pinned revision + the selected adapter";
  - when the experiment config sets `merge: true`, finalize also merges the selected adapter into the base model, saves a separate full model directory (with the readout settings), and rescores once more with the merged model; the result should match "base model + adapter" (initial tolerance 1e-3; a bf16 merge has a small error);
  - no merge by default. The merged directory is large, and it too is only listed as a deletion candidate, never deleted automatically.
- **Question text**: read directly from each row's own `question` field; no separate question file is passed. DynamicServe's exported rows hold exactly the elephant_r8 question text v1 scored with; acceptance check A2 verifies that the scores from the two agree.

## 10. Evaluator and baselines (all on the training side)

**General input conventions**: the conventions are about formats, not paths.
- Training and eval files: listed explicitly in the experiment config; files not listed are never read.
- Label field `fields.label`: the key of the positive class in `target`.
- An optional group field `fields.group`.
- An optional split file `data.split_file`: structured as `{eval set name: {"assignment": {id: "select" | "report"}}}`; DynamicServe's `splits.json` has exactly this structure. Without a split file, the whole eval set counts as select.
- An optional consistency field `fields.consistency`: the "share at budget" is computed only when it is given.
- Baseline text `fields.text`:
  - `messages`: joins `state.messages` into one "role: content" per line, as v1's baselines did;
  - `state_json`: serializes the state as JSON;
  - or a function named by the adapter.

**The built-in evaluator `binary_decision`**:
- **Pooled select set**: the select parts of all eval sets together, used for checkpoint selection and thresholds. For the v1 reproduction it must be identical to the existing `train/data/select.jsonl` (380 rows).
- **Thresholds**: locked on the pooled select set:
  - one best-Jaccard threshold;
  - when a consistency field is given, one more threshold for each budget, satisfying "inconsistency rate ≤ budget".

  Inconsistency rate = the mean of (1 − consistency) over all questions judged positive, not computed from 0/1 labels. Every threshold also reports its actual inconsistency rate per eval set; a threshold that meets the budget on the pooled set may exceed it on a single eval set.
- **Metrics**: computed on the select part of each eval set and on the pooled select set:
  - AUC;
  - within-group AUC (needs the group field);
  - the positive share at each budget (needs the consistency field);
  - Jaccard at each method's own best threshold;
  - ECE.
- **Baselines** (computed automatically at finalize, with the same training data and the same select questions):
  - **TF-IDF**: a complete port of v1's `TextBaseline` (`data_pipeline_v2/sanity_check/step1_data/cheap_baseline.py`), with the code copied into `harness/baselines/` and its origin noted:
    - features: TF-IDF of word 1–2 grams and character (`char_wb`) 2–5 grams (`min_df=2`, `sublinear_tf`, at most 200,000 dimensions each), plus one dimension of log1p(text length) ÷ 10;
    - model: logistic regression, `max_iter=2000`. For soft targets, each question is duplicated into one positive and one negative row with weights y and 1 − y (each plus 1e-9);
    - the regularization strength is chosen from {1, 10, 100}: 3-fold cross-validation on the training questions (`KFold`, shuffled, seed 0), taking the highest held-out AUC. With fewer than 60 training questions it is fixed at 10.
  - **Group prior**: computed when a group field is given; the mean label of each group in the training set, with the overall mean for unseen groups.
  - **All positive**: a share of 100%, reporting the inconsistency rate there.
  - **oracle**: computed when a consistency field is given, ranking directly by the true consistency.
- **Gate** (can be turned off in the experiment config): on the select part of each eval set, the router's AUC and within-group AUC must both beat TF-IDF and the group prior (from section 15 on: beat the best available registered baseline, length included). If it doesn't, the run is marked `failed`, but the record is still written as usual.
- **Report**: the comparison table puts the router and every baseline together, per eval set.
- **report and test**:
  - `ojh eval-report` evaluates the report part only with `--allow-report`, using the locked checkpoint and thresholds, with no retuning;
  - rows whose split is test are always refused unless `--allow-test` is given explicitly. That needs user approval and goes into the record.

**Plugins for other tasks**: tasks other than binary decisions (e.g. one-of-many choice, multi-level scores) are handled by a plugin the user names by its path. The repo holds only the interface description:

| Hook | Purpose | When not provided |
|---|---|---|
| `validate(rows)` | Task-specific data checks | No check |
| `select_rule(events)` | Checkpoint selection rule | Lowest NLL |
| `calibrate(preds, rows)` | Decision thresholds | No thresholds |
| `baselines(train_rows, eval_rows)` | Baselines | Only TF-IDF and group prior |
| `acceptance(preds, rows)` | Metrics and gate | Only NLL, accuracy, ECE |

## 11. Records and registry

Each run has a directory `<out_root>/<exp>/<run_id>/` that contains:
- `run.lock.yaml`, and the commands actually run;
- the environment fingerprint, and the UUIDs and models of the GPUs used;
- OneJev's `args.json` and `log.jsonl`; the per-question predictions at every step; the checkpoints;
- the per-question predictions of the selected checkpoint after reloading, `predictions_select.jsonl`;
- `thresholds.json`, `comparison.json` (the metrics and gate of the router plus the baselines);
- `timing.json`: the wall time, and GPU time = training time × GPU count;
- `RUN_CARD.md`: a one-page summary;
- `status`: `running`, `done`, `failed` or `incomplete`.

After finalize, a row is appended to the registry with:
- experiment name, run id, seed;
- training label version, reference label version, data sha256;
- base model, recipe, OneJev version;
- GPU model and count, GPU time;
- training mode; the selected step and the checkpoint's sha256 (for LoRA, the adapter's sha256 and the base model revision, plus the merged model's sha256 when it was merged);
- the main metrics, the baseline metrics, the gate result;
- overrides;
- a one-sentence conclusion (filled in by the agent, stating its basis).

If any item is missing the record is marked `incomplete`, and `ojh table` hides such runs by default.

**Multiple seeds**: the seeds in one config run one after another (no parallelism in v1). finalize writes one record for each seed as it completes, and once all are done one more summary record with the mean and standard deviation of each metric.

## 12. Agent skills

**Main skill `training-with-onejev`**:
- when to use it;
- the flow: prepare → resolve → launch → status → finalize;
- three decision points: editing an override, writing an adapter, handling errors by the troubleshooting table;
- when full fine-tuning doesn't fit, a LoRA option can be listed (resolve's alternatives include the full `ojh run … --recipe <LoRA recipe>`); switch only after the user agrees, using `--recipe` to move to the LoRA recipe, not a `mode` override (other settings in the recipe, such as `fsdp: true`, are incompatible with LoRA); within one set of comparison experiments, full fine-tuning and LoRA results are read separately, never mixed in one comparison;
- approval rules: deleting checkpoints, using report or test, and pushing the repo all require asking the user first;
- the long-task rule: right after launch returns, report the session name, the log and the done marker, and don't poll;
- the troubleshooting table:
  - OOM: lower `batch_tokens` and then `max_rows` by the table;
  - FLA kernel errors;
  - NCCL timeouts;
  - plan-only failures (most likely a data or adapter problem);
  - GPU wait timeouts;
  - rescored NLL mismatches.

**Data skill `adapting-data-for-onejev`**:
- the OneJev row format: `id`, `state`, `question{type,instructions,criteria}`, `target` (a distribution over the labels), `meta`, `split`. Labels: noul is always `yes`/`no` (`criteria` may be omitted; when written it is `{"true": …, "false": …}`), choice uses the keys of `criteria`, score uses `"0"`…; prepare validates by this, and a noul `criteria` with other keys (such as `yes`/`no`, which OneJev ignores) fails outright;
- how to write an adapter, and how to self-test it.

The skills describe only the flow and the judgements; every parameter comes from the machine config, the experiment config and the lock.

## 13. Acceptance

| # | Check | Pass criterion |
|---|---|---|
| A1 | Reproduce v1 elephant: data sha256 `fe838460…` (5,695 rows), the same `splits.json`, example recipe `elephant_full_fsdp`, seed 42 | Selects step154 or the adjacent step176 (their select NLL differs by only 0.0003); select NLL ≈ 0.457, pooled AUC ≈ 0.856, within-group AUC ≈ 0.816; initial tolerances NLL ±0.01 and AUC ±0.01, with any deviation caused by GPU nondeterminism written into the report |
| A2 | Rescore the existing `ckpt-step154` with the harness | Matches `predictions_select_elephant_{val_id,val_catood}.jsonl` question by question (tolerance 1e-4) |
| A3 | The TF-IDF, group prior, oracle and the three thresholds computed by the built-in evaluator on the v1 data | Match `gate_elephant.json` and `thresholds_elephant.json` (tolerance 1e-3) |
| A4 | A short run of the joey example recipe on 1 GPU (`max_steps` set to a small value) | Finishes and produces a complete registry record |
| A5 | Another machine config and `out_root`, simulating another person | Runs through; no personal path or machine value can be found in the code |
| A6 | A new agent that has only this repo completes A4 by following the skill | Completes it without extra hints; every skill problem found is fixed |
| A7 | A short run of the joey LoRA example recipe on 1 GPU, with `merge: true` | Finishes and produces a complete record; the "base model + adapter" rescored NLL matches training; the merged model's rescore matches "base model + adapter" (tolerance 1e-3); the record has the adapter's sha256 and the base model revision |
| A8 | `mammoth_lora_ddp` with only `resolve`, plus plan-only | Gives a feasible or infeasible verdict on the given GPUs, with a memory estimate; lists alternatives when infeasible. Actual training is not required |

A1 is the criterion for "the harness is equivalent to the old flow". If it fails, the harness can still be used for new experiments, but the README and every run card must state "not yet aligned with v1"; debugging starts by comparing how the training entry point and the v1 wrapper differ in evaluation and auditing.

## 14. Left to the implementer

- the command-line framework, the package organization, the config parsing library;
- test granularity: the resolution rules, the evaluator, the baselines and the data validation need unit tests; the GPU parts are covered by the acceptance tests;
- the output format of `status` (it must be short), the layout of `RUN_CARD.md`, the columns of `ojh table`;
- the tmux session naming (it must include the user name, to avoid clashing with others);
- the concrete levels of the OOM reduction table;
- whether the LoRA merge uses OneJev's own `--merge` logic or merges directly with peft (the merge must keep the readout settings and pass A7's consistency check);
- baseline details such as `char_wb` follow the copied v1 code, and A3 checks them.

## 15. One-shot flow

### Division of labor

repo = skills + a pinned OneJev + scripts. The user gives only three things: **the data location, the GPUs to use, the base model**.

- **Reading and changing the data is the skill's job**: the agent looks at the facts with `ojh inspect`, decides the format and fields (label, group, consistency, text, split), writes an adapter when needed and fills in the experiment config.
- **The scripts only do mechanical work**: read-only facts, deterministic splits, validation, resolution, launch, finalize, the result page.
- **The code does no automatic format detection and picks no base model**. The base model, GPUs and training mode are decided by the user; when the run is infeasible it reports the reason and the alternatives, and never switches automatically.

Main path: `ojh inspect` → the agent writes the adapter and `exp.yaml` → `ojh run --base --gpus` → `ojh status` → read `RESULT.md`.

### `ojh inspect <path> [--json] [--rows N]`

Read-only: writes no files and makes no judgements. `<path>` is a file or a directory (directories are walked recursively, skipping hidden entries). Supports jsonl, json, csv and tsv; also parquet when pyarrow is installed, otherwise such files are listed under `skipped`. For each file (the keys of `--json`):

- `type`, `size_bytes`, `rows`; `name_hint`: train/training/val/valid/validation/dev/test/eval in the file name;
- `fields`: for each dotted path (list elements written as `[]`, e.g. `conversation[].role`) its `types` (type counts) and `fill` (fill rate); `distinct` (the number of distinct values, given instead as `distinct_more_than` above 500); for low cardinality (≤20 distinct values and not one per row) `values` (the values and their counts), and for 21–500 distinct values `top_values` (the 20 most common, with counts); a string or integer field with at least two rows per value on average and 2–500 distinct values is marked `group_candidate` (a candidate group field), and when one file has both train rows and other rows it also gets `values_only_in_non_train_rows` (the number of values that appear only in non-train rows); when there is a file named train, the other files get `values_not_in_train_files` (for each candidate group field, the number of values the train files don't have); numbers get `min`/`max`/`mean`/`unit_interval` (whether all lie in [0,1]); strings `avg_len`/`text_like` (average length ≥20); lists `avg_items`. csv/tsv cells are counted as numbers only when the text would stay unchanged (no leading zero, no `+`), id-like columns (id, uid, `*_id` and so on) always stay strings, and empty cells count as missing; jsonl, csv and tsv are streamed row by row; a file that can't be read (not UTF-8 and so on) gets an `error` under that file, and the other files go on as usual;
- `split_columns`: low-cardinality fields named like a split (split, set, fold, partition and so on) or whose values all look like split names, with the row count of each value;
- `split_file`: read the same way prepare reads it: every top-level entry in the JSON that has an `assignment` map counts as an eval set, with the select/report counts of each set (other values are counted in `other`, and prepare fails on such rows); the other keys in an entry and other top-level keys (such as seed, created, method) are ignored, the latter listed in `split_file_other_keys`;
- `onejev`: `passes`, `errors`, `first_errors`, checking with `prepare.validate_rows` whether the rows are already OneJev rows;
- `samples`: the first N rows (default 3), with strings cut to 200 characters and lists to 5 items.

Test data is recognized in one place, `harness/heldout.py` (shared by inspect and make-split): for a file where any directory name or file name below the inspected directory (or the name of the inspected directory itself) starts with test (case-insensitive), only the rows are counted (explained in `note`); rows where any split-like key (split, set, subset, partition, fold and so on, case-insensitive, at any dict depth), or a column whose values look like split names, has a value starting with test are removed before fields, values, samples and the schema check are computed, counted only in `split_columns`, with their row count in `test_rows`.

### `ojh make-split`

`ojh make-split --out <out> --group <dotted field> [--id <dotted field>] [--seed 20261115] [--frac 0.5] [--mode select-report|holdout] [--allow-test] <file>...`

Deterministic and by group: the group keys are sorted, shuffled with `random.Random("<seed>:<set name>")`, and assigned greedily group by group: a group joins the first part if that brings its row count closer to `frac × total rows`, otherwise it goes to the second part. A group always stays on one side. A row missing the group field is an error.

- **select-report** (default): each file is one eval set, named by its file stem, or written as `name=path`. `--frac` is the select fraction. `--out` is the split file, in exactly the format of `data.split_file`: `{set: {"assignment": {id: "select"|"report"}, "seed", "frac", "group", "source", "source_sha256", "rows": {"select", "report"}, "groups": {"select": [...], "report": [...]}}}`. Each row's id is taken from `--id` (a dotted field, default `id`) and always written as text (`7` is written as `"7"`, `"0007"` stays as it is; csv/tsv cells are read as written, not converted to numbers, so `"1.50"` does not become `"1.5"`), recorded in `id_field`; prepare also matches the split file's ids as text (JSON keys are all text; `"0"` matches the row whose id is `0`); the adapter must produce the same text as the row id, so the raw files need not be converted to OneJev rows first. An existing `--out` with different contents is never overwritten.
- **holdout**: accepts only one training file; `--frac` is the val fraction; `--out` is a **directory** (an `--out` that looks like a `.json` file name is an error). It writes:
  - `<out>/train.jsonl`, `<out>/val.jsonl`: the rows copied as they are, in source file order, one JSON object per line; when the source file is csv/tsv the cells stay text (a label `1` is written as `"1"`, `1.50` as `"1.50"`, so ids and groups are kept as they are), and the adapter has to compare strings or convert explicitly (e.g. `float(r["label"])`), never write `== 1`; ids are neither added nor changed, and the adapter reads both files with the same rules;
  - `<out>/manifest.json`: `{"mode": "holdout", "source", "source_sha256", "group", "seed", "frac", "rows": {"train", "val"}, "groups": {"train": [...], "val": [...]}, "sha256": {"train.jsonl", "val.jsonl"}}`.

  In the experiment config, `data.train` points to `<out>/train.jsonl` and `data.eval.val.train_labels` to `<out>/val.jsonl`; without a `split_file`, all of val counts as select. Existing output files are never overwritten.
- Test data (the same rules as above; without an inspected directory, the file name and the name of the directory it is in are checked) is read only with `--allow-test`.

### `ojh run <exp.yaml> --base <name> --gpus <i,j,...> [--recipe <path>] [--machine <m.yaml>] [--allow-test]`

prepare → resolve → launch in one go; it returns at once and prints JSON: `run_dir`, `session` (the tmux session), `log`, `done` (the DONE path), `base`, `recipe` (`path`, `source`, `mode`), `gpus` (each GPU's index, UUID, model, free memory, memory needed and the processes on it), `data_sha256`, `machine` (the source of the machine config), `result` (where `RESULT.md` will appear).

- `--base` and `--gpus` override or fill in `base` and `gpus` in `exp.yaml` (`gpus` can be a list of GPU ids). The base model is never picked automatically: when neither gives one, it fails and lists the base models in the catalog.
- Recipe: `--recipe` > the `recipe` in `exp.yaml` > the base model's `default_recipes`.
- When resolve finds the run infeasible: exit code 2, and the alternatives are printed; no change of base model or recipe, no launch.

### Experiment name and the prepared directory

Prepared data lives in `<out_root>/<name>/prepared/`, and `prepared.json` records the paths of the experiment file and the training file it was made from. `ojh resolve` (and `ojh run`, `ojh check`) checks three things: the prepared data comes from the current experiment file, it comes from the current `data.train`, and the training file's sha256 is the same as at prepare time; otherwise it refuses, suggesting `ojh prepare <exp> --force` or another name. Preparing again with the same `name` from another experiment file (including through `ojh run` and `ojh check`) is refused, so that two experiments don't overwrite each other's data; rerunning the same file overwrites as usual; `--force` forces the overwrite (a run already resolved then fails at its sha256 check). The skill suggests a name that contains the data name, base model, training mode and GPU count.

### `ojh check` (checks without the GPUs)

The same arguments as `ojh run`. Runs, in order, prepare, the config and recipe, the consistency of the adapter and its args with the prepared data, plan-only and the environment fingerprint, and prints JSON (per-GPU memory estimate, plan, fingerprint, data sha256); it doesn't judge the GPUs, write a lock, create a run directory or launch. The data is prepared into a temporary directory under `<out_root>/.check/`, removed after the check: an existing `<out_root>/<name>/prepared` (perhaps in use by a run) is never touched; when another experiment file holds the name, it refuses just like `ojh run`. resolve itself follows the same order: the GPUs are checked last, so busy GPUs don't hide errors in the data or the plan.

### Named GPUs (`gpu_source: explicit`)

Every GPU listed in `--gpus` must: exist in nvidia-smi; not be excluded by `gpu_include`/`gpu_exclude`; have free memory ≥ max(resolve's per-GPU estimate, `min_free_mib`); have no compute process on it (at check time this run hasn't started yet, so any process seen is not its own). A GPU with processes on it is refused by default; only `ojh run --allow-shared` allows sharing, which is recorded in the lock as `machine.gpu.allow_shared` and followed by the runner when it acquires GPUs. `ojh finalize` and `ojh eval-report` run on their own are foreground commands: they check the GPUs once and never block (when the GPUs don't qualify they list each GPU's problem at once, along with `--wait` and `--allow-shared` commands that can be run directly); only `--wait` polls, for at most `wait_timeout_s`. Only the runner in tmux (including the finalize it calls itself) waits for GPUs, by the scan rules. They rescore on the run's first GPU: when the lock allows sharing, they use it as is; when it doesn't and the GPU already has processes, they refuse, and with the user's agreement `--allow-shared` can be added for that one invocation. Locks written before this rule have no `allow_shared` key: the runner, `ojh finalize` and `ojh eval-report` all apply the rule of the time to them (memory only, sharing allowed; the same for scan and explicit, see `runner.lock_allows_sharing`), so old locks still launch and old runs still finalize. On failure the reason is given per GPU, along with the processes on it (pid, user, process name, memory; from `--query-compute-apps` and `ps`, with a user that can't be seen recorded as `?`); resolve lists the other GPUs with enough free memory as facts among the alternatives. The lock records `machine.gpu.source: explicit` and the GPU ids, and `feasibility.cards` records the check results. The runner neither scans nor waits for GPUs: it rechecks the GPU ids in the lock, locks them too when `lock_dir` is configured (a GPU locked by someone else fails the run, with `DONE`'s `stage` as `acquire`), and then hands these GPUs to training as preassigned GPUs. `scan` and `preassigned` are unchanged.

### Default recipes of the base models

`default_recipes` in `catalog/bases/<base>.yaml`: the keys are a GPU count `N`, a range `A-B` or `A+`, and the values recipe paths relative to the repo root. The current ones: joey-1 1 GPU → `joey_full_1gpu`; elephant-1 2–8 GPUs → `elephant_full_fsdp`; mammoth-1 2–8 GPUs → `mammoth_lora_ddp`. The other base models have no suitable example recipe and get none. When there is no default for the GPU count, it fails and lists that base model's defaults, every example recipe and `--recipe`.

### The machine config is optional

The first one found, in this order: `--machine`; `$OJH_MACHINE` (the file it points to must exist); `~/.config/onejev-harness/machine.yaml`; inferred defaults: python = `<repo>/.venv/bin/python`, `out_root` = `$OJH_OUT_ROOT` or `~/ojh_runs` (made absolute; not the current directory, since agents often run inside the repo), `model_dir` = `$OJH_MODEL_DIR` or `~/.cache/onejev-harness/models`, the registry under `out_root`, no locks, `gpu_source: explicit`. An `out_root` or `model_dir` inside the repo (from any source) raises `ConfigError`; `.gitignore` also ignores `ojh_runs/`. `setup`, `fetch-base`, `prepare`, `resolve`, `run` and `table` all use this order. The lock's `machine` records every setting actually used and the `origin` (the source and the file path); existing machine config files keep working as before.

### Adapters

`data.adapter` can be a module name in `adapters/` or the path of a `.py` file (relative to the experiment config file). Args: `data.adapter_args` (all files), `data.train_adapter_args` (the training file), `data.eval.<set>.adapter_args` (that eval set's file); the latter two are merged on top of the former and passed as `adapt(path, **args)`, so one file with a split column can be both the training and the eval source. The adapter gives training rows `split: "train"` (the recipes use `--split train`). prepare records the adapter file's sha256 and args in `prepared.json`; resolve fails when the adapter file or the args changed after prepare, writes the sha256 and args into the lock, and copies the file to `<run>/adapter/`; finalize and eval-report read the eval labels through this copy and refuse when it is missing or its sha256 doesn't match the lock (finalize records a failure, eval-report fails); `RUN_CARD.md` and `RESULT.md` state the adapter and its sha256. The deterministic checks are unchanged.

### Experiment config template

`examples/exp.template.yaml`: every key is commented (`data.train`, eval sets with `train_labels`/`reference`/`adapter_args`, `split_file`, `fields.label/group/consistency/text`, `subset`, `evaluator`, `seeds`, `merge`, `overrides`). `base`, `gpus` and `recipe` can be left out; `ojh run` supplies them.

### Result page: `RESULT.md` and `result.json`

finalize writes them into the run directory as its last step (`result.json` is the same content, machine-readable):

- data: the row counts of each part (train, select and each eval set, report), the training and reference label versions, sha256, the adapter;
- the base model, the recipe (the lock records the recipe path and sha256), the GPUs and the training wall time, GPU time;
- the training curve (the select NLL at each evaluation), the selected step, checkpoint and sha256, the rescored NLL;
- the metric table on the pooled select set, and the same table for the select part of each eval set: for the model, each baseline, all-positive and oracle, the AUC, within-group AUC, share at each budget (with 95% bootstrap confidence intervals) and the Jaccard at each one's own best threshold;
- the locked thresholds: share, Jaccard and inconsistency rate on the pooled set and on each eval set;
- the gate verdict and the reason for each item (the model compared with the best baseline); failures, warnings (dropped ids, unseen groups, too few select rows, bootstrap by question, test read, overrides, gate off, inferred machine config);
- next commands: `ojh note`, `ojh eval-report --allow-report`, `ojh cleanup`, `ojh cleanup --confirm`, with the two that read report and delete marked as needing user approval.

`ojh status <RUN>` prints the path of `RESULT.md` once it exists.

### Bootstrap confidence intervals

The evaluator gives 95% confidence intervals (the 2.5 and 97.5 percentiles) for AUC, within-group AUC and the share at each budget: each replicate first draws, with replacement, as many groups as there are, then within each drawn group, with replacement, as many questions as the group has; a group drawn twice counts as two clusters (within-group AUC doesn't pair across clusters). All methods on one eval set use the same replicates, so their intervals can be compared pairwise. By default 1000 replicates with seed 20261115, changeable with `evaluator.bootstrap_reps` and `evaluator.bootstrap_seed`; 0 turns it off. A replicate in which a metric is undefined (only one class) is skipped, and the skips are counted per metric (`ci95_skipped`) and shown after the interval on the result page. Without a group field, questions are resampled individually, and the result says so. The computation is vectorized, and tests check it against the v1 functions ported in section 10.

### Baseline plugins

`harness/baselines` has a small registry: `Baseline(name, needs, fit, description)`, where `needs` are the fields required (`text`, `group`), and a baseline missing them is skipped; `fit(training examples)` returns an object with `predict(example) -> probability in [0,1]`. Built in: `tfidf`, `group_prior` and `length` (a logistic regression on log(1 + character length), soft targets as in TF-IDF); `register()` adds more. The gate compares the model on each eval set with the best available baseline (the best taken separately for each metric) and records which one that was; a set with no baseline at all still fails. The default baselines of plugin evaluators use this registry too.
