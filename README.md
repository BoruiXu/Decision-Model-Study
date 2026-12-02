# Decision Model RSI Framework

This framework builds a decision model from a plain request and keeps improving it, round after round. You describe the decision, for example "given a transaction, decide whether to allow it, block it or send it to a person", and confirm a task definition that an operator session drafts with you. From then on a flow engine written in code runs the loop. It dispatches agents that make the data, train and tune the model, deliver it and judge it. It checks and registers what they hand back, and it decides by fixed rules whether a new candidate replaces the current best version. An LLM works only inside the modules and at a few decision points that the code defines. The framework uses only the Python standard library and is not tied to any task, machine or model backend.

## Why the loop is code

Almost every self-improving or automated ML engineering system that publishes its internals is an outer loop in code that calls LLM operators, for example FunSearch, AlphaEvolve, DGM, AIDE, AIRA2, MLE-STAR, R&D-Agent and AI Scientist v2. When an LLM schedules the loop itself, it tends to end early, skip steps, repeat work and miss when to stop. Rules written in a prompt get skipped or worked around, and an LLM that evaluates and selects its own models can game the evaluation. At the same time, AIRA2 shows that agents with more freedom inside a module produce better results.

This framework therefore puts into code everything that has clear rules, would contaminate the results when done wrong, or must be reproducible. Work that needs understanding, diagnosis or creativity goes to agents. Thresholds and resources that vary by task go into the task definition, which you confirm. [docs/plan.md](docs/plan.md) gives the full split.

## How it works

![The main flow of a run with five stages, the promote-or-keep check, the stop check, the plan and the milestone release](docs/images/flow.png)

*Each round runs ① to ⑤, then code decides promote or keep and checks the stop. Fills show who acts at each step.*

Each round runs the stages ① Data → ② Train & tune → ③ Compare → ④ Deliver → ⑤ Judge & decide, starting at the round's entry module.

- **① Data** gets or generates the data and checks its quality. Round 1 also produces the valset, the evalset and the sealed testset.
- **② Train & tune** searches the task's search space for how to train, trains every trial in the background and packs each finished trial as a candidate. The best candidate on the valset that passes the train gate goes on.
- **③ Compare** runs only when the task definition has a `compare` section. It is fixed code that trains baselines and reports the candidate against them on the valset. It is a report and never a gate.
- **④ Deliver** packages the candidate behind a prediction interface and runs it on the evalset inputs, which carry no labels.
- **⑤ Judge & decide** holds the evalset labels. It scores the delivery, compares it with the current best version and the baselines, recommends promote or keep, and attributes each failure to one module.

After ⑤ the code applies the task's promotion rule to the registered numbers and records promote or keep. It then checks the stop conditions, which are the target, the round limit, the number of rounds in a row without promotion, the budget and a stop you ask for. When the run goes on, ⑤ writes the next round's plan, you approve it, and the next round enters at ①, ② or ④ as the plan names. When the run stops with a best version, you decide whether a milestone release scores it on the sealed testset. The run ends with a run report and the best version's model package.

| What | Who decides |
|---|---|
| Stage order, the next module to dispatch, closing a round, opening the next round, stopping | Code (`rsi/flow.py`, `rsi/rules.py`) |
| Metrics, baselines, intervals, gates, the candidate sent to evaluation, promotion | Code. Modules compute their numbers with `rsi score`, and registration recomputes them and refuses a mismatch |
| The inputs each module may read and the structured part of its brief | Code (`rsi/briefs.py`) |
| Data, training method, packaging, failure analysis, the next round's plan | Module agents |
| What to do after a failed gate or a refused hand-back | Code by default, which sends the work back to the same agent session with the reason. A task can let a decision agent choose instead. You are asked once the return limit is used up, except for ③ Compare, which is skipped |
| The task definition, each plan, going over budget, refreshing the evalset, using the sealed testset, deleting artifacts | You |

![Architecture with you and the operator skill, the flow engine, the modules, the workspace and the GPU jobs](docs/images/architecture.png)

*Blue boxes are Claude Code sessions, purple boxes are fixed code, green boxes are files and the pink box is the background GPU jobs.*

`rsi run` is the flow engine. At each step it calls `next_action`, a pure function of the workspace state, and carries out the action it returns. To dispatch a module, the engine writes a brief into a new output directory and starts the module agent there as a headless Claude Code session, with the module's `SKILL.md` and the brief as its prompt. The agent writes its artifacts and a `handback.json`. The engine validates and registers the artifacts and rewrites the progress pages. A module that trains starts the job in the background and hands back with the path of a completion marker, and the engine resumes the same session once the marker appears. ③ Compare has no agent, so the engine runs its fixed command under the same protocol. The operator skill is optional. It drafts the task with you, runs `rsi run`, relays the questions and records your answers, but it never decides the flow.

## Key concepts

**Workspace.** One directory holds the whole state of a run. It contains `STATE.json`, the append-only `registry.jsonl`, the registered artifacts under `artifacts/`, the engine's working files under `work/` and the progress pages. Since all state lives there, `rsi run` can be interrupted at any time. Running it again picks up where it stopped and never dispatches or registers anything twice.

**Artifacts and the registry.** Every hand-over is an artifact directory of a known kind, such as `trainset`, `candidate`, `delivery`, `evaluation`, `plan` or `record`, with a `manifest.json`. Registration validates the directory against its schema, recomputes every reported number, checks the gates and the overlap between sets, copies it into `artifacts/<id>/` and appends one line to the registry. The evalset and the sealed testset are moved in whole, so only the judge module reads their labels. [docs/interfaces/README.md](docs/interfaces/README.md) lists the kinds and their fields.

**Rounds and versions.** A round runs from its entry module to ⑤ and ends with one decision, promote or keep. A promoted candidate becomes the next version, `V1`, `V2` and so on, so the current best version only gets better or stays. Each search of the train module counts as one attempt, and a round has at most `stop.max_attempts_per_round` attempts, 3 by default. When no candidate has passed the train gate by then, the round is closed as keep.

**Gates.** Code checks each module's output at registration. A trainset must pass the task's quality checks. A candidate passes the train gate only when its valset primary metric is strictly better than every baseline the task lists. A delivery must reproduce the candidate's valset predictions row by row. An evaluation's recommendation must agree with the promotion rule.

**Sealed testset and milestone.** The valset stays fixed after round 1, so every comparison uses one ruler. The evalset decides promotion and has a use limit, after which a refresh needs your approval. The sealed testset is used only by a milestone release, which runs when a stop condition holds, a best version exists and you say yes.

**Long jobs and check-ins.** A module starts long training or inference in the background and hands back `long_job` with the path of its completion marker. Without check-ins, `rsi run` exits with code 11 and you run it again once the marker exists. With `flow.checkin_minutes` set, `rsi run` keeps waiting and resumes the module's session on that schedule to look at the job. When the run is stopped, the engine terminates the job through the pid file the module writes next to the marker.

**Budget.** A spend ledger counts four resources against optional caps in the task's `budget`, namely GPU hours, dollars of the LLM calls that generate data, dollars of the agent sessions, and annotation items. Once a cap is reached, the run stops after the current round's decision. With the `over_budget` approval in the task, you are also asked before more data, training or comparison work is dispatched. [docs/interfaces/spend.md](docs/interfaces/spend.md) describes the ledger.

## Quick start

Real runs need a GPU machine, since module agents, training and ③ Compare all run there. `rsi` itself needs only Python 3.9 or later, and module agents need Claude Code.

```bash
git clone <this repository> rsi && cd rsi
bash setup.sh --root /big/disk/rsi   # skills, the training environment, checks; safe to rerun
claude                               # once, to log in to Claude Code
```

`setup.sh` symlinks the skills into `~/.claude/skills`, builds the in-repo training harness `onejev-harness` below `--root`, and checks `claude` and `python3`. `--check` prints what it would do without changing anything, and `--skip-env` leaves out the training environment on a machine that only runs the tests. Base models download on first use. [Setup](docs/reference.md#setup) in the reference describes every step.

Next, prepare the task's data on this machine and write the task. In Claude Code, state your request or call `/rsi-orchestrator`, and the operator skill drafts `task.json` and `TASK.md` with you. To write them by hand, start from `skills/rsi-orchestrator/templates/` or from the [Elliptic++ example](examples/elliptic_onejev/README.md). The train command defaults to `<repo root>/modules/train/train`, and the task's `resources.train_command` can replace it.

Then run the loop from the repository root.

```bash
export PYTHONPATH=$PWD
python3 -m rsi validate task <task dir>       # the directory holds task.json and TASK.md
python3 -m rsi init <ws> --task <task dir>     # creates the workspace and opens the progress page
python3 -m rsi run <ws>                        # runs until it needs you, waits for a long job, or ends
# exit code 10: the run waits for your answer; the printed line gives the question and its options
python3 -m rsi answer <ws> <option> --by <your name> --quote "<your own words>"
python3 -m rsi run <ws>                        # goes on; exit code 0 once the run has ended
```

## What a run looks like

`rsi run` prints a status line on stderr whenever the state changes, and every few minutes while it waits.

```
20:23 round 1 ② Train & tune d-0001 · training 3 trials (GPUs 0, 4, 6) · configs 3/3 · GPU hours 1.3/8 · incumbent c4339e55d6 (lr 5e-6) · next check-in 20:46
```

Its exit code says where it stopped.

| Exit code | Meaning | Next step |
|---|---|---|
| 0 | The run has ended and `REPORT.md` is written | Read the report |
| 10 | Waiting for your answer | `rsi answer`, then `rsi run` |
| 11 | Waiting for a long job's completion marker | `rsi run` once the marker exists |
| 12 | Waiting for a manual hand-back (`--runner manual`) | Fill the output directory, then `rsi run` |
| 13 | `--max-steps` used up | `rsi run` again |
| 1 | Refused or an error, with the state unchanged | Act on the error message |

The progress page `<ws>/dashboard.html` reloads every 5 seconds. It shows the questions waiting for you, a workflow diagram of the five stages with the current step marked, the current best version, how far the run is from a stop, what each running module reports, the agents' latest notes, GPU use and recent events. Three more pages under `<ws>/dashboard/` list the rounds and their artifacts, the event log and the run report. `rsi status <ws>` prints the same state as text.

When the run stops, `REPORT.md` gives the stop reason, each round's decision, the versions with the best version's model package and evaluation report, milestone results, the experiment records and the budget used. When no version was promoted, the report opens with "No releasable version was produced".

## Commands at a glance

| Command | What it does |
|---|---|
| `rsi init` | Creates a workspace from a task directory and writes the progress pages |
| `rsi validate` | Validates an artifact directory against its kind's schema |
| `rsi run` | Runs the flow engine until it needs you, waits for a long job, or the run ends |
| `rsi answer` | Records your answer to the question the run waits for, in your own words. When a module asked the question, none of the artifacts of this hand-back is registered until the next `rsi run` sends your answer back to the same session |
| `rsi approve` | Records an approval in your own words |
| `rsi stop` | Ends the run at your request |
| `rsi status` | Prints what the run is doing now and the state of the current round |
| `rsi dashboard` | Rewrites the progress pages and opens the overview |
| `rsi report` | Prints the run report, or writes it with `--out` |
| `rsi brief` | Prints the brief a module would get now |
| `rsi score` | Computes metrics, baselines and deltas by the definitions fixed in code |
| `rsi register` | Registers an artifact, which the engine does for every hand-back |
| `rsi promote`, `rsi close-round`, `rsi next`, `rsi check-stop` | The round's rule steps, which `rsi run` performs by itself |

`python3 -m rsi --help` lists every command. [Commands](docs/reference.md#commands) in the reference gives the full semantics, the refusals and the exit codes.

## Module contract

Each module lives in `modules/<module>/` with its entry skill `SKILL.md` and its own code, references and tests, kept by its owner. How a module works inside is up to the owner, while its interface is fixed. A module agent follows these steps.

1. Read `brief.md` or `brief.json` in its output directory, and read only the paths the brief's `inputs` list.
2. Write each artifact as a subdirectory of the output directory, with a `manifest.json` whose `id` is null.
3. Check each artifact with `rsi validate` and compute every reported number with `rsi score`. Modules run no other `rsi` command.
4. Write `handback.json` with `status`, which is `ok`, `failed` or `long_job`, and with `artifacts`, `marker`, `notes` and `questions`.
5. For a long job, write the job's pid into `<marker>.pid`, hand back `long_job`, and let the job write the completion marker when it ends.
6. Hand in a `record` for every improvement experiment. A module may also keep `progress.json` for the progress page and append what it spends to `spend.jsonl`.

When the engine sends work back, the same session gets a `feedback-<k>.md` that says why. An owner can run a module standalone on copies of registered artifacts, as its `SKILL.md` describes. A new module starts from [modules/_template/SKILL.md](modules/_template/SKILL.md). [docs/interfaces/modules.md](docs/interfaces/modules.md) lists every module's inputs, outputs and gates.

## Repository layout

| Path | Content |
|---|---|
| `rsi/` | The `rsi` command line and the flow engine, with briefs, runners, registration, metrics, rules, progress pages and the report |
| `skills/rsi-orchestrator/` | The operator skill and its templates |
| `modules/` | One folder per module (`data`, `train`, `compare`, `deliver`, `judge`), shared components in `common/` and the module template in `_template/` |
| `onejev-harness/` | The training harness `ojh` that ② and ③ train with |
| `examples/` | The Elliptic++ example task and the mock modules the tests use |
| `docs/` | Design, plan, reference and interface documents, and the figures in `docs/images/` |
| `tests/` | Standard-library unittest tests |
| `setup.sh` | Sets a machine up in one command |

[Repository layout](docs/reference.md#repository-layout) in the reference describes each part in more detail.

## Known limitations

- Module agents run with all permissions on the same machine as the workspace. Read-deny rules built from each brief stop the agent's own file tools from reading data it should not see, but they do not stop the child processes it starts. Metric recomputation keeps the reported numbers real, but it cannot stop an agent from peeking at labels.
- After round 1, only the operator's `chmod 000` keeps the raw data out of the agents' reach. Labelled copies elsewhere on the machine are not protected.
- Module agents load your Claude Code configuration, including your user settings, the `CLAUDE.md` files above the output directory and your memory. `runner.claude.setting_sources` limits only the settings files.

[Known limitations](docs/reference.md#known-limitations) in the reference gives the full text.

## Tests

```bash
python3 -m unittest discover -s tests -q
```

The suite needs only the Python standard library and passes on Python 3.9 and later. It runs mock modules in place of agents, so it calls no model and needs no GPU. `tests/test_e2e.py` drives real `rsi` commands through two rounds, a milestone release and a run that stops after three rounds without promotion, and [the walkthrough](docs/reference.md#walkthrough-of-the-end-to-end-test) in the reference follows it step by step. The modules' own tests run with pytest, as `modules/train/README.md` and `modules/compare/SKILL.md` describe.

## Documentation

| Document | What it covers |
|---|---|
| [docs/reference.md](docs/reference.md) | Setup in detail, every command, exit codes and refusals, the progress pages, known limitations, the end-to-end walkthrough |
| [docs/design.md](docs/design.md) | The original layered design, the five modules, the data split and the three levels of RSI |
| [docs/plan.md](docs/plan.md) | Why the main flow moved into code, what is fixed and what is left to agents, the decision points |
| [docs/interfaces/README.md](docs/interfaces/README.md) | Artifact kinds, common manifest fields, the workspace layout and row formats |
| [docs/interfaces/engine.md](docs/interfaces/engine.md) | The flow engine, with actions, dispatch records, decision points, runners, stopping, exit codes and locks |
| [docs/interfaces/task.md](docs/interfaces/task.md) | Every field of the task definition and the metric definitions |
| [docs/interfaces/modules.md](docs/interfaces/modules.md) | Each module's inputs, outputs and gates, and who sees which labels |
| [datasets](docs/interfaces/datasets.md), [models](docs/interfaces/models.md), [compare](docs/interfaces/compare.md), [delivery](docs/interfaces/delivery.md), [evaluation](docs/interfaces/evaluation.md), [record](docs/interfaces/record.md) | The fields of each artifact kind |
| [progress](docs/interfaces/progress.md), [spend](docs/interfaces/spend.md) | A module's progress file and the spend ledger |
| [skills/rsi-orchestrator/SKILL.md](skills/rsi-orchestrator/SKILL.md) | How the operator runs a task, relays questions and handles problems |
| [modules/train/README.md](modules/train/README.md) | The train module, its `trsi` command line and its environment |
| [examples/elliptic_onejev/README.md](examples/elliptic_onejev/README.md) | A three-round example that starts from raw data |
| [onejev-harness/README.md](onejev-harness/README.md) | The training harness |
| [docs/images/make_figures.py](docs/images/make_figures.py) | The script that draws the figures on this page |
