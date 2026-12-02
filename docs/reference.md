# Reference

This page holds the detail behind the [README](../README.md). It covers the full repository layout, every setup step, how to run a task, the progress pages, the semantics of each command, exit codes, the known limitations and the end-to-end walkthrough. The formats of the artifacts are in [interfaces/README.md](interfaces/README.md), and the flow engine's interface is in [interfaces/engine.md](interfaces/engine.md).

## Repository layout

| Path | Description |
|---|---|
| `rsi/` | Command-line entry and the code of the mechanical steps (validation, registration, promotion decisions, moving rounds on, the run report, and so on) |
| `rsi/cli.py` | Registration and dispatch of the `rsi` subcommands |
| `rsi/flow.py` | The main-flow state machine: `next_action(ws)` is a read-only pure function that returns the next action (shared by the pages and the engine) |
| `rsi/engine.py`, `rsi/decisions.py` | The main loop of `rsi run` (dispatches, registering hand-backs, returns, long jobs, the run log); decision points, default choices, asking the user and `rsi answer` |
| `rsi/briefs.py` | The module briefs the code builds (`rsi brief`) and the format and checks of `handback.json` |
| `rsi/runners/` | Runners: `claude` (a headless Claude Code session), `mock` (scripts for tests), `manual` (a person fills the output directory), `code` (a code module's fixed command, e.g. compare's; the engine picks it for those dispatches) |
| `rsi/__main__.py` | Lets `python3 -m rsi` work |
| `rsi/schemas/` | JSON schemas of the artifact kinds and the task definition |
| `skills/rsi-orchestrator/` | A thin "operator" skill: drafts the task definition with the user, runs `rsi run`, relays the questions waiting for an answer and records the answers with `rsi answer`, relays progress; it does not decide the flow. `templates/` holds the task description template, a filled-in task definition example and a description of the brief's structure |
| `modules/data/`, `modules/train/`, `modules/deliver/`, `modules/judge/` | One folder per module, each kept by its module owner: the entry skill `SKILL.md` (the engine gives its full text to the module agent when it dispatches it; fixed inputs, outputs, gates and how to run it standalone), plus the module's own code, references and tests. `modules/train/` is the train module: the `trsi` command line, the train command `train` and `reference/`; see its `README.md` |
| `modules/compare/` | ③ Compare, a code module the engine runs as a fixed command (`run`) with no agent; its `SKILL.md` is the command's contract |
| `modules/common/` | Standard-library components the modules share, not a module: `features` (a row's state as numbers for baselines and data generation, the task's features adapter), `bases.py` (base models fetched on demand) |
| `onejev-harness/` | The training harness `ojh` (merged in with its history): OneJev pinned, its skills, its own `setup.sh`; built by `setup.sh` |
| `setup.sh` | One command that sets a machine up: skills, the training environment, checks (see "Setup" below) |
| `modules/_template/SKILL.md` | The template of a module skill |
| `examples/elliptic_onejev/` | A three-round example task on Elliptic++ data that starts from the raw data |
| `examples/mock_modules/` | Mock module scripts for `rsi run --runner mock`, used by the tests and flow simulations |
| `docs/design.md` | Top-level design |
| `docs/plan.md` | The plan of the code-driven main flow: what is fixed in code and what is left to agents |
| `docs/reference.md` | This page |
| `docs/images/` | The README figures and `make_figures.py`, which draws them |
| `docs/interfaces/` | Interface descriptions of the artifact kinds: overview, task definition, data, models, delivery, evaluation and plan, experiment records, module inputs and outputs, and the flow engine (`engine.md`: actions, the dispatch and decision records in STATE, decision points, runners, exit codes, locks) |
| `tests/` | Standard-library unittest tests |

## Setup

Set up the machine that runs the loop. Real runs need a GPU machine, since module agents, training and ③ Compare all run there.

```bash
git clone <this repository> rsi && cd rsi
bash setup.sh --root /big/disk/rsi   # skills, the training environment below /big/disk/rsi/ojh, checks; safe to rerun
claude                               # once: log in to Claude Code
# prepare the task's data on this machine, then write the task (with /rsi-orchestrator in Claude Code, or by hand
# from skills/rsi-orchestrator/templates/ or an example such as examples/elliptic_onejev/)
PYTHONPATH=$PWD python3 -m rsi validate task <task dir>
PYTHONPATH=$PWD python3 -m rsi init <ws> --task <task dir>
PYTHONPATH=$PWD python3 -m rsi run <ws>
```

`bash setup.sh --help` prints the usage. `--check` changes nothing and prints what `setup.sh` would do, and `--bases <name,...>` also downloads those bases now. `setup.sh` takes four steps.

1. **Skills.** It symlinks `skills/rsi-orchestrator` and `modules/{data,train,deliver,judge}`, the latter as `rsi-<module>`, plus onejev-harness's `skills/*`, into `--skills-dir`. The default is `~/.claude/skills`, and a project's `.claude/skills/` works too. A symlink that points elsewhere is replaced. A real directory of the same name is never touched, and `setup.sh` says so and skips it. The skills are symlinked rather than copied for two reasons. The operator skill resolves its own SKILL.md to the real path and walks up to the directory that holds `rsi/cli.py`, which it takes as `<repo root>`. The symlinked skills also stay current after `git pull`.
2. **Training environment.** `--skip-env` leaves this step out, for example on a laptop that only runs the mock tests. The in-repo onejev-harness in `onejev-harness/`, the training harness `ojh`, is built with its own `setup.sh`. That script installs uv, Python 3.11, the venv, the pinned packages and OneJev, and needs no root. Every directory it writes, namely uv, Python, the venv, caches, base models, runs and temporary files, lies below `<root>/ojh`. `--root` defaults to `<repo>/.local`, which git ignores. On a machine whose home disk is small, pass a directory on a big disk. The step writes ojh's env file `<root>/ojh/ojh-env.sh` and machine config `<root>/ojh/machine.yaml` once and then keeps them. When the root is elsewhere, it points the symlink `<repo>/.local/ojh` to `<root>/ojh`. It then runs `modules/train/install_env.sh` with these files, which installs the training extras and the libraries of ③ Compare and dgen, and runs a test on one GPU.
3. **Claude Code.** It checks that `claude` is on PATH, without ever running it, and that `python3` is 3.9 or later.
4. **Summary.** It prints what was done, what is left by hand and the commands to start.

A task needs no `resources.onejev` paths. `python` and `ojh_bin` default to the in-repo `onejev-harness/.venv/bin/python` and `.../ojh`, and `machine` and `env_file` default to the files `setup.sh` wrote, as `rsi.rules.onejev_settings` resolves them. A task that sets these paths keeps them, and a relative path is taken from the repository root.

**Base models download on first use.** Before a training, and before ③ Compare scores an untrained base, the framework checks ojh's model directory. When the base is not there, it runs `ojh fetch-base <base>`, which fetches the catalog's pinned revision and verifies its sha256 (`modules/common/bases.py`). The download runs detached, with its pid and log in `<model_dir>/.fetch-<base>.pid` and `.log`, and prints a `downloading <base>` line every minute. A command cut off while it waits leaves the download running, and the same command run again waits for it. elephant-1 is about 18 GB and joey-1 about 5 GB. To download bases ahead of time instead, add `--bases joey-1,elephant-1` to `setup.sh`. This is optional, and the default downloads none.

`rsi` itself needs no install, only Python 3.9 or later with its standard library. The train command is `<repo root>/modules/train/train` by default, and the task definition's `resources.train_command`, an absolute path, can replace it. It is called with `PYTHONPATH=<repo root>` in the environment. The engine dispatches module agents and gives them the full text of `modules/<module>/SKILL.md` directly, so it does not rely on the symlinked skills. The symlinked module skills let module owners run a module standalone in their own sessions. `modules/_template/` is the template for writing a module skill and is not symlinked.

## Running a task

**In Claude Code.** Once `setup.sh` has symlinked the skills, state your request, or call `/rsi-orchestrator` explicitly. The operator skill drafts the task definition, `task.json` and `TASK.md`, with you. After you confirm it, the skill runs `rsi init` and then `rsi run` in the background. When the run stops at a question for you, the skill relays the question and the options, records your own words with `rsi answer` and runs `rsi run` again. It does not decide the flow.

**From the command line.** Run these at the repository root. `python3 -m rsi --help` lists all commands.

```bash
python3 -m rsi validate task <task dir>          # the task directory holds task.json and TASK.md
python3 -m rsi init <ws> --task <task dir>        # create the workspace, write and open the progress pages
python3 -m rsi run <ws>                            # default --runner claude: each module is a headless Claude Code session
# Exit code 10: waiting for your answer. The question and the options are in the printed line, and in "What the run waits for" on the progress page
python3 -m rsi answer <ws> <option> --by <your name> --quote "<your own words>"
python3 -m rsi run <ws>                            # go on until the end (exit code 0)
```

`rsi run` runs for a long time, since it waits while module agents work. You may interrupt it at any time, and running it again picks up where it left off. `rsi brief <ws> <module>` prints the brief a module would get now. Code builds it from the workspace state, and no dispatch record is needed. Use it to check a brief or to dispatch by hand, since `rsi run --runner manual` only writes the brief and waits until `handback.json` appears in the output directory. Module agents get all permissions by default, as "Known limitations" below explains.

## Progress pages

Once `rsi init` has created the workspace, it writes the progress pages and opens the overview `<ws>/dashboard.html` in the default browser. The overview holds these parts, from the top.

- The questions waiting for your answer in Claude, shown only when there are some.
- The standing workflow diagram. It draws the five stages, with `③ Compare (off)` when the task has no `compare` section, plus the top-level check and stop & deliver. The current step is highlighted and has one more line of module progress, e.g. "configs 3/3". Once ③ is done, its node has one more line with the round's strongest baseline and the candidate's delta over it on the valset, e.g. "vs gbdt Δ+0.031".
- Three cards. "Current best" also shows the best candidate of this round on the valset. The other two show how far the run is from the stop and what the run waits for.
- "What is running now". For each open dispatch it shows the launch, the check-ins, the completion marker and the module's `progress.json`, namely its summary, facts, trial table and update time, marked when stale.
- "Agent judgement", the notes and questions of the latest 6 hand-backs.
- "GPU", for the task's `resources.gpu_ids` or else all GPUs. It shows GPU memory, utilisation and the processes of this user and of other users, from `<ws>/work/gpus.json`, which `rsi run` takes while it waits.
- "Recent events", the latest 10 entries of the event log.

`<ws>/dashboard/` holds three secondary pages. `rounds.html` shows rounds and artifacts, one block per round with the newest round expanded. `events.html` shows the event log, newest first. `report.html` shows the run report, `REPORT.md` rendered as Markdown.

The top bar shows the run status and the run's total time. Like the run report, the total time counts from the first `rsi run`, or from `rsi init` when there has been no run, and while the run is running the browser's clock counts it live. Each round's title shows that round's elapsed time. The status is "● running" only while an `rsi run` is running and holds `<ws>/work/run.lock`. Otherwise it is "waiting for rsi run" or what the run waits for, which is the user's answer, a long job, a manual hand-back or stopped.

The four pages reload every 5 seconds. A successful `rsi init`, `register`, `promote`, `close-round`, `approve`, `next`, `stop` or `report` rewrites them all. A failed write only prints `warning: dashboard not updated: <reason>` on stderr and does not affect the command. To keep the browser closed, set the environment variable `RSI_NO_BROWSER=1`, or pass `--no-open` to `rsi init` or `rsi dashboard`. Without a graphical display, open the file yourself.

## Commands

| Command | What it does |
|---|---|
| `rsi init` | Creates a workspace and writes the task definition |
| `rsi validate` | Validates an artifact directory against its kind's schema |
| `rsi register` | Registers an artifact in the workspace registry and prints its registered id; for a delivery with decision-flip rows the task allows, it appends `(decision mismatches: <rows>)` to the line; the artifact directory is copied into the workspace, while an evalset, a testset or a corpus is moved in (after registration the source directory no longer exists, and the producing module keeps no labels); for a trainset, candidate or search, the module gate's result follows the id in brackets. Each round registers at most `stop.max_attempts_per_round` (default 3) searches: one search counts as one attempt, and its trial candidates do not count separately. The metrics, baselines, train gate, deltas and intervals that candidates and evaluation reports state are recomputed by the definitions of `rsi score`, and a mismatch is refused; metric and baseline names `rsi` does not know are not checked, and `(not verified: <names>)` is appended to the line |
| `rsi status` | First line `now: <status line>`: what the run is doing now, the same line `rsi run` prints on stderr; then the workspace state and the current round, the stop settings in effect (defaults marked `(default)`), the attempts of this round (`attempts: <used> of <limit>`, with a hint to run `rsi close-round` when they are used up and no candidate passed the train gate), then a `best delivery on current evalset:` line (the current best version's delivery on the current evalset; after an evalset refresh without one it says to deliver again first), with ③ Compare on a `compare: <comparison id> (vs <strongest baseline> Δ<primary metric> <delta on the valset>)` line for the current round (report only), and last the artifacts registered this round with their gate results (deliveries with `predictions_test` are marked as milestones) |
| `rsi promote` | Decides this round's evaluation by the task definition's promotion rule: prints `promote V<n>: reason` or `keep: reason`; once per round |
| `rsi approve` | Records a user approval (`--by`, `--quote` the user's own words; `--ref <plan id>` when approving a plan); while the run waits for this approval, it also counts as the answer (clears the waiting question and records a decision) |
| `rsi answer` | Answers the question the run waits for: `rsi answer <ws> <option> [--ref <question id>] --by <name> --quote <user's own words>`; the option must be one the question gives (printed when `rsi run` stops, together with the question id `q-NNNN`; a `--ref` that is not the question waiting now is refused). Approval questions: `approve` records the approval, `stop` stops the run, `revise` (plan) sends the user's words back to rsi-judge to change the plan; when a hand-back's candidates would go over the compute budget, that hand-back is not registered for now and `over_budget` is asked first; after `approve` the next `rsi run` registers the same hand-back (without training again), this round goes on to its decision and then the run stops on the budget; decision-point questions: `resume`, `new_session`, `close_round`, `stop` (plus `train` and `data` when the train gate failed, and `skip` for a compare dispatch: close it as skipped and go on without ③), where `close_round`, `stop` and `skip` take effect at once and the others are carried out by the next `rsi run`; milestone: `yes` / `no`; questions a module asks in its hand-back are answered `answered`: none of the artifacts of this hand-back is registered before the answer, the next `rsi run` sends the user's words back to the same session of the module that asked, and only its new hand-back is registered. The answer is recorded in STATE's `decisions` and `<ws>/work/run.jsonl`; prints `answered <question>: <option> (by <name>; <what happens next>)` |
| `rsi next` | Refuses first when this round has a registered evaluation without a promotion decision (asks for `rsi promote`); then checks the stop conditions, and when one holds prints `stop: reason` and stops; otherwise opens the next round and prints `round <n>: <module>`. Refuses when this round has no decision, pointing to `rsi promote` or `rsi close-round` |
| `rsi check-stop` | Only prints `stop: reason` or `continue: reason`; changes no state |
| `rsi close-round` | Closes this round when it has no candidate to evaluate (e.g. the attempts are used up and still no candidate passed the train gate): `--reason` is required; recorded as keep (`keep`), counted in the completed rounds and the rounds in a row without promotion; the next plan's `evaluation_id` is null; the round's dispatches that failed and whose long jobs may still run are closed first, and their long jobs are terminated after the save (see "Stopping mid-run" in docs/interfaces/engine.md) |
| `rsi stop` | Records a stop when the user asks to end the run (`--by`, `--quote` the user's own words); allowed at any time, refused once stopped; prints `stop: user requested: <words>` |
| `rsi report` | Prints the run report (Markdown), or writes it into a file with `--out <file>`; changes no state, but every call rewrites the progress pages. When no version was promoted it opens with "No releasable version was produced"; when the run has not stopped it is a progress report; it includes the total time (from the first `rsi run`, or from `rsi init` when there has been no run, also stating when the workspace was created) and each round's elapsed time; with ③ Compare on, a `### ③ Compare (round n)` subsection per round (the candidate against its strongest baseline on the valset and the evalset, and the comparison's table) and, in the milestone section, a line per baseline on the sealed testset |
| `rsi dashboard` | Rewrites the progress pages: the overview `<ws>/dashboard.html` and `rounds.html`, `events.html`, `report.html` under `<ws>/dashboard/` (it reads `rsi`'s own state and registry, plus `REPORT.md`, the `## Questions for the user` section of `work/notes.md`, `work/run.jsonl`, the process id in `work/run.lock` and the directory listing of `work/`), prints the overview's absolute path and opens it in the browser; `--no-open` only rewrites |
| `rsi brief` | Prints a module's brief (Markdown): input paths, output directory, budget, commands and the hand-back format, all built by code from the workspace state; `--purpose` gives the dispatch's purpose. When the engine dispatches, it writes the same brief as `brief.md` and `brief.json` into the output directory |
| `rsi run` | The engine runs the main flow by itself: it dispatches module agents by `next_action` of `rsi/flow.py` (`--runner claude` by default, a headless Claude Code session; `mock` uses the mock scripts in `--mock-dir`; `manual` only writes the brief and waits for `handback.json` to appear in the output directory), registers hand-backs and makes decisions by the code's defaults, until it must ask the user, wait for a long job, wait for a manual hand-back, the run ends or `--max-steps` (default 200) is used up, and prints why it stopped (one line; with `--json`, `{"status": ..., "reason": ...}`). Each action and result is logged in `<ws>/work/run.jsonl`, and the progress pages are rewritten after each step; while it waits for an agent, and while it waits for a long job with check-ins on (`flow.checkin_minutes`), it takes a GPU snapshot (`<ws>/work/gpus.json`) and rewrites the pages every `flow.page_refresh_seconds` (default 60) seconds; without check-ins, an `rsi run` waiting for a long job stops with exit code 11, and the pages are updated only by the next `rsi` command (or `rsi dashboard`). When the state changes, and every `flow.status_minutes` (default 5) minutes while it waits, it prints a status line on stderr, e.g. `20:23 round 1 ② Train & tune d-0001 · training 3 trials (GPUs 0, 4, 6) · configs 3/3 · GPU hours 1.3/8 · incumbent c4339e55d6 (lr 5e-6) · next check-in 20:46` (stdout is unchanged; with `--json` it still holds only the one JSON object). You may interrupt it at any time; running it again picks up where it left off, without dispatching or registering twice. Exit codes below |
| `rsi score` | Needs no workspace: `--task <task.json> --labels <label rows> --predictions <predictions>` computes the known metrics the task lists by the definitions fixed in code; add `--train <trainset rows.jsonl>` for the baselines, and `--compare <other predictions>` (with `--clusters <inputs.jsonl>`) for the primary metric's delta and its paired cluster bootstrap interval, and `--baselines-on evalset|testset --baseline <dir>`… (with `--clusters`) for ③ Compare's baselines as an evaluation reports them (`baselines_eval` or `baselines_test`, the whole object); prints one JSON object. Modules use it for the numbers they report, and `rsi register` recomputes them by the same definitions at registration and refuses a mismatch (see "Metric definitions" in docs/interfaces/task.md) |

## Exit codes and refusals

These commands decide promotion, the stop and whether the next round may start, each by rule, and the rules are in `rsi/rules.py`. The orchestrating agent does not decide them itself.

| Exit code | When |
|---|---|
| 0 | Success. When `rsi register` registered the artifact but something needs a person's attention, for example the source directory of an evalset or testset could not be deleted, the id is printed on stdout as usual and a note starting with `warning:` goes to stderr. The exit code is still 0 |
| 1 | A precondition does not hold. The command refuses, the error says which step is missing, and the state is unchanged |
| 2 | The command line is wrong, such as a missing argument, a missing required option such as `--reason`, `--by` or `--quote`, an unknown subcommand or a value out of its choices. argparse prints the usage |

The exit code of `rsi run` says where it stopped. With `--json`, the printed status names the same place.

| Exit code | `--json` status | Meaning |
|---|---|---|
| 0 | `done` | The run has ended. It stopped and the report is written |
| 10 | `waiting_user` | Waiting for the user's answer |
| 11 | `waiting_long_job` | Waiting for a long job's completion marker |
| 12 | `waiting_manual` | Waiting for a manual hand-back |
| 13 | `max_steps` | `--max-steps` used up |
| 1 | `error` | Refused, or an error |

Once the run has stopped, because `rsi next` hit a stop condition or because of `rsi stop`, only two commands still change state. `rsi approve <ws> delete` records a cleanup, and `rsi register <ws> record <dir>` registers the last experiment records. Other approvals and registrations, `rsi promote`, `rsi close-round`, `rsi next` and `rsi stop` are all refused. The read-only `rsi status` and `rsi check-stop` work at any time, and so does `rsi report`, which changes no state and only rewrites the progress pages.

## Known limitations

**Permissions and isolation.** Module agents have all permissions (`claude -p --dangerously-skip-permissions`) and run on the same machine as the workspace, so technically they can read the labels of the evalset and testset in the workspace. The isolation rests on three things. The brief gives only the paths needed, the module skills set conventions, and the `claude` runner passes read-deny rules built from the brief to `--disallowedTools`. The rules deny both Read and Edit on the whole directory of each registered artifact the brief does not give, on the other files of a dataset of which only some files are given, and on the output directories of data's other dispatches. Decision agents have a list too, and the dispatch record's `denied` keeps each list. The metric recomputation at registration guarantees that the reported numbers are real, but it cannot stop an agent from peeking at the labels to tune the model. When stronger isolation is needed later, a runner that runs modules in a container or as a separate user can be added.

The deny rules only guard against the agent's own tools reading by mistake, which means Read, Edit and commands such as `cat` that name a file. They are not isolation. The child processes the agent starts, such as `open()` in `python`, `grep -r`, `find` and `cp`, are not restricted. A workspace path containing `( ) * ? [` is refused at launch. The `mock`, `manual` and `code` runners only record the list and do not enforce it.

**Raw data and labelled copies.** After the data module's first round, only the operator's `chmod 000` keeps out the raw data, the task's `data.sources`, once the corpus is registered. The "Running" section of the orchestrator skill gives the line that waits in the background for the corpus to be registered and then locks the raw data. Without the lock, later agents can still read it through child processes. Labelled copies elsewhere on the same machine, such as copies of the raw data, download directories and the workspaces of earlier runs, are not on the read-deny list and are not locked. A data dispatch for an approved evalset refresh gets the whole corpus, which holds the labels of the sealed testset and of earlier evalsets. That dispatch uses the corpus only through `dset refresh` and does not open it itself, which rests on convention.

**Your Claude Code configuration.** Module agents also carry your Claude Code configuration. `claude -p` reads your user settings as usual, including hooks, permissions and MCP servers, the project settings and `CLAUDE.md` of every directory above the output directory, and your memory. The task definition's `runner.claude.setting_sources` takes some of `user`, `project` and `local`, passes them to `--setting-sources`, and so limits which settings files are read. It does not affect `CLAUDE.md` or memory. "Runners" in docs/interfaces/engine.md has the details.

## Walkthrough of the end-to-end test

`tests/test_e2e.py` uses the fictional binary task `spam-check` and synthetic artifacts that `tests/fixtures.py` generates. It goes through real `python -m rsi` commands, without running any real module, over two rounds, a milestone release and a run in which three rounds bring no promotion. `rsi/metrics.py` computes the numbers in the synthetic candidates and evaluation reports from synthetic predictions, for example by making a few rows wrong, and registration recomputes and checks them as usual.

```bash
python3 -m unittest discover -s tests -p test_e2e.py -v
```

The test covers five parts.

1. **Round 1.** After `init`, the testset, evalset, valset and trainset are registered in turn, and their row ids do not overlap. Then a candidate, a delivery and an evaluation are registered, and `rsi promote` prints `promote V1`. After a plan with entry module `train` is registered, `rsi next` is refused while the plan is not approved. After `rsi approve ... plan` it prints `round 2: train`.
2. **Round 2.** A new candidate, delivery and evaluation are registered, and the primary metric gets worse. `rsi promote` prints `keep`. After a plan is registered and approved, `rsi next` prints `stop:` because the task definition has `stop.patience: 1`, and `rsi status` shows that the run has stopped.
3. **Milestone release.** Once round 1 has promoted V1, `stop.target` is reached and `rsi check-stop` prints `stop:`. After a `use_testset` approval is recorded, a delivery of the V1 candidate on the evalset and testset inputs is registered. After another approval, a milestone evaluation is registered, with `uses_testset` true, with `metrics_test` and recommending keep. `rsi promote` refuses it, and `rsi next` prints `stop:`.
4. **Three rounds without promotion.** The task definition leaves out `patience`, so it is 3 by default. Each round registers three searches, each with two trial candidates that fail the train gate. The fourth search is refused with `3 of 3 attempts used`, `rsi status` hints at `rsi close-round`, and `rsi next` is refused and points to `rsi promote` or `rsi close-round`. `rsi close-round` closes the round. The first two rounds register a plan whose `evaluation_id` is null and move on to the next round once it is approved, entering at `data`, which registers a new trainset. After the third round is closed, `rsi check-stop` and `rsi next` both print `stop:` for patience 3, and `rsi report --out` writes a failure report that opens with "No releasable version was produced".
5. **Three out-of-order cases.** `promote` is refused without an evaluation. An evaluation whose recommendation disagrees with the rule's decision is refused at registration. A trainset that overlaps the evalsets is refused at registration.
