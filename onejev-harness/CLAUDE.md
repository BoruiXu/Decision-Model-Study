# Instructions for Claude Code

This repo is skills + a pinned OneJev + the `ojh` script: the user gives a **data location, GPUs and a base model**, and the agent trains the data into a OneJev decision model.

- Entry skill: `training-with-onejev`; for reading the data and writing `exp.yaml`, `adapting-data-for-onejev` (`.claude/skills/` holds symlinks to `skills/`). Main path: `ojh inspect` → ask the user / write the adapter → `exp.yaml` → `ojh run` → hand back, don't poll → read `RESULT.md`.
- The base model, GPUs, training mode and label meaning are the user's decisions; when something is infeasible or a check fails, report the reason and ask the user; never switch on your own.
- Experiment workspaces live outside the repo; ask the user before `eval-report`, `--allow-test`, `cleanup --confirm`, any override and `git push`. The same instructions are in `AGENTS.md`; design: `docs/design.md`.
