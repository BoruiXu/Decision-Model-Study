# Instructions for agents

This repo is skills + a pinned OneJev + the `ojh` script: the user gives a **data location, GPUs and a base model**, and the agent trains the data into a OneJev decision model.

- Entry skill: `skills/training-with-onejev/SKILL.md`. Main path: confirm the three inputs → read the data and write `exp.yaml` (`skills/adapting-data-for-onejev/SKILL.md`, starting from `ojh inspect`) → `ojh run exp.yaml --base … --gpus …` → hand back, don't poll → read `RESULT.md` and report.
- The base model, GPUs, training mode and label meaning are the user's decisions; when something is infeasible or a check fails, report the reason and ask the user; never switch on your own.
- Experiment workspaces (`exp.yaml`, adapters) live outside the repo; don't write paths or machine values into the repo's code.
- Ask the user first: `eval-report`, `--allow-test`, `cleanup --confirm`, any override, `git push`. Design: `docs/design.md`.
