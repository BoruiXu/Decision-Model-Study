---
name: adapting-data-for-onejev
description: Use when a user's dataset (jsonl, csv, chat logs, a directory of split files, soft or hard labels, OneJev rows or not) must become a OneJev training experiment — before the first ojh run on new data, when it is unclear which field is the label, group, consistency or split, when there is no validation set, or when ojh prepare / plan-only rejects the rows. Reading the data, writing the adapter, writing exp.yaml, splitting select/report.
---

# Turning data into a OneJev experiment

## Overview

Reading the data, writing the adapter and filling in `exp.yaml` all happen in this skill, not in code. `ojh inspect` only gives facts; the judgement is yours; **the label meaning and the decision question are confirmed by the user**. The outputs go in the experiment workspace (its location is in `training-with-onejev`; not inside this repo):

```
<workspace>/exp.yaml      # always
<workspace>/adapter.py    # when the data are not OneJev rows
<workspace>/splits.json   # when split with ojh make-split
```

## Steps

1. **Look at the facts**: `ojh inspect <data location> --json`. For each file it gives: row count, types and fill rates of the field paths (`fields`), value counts of low-cardinality fields (`values`), numbers in [0,1] (`unit_interval`), text fields (`text_like`), samples (`samples`), split columns (`split_columns`), file name hints (`name_hint`), split file structure (`split_file`), and whether the rows are already OneJev rows (`onejev.passes`). For test files and test rows it reports only row counts, no fields or samples.
2. **Decide the format with the decision table below**; details and small examples are in `formats.md` in the same directory.
3. **Ask the user** (whatever can't be inferred, all in one go; see "Must ask the user").
4. **Write the adapter** (not needed when the data are already OneJev rows).
5. **Split when needed**: `ojh make-split`.
6. **Fill in `exp.yaml`**: copy `<repo>/examples/exp.template.yaml` into the workspace and edit it there.
7. **Self-test**: small-sample `ojh prepare` → full `ojh prepare` → back to `ojh run` in `training-with-onejev`.

## Decision table

| What inspect shows | Judgement | What to do |
|---|---|---|
| `onejev.passes: true` | Already OneJev rows | `data.adapter: onejev_rows`, no code |
| `messages` (a role/content list) + a label field | Conversation + label | `state.messages` uses `messages` directly |
| One text field (prompt/text/question…) + a label field, jsonl or csv | Text + label | `state.messages = [{"role": "user", "content": text}]` |
| One file, `split_columns` non-empty (train/val/test) | Single file with a split column | The same file is both `data.train` and an eval set; `adapter_args` tells the adapter which split to take, see `formats.md` |
| Several files, `name_hint` is train/validation/test | Split by file name | train → `data.train`, val/dev → `data.eval`; **the test file does not go into the config** |
| Only one dataset, with no split column and no validation set | No validation set | `ojh make-split --mode holdout` cuts it into two files, `train.jsonl`/`val.jsonl`; when there is no test, don't make one |
| A validation set but no select/report split | No report part | When the validation set is large enough (about ≥200 rows), `--mode select-report`; when it is too small, don't split: all of it counts as select, and tell the user |
| Labels are decimals in [0,1] | Soft labels | `target = {"yes": p, "no": 1 - p}` |
| Labels are 0/1, true/false or two strings | Hard labels | `target = {"yes": 1.0, "no": 0.0}` or the reverse, by the positive class the user confirmed |
| More than two label classes | Not binary | `choice`/`score` question type, and an evaluator plugin is needed (`plugins/README.md`); confirm the task with the user first |

**Group field** (`fields.group`): a low-cardinality field such as a category, source, topic or template (look in inspect's value counts). Used for the group prior baseline and the within-group AUC.

**Groups for splitting** (`make-split --group`): rows of the same question, the same template or the same conversation must be on the same side. If there is a finest "same origin" field, use it; when there is only a coarse category (such as a `source` with a few to a few dozen values), it still serves as `fields.group`, but ask the user which grouping to split by: whole categories (testing generalization beyond the categories), or the id as the group (a random split by row).

**Consistency field** (`fields.consistency`): per question, the fraction for which "judging it positive is right", e.g. the consistent fraction over several samples, `meta.f`. Source: a numeric field in [0,1] whose meaning the user confirms; when the soft label is itself that fraction, use the same value. When training on hard labels with a separate fraction field (e.g. majority labels + `meta.f`), put the fraction in `meta` and name it in `fields.consistency`. When there is none, leave it out; you only lose the share at budget and the oracle.

## Must ask the user (when it can't be inferred, all in one go)

Send the user this template and wait for confirmation before writing the adapter:

```
Data: <files and row counts>; label field <label>, values <value: count, ...>
1. The positive class (yes) is <label = ?>, meaning: <…>. Correct?
2. The decision question the model sees (instructions) is proposed as:
   "<Based on the content above, decide: …?>"
   yes means: <…>; no means: <…>
   Use it as it is, or edit it.
3. Group field: <source> (<k> values), used for the group baseline and the within-group AUC. Correct?
4. Consistency field: <none / meta.f (meaning …)>
5. Split: <existing val / val cut from all the data by <group field> at <fraction, 0.1–0.2 suggested> / val halved again into select and report>
6. Workspace: <path>
```

Ask items 3–5 only when they are genuinely ambiguous; items 1 and 2 must always be asked, unless the data already states them (e.g. they are already OneJev rows). Write the user's answers as comments in `exp.yaml`.

## Writing the adapter

- Copy `<repo>/adapters/template.py` to `<workspace>/adapter.py` and implement `adapt(path, **args) -> Iterator[dict]`: read one source file and yield OneJev rows one by one. In `exp.yaml` write `data.adapter: ./adapter.py` (relative to `exp.yaml`). The adapter file's sha256 and its args are both recorded in the lock; if the adapter changes after prepare, resolve fails, and you have to prepare again.
- Args: `data.adapter_args` (all files), `data.train_adapter_args` (the training file), `data.eval.<set name>.adapter_args` (that eval set); the latter two are merged on top of the former and passed as `adapt(path, **args)`. Use them to tell apart the roles of one file (e.g. `{split: val}`), not file names or symlinks.
- OneJev rows: `id`, `state`, `question`, `target`, `meta`, `split` (field table in `formats.md`).
- `question` is the same for every row: `{"type": "noul", "instructions": <the question the user confirmed>, "criteria": {"true": <what a "yes" answer means>, "false": <what a "no" answer means>}}`; `target` is `{"yes": p, "no": 1 - p}`. noul's `criteria` keys are `true`/`false` and `target`'s keys are `yes`/`no`; don't mix them up (see the table in `formats.md`).
- `split`: rows of the training file get `"train"` (the example recipes take training rows with `--split train`), rows of eval files get `"val"`.
- `id`: when the data has a unique id column (`id`, `qid`, `meta.uid` and so on), use its **text** as the id (`str(...)`; `"0007"` stays `"0007"`), and pass the same column to `ojh make-split --id <field>` when splitting; otherwise derive a stable id (e.g. `<file name>:<line number>`, or a hash of the text), and then make-split can't split the raw file. Ids must not repeat between train and the eval sets.
- Put the group field and the consistency field in `meta`.
- **Deterministic**: no random numbers, no time, no iteration over unordered sets/dicts; the same file yields the same rows in the same order every time.
- **No relabeling**: only rewrite by the mapping the user confirmed. Skip rows with a missing label and tell the user how many; don't fill them in, don't guess.
- **Don't read test**: don't yield rows whose split starts with `test`, don't open test files (inspect already keeps test fields and samples from you; don't go around it to look).

## Splitting: `ojh make-split`

```bash
# No validation set: cut val out of the training file by group; --out is a directory
ojh make-split --mode holdout --out <workspace>/holdout --group <group field> --frac <val fraction> <training file>
# With a validation set: split into select / report by group; --out is the split file
ojh make-split --mode select-report --out <workspace>/splits.json --group <group field> --id <id field> <set name>=<val file>
```

- Both modes split by group (a group always stays on one side), with defaults `--seed 20261115 --frac 0.5`, deterministically. Don't write your own split script, and don't change the seed to pick a result. Existing outputs are never overwritten: if the arguments change, use another output location.
- `--group` is a dotted field on the **raw rows** (e.g. `source`), not `meta.source`; a row missing the field is an error.
- **holdout**: `--frac` is the val fraction; the default 0.5 is too large, so pass the fraction the user confirmed in question 5. `--out` is a directory (a `.json` name is refused) holding `train.jsonl`, `val.jsonl` (rows copied as they are, ids neither added nor changed; when the source is csv the cells stay text: `label` is `"1"`, not an integer, so the adapter writes `r["label"] == "1"` or `float(r["label"])`, never `== 1`, or every row gets labeled 0) and `manifest.json`. `data.train` points to `<out>/train.jsonl` and `data.eval.val.train_labels` to `<out>/val.jsonl`; the adapter reads both jsonl files with the same rules (as jsonl even when the source was csv). All of val counts as select (there is no report part); say so in the report.
- **select-report**: each file is one eval set, named by its file stem or by `name=path`, and the names must match the keys of `data.eval`; the output goes into `data.split_file`. `--id <dotted field>` (default `id`) names the id column in the raw rows; make-split writes it as text, and the adapter must produce the same text as the row id; raw csv and chat jsonl can both be split directly, so don't convert them to OneJev rows first (that would bypass the adapter file, `adapter_args` and the adapter sha256 in the lock). When the raw data has no id column at all: don't split, all of it counts as select, and tell the user.

## Filling in exp.yaml

Copy it from `examples/exp.template.yaml` and fill it in by its comments: `name`, `data.adapter` (and any `adapter_args` needed), `data.train`, `data.eval.<set name>.train_labels` (optionally `reference`), `data.split_file`, `fields.label: target.yes`, `fields.group`, `fields.consistency`, `fields.text: messages`. Leave out `base`, `gpus` and `recipe`; `ojh run --base --gpus` supplies them. prepare rejects keys it doesn't know.

## Self-test

1. Small sample: put the first 200 rows of each source file into `<workspace>/sample/` (for csv, `head -n 201` keeps the header), copy an `exp.sample.yaml` that points to them, with `-sample` added to `name`. Run `ojh prepare <workspace>/exp.sample.yaml`.
2. Fix the adapter by the errors (the first 20 are listed: schema, duplicate ids, invalid target, ids overlapping between train and the eval sets). Check that the counts (train / select / report) and `dropped` in `prepared.json` are reasonable.
3. Check the label distribution: `ojh inspect <out_root>/<experiment name>-sample/prepared/train.jsonl`, look at the value counts of `target.yes`, and match them item by item against the label column's counts from `ojh inspect` on the raw file (e.g. raw `good` 120 rows and `bad` 80 rows means prepared should have `1.0` 120 and `0.0` 80). A result of all 0 or all 1 almost always means the comparison is wrong (such as comparing the text `"1"` with the integer `1`); fix the adapter first.
4. Full: `ojh prepare <workspace>/exp.yaml`. Write the printed source file sha256 into `data.train_sha256` (the full value), and check the label distribution of the full data once more the same way.
5. Back to step 3 of `training-with-onejev`.

## Common mistakes

| Mistake | Correct way |
|---|---|
| Deciding the positive class yourself from the label values | Ask the user; the positive class sets the direction of every metric |
| Making up the decision question and using it directly | Show it to the user with the template; write it after confirmation |
| Using a high-cardinality field (id, prompt) as `fields.group` | Use a low-cardinality category/source field |
| Splitting randomly by row although there is a same-origin field, so one question lands on both sides | Use the same-origin field for `--group` |
| Putting the test file in `data.eval`, or looking at test contents with `head`/`cat` | test stays out of the config and unread |
| holdout with the default `--frac 0.5`, putting half the data into val | Use the fraction the user confirmed in question 5 |
| select-report's `--id` is not the column the adapter takes ids from, or the adapter turns ids into numbers | `--id` names the column the adapter takes the id from; the adapter uses `str(...)` |
| Telling the train/val of one file apart by symlinks or file names | Use `train_adapter_args` / `eval.<set name>.adapter_args` |
| Filling rows with a missing label with 0 or the majority class | Skip them and report the count |
| `random.shuffle` or iterating a set in the adapter | Keep the source file's order |
| Writing `adapter.py` or `exp.yaml` into the repo's `adapters/` | Write them in the workspace |
| Treating soft labels as hard labels (rounding) | Write them as a distribution as they are, unless the user asks for hard labels |
| Skipping the small-sample self-test and running a full `ojh run` | `ojh prepare` the small sample first |
| Leaving out `train_sha256` | Write the full value after the full prepare |
