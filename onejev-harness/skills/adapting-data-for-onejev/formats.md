# OneJev row format and examples of common data formats

## OneJev rows

| Field | Contents |
|---|---|
| `id` | A unique string; must not repeat between train and the eval sets, nor between eval sets |
| `state` | `{"messages": [{"role": ..., "content": ...}, ...]}`, the model input; must not be empty |
| `question` | `{"type": ..., "instructions": ..., "criteria": ...}` |
| `target` | `{label: probability}`; the keys must be labels of the question type, the values in [0, 1], summing to 1 |
| `meta` | A free dict; `fields.group`, `fields.consistency` and `subset.where` refer to fields here (e.g. `meta.category`) |
| `split` | `"train"` for training rows, `"val"` for eval rows; rows starting with `test` are always refused without `--allow-test` |

Question types, `criteria` and valid labels (as OneJev's `qev/schema.py` and `qev/prompt.py` define them; prepare validates against them):

| `question.type` | `question.criteria` | Keys of `target` (labels) |
|---|---|---|
| `noul` (yes/no) | Optional; when written, `{"true": what a "yes" answer means, "false": what a "no" answer means}`, with only the two keys `true`/`false` | Always `yes`, `no` |
| `choice` | `{label: description, ...}` (1–255 of them) | The keys of `criteria` |
| `score` | `[description of level 0, description of level 1, ...]` (1–10 levels) | `"0"`, `"1"`…, as many as the list is long |

noul is the easiest to get wrong: `criteria` uses `true`/`false` and `target` uses `yes`/`no`; the two differ. When `criteria` is written as `{"yes": ..., "no": ...}`, OneJev raises no error but ignores these two descriptions and uses its default text instead, so prepare fails outright. Example:

```json
{"type": "noul", "instructions": "Do the two answers reach the same final conclusion?",
 "criteria": {"true": "The conclusions agree", "false": "The conclusions differ"}}
```
with `"target": {"yes": 0.8, "no": 0.2}`. `fields.label` names the key of the positive class, which for binary is `target.yes`.

The examples below show only the body of `adapt`; `Q` is the `question` dict the user confirmed, `POS` the positive-class value the user confirmed, and `SPLIT` comes from `adapter_args` (`{split: train}` for the training file, `{split: val}` for an eval set, see example 6).

## 1. Already OneJev rows

`data.adapter: onejev_rows`, no code. Only check that the `question` text is what the user wants and that `fields.label` points to the positive class.

## 2. Conversation + label (jsonl)

```python
for i, line in enumerate(open(path, encoding="utf-8")):
    r = json.loads(line)
    if r.get("label") is None:
        continue                                   # missing label: skip it, tell the user the count
    yes = 1.0 if r["label"] == POS else 0.0
    yield {"id": r.get("id") or f"{path.name}:{i}", "state": {"messages": r["messages"]},
           "question": Q, "target": {"yes": yes, "no": 1.0 - yes},
           "meta": {"category": r.get("category")}, "split": SPLIT}
```

## 3. Text + label (csv)

```python
for i, r in enumerate(csv.DictReader(open(path, encoding="utf-8", newline=""))):
    yes = 1.0 if r["label"] == POS else 0.0          # everything in a csv is a string, so POS is a string too
    yield {"id": f"{path.name}:{i}", "state": {"messages": [{"role": "user", "content": r["prompt"]}]},
           "question": Q, "target": {"yes": yes, "no": 1.0 - yes},
           "meta": {"source": r["source"]}, "split": SPLIT}
```
`exp.yaml`: `fields.group: meta.source`.

## 4. Soft label + consistency

The label `p_agree` is in [0,1] and is itself the consistent fraction:

```python
p = float(r["p_agree"])
row["target"] = {"yes": p, "no": 1.0 - p}
row["meta"]["f"] = p                               # fields.consistency: meta.f
```

With hard labels and a separate fraction field: `target` uses the hard label, `meta["f"] = float(r["agree_rate"])`.

## 5. Single file with a split column

One file serves both training and evaluation; `adapter_args` tells the adapter which part to take:

```yaml
data:
  adapter: ./adapter.py
  train: <data>/data.csv
  train_adapter_args: {split: train}
  eval:
    val: {train_labels: <data>/data.csv, adapter_args: {split: val}}
```
```python
def adapt(path, split):
    for i, r in enumerate(csv.DictReader(open(path, encoding="utf-8", newline=""))):
        if r["split"] != split:                    # test rows are skipped here, their contents unseen
            continue
        ...  # as in example 3; "split": "train" if split == "train" else "val"; the id is the data's id, or f"{path.name}:{i}" when there is none
```

## 6. Several files by name

`train.jsonl`, `dev.jsonl`, `test.jsonl`:

```yaml
data:
  train: <data>/train.jsonl
  eval:
    dev: {train_labels: <data>/dev.jsonl}
  # test.jsonl is not listed; it is handled separately only if the user approves --allow-test
```
Then add `train_adapter_args: {split: train}` and `adapter_args: {split: val}` for `dev`; the adapter writes it into the row's `split` field.

## 7. No validation set (holdout)

```bash
ojh make-split --mode holdout --out <workspace>/holdout --group source --frac 0.2 <data>/data.csv
# writes <workspace>/holdout/{train.jsonl, val.jsonl, manifest.json}
```
```yaml
data:
  adapter: ./adapter.py
  train: holdout/train.jsonl                       # relative to exp.yaml
  train_adapter_args: {split: train}
  eval:
    val: {train_labels: holdout/val.jsonl, adapter_args: {split: val}}
```
Both files are jsonl; the adapter reads them with `json.loads`, and the `split` arg is used only to write the row's `split` field. When the source file is csv, the cells stay text: `label` is the string `"1"`, `score` is `"1.50"`. Compare strings or convert explicitly; don't compare with integers:

```python
y = float(r["label"])            # or y = 1.0 if r["label"] == "1" else 0.0; r["label"] == 1 is always False
```
When the raw row has an `id`, use it as it is; when it doesn't, derive one (e.g. `f"{path.stem}:{i}"`; the two file names differ, so the ids can't collide).
