# Evaluator plugins

For tasks other than binary decisions (e.g. one-of-many choice, multi-level scores), the user writes a Python file as an evaluator plugin and names it in the experiment config like this:

```yaml
evaluator:
  type: plugin
  path: <PLUGIN>/my_task.py
```

The repo provides only the interface, no plugins for particular tasks. Every hook in a plugin is optional; a hook not provided falls back to the default behavior.

## Hooks

| Hook | Purpose | When not provided |
|---|---|---|
| `validate(rows) -> list[str] \| None` | Task-specific data checks; returning a non-empty list of errors fails the run | No check |
| `select_rule(events) -> int` | Checkpoint selection rule: returns the step to select from the `harness_eval` events in the training log | Lowest NLL |
| `calibrate(preds, rows) -> dict` | Decision thresholds; the returned dict is written to the record | No thresholds |
| `baselines(train_rows, eval_rows) -> dict` | Baselines, returned as `{name: metrics dict}` | Only TF-IDF and group prior |
| `acceptance(preds, rows) -> dict` | The router's metrics, optionally with `"gate"` (`{"passed": bool, ...}`, or a bool directly) | Only NLL, accuracy, ECE |

- `preds` is `{row id: {"id", "labels", "probs", "target"}}`, the per-question records after rescoring.
- `acceptance` and `baselines` are called once on the pooled select set and once on the select part of each eval set.
- Whether the gate applies is still decided by `evaluator.gate` in the experiment config; the run passes only when every set that returns a `gate` passes.

## Minimal example

```python
"""my_task.py: checks the data only; everything else uses the defaults."""


def validate(rows):
    errors = []
    for r in rows:
        if len(r["target"]) < 2:
            errors.append(f"{r['id']}: target needs at least 2 labels")
    return errors


def acceptance(preds, rows):
    # e.g. top-1 accuracy, and the gate passes only at 0.5 or higher
    ok = 0
    for r in rows:
        p = preds[r["id"]]
        top = max(range(len(p["probs"])), key=p["probs"].__getitem__)
        ok += p["target"][top] == max(p["target"])
    acc = ok / len(rows) if rows else 0.0
    return {"n": len(rows), "accuracy": acc, "gate": {"passed": acc >= 0.5}}
```
