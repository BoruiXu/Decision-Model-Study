import json
import re
from pathlib import Path

import pytest
import yaml

from harness.config import load_experiment, load_machine
from harness.resolve import resolve

ROOT = Path(__file__).resolve().parent.parent
EXAMPLES = ROOT / "examples"
RECIPES = sorted((EXAMPLES / "recipes").glob("*.yaml"))
BASE_OF = {"elephant_full_fsdp": "elephant-1", "joey_full_1gpu": "joey-1",
           "joey_lora_1gpu": "joey-1", "mammoth_lora_ddp": "mammoth-1"}
V1_SHA = "fe83846076cb6c72d80a048548f38edae751bb9df9865f11409992289c3515f2"
CARD_MIB = 81920  # 80 GiB: enough for every example recipe (mammoth LoRA needs ~62 GiB)


def fill(src: Path, dst: Path, tmp: Path) -> Path:
    """Copy a template, replacing every <PLACEHOLDER> with a path below tmp."""
    text = re.sub(r"<([A-Z_]+)>", lambda m: str(tmp / m.group(1).lower()), src.read_text())
    dst.write_text(text)
    return dst


def prepared(out_root: Path, name: str, train: str) -> None:
    """Fake prepared data for ``train`` (written here), as prepare records it."""
    import hashlib
    Path(train).parent.mkdir(parents=True, exist_ok=True)
    Path(train).write_text("{}\n")
    prep = out_root / name / "prepared"
    prep.mkdir(parents=True)
    for f in ("train.jsonl", "select.jsonl", "select_index.json"):
        (prep / f).write_text(f"{f}\n")
    (prep / "prepared.json").write_text(json.dumps({
        "train_sha256_source": hashlib.sha256(Path(train).read_bytes()).hexdigest(),
        "train_sha256_prepared": "p" * 64, "subset": None, "counts": {}, "dropped": {}}))


def resolve_with(exp, machine, n_gpus):
    return resolve(
        exp, machine,
        query=lambda uuid=None: "".join(
            f"{i}, GPU-{i}, NVIDIA A100-SXM4-80GB, {CARD_MIB}\n" for i in range(8)),
        plan_runner=lambda lock: f"PLAN_OK\n176 steps for {n_gpus} ranks\n",
        fingerprint=lambda: {"pip_freeze_sha256": "ab" * 32, "driver_version": "570.00"})


def test_examples_load(tmp_path):
    m = load_machine(fill(EXAMPLES / "machine.example.yaml", tmp_path / "m.yaml", tmp_path))
    assert m.gpu_source == "scan" and m.order == "free_desc"
    exp = load_experiment(fill(EXAMPLES / "dynamicserve_v1_repro.yaml", tmp_path / "e.yaml", tmp_path))
    assert exp.data.train_sha256 == V1_SHA
    # the recipe is not next to the experiment file, so it resolves below the repo root
    assert exp.recipe == str(ROOT / "examples" / "recipes" / "elephant_full_fsdp.yaml")
    assert exp.data.train == str(tmp_path / "data" / "export_majority75" / "binary" / "train.jsonl")
    assert exp.seeds == [42] and exp.base == "elephant-1"


def test_machine_example_lists_every_key():
    text = (EXAMPLES / "machine.example.yaml").read_text()
    from harness.config import MachineConfig
    for key in MachineConfig.__dataclass_fields__:
        assert re.search(rf"^#?\s*{key}:", text, re.M), key


@pytest.mark.parametrize("recipe", RECIPES, ids=lambda p: p.stem)
def test_examples_resolve(tmp_path, recipe, monkeypatch):
    monkeypatch.chdir(tmp_path)  # any cwd: config paths are absolute once loaded
    machine = load_machine(fill(EXAMPLES / "machine.example.yaml", tmp_path / "m.yaml", tmp_path))
    exp = load_experiment(fill(EXAMPLES / "dynamicserve_v1_repro.yaml", tmp_path / "e.yaml", tmp_path))
    prepared(Path(machine.out_root), exp.name, exp.data.train)
    for p in [s.train_labels for s in exp.data.eval.values()] + [exp.data.split_file]:  # hashed into the lock
        Path(p).parent.mkdir(parents=True, exist_ok=True)
        Path(p).write_text("{}\n")
    if recipe.stem != "elephant_full_fsdp":
        exp.recipe, exp.base, exp.gpus = str(recipe), BASE_OF[recipe.stem], None
    n = exp.gpus or yaml.safe_load(recipe.read_text())["gpus"]
    lock = yaml.safe_load(resolve_with(exp, machine, n).read_text())
    assert lock["mode"] == yaml.safe_load(recipe.read_text())["mode"]
    assert lock["base"]["name"] == BASE_OF[recipe.stem]
    assert lock["plan"]["steps"] == 176 and lock["seeds"] == [42]


def test_skill_symlinks_resolve():
    for name in ("training-with-onejev", "adapting-data-for-onejev"):
        link = ROOT / ".claude" / "skills" / name
        assert link.is_symlink()
        assert not Path(link.readlink()).is_absolute()
        assert (link / "SKILL.md").is_file()
        assert (ROOT / "skills" / name / "SKILL.md").samefile(link / "SKILL.md")
        head = (link / "SKILL.md").read_text().split("---")[1]
        assert yaml.safe_load(head)["name"] == name


def test_docs_call_ojh_from_the_venv():
    # setup.sh never activates .venv, so a bare `ojh` is not on PATH (over ssh in particular)
    for p in (ROOT / "README.md", ROOT / "skills" / "training-with-onejev" / "SKILL.md"):
        text = p.read_text()
        assert "<repo>/.venv/bin/ojh" in text and "&& <repo>/.venv/bin/ojh" in text and "ssh <host> '" in text, p
        assert not re.search(r"ssh <host> ojh", text), p


def test_exp_template_loads_and_covers_every_field(tmp_path):
    from harness.config import (DataSpec, EvalSetSpec, EvaluatorSpec, ExperimentConfig, FieldsSpec,
                                SubsetSpec)
    path = EXAMPLES / "exp.template.yaml"
    text = path.read_text()
    for cls in (ExperimentConfig, DataSpec, EvalSetSpec, FieldsSpec, EvaluatorSpec, SubsetSpec):
        for key in cls.__dataclass_fields__:
            assert re.search(rf"^\s*#?\s*{key}:", text, re.M), f"{cls.__name__}.{key}"
    exp = load_experiment(fill(path, tmp_path / "exp.yaml", tmp_path))
    assert exp.base is None and exp.recipe is None and exp.gpus is None  # ojh run supplies them
    assert exp.data.train == str(tmp_path / "data" / "train.jsonl")
    assert set(exp.data.eval) == {"val"} and exp.fields.label == "target.yes"
    assert all(line.startswith("#") or not line.strip() or "#" in line
               for line in text.splitlines()), "every active line carries a comment"


def test_exp_template_names_each_key_once():
    keys = re.findall(r"^\s*#?\s*([a-z_]+):", (EXAMPLES / "exp.template.yaml").read_text(), re.M)
    dupes = {k for k in keys if keys.count(k) > 1} - {"train_labels", "reference", "adapter_args", "split", "n",
                                                       "seed", "where"}
    assert not dupes, dupes


def test_adapter_template_takes_adapter_args():
    import inspect as pyinspect

    from adapters import template
    params = pyinspect.signature(template.adapt).parameters
    assert any(p.kind is p.VAR_KEYWORD for p in params.values())
    assert "adapter_args" in template.__doc__


def test_docs_reference_existing_examples():
    texts = [p.read_text() for p in (ROOT / "README.md", ROOT / "docs" / "design.md",
                                     *(ROOT / "skills").rglob("*.md"))]
    refs = {m for t in texts for m in re.findall(r"examples/[A-Za-z0-9_./-]+\.(?:ya?ml|sh)", t)}
    assert "examples/dynamicserve_v1_repro.yaml" in refs and "examples/env.example.sh" in refs
    missing = sorted(r for r in refs if not (ROOT / r).is_file())
    assert not missing, missing
    on_disk = {f"examples/{p.name}" for p in EXAMPLES.glob("*.*")}
    assert on_disk <= refs, sorted(on_disk - refs)  # every example is documented somewhere


def test_env_file_is_kept_on_the_big_disk_not_in_home():
    for p in (ROOT / "README.md", EXAMPLES / "env.example.sh"):
        text = p.read_text()
        assert not re.search(r"cp examples/env\.example\.sh ~", text), p
        assert "$OJH_HOME/ojh-env.sh" in text, p


def test_readme_disk_needs_explain_the_cache_venv_split():
    text = (ROOT / "README.md").read_text()
    row = next(line for line in text.splitlines() if line.startswith("| Disk |"))
    assert "hard link" in row and "11 GB" in row and "95 MB" in row and "5.2 GB" in row


def test_remote_use_recommends_one_ssh_connection():
    for p in (ROOT / "skills" / "training-with-onejev" / "SKILL.md", ROOT / "README.md"):
        text = p.read_text()
        assert "ControlMaster" in text and "ControlPersist" in text, p


def test_skill_switches_to_lora_with_a_recipe_not_a_mode_override():
    text = (ROOT / "skills" / "training-with-onejev" / "SKILL.md").read_text()
    assert "`mode` override" not in text  # a mode override breaks recipes such as elephant's (fsdp: true)
    lora_lines = [line for line in text.splitlines() if "LoRA" in line and ("agree" in line or "propose" in line)]
    assert lora_lines and all("--recipe" in line for line in lora_lines), lora_lines


def test_design_fingerprint_matches_the_code():
    assert "pip freeze" not in (ROOT / "docs" / "design.md").read_text()


def test_env_file_is_sourced_by_its_literal_path():
    # a fresh shell has no OJH_HOME until the env file sets it, so "source $OJH_HOME/..." cannot work there
    for p in (ROOT / "README.md", EXAMPLES / "env.example.sh"):
        text = p.read_text()
        assert not re.search(r"source \"?\$OJH_HOME", text), p
        assert re.search(r"source /big/disk/ojh/ojh-env\.sh", text), p
    assert "sets OJH_HOME" in (EXAMPLES / "env.example.sh").read_text()
    assert "itself sets `OJH_HOME`" in (ROOT / "README.md").read_text()


def test_ssh_examples_source_the_env_file():
    for p in (ROOT / "README.md", ROOT / "skills" / "training-with-onejev" / "SKILL.md"):
        text = p.read_text()
        assert "ssh <host> 'source /big/disk/ojh/ojh-env.sh && <repo>/.venv/bin/ojh" in text, p


def test_design_switches_to_lora_with_a_recipe():
    text = (ROOT / "docs" / "design.md").read_text()
    lora = [line for line in text.splitlines() if "LoRA" in line and ("switch" in line or "propose" in line)]
    assert lora and not any("override" in line and "--recipe" not in line for line in lora), lora


def test_docs_say_foreground_commands_never_wait():
    for p in (ROOT / "README.md", ROOT / "docs" / "design.md", ROOT / "skills" / "training-with-onejev" / "SKILL.md"):
        assert "--wait" in p.read_text(), p
