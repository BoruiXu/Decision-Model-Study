"""One repository, one setup command: the in-repo onejev-harness is the default of resources.onejev
(rsi.rules.onejev_settings), base models are fetched on demand (modules/common/bases.py, with a fake ojh: no network,
no GPU), and setup.sh links the skills (its training environment step is not run here)."""
import os
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock

from rsi import rules
from rsi.rules import onejev_settings

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "modules", "common"))
from bases import BaseError, ensure_base  # noqa: E402

SETUP = os.path.join(REPO, "setup.sh")
VENV_BIN = os.path.join(REPO, "onejev-harness", ".venv", "bin")
# fetch-base <name> [--machine <file>]: logs its arguments and HF_HUB_OFFLINE, waits for the file $FAKE_FETCH_HOLD when
# it is set, then fails (FAKE_FETCH_FAIL) or writes the files of the catalog entry below into $FAKE_MODELS/<name>
# (FAKE_MODELS is set by the env file only)
FAKE_OJH = """#!/bin/sh
echo "$* HF_HUB_OFFLINE=$HF_HUB_OFFLINE" >> "$FAKE_FETCH_LOG"
if [ -n "$FAKE_FETCH_HOLD" ]; then while [ ! -e "$FAKE_FETCH_HOLD" ]; do sleep 0.05; done; fi
if [ -n "$FAKE_FETCH_FAIL" ]; then echo "LocalEntryNotFoundError: cannot reach the Hub" >&2; exit 1; fi
mkdir -p "$FAKE_MODELS/$2" && touch "$FAKE_MODELS/$2/config.json" "$FAKE_MODELS/$2/model.safetensors"
"""
CATALOG_ENTRY = "name: tiny-1\nhf_repo: lab/tiny-1\nsha256:\n  config.json: %s\n  model.safetensors: %s\n" \
                "default_recipes:\n  1: examples/recipes/tiny.yaml\n" % ("ab" * 32, "cd" * 32)


def write(path, text, mode=None):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write(text)
    if mode:
        os.chmod(path, mode)


class TestOnejevDefaults(unittest.TestCase):
    def test_the_in_repo_harness_is_the_default(self):
        with tempfile.TemporaryDirectory() as d, mock.patch.object(rules, "OJH_LOCAL", d), \
                mock.patch.dict(os.environ, {"HOME": d}):
            os.environ.pop("RSI_ONEJEV_MACHINE", None)
            inrepo = {"python": os.path.join(VENV_BIN, "python"), "ojh_bin": os.path.join(VENV_BIN, "ojh")}
            self.assertEqual(onejev_settings({}), inrepo)                       # setup.sh has written nothing yet
            write(os.path.join(d, "machine.yaml"), "")
            write(os.path.join(d, "ojh-env.sh"), "")
            task = {"resources": {"onejev": {"default_config": {"base": "joey-1"}, "estimate": 0.3}}}
            self.assertEqual(onejev_settings(task), dict(inrepo, machine=os.path.join(d, "machine.yaml"),
                                                         env_file=os.path.join(d, "ojh-env.sh"),
                                                         default_config={"base": "joey-1"}, estimate=0.3))
            # set values are kept (~ expanded, a relative one taken from the repository root); with only one of python
            # and ojh_bin the other is its sibling, and another ojh gets none of setup.sh's files
            given = {"python": "~/v/bin/python", "machine": "conf/m.yaml", "env_file": "/e/env.sh"}
            self.assertEqual(onejev_settings({"resources": {"onejev": given}}),
                             {"python": os.path.join(d, "v/bin/python"), "ojh_bin": os.path.join(d, "v/bin/ojh"),
                              "machine": os.path.join(REPO, "conf/m.yaml"), "env_file": "/e/env.sh"})
            self.assertEqual(onejev_settings({"resources": {"onejev": {"ojh_bin": "/o/.venv/bin/ojh"}}}),
                             {"python": "/o/.venv/bin/python", "ojh_bin": "/o/.venv/bin/ojh"})
            with mock.patch.dict(os.environ, {"RSI_ONEJEV_MACHINE": "/m.yaml"}):
                self.assertEqual(onejev_settings(task)["machine"], "/m.yaml")


def fake_ojh_world(d):
    """A fake ojh (FAKE_OJH) with tiny-1 in its catalog, an env file and a machine config whose model_dir is <d>/models;
    returns (onejev, catalog, target, fetch log)."""
    ojh_bin = os.path.join(d, "ojh", ".venv", "bin", "ojh")
    write(ojh_bin, FAKE_OJH, 0o755)
    catalog = os.path.join(d, "ojh", "catalog", "bases")
    write(os.path.join(catalog, "tiny-1.yaml"), CATALOG_ENTRY)
    write(os.path.join(d, "env.sh"), "export FAKE_MODELS=%s\n" % os.path.join(d, "models"))
    write(os.path.join(d, "machine.yaml"), "python: python3\nmodel_dir: $FAKE_MODELS   # the env file's\nout_root: runs\n")
    onejev = {"python": sys.executable, "ojh_bin": ojh_bin, "machine": os.path.join(d, "machine.yaml"),
              "env_file": os.path.join(d, "env.sh")}
    return onejev, catalog, os.path.join(d, "models", "tiny-1"), os.path.join(d, "fetch.log")


def read_lines(path):
    with open(path) as f:
        return f.read().splitlines()


class TestEnsureBase(unittest.TestCase):
    def test_a_missing_base_is_fetched_once(self):
        with tempfile.TemporaryDirectory() as d:
            onejev, catalog, target, log = fake_ojh_world(d)
            lines = []
            with mock.patch.dict(os.environ, {"FAKE_FETCH_LOG": log, "HF_HUB_OFFLINE": "1"}):
                for k in ("FAKE_FETCH_FAIL", "FAKE_FETCH_HOLD"):
                    os.environ.pop(k, None)
                self.assertEqual(ensure_base(onejev, "tiny-1", lines.append), target)
                self.assertEqual(ensure_base(onejev, "tiny-1", lines.append), target)   # there now: not fetched
                self.assertEqual(read_lines(log), ["fetch-base tiny-1 --machine %s HF_HUB_OFFLINE=0" % onejev["machine"]])
                self.assertEqual(len(lines), 2)                 # one line as the download starts, one as it ends
                self.assertTrue(lines[0].startswith("base tiny-1: downloading") and target in lines[0], lines)
                os.remove(os.path.join(target, "model.safetensors"))   # a file the catalog lists is missing
                with mock.patch.dict(os.environ, {"FAKE_FETCH_FAIL": "1"}), self.assertRaises(BaseError) as cm:
                    ensure_base(onejev, "tiny-1", lines.append)
                self.assertIn("ojh fetch-base tiny-1 failed (exit 1)", str(cm.exception))
                self.assertIn("cannot reach the Hub", str(cm.exception))
                with self.assertRaises(BaseError) as cm:
                    ensure_base(onejev, "huge-9", lines.append)
                self.assertIn("huge-9 is not in onejev-harness's catalog %s (known: tiny-1)" % catalog,
                              str(cm.exception))

    def test_a_running_download_is_joined_not_started_again(self):
        # the download is detached: a second call (e.g. the same command run again after the first was cut off) waits
        # for the running one
        with tempfile.TemporaryDirectory() as d:
            onejev, _, target, log = fake_ojh_world(d)
            hold, got, first, second = os.path.join(d, "release"), [], [], []
            with mock.patch.dict(os.environ, {"FAKE_FETCH_LOG": log, "FAKE_FETCH_HOLD": hold}):
                os.environ.pop("FAKE_FETCH_FAIL", None)
                t = threading.Thread(target=lambda: got.append(ensure_base(onejev, "tiny-1", first.append)))
                t.start()
                pid_file = os.path.join(d, "models", ".fetch-tiny-1.pid")
                end = time.time() + 20
                while not (os.path.exists(pid_file) and os.path.exists(log)) and time.time() < end:
                    time.sleep(0.02)
                threading.Timer(0.5, lambda: open(hold, "w").close()).start()
                got.append(ensure_base(onejev, "tiny-1", second.append))
                t.join(20)
            self.assertEqual(got, [target, target])
            self.assertEqual(len(read_lines(log)), 1)                     # one fetch-base
            self.assertIn("downloading tiny-1 is already running", second[0])


class TestSetupScript(unittest.TestCase):
    def run_setup(self, *args):
        p = subprocess.run(["bash", SETUP] + list(args), capture_output=True, text=True)
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        return p.stdout

    def test_setup_links_the_skills(self):
        with tempfile.TemporaryDirectory() as d:
            skills = os.path.join(d, "skills")
            os.makedirs(os.path.join(skills, "rsi-judge"))                             # a real directory: kept
            os.symlink("/nowhere/rsi-train", os.path.join(skills, "rsi-train"))          # a stale link: replaced
            out = self.run_setup("--check", "--root", os.path.join(d, "root"), "--skills-dir", skills, "--bases",
                                 "joey-1,elephant-1")
            self.assertIn("would link %s" % os.path.join(skills, "rsi-train"), out)
            self.assertIn("would download the base elephant-1 into %s" % os.path.join(d, "root", "ojh", "models"), out)
            self.assertEqual(os.readlink(os.path.join(skills, "rsi-train")), "/nowhere/rsi-train")
            self.assertEqual(sorted(os.listdir(skills)), ["rsi-judge", "rsi-train"])   # --check changed nothing
            self.assertFalse(os.path.exists(os.path.join(d, "root")))
            for _ in range(2):                                                         # a rerun changes nothing
                out = self.run_setup("--skip-env", "--skills-dir", skills)
            want = dict([("rsi-orchestrator", "skills/rsi-orchestrator")]
                        + [("rsi-" + m, "modules/" + m) for m in ("data", "train", "deliver")]
                        + [(s, "onejev-harness/skills/" + s) for s in os.listdir(os.path.join(REPO, "onejev-harness",
                                                                                              "skills"))])
            self.assertEqual(dict((n, os.readlink(os.path.join(skills, n))) for n in want),
                             dict((n, os.path.join(REPO, rel)) for n, rel in want.items()))
            self.assertFalse(os.path.islink(os.path.join(skills, "rsi-judge")))
            self.assertIn("skipped %s: a real directory" % os.path.join(skills, "rsi-judge"), out)
            with open(os.path.join(REPO, ".gitignore")) as f:
                self.assertIn(".local/", f.read().split())


if __name__ == "__main__":
    unittest.main()
