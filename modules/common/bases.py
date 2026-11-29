"""Base models fetched on demand (standard library only, Python 3.9).

ensure_base(onejev, name, log) is called before every training (trsi launch, before `ojh run`), before `trsi check
--ojh` (ojh's plan-only loads the base) and before ③ Compare scores an untrained base: when ojh's model directory lacks
<model_dir>/<name>, or a file the base's catalog entry lists, it runs `<ojh_bin> fetch-base <name> [--machine
<machine>]` with the env file sourced first and HF_HUB_OFFLINE=0 for that call only (training itself runs offline),
which downloads the catalog's pinned revision and verifies every sha256.

The download runs detached (its own session, its parent gone at once), so it survives the caller being killed, e.g. an
agent's Bash call that timed out: huggingface_hub restarts a file from zero when its download is interrupted, so a
download tied to the call might never finish. Its files are <model_dir>/.fetch-<name>.pid (the download's pid),
.fetch-<name>.log (ojh's output) and .fetch-<name>.exit (its exit code, written as it ends, kept until the next
download: a base whose last download failed, e.g. a sha256 mismatch, does not count as there). A call that finds a live
download of the base waits for that one instead of starting another, so running the same command again after a
timeout keeps waiting on the same download. While waiting it prints a line with "downloading <name>" every
LOG_EVERY_S seconds.

`onejev` is the task's resources.onejev as rsi.rules.onejev_settings resolves it (python, ojh_bin, machine, env_file).
"""
import json
import os
import re
import subprocess
import sys
import time

USER_MACHINE = "~/.config/onejev-harness/machine.yaml"   # ojh's own lookup (onejev-harness harness/config.py)
DEFAULT_MODEL_DIR = "~/.cache/onejev-harness/models"
LOG_EVERY_S = 60.0   # a "downloading <name>" line this often while waiting
POLL_MAX_S = 5.0     # the wait checks the download every 0.1 s at first, doubling up to this
# The detached download: a background subshell of a shell in a new session that exits at once (so the download's
# parent is init, out of the caller's process group and tree), which runs the fetch and then writes its exit code.
DETACH = '( "$@"; echo $? > "$RSI_FETCH_EXIT" ) </dev/null >"$RSI_FETCH_LOG" 2>&1 & echo $!'
_VAR = re.compile(r"\$(?:\{([A-Za-z_][A-Za-z0-9_]*)\}|([A-Za-z_][A-Za-z0-9_]*))")


class BaseError(RuntimeError):
    """A base the catalog does not know, a machine config without model_dir, or a download that failed."""


def environment(onejev):
    """The environment ojh runs in: this process's, with onejev's env_file sourced on top when it gives one."""
    env_file = onejev.get("env_file")
    if not env_file:
        return dict(os.environ)
    script = 'source "$0" >/dev/null && exec "$1" -c "import json, os, sys; json.dump(dict(os.environ), sys.stdout)"'
    p = subprocess.run(["bash", "-c", script, env_file, sys.executable], stdin=subprocess.DEVNULL,
                       stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True)
    if p.returncode != 0:
        raise BaseError("cannot source the env file %s: %s" % (env_file, p.stderr.strip()[-500:] or "exit %d"
                                                                % p.returncode))
    return json.loads(p.stdout)


def _expand(value, env):
    """~ and $VAR or ${VAR} expanded from `env` (a variable it does not have stays as written)."""
    return os.path.expanduser(_VAR.sub(lambda m: env.get(m.group(1) or m.group(2), m.group(0)), str(value)))


def yaml_value(path, key):
    """The value of a top-level `key: value` line of a YAML file (its quotes or end-of-line comment taken off), or
    None when there is none."""
    with open(path, encoding="utf-8") as f:
        for line in f:
            m = re.match(r"%s:\s*(.*?)\s*$" % re.escape(key), line)
            if m:
                v = m.group(1)
                if v[:1] in ("'", '"'):
                    end = v.find(v[0], 1)
                    return v[1:end] if end > 0 else v[1:]
                return re.sub(r"\s+#.*$", "", v) or None
    return None


def model_dir(onejev, env=None):
    """ojh's model directory, as its find_machine reads it: the machine config onejev["machine"], else $OJH_MACHINE,
    else ~/.config/onejev-harness/machine.yaml when it is a file: its model_dir (~ and $VAR expanded, a relative one
    taken from the file's directory); without a machine config $OJH_MODEL_DIR, else ~/.cache/onejev-harness/models.
    `env` is environment(onejev) (computed when not given)."""
    env = environment(onejev) if env is None else env
    machine = onejev.get("machine") or env.get("OJH_MACHINE")
    if not machine and os.path.isfile(os.path.expanduser(USER_MACHINE)):
        machine = USER_MACHINE
    if not machine:
        return os.path.abspath(_expand(env.get("OJH_MODEL_DIR") or DEFAULT_MODEL_DIR, env))
    path = os.path.abspath(_expand(machine, env))
    d = yaml_value(path, "model_dir")
    if not d:
        raise BaseError("the machine config %s has no model_dir" % path)
    return os.path.normpath(os.path.join(os.path.dirname(path), _expand(d, env)))


def catalog_dir(onejev, env=None):
    """onejev-harness's base catalog, <ojh repo>/catalog/bases, where ojh_bin is <ojh repo>/.venv/bin/ojh."""
    env = environment(onejev) if env is None else env
    repo = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(_expand(onejev["ojh_bin"], env)))))
    return os.path.join(repo, "catalog", "bases")


def catalog_files(entry):
    """The file names a catalog entry's sha256 section lists: what a downloaded base holds."""
    files, inside = [], False
    with open(entry, encoding="utf-8") as f:
        for line in f:
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            if not line[0].isspace():
                inside = line.split(":", 1)[0].strip() == "sha256"
            elif inside:
                files.append(line.split(":", 1)[0].strip().strip("'\""))
    return files


def fetch_command(onejev, name):
    """`<ojh_bin> fetch-base <name> [--machine <machine>]` in bash: the env file sourced first, variables left in
    ojh_bin expanded after it (as trsi runs ojh), HF_HUB_OFFLINE=0."""
    args = ["fetch-base", name] + (["--machine", onejev["machine"]] if onejev.get("machine") else [])
    script = 'export HF_HUB_OFFLINE=0 && b=$1 && shift && eval "b=\\"$b\\"" && exec "$b" "$@"'
    if onejev.get("env_file"):
        script = 'source "$0" && ' + script
    return ["bash", "-c", script, onejev.get("env_file") or "fetch-base", onejev["ojh_bin"]] + args


def _holds(target, files):
    return os.path.isdir(target) and all(os.path.isfile(os.path.join(target, f)) for f in files)


def fetch_files(models, name):
    """(pid, log, exit) files of the detached download of base `name` in the model directory `models`."""
    return tuple(os.path.join(models, ".fetch-%s.%s" % (name, ext)) for ext in ("pid", "log", "exit"))


def _read(path):
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            return f.read()
    except OSError:
        return None


def _live_pid(pid_file, exit_file):
    """The pid of the base's download while it runs (its pid file names a live process and it has written no exit
    code), else None."""
    try:
        pid = int((_read(pid_file) or "").split()[0])
    except (ValueError, IndexError):
        return None
    if os.path.exists(exit_file):
        return None
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return None
    except PermissionError:
        pass   # alive, another user's
    return pid


def _remove(*paths):
    for p in paths:
        try:
            os.remove(p)
        except FileNotFoundError:
            pass


def start_fetch(onejev, name, models):
    """Start `ojh fetch-base <name>` detached (DETACH) and write its pid file; returns the pid."""
    pid_file, log_file, exit_file = fetch_files(models, name)
    os.makedirs(models, exist_ok=True)
    _remove(exit_file)
    p = subprocess.run(["sh", "-c", DETACH, "fetch"] + fetch_command(onejev, name), stdin=subprocess.DEVNULL,
                       stdout=subprocess.PIPE, universal_newlines=True, start_new_session=True,
                       env=dict(os.environ, RSI_FETCH_LOG=log_file, RSI_FETCH_EXIT=exit_file))
    pid = int(p.stdout.split()[0])
    with open(pid_file + ".tmp", "w") as f:
        f.write("%d\n" % pid)
    os.replace(pid_file + ".tmp", pid_file)
    return pid


def ensure_base(onejev, name, log=None):
    """<model_dir>/<name>, downloaded first with `ojh fetch-base` when it is missing or lacks a file the catalog entry
    lists (a download of it already running is waited for, never started twice; see the module docstring). `log`
    (default: print) gets a line as the download starts or is joined, a "downloading <name>" line every LOG_EVERY_S
    seconds while it runs, and one as it ends. BaseError when the catalog does not know `name` (naming the catalog and
    the bases it knows) or the download fails (with its exit code and ojh's last lines)."""
    log = log or (lambda s: print(s, flush=True))
    env = environment(onejev)
    catalog = catalog_dir(onejev, env)
    entry = os.path.join(catalog, "%s.yaml" % name)
    if not os.path.isfile(entry):
        known = sorted(f[:-5] for f in os.listdir(catalog) if f.endswith(".yaml")) if os.path.isdir(catalog) else []
        raise BaseError("the base %s is not in onejev-harness's catalog %s (known: %s)"
                        % (name, catalog, ", ".join(known) or "none"))
    models = model_dir(onejev, env)
    target, files = os.path.join(models, name), catalog_files(entry)
    pid_file, log_file, exit_file = fetch_files(models, name)
    pid = _live_pid(pid_file, exit_file)
    if pid is None and _holds(target, files) and (_read(exit_file) or "0").strip() == "0":
        return target
    if pid is None:
        pid = start_fetch(onejev, name, models)
        log("base %s: downloading %s into %s with ojh fetch-base (detached, pid %d: running this again waits for the "
            "same download; log %s)" % (name, name, target, pid, log_file))
    else:
        log("base %s: downloading %s is already running (pid %d): waiting for it (log %s)" % (name, name, pid, log_file))
    try:
        t0 = os.path.getmtime(pid_file)
    except OSError:
        t0 = time.time()
    pause, last = 0.1, time.time()
    while _live_pid(pid_file, exit_file) == pid:
        time.sleep(pause)
        pause = min(pause * 2, POLL_MAX_S)
        if time.time() - last >= LOG_EVERY_S:
            last = time.time()
            log("base %s: downloading %s, %.0f min so far (log %s)" % (name, name, (last - t0) / 60.0, log_file))
    code = (_read(exit_file) or "").strip()   # kept: a failed download is started afresh by the next call
    if code != "0" or not _holds(target, files):
        tail = [x.strip() for x in (_read(log_file) or "").replace("\r", "\n").splitlines() if x.strip()]
        raise BaseError("ojh fetch-base %s failed (exit %s%s): %s" % (
            name, code or "unknown: it ended without an exit code",
            ", yet %s lacks files the catalog lists" % target if code == "0" else "",
            " | ".join(tail[-5:])[-1500:] or "no output"))
    log("base %s: downloaded into %s in %.1f min" % (name, target, (time.time() - t0) / 60.0))
    return target
