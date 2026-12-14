"""Run one experiment: train every variant with every seed, test each network, write one results CSV (task T07).

    python experiments/run.py e3 --list       show the runs and a time estimate, start nothing
    python experiments/run.py e3 --trial      a few updates of every variant, to check that everything starts
    python experiments/run.py e3              the real thing
    python experiments/run.py e6 --only coop  only the runs whose name contains "coop"

"e3" means experiments/configs/e3.yaml. Give the same command again after a stop or a crash: finished runs
are skipped and an interrupted run continues from its last checkpoint.

A settings file:

    name: e3                        # start of every run name: e3_<variant>_<algo>_s<seed>
    seeds: [1, 2, 3]
    algos: [shared]                 # any of shared, ippo, mappo; every variant runs with each of them
    init_from: checkpoints/<run>/latest.pt      # starting network; leave out to start untrained.
                                    # Per method:  init_from: {shared: ..., ippo: ..., mappo: ...}
    test: {games: 256, levels: [01.txt]}        # leave out levels to test on the training level
    settings:                       # the same for every run; the names are the train.py options, with _
      level_file: 01.txt
      total_steps: 10_000_000
    variants:                       # what differs; may also change algo, init_from
      low_lr: {lr: 0.0001}
      high_lr: {lr: 0.001}

Anything not given keeps its default from PPOConfig in marl/ppo.py. A misspelled name is an error.

Output: results/data/<name>_results.csv (one line per run and test, in git), and for each run
runs/<run>/log.csv (learning curve), runs/<run>/stdout.txt and checkpoints/<run>/latest.pt (not in git).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from marl.model import ALGOS  # noqa: E402
from marl.ppo import PPOConfig  # noqa: E402

CONFIGS = ROOT / "experiments" / "configs"
TOP_KEYS = {"name", "seeds", "algos", "init_from", "test", "settings", "variants"}
TYPES = {f.name: type(getattr(PPOConfig(), f.name)) for f in fields(PPOConfig)}
SPEED = {"shared": 4500, "ippo": 2500, "mappo": 2240}  # steps per second on the GTX 1660 (results/RESULTS.md)
TRIAL_UPDATES, TRIAL_GAMES = 3, 16


class ConfigError(Exception):
    pass


@dataclass
class Run:
    variant: str
    cfg: PPOConfig
    init_from: str  # relative to the project folder, or ""
    test_games: int
    test_levels: list[str]

    @property
    def name(self) -> str:
        return self.cfg.run_name

    @property
    def dir(self) -> Path:
        return ROOT / "runs" / self.name

    @property
    def ckpt(self) -> Path:
        return ROOT / "checkpoints" / self.name / "latest.pt"

    def spec(self) -> dict:
        """Everything that decides what this run trains; a finished or half-finished run must match it."""
        level = ROOT / "levels" / self.cfg.level_file
        return {"config": asdict(self.cfg), "init_from": self.init_from,
                "level": hashlib.sha1(level.read_bytes()).hexdigest()[:10] if level.exists() else "missing"}


# ------------------------------------------------------------------------------------------ settings file
def convert(key: str, value):
    """The value as the type train.py expects. YAML reads 1e-4 (no dot) as text, so numbers may be text."""
    if key not in TYPES:
        raise ConfigError(f"unknown setting '{key}' (the names are the fields of PPOConfig in marl/ppo.py)")
    want = TYPES[key]
    if want is str:
        return str(value)
    if want is bool:
        if isinstance(value, bool):
            return value
        raise ConfigError(f"{key}: expected true or false, got {value!r}")
    try:
        if isinstance(value, bool):
            raise ValueError
        number = float(value)
    except (TypeError, ValueError):
        raise ConfigError(f"{key}: expected a number, got {value!r}") from None
    if want is float:
        return number
    if number != int(number):
        raise ConfigError(f"{key}: expected a whole number, got {value!r}")
    return int(number)


def expand(conf: dict, trial: bool = False) -> list[Run]:
    """All runs of an experiment. Seed by seed, so a stopped experiment has every variant at least once."""
    unknown = set(conf) - TOP_KEYS
    if unknown:
        raise ConfigError(f"unknown entries {sorted(unknown)}; allowed: {sorted(TOP_KEYS)}")
    for key in ("name", "seeds", "settings", "variants"):
        if not conf.get(key):
            raise ConfigError(f"'{key}' is missing or empty")
    test = conf.get("test") or {}
    if set(test) - {"games", "levels"}:
        raise ConfigError(f"test: only games and levels are allowed, got {sorted(test)}")
    runs = []
    for seed in conf["seeds"][:1] if trial else conf["seeds"]:
        for variant, changes in conf["variants"].items():
            merged = {**conf["settings"], **(changes or {})}
            init = merged.pop("init_from", conf.get("init_from"))
            for reserved in ("seed", "run_name"):
                if reserved in merged:
                    raise ConfigError(f"'{reserved}' is set by run.py; use 'seeds' and 'name'")
            algos = [merged.pop("algo")] if "algo" in merged else conf.get("algos", ["shared"])
            for algo in algos:
                if algo not in ALGOS:
                    raise ConfigError(f"unknown algo '{algo}'; allowed: {', '.join(ALGOS)}")
                if isinstance(init, dict) and algo not in init:
                    raise ConfigError(f"init_from has no entry for {algo}")
                cfg = PPOConfig(algo=algo, seed=int(seed), **{k: convert(k, v) for k, v in merged.items()})
                if not cfg.level_file:
                    raise ConfigError("level_file is missing")
                cfg.run_name = f"{'trial_' if trial else ''}{conf['name']}_{variant}_{algo}_s{seed}"
                if trial:
                    cfg.total_steps = TRIAL_UPDATES * cfg.envs * cfg.rollout
                runs.append(Run(str(variant), cfg, (init[algo] if isinstance(init, dict) else init) or "",
                                TRIAL_GAMES if trial else int(test.get("games", 256)),
                                list(test.get("levels") or [cfg.level_file])))
    names = [r.name for r in runs]
    if len(set(names)) != len(names):
        raise ConfigError("two runs have the same name; check seeds, algos and variants for repeats")
    return runs


def missing_files(run: Run) -> list[str]:
    levels = {run.cfg.level_file, *run.test_levels, *(f for f in run.cfg.rehearse.split(",") if f)}
    need = [ROOT / "levels" / f for f in sorted(levels)] + ([ROOT / run.init_from] if run.init_from else [])
    return [str(p.relative_to(ROOT)) for p in need if not p.exists()]


# ----------------------------------------------------------------------------------------------- one run
def code_version() -> str:
    def git(*a):
        return subprocess.run(["git", *a], cwd=ROOT, capture_output=True).stdout
    diff = git("diff", "HEAD", "--", "marl", "fbwg", "train.py")
    return git("rev-parse", "--short", "HEAD").decode().strip() + \
        ("+" + hashlib.sha1(diff).hexdigest()[:8] if diff else "")


def train_command(run: Run) -> list[str]:
    cmd = [sys.executable, "-u", "train.py"]
    for key, value in asdict(run.cfg).items():
        if value != "":
            # --key=value, so that negative numbers are not taken for options
            cmd.append(f"--{key.replace('_', '-')}={str(value).lower() if isinstance(value, bool) else value}")
    return cmd


def train(run: Run, view: bool) -> None:
    """Train `run`, or continue it. Raises RuntimeError if it does not reach its end."""
    spec_path = run.dir / "experiment.json"
    cmd = train_command(run)
    if run.ckpt.exists():
        old = json.loads(spec_path.read_text()) if spec_path.exists() else None
        if old != run.spec():
            raise RuntimeError(f"{run.name} already exists with other settings or another version of the level. "
                               f"Change 'name' in the settings file, or delete runs/{run.name} and "
                               f"checkpoints/{run.name}")
        cmd += ["--resume", str(run.ckpt)]
        print("  continuing from its last checkpoint", flush=True)
    else:
        run.dir.mkdir(parents=True, exist_ok=True)
        (run.dir / "log.csv").unlink(missing_ok=True)  # stopped before its first checkpoint: starts over
        if run.init_from:
            cmd += ["--init-from", str(ROOT / run.init_from)]
    if not view:
        cmd.append("--no-view")
    spec_path.write_text(json.dumps(run.spec(), indent=1))
    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    # the courses slowed down when GPU memory filled up; this fixed it (memory handling only)
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "garbage_collection_threshold:0.6")
    last, tail = 0.0, []
    with open(run.dir / "stdout.txt", "a", encoding="utf-8") as out:
        out.write(f"### {time.strftime('%Y-%m-%d %H:%M')} code {code_version()}: {' '.join(cmd)}\n")
        with subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              encoding="utf-8", errors="replace") as p:
            for line in p.stdout:
                out.write(line)
                out.flush()
                tail = (tail + [line.rstrip()])[-15:]
                if line.startswith("it ") and time.time() - last > 60:  # progress, once a minute
                    last = time.time()
                    print("  " + line.rstrip(), flush=True)
    if p.returncode or not run.ckpt.exists():
        raise RuntimeError(f"training crashed (exit code {p.returncode}); end of runs/{run.name}/stdout.txt:\n    "
                           + "\n    ".join(tail))


def learning_curve(run: Run) -> list[dict]:
    """log.csv without the updates that were done twice because a run went back to its last checkpoint."""
    rows: list[dict] = []
    with open(run.dir / "log.csv", newline="") as f:
        for row in csv.DictReader(f):
            while rows and int(rows[-1]["env_steps"]) >= int(row["env_steps"]):
                rows.pop()
            rows.append(row)
    return rows


def steps_to(rows: list[dict], rate: float = 0.9) -> int | str:
    """Training steps until the real-start win rate, averaged over 5 updates, reaches `rate` ("" = never)."""
    recent: list[float] = []
    for row in rows:
        win = float(row["win_rate_full"])
        if not math.isnan(win):
            recent = (recent + [win])[-5:]
        if len(recent) == 5 and sum(recent) / 5 >= rate:
            return int(row["env_steps"])
    return ""


def test(run: Run) -> dict:
    """Full games from the real start, sampled and greedy, like the courses' final test."""
    import torch

    from marl.ppo import build, evaluate, load_weights, pick_device
    ck = torch.load(run.ckpt, map_location="cpu", weights_only=False)
    stopped_early = run.cfg.stop_at_win > 0 and "PASSED after" in (run.dir / "stdout.txt").read_text(encoding="utf-8")
    if ck["env_steps"] < run.cfg.total_steps and not stopped_early:
        raise RuntimeError(f"stopped after {ck['env_steps']:,} of {run.cfg.total_steps:,} steps (window closed?); "
                           f"run the same command again to continue")
    dev = pick_device(run.cfg.device)
    tests = []
    for file in run.test_levels:
        cfg = PPOConfig(**{**ck["config"], "level_file": file, "rehearse": "", "box_shaping": 0.0})
        level, _, policy = build(cfg, dev, 1)
        load_weights(policy, ck, cfg, policy.static)
        torch.manual_seed(0)  # the same test for every network
        for mode in ("sampled", "greedy"):
            ev = evaluate(policy, level, cfg, dev, run.test_games, greedy=mode == "greedy")
            tests.append({"test_level": file, "mode": mode, "games": run.test_games,
                          "win_rate": round(ev["win_rate"], 4),
                          "steps_per_won_game": "" if math.isnan(ev["win_len"]) else round(ev["win_len"], 1),
                          "death_rate": round(ev["death_rate"], 4)})
            print(f"  TEST {file} {mode}: win {ev['win_rate']:.1%}, won games take {ev['win_len']:.0f} steps, "
                  f"died {ev['death_rate']:.1%}", flush=True)
    if dev.type == "cuda":
        torch.cuda.empty_cache()  # leave the GPU to the next training run
    return {"run": run.name, "variant": run.variant, "algo": run.cfg.algo, "seed": run.cfg.seed,
            "train_steps": int(ck["env_steps"]), "steps_to_90": steps_to(learning_curve(run)),
            "code": code_version(), "tests": tests}


def saved_result(run: Run) -> dict | None:
    """The result of a finished run, if it was made with these settings and this test."""
    result, spec = run.dir / "result.json", run.dir / "experiment.json"
    if not (result.exists() and spec.exists()) or json.loads(spec.read_text()) != run.spec():
        return None
    res = json.loads(result.read_text())
    wanted = [(f, m, run.test_games) for f in run.test_levels for m in ("sampled", "greedy")]
    return res if [(t["test_level"], t["mode"], t["games"]) for t in res["tests"]] == wanted else None


def write_results(path: Path, runs: list[Run]) -> None:
    """One line per run and test, rebuilt from every finished run."""
    rows = []
    for run in runs:
        res = saved_result(run)
        if res:
            base = {k: v for k, v in res.items() if k != "tests"}
            rows += [{**base, **t} for t in res["tests"]]
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


# ---------------------------------------------------------------------------------------------- the queue
def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("config", help="a settings file, or its name in experiments/configs/ (e3 = e3.yaml)")
    p.add_argument("--list", action="store_true", help="show the runs and a time estimate, start nothing")
    p.add_argument("--trial", action="store_true", help="short check of every variant; its results do not count")
    p.add_argument("--only", metavar="TEXT", default="", help="only the runs whose name contains TEXT")
    p.add_argument("--view", action="store_true", help="show the live training window (closing it stops the run)")
    a = p.parse_args()
    path = Path(a.config) if Path(a.config).exists() else CONFIGS / f"{a.config.removesuffix('.yaml')}.yaml"
    try:
        if not path.exists():
            raise ConfigError("no such file")
        conf = yaml.safe_load(path.read_text(encoding="utf-8"))
        if not isinstance(conf, dict):
            raise ConfigError("not a settings file")
        every = expand(conf, a.trial)
    except (ConfigError, yaml.YAMLError) as e:
        print(f"{path}: {e}")
        return 2
    runs = [r for r in every if a.only in r.name]
    if not runs:
        print(f"no run has '{a.only}' in its name")
        return 2
    missing = {}
    for r in runs:
        files = missing_files(r)
        if files:
            missing[r.name] = files
    print(f"{path.name}: {len(runs)} runs, about "
          f"{sum(r.cfg.total_steps / SPEED[r.cfg.algo] for r in runs) / 3600:.1f} h on the GTX 1660 without tests")
    for r in runs:
        state = "done" if saved_result(r) and not a.trial else "started" if r.ckpt.exists() else "to do"
        print(f"  {r.name}: {r.cfg.level_file}, {r.cfg.total_steps:,} steps, {state}"
              + (f"  MISSING {', '.join(missing[r.name])}" if r.name in missing else ""))
    if a.list:
        return 0
    if missing:  # better now than in the middle of the night
        print("files are missing, nothing started (--only leaves runs out)")
        return 2
    csv_path = ROOT / "runs" / f"trial_{conf['name']}_results.csv" if a.trial else \
        ROOT / "results" / "data" / f"{conf['name']}_results.csv"
    failed = []
    for i, run in enumerate(runs, 1):
        if a.trial:  # always a fresh check
            shutil.rmtree(run.dir, ignore_errors=True)
            shutil.rmtree(run.ckpt.parent, ignore_errors=True)
        elif saved_result(run):
            continue
        print(f"[{time.strftime('%Y-%m-%d %H:%M')}] run {i}/{len(runs)}: {run.name}", flush=True)
        try:
            train(run, a.view)
            (run.dir / "result.json").write_text(json.dumps(test(run), indent=1))
        except Exception as e:  # one broken run must not cost the rest of the night
            failed.append(run.name)
            print(f"!!! {run.name}: {e}", flush=True)
        write_results(csv_path, every)
    write_results(csv_path, every)
    print(f"{len(runs) - len(failed)} of {len(runs)} runs finished; results: {csv_path.relative_to(ROOT)}")
    if failed:
        print("not finished: " + ", ".join(failed))
    return 1 if failed else 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\nstopped; run the same command again to continue")
        sys.exit(130)
