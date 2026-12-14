"""Checks of experiments/run.py (settings files, no training): python tests/test_experiments.py"""

import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

from run import CONFIGS, ConfigError, expand, steps_to, train_command  # noqa: E402

BASE = """
name: x
seeds: [1, 2]
algos: [shared, ippo]
init_from: {shared: a.pt, ippo: b.pt}
settings: {level_file: 01.txt, total_steps: 4e6, lr: 1e-4}
variants: {low: {clip: 0.1}, only_mappo: {algo: mappo, init_from: c.pt, curriculum: false}}
"""


def fails(text: str, word: str) -> None:
    try:
        expand(yaml.safe_load(text))
    except ConfigError as e:
        assert word in str(e), e
        return
    raise AssertionError(f"should be refused: {word}")


def test_runs_and_values():
    runs = expand(yaml.safe_load(BASE))
    assert [r.name for r in runs] == ["x_low_shared_s1", "x_low_ippo_s1", "x_only_mappo_mappo_s1",
                                      "x_low_shared_s2", "x_low_ippo_s2", "x_only_mappo_mappo_s2"]
    assert [r.init_from for r in runs[:3]] == ["a.pt", "b.pt", "c.pt"]
    cfg = runs[0].cfg
    assert cfg.lr == 1e-4 and cfg.total_steps == 4_000_000 and isinstance(cfg.total_steps, int) and cfg.clip == 0.1
    assert cfg.curriculum is True and runs[2].cfg.curriculum is False
    assert runs[0].test_levels == ["01.txt"] and runs[3].cfg.seed == 2


def test_mistakes_are_refused():
    fails(BASE.replace("lr:", "learning_rate:"), "learning_rate")
    fails(BASE.replace("1e-4", "fast"), "lr")
    fails(BASE.replace("ippo: b.pt", "mappo: b.pt"), "ippo")
    fails(BASE.replace("[1, 2]", "[1, 1]"), "same name")
    fails(BASE.replace("curriculum: false", "curriculum: 0"), "curriculum")
    fails(BASE + "sedes: [1]\n", "sedes")


def test_train_py_understands_every_setting():
    """train.py must end up with exactly the settings of the run."""
    from unittest import mock

    import train
    for run in expand(yaml.safe_load(BASE)):
        with mock.patch.object(sys, "argv", train_command(run)[2:]), mock.patch.object(train, "train") as started:
            train.main()
        assert started.call_args.args[0] == run.cfg


def test_every_settings_file_in_configs_is_valid():
    for path in CONFIGS.glob("*.yaml"):
        assert expand(yaml.safe_load(path.read_text(encoding="utf-8"))), path


def test_steps_to_90():
    rows = [{"env_steps": str(k), "win_rate_full": w} for k, w in
            enumerate(["nan", "0.0", "1", "1", "1", "1", "1", "1"])]
    assert steps_to(rows) == 6
    assert steps_to(rows[:5]) == ""


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
