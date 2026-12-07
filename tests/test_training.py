"""Checks of the training code: python tests/test_training.py"""

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from marl.ppo import PPOConfig, build, load_weights  # noqa: E402


def test_init_from_another_level_keeps_the_new_layout():
    # A network trained on level 1, loaded for training on level 2 (the next
    # "lesson"), must use level 2's walls and doors, not level 1's.
    dev = torch.device("cpu")
    cfg1, cfg2 = PPOConfig(level=0), PPOConfig(level=1)
    _, env1, pol1 = build(cfg1, dev, 1)
    _, env2, pol2 = build(cfg2, dev, 1)
    with torch.no_grad():
        for p in pol1.parameters():
            p.add_(0.5)  # make the "trained" weights recognisable
    ck = {"policy": pol1.state_dict(), "config": vars(cfg1)}
    load_weights(pol2, ck, cfg2, env2.static_obs())
    assert torch.equal(pol2.static[0], env2.static_obs())
    assert not torch.equal(pol2.static[0], env1.static_obs())
    w1 = dict(pol1.named_parameters())
    for name, p in pol2.named_parameters():
        assert torch.equal(p, w1[name]), name  # the learned weights did come over


def test_init_from_refuses_a_different_method():
    dev = torch.device("cpu")
    _, _, pol = build(PPOConfig(algo="shared"), dev, 1)
    cfg_ippo = PPOConfig(algo="ippo")
    _, env, pol_ippo = build(cfg_ippo, dev, 1)
    try:
        load_weights(pol_ippo, {"policy": pol.state_dict(), "config": vars(PPOConfig(algo="shared"))},
                     cfg_ippo, env.static_obs())
    except ValueError:
        return
    raise AssertionError("loading a shared-PPO network into IPPO should fail")


def test_network_from_before_new_inputs_still_loads_and_acts_the_same():
    from fbwg.grid import N_BASE_VEC, N_LOOK_VEC
    dev = torch.device("cpu")
    cfg = PPOConfig(level_file="tut1_walk.txt")
    _, env, pol = build(cfg, dev, 4)
    sd = pol.state_dict()
    # shrink every first fc layer to the old width, as a checkpoint from before the gem inputs has it
    from fbwg.grid import VEC_FEATURES
    extra = len(VEC_FEATURES) - (N_BASE_VEC + N_LOOK_VEC)
    old = {k: (t[:, :-extra].clone() if k.endswith("fc.0.weight") else t) for k, t in sd.items()}
    _, env2, pol2 = build(cfg, dev, 4)
    load_weights(pol2, {"policy": old, "config": vars(cfg)}, cfg, env2.static_obs())
    w = pol2.state_dict()
    for k in sd:
        if k.endswith("fc.0.weight"):
            assert torch.equal(w[k][:, :-extra], old[k]) and not w[k][:, -extra:].any()


def test_rehearsal_games_use_their_own_level_layout():
    from marl.ppo import MultiGame
    dev = torch.device("cpu")
    cfg = PPOConfig(level_file="tut2_jumps.txt", rehearse="tut0a_doors_middle.txt,tut1_walk.txt", rehearse_share=0.5)
    level, env, pol = build(cfg, dev, 16)
    assert isinstance(env, MultiGame) and env.n == 16 and env.games[0].n == 8
    assert pol.static.shape[0] == 3  # lesson + 2 rehearsed levels
    for k, g in enumerate(env.games):
        assert torch.equal(pol.static[k], g.static_obs())
    maps, vec = env.obs()
    a, _, _ = pol.act_env(maps, vec, lvl=env.level_ids)
    r, d, info = env.step(a)
    assert r.shape == (16,) and bool((info["start_idx"][env.level_ids > 0] == -3).all())
    # level index changes what the network sees: same observation, other layout -> other output
    lg0, _ = pol(maps[:1, 0], vec[:1, 0], torch.tensor([0]), lvl=torch.tensor([0]))
    lg2, _ = pol(maps[:1, 0], vec[:1, 0], torch.tensor([0]), lvl=torch.tensor([2]))
    assert not torch.allclose(lg0, lg2)


def test_every_rehearsed_lesson_gets_games():
    """512 games over 28 lessons: chunk() made 27 groups and dropped the last lesson; the live window
    (which builds all 28) then crashed on the size mismatch."""
    files = sorted(p.name for p in (Path(__file__).resolve().parent.parent / "levels").glob("tut*.txt"))
    files = [f for f in files if f != "tut2_jumps.txt"][:28]
    cfg = PPOConfig(level_file="tut2_jumps.txt", rehearse=",".join(files), rehearse_share=0.5)
    _, env, pol = build(cfg, torch.device("cpu"), 1024)
    _, _, viewer_pol = build(cfg, torch.device("cpu"), 1)
    assert len(env.games) == 29 and all(g.n > 0 for g in env.games) and env.n == 1024
    assert pol.static.shape == viewer_pol.static.shape


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
