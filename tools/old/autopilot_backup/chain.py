import sys, torch; sys.path.insert(0, ".")
from marl.ppo import load_policy
from fbwg.grid import GridGame, RewardConfig
ck = sys.argv[1]; lvl = sys.argv[2] if len(sys.argv) > 2 else ""
cfg, level, policy = load_policy(ck, "cpu", lvl)
n = 128
env = GridGame(level, n, "cpu", 500, RewardConfig(board=1.0), auto_reset=False)
done = torch.zeros(n, dtype=torch.bool); won = torch.zeros_like(done)
pressed_t = torch.full((n,), -1); held = torch.zeros(n, 2)
with torch.no_grad():
    for t in range(500):
        m, v = env.obs(); a, _, _ = policy.act_env(m, v); _, d, info = env.step(a)
        on_btn = env.sw_idx[env.pos[..., 0], env.pos[..., 1]] > 0
        held += (on_btn & ~done[:, None]).float()
        first = (env.sw_on[:, 1:].any(1)) & (pressed_t < 0); pressed_t[first] = t
        won |= d & ~done & info["won"]; done |= d
        if bool(done.all()): break
pr = env.sw_used[:, 1:].any(1).float().mean()
bo = env.boarded.any(1).any(1).float().mean()  # someone stood on the moved elevator
bo_p = env.boarded[:, :, 0].any(1).float().mean(); bo_d = env.boarded[:, :, 1].any(1).float().mean()
ri = env.rode.any(1).any(1).float().mean()
print(f"{ck} on {lvl or cfg.level_file}: a button pressed {pr:.0%} (median first press at step {pressed_t[pressed_t >= 0].median().item() if (pressed_t >= 0).any() else '-'}), "
      f"avg steps on a button Pink {held[:, 0].mean():.0f} Dude {held[:, 1].mean():.0f}; boarded a moved elevator {bo:.0%} (Pink {bo_p:.0%}, Dude {bo_d:.0%}); "
      f"carried up {ri:.0%}; won {won.float().mean():.0%}")
