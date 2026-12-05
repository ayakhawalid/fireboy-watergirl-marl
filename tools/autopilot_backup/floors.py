"""Random starts + moved doors on a 3-floor map: per hero, start floor -> door floor -> reached."""
import sys, torch, collections; sys.path.insert(0, ".")
from marl.ppo import load_policy
from fbwg.grid import GridGame
ck, lvl = sys.argv[1], sys.argv[2]
cfg, level, policy = load_policy(ck, "cpu", lvl)
def floor(r):
    return {23: "bottom", 22: "bottom", 19: "A", 18: "A", 15: "B", 14: "B", 11: "C", 10: "C"}.get(int(r), f"row{int(r)}")
n = 512
env = GridGame(level, n, "cpu", 500, auto_reset=False); env.random_start, env.random_door = 1.0, 1.0; env.reset()
start = env.pos.clone(); door = env.door.clone()
done = torch.zeros(n, dtype=torch.bool); won = torch.zeros_like(done)
with torch.no_grad():
    while not bool(done.all()):
        m, v = env.obs(); a, _, _ = policy.act_env(m, v); _, d, info = env.step(a)
        won |= d & ~done & info["won"]; done |= d
stats = collections.defaultdict(lambda: [0, 0])
for i in range(n):
    for h in (0, 1):
        key = (floor(start[i, h, 0]), floor(door[i, h, 0]))
        stats[key][0] += 1; stats[key][1] += int(env.at_door[i, h])
print(f"{ck} on {lvl}: games won {won.float().mean():.0%}")
for key in sorted(stats):
    tot, ok = stats[key]
    print(f"  {key[0]:>6s} -> {key[1]:<6s}: {ok / tot:4.0%}  ({tot})")
