"""PPO for two cooperating heroes on the batched grid game.

One implementation covers the three methods of the project (see model.py):
shared PPO, independent PPO (IPPO) and MAPPO. All of them use the same team
reward, the same rollout and the same update; only the networks differ.
"""

from __future__ import annotations

import csv
import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from torch.distributions import Categorical

from fbwg.grid import DYN_CHANNELS, N_ACTIONS, VEC_FEATURES, GridGame, GridLevel, RewardConfig

from .model import MultiAgentPolicy

ROOT = Path(__file__).resolve().parent.parent


@dataclass
class PPOConfig:
    algo: str = "shared"
    level: int = 0
    envs: int = 1024
    rollout: int = 32  # steps per env per update
    total_steps: int = 50_000_000  # env steps (each env step = one action for each hero)
    lr: float = 2.5e-4
    anneal_lr: bool = True
    epochs: int = 4
    minibatch: int = 8192  # hero-observations per gradient step
    gamma: float = 0.99
    lam: float = 0.95
    clip: float = 0.2
    ent_coef: float = 0.01
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    max_steps: int = 500  # episode time limit in grid steps
    shaping: float = 0.05
    hidden: int = 256
    seed: int = 1
    device: str = "auto"
    amp: bool = False  # half precision: slower on GPUs without tensor cores (GTX 16xx)
    save_every: int = 20  # iterations
    run_name: str = ""


def pick_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def build(cfg: PPOConfig, device: torch.device, n_envs: int):
    level = GridLevel.from_index(cfg.level)
    env = GridGame(level, n_envs, device, cfg.max_steps, RewardConfig(shaping=cfg.shaping, gamma=cfg.gamma))
    policy = MultiAgentPolicy(cfg.algo, env.static_obs(), len(DYN_CHANNELS), len(VEC_FEATURES), N_ACTIONS,
                              cfg.hidden).to(device)
    return level, env, policy


def save_checkpoint(path: Path, policy, opt, cfg: PPOConfig, it: int, env_steps: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save({"policy": policy.state_dict(), "opt": opt.state_dict(), "config": asdict(cfg), "iter": it,
                "env_steps": env_steps}, tmp)
    tmp.replace(path)


def load_policy(path: str | Path, device: str = "auto"):
    """Load a checkpoint for watching. Returns (cfg, level, policy)."""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cfg = PPOConfig(**ck["config"])
    dev = pick_device(device)
    level, _, policy = build(cfg, dev, 1)
    policy.load_state_dict(ck["policy"])
    policy.eval()
    return cfg, level, policy


def train(cfg: PPOConfig, view: bool = True, resume: str | None = None, log=print) -> Path:
    torch.manual_seed(cfg.seed)
    torch.backends.cudnn.benchmark = True
    dev = pick_device(cfg.device)
    amp = cfg.amp and dev.type == "cuda"
    level, env, policy = build(cfg, dev, cfg.envs)
    opt = torch.optim.Adam(policy.parameters(), lr=cfg.lr, eps=1e-5)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    it, env_steps = 0, 0
    if resume:
        ck = torch.load(resume, map_location=dev, weights_only=False)
        policy.load_state_dict(ck["policy"])
        opt.load_state_dict(ck["opt"])
        it, env_steps = ck["iter"], ck["env_steps"]
        log(f"resumed from {resume} at iteration {it}, {env_steps:,} env steps")

    name = cfg.run_name or f"{cfg.algo}_level{cfg.level + 1}_{time.strftime('%Y%m%d-%H%M%S')}"
    run_dir = ROOT / "runs" / name
    ckpt = ROOT / "checkpoints" / name / "latest.pt"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2))
    log_f = open(run_dir / "log.csv", "a", newline="")
    writer = None

    viewer = None
    if view:
        from .live import LiveView

        viewer = LiveView(level, policy, dev, cfg.max_steps, f"{cfg.algo} PPO - level {cfg.level + 1}", env)

    T, N = cfg.rollout, cfg.envs
    H, W = env.H, env.W
    Cd, D = len(DYN_CHANNELS), len(VEC_FEATURES)
    b_maps = torch.zeros(T, N, 2, Cd, H, W, dtype=torch.uint8, device=dev)
    b_vec = torch.zeros(T, N, 2, D, device=dev)
    b_act = torch.zeros(T, N, 2, dtype=torch.long, device=dev)
    b_logp = torch.zeros(T, N, 2, device=dev)
    b_val = torch.zeros(T, N, 2, device=dev)
    b_rew = torch.zeros(T, N, device=dev)
    b_done = torch.zeros(T, N, device=dev)
    keys = ["won", "died_pink", "died_dude", "timeout"]
    episodes_total = 0
    t_start = time.perf_counter()
    maps, vec = env.obs()
    log(f"training {cfg.algo} on level {cfg.level + 1}: {N} envs x {T} steps per update, device {dev}, "
        f"{sum(p.numel() for p in policy.parameters()):,} parameters")
    log(f"logs: {run_dir}   checkpoint: {ckpt}")

    def wait_if_paused():
        while viewer is not None and viewer.paused and not viewer.stop:
            viewer.tick()
            time.sleep(0.01)

    while env_steps < cfg.total_steps:
        it += 1
        t_iter = time.perf_counter()
        if cfg.anneal_lr:
            for g in opt.param_groups:
                g["lr"] = cfg.lr * max(0.05, 1.0 - env_steps / cfg.total_steps)
        # ---------------------------------------------------------- rollout
        acc = {k: torch.zeros((), device=dev) for k in keys + ["ret", "len", "gems", "n"]}
        policy.eval()
        for t in range(T):
            with torch.no_grad(), torch.autocast("cuda", enabled=amp):
                a, logp, val = policy.act_env(maps, vec)
            b_maps[t], b_vec[t], b_act[t], b_logp[t], b_val[t] = maps, vec, a, logp, val
            r, d, info = env.step(a)
            b_rew[t], b_done[t] = r, d.float()
            df = d.float()
            acc["n"] += df.sum()
            for k in keys:
                acc[k] += (info[k].float() * df).sum()
            acc["ret"] += (info["ep_return"] * df).sum()
            acc["len"] += (info["ep_len"].float() * df).sum()
            acc["gems"] += (info["ep_gems"].float() * df).sum()
            maps, vec = env.obs()
            if viewer is not None:
                viewer.tick()
                wait_if_paused()
        env_steps += T * N
        with torch.no_grad(), torch.autocast("cuda", enabled=amp):
            _, _, last_val = policy.act_env(maps, vec)
        # ------------------------------------------------------------- GAE
        adv = torch.zeros_like(b_val)
        gae = torch.zeros(N, 2, device=dev)
        for t in reversed(range(T)):
            nextv = last_val if t == T - 1 else b_val[t + 1]
            nonterm = (1.0 - b_done[t])[:, None]
            delta = b_rew[t][:, None] + cfg.gamma * nextv * nonterm - b_val[t]
            gae = delta + cfg.gamma * cfg.lam * nonterm * gae
            adv[t] = gae
        ret = adv + b_val
        # ---------------------------------------------------------- update
        policy.train()
        B = T * N * 2
        f_maps = b_maps.view(T * N, 2, Cd, H, W)
        f_vec = b_vec.view(T * N, 2, D)
        f_act, f_logp = b_act.view(-1), b_logp.view(-1)
        f_adv, f_ret = adv.view(-1), ret.view(-1)
        stats = {"pg_loss": 0.0, "v_loss": 0.0, "entropy": 0.0, "approx_kl": 0.0, "clipfrac": 0.0}
        n_mb = 0
        for _ in range(cfg.epochs):
            perm = torch.randperm(B, device=dev)
            for s0 in range(0, B, cfg.minibatch):
                i = perm[s0:s0 + cfg.minibatch]
                tn, h = i // 2, i % 2
                with torch.autocast("cuda", enabled=amp):
                    logits, value = policy(f_maps[tn, h], f_vec[tn, h], h, f_maps[tn, 1 - h], f_vec[tn, 1 - h])
                dist = Categorical(logits=logits.float())
                newlogp = dist.log_prob(f_act[i])
                entropy = dist.entropy().mean()
                logratio = newlogp - f_logp[i]
                ratio = logratio.exp()
                a = f_adv[i]
                a = (a - a.mean()) / (a.std() + 1e-8)
                pg = torch.max(-a * ratio, -a * ratio.clamp(1 - cfg.clip, 1 + cfg.clip)).mean()
                vloss = 0.5 * (value.float() - f_ret[i]).pow(2).mean()
                loss = pg + cfg.vf_coef * vloss - cfg.ent_coef * entropy
                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(policy.parameters(), cfg.max_grad_norm)
                scaler.step(opt)
                scaler.update()
                with torch.no_grad():
                    stats["pg_loss"] += float(pg)
                    stats["v_loss"] += float(vloss)
                    stats["entropy"] += float(entropy)
                    stats["approx_kl"] += float(((ratio - 1) - logratio).mean())
                    stats["clipfrac"] += float(((ratio - 1).abs() > cfg.clip).float().mean())
                n_mb += 1
                if viewer is not None:
                    viewer.tick()
                    wait_if_paused()
        for k in stats:
            stats[k] /= max(1, n_mb)
        # ----------------------------------------------------------- stats
        n = float(acc["n"])
        episodes_total += int(n)
        nan = float("nan")
        elapsed = time.perf_counter() - t_start
        row = {
            "iter": it,
            "env_steps": env_steps,
            "elapsed": elapsed,
            "sps": T * N / (time.perf_counter() - t_iter),
            "episodes": int(n),
            "episodes_total": episodes_total,
            "win_rate": float(acc["won"]) / n if n else nan,
            "pink_death_rate": float(acc["died_pink"]) / n if n else nan,
            "dude_death_rate": float(acc["died_dude"]) / n if n else nan,
            "timeout_rate": float(acc["timeout"]) / n if n else nan,
            "mean_return": float(acc["ret"]) / n if n else nan,
            "mean_len": float(acc["len"]) / n if n else nan,
            "mean_gems": float(acc["gems"]) / n if n else nan,
            "lr": opt.param_groups[0]["lr"],
            **stats,
        }
        if writer is None:
            writer = csv.DictWriter(log_f, fieldnames=list(row))
            if log_f.tell() == 0:
                writer.writeheader()
        writer.writerow(row)
        log_f.flush()
        if viewer is not None:
            viewer.add_iteration(row)
        if it % 5 == 0 or it == 1 or viewer is None:
            wr = "-" if math.isnan(row["win_rate"]) else f"{row['win_rate']:.1%}"
            log(f"it {it:5d}  steps {env_steps:>11,}  {row['sps']:>7,.0f}/s  win {wr:>6}  "
                f"return {row['mean_return']:7.2f}  len {row['mean_len']:5.0f}  ent {row['entropy']:.2f}")
        stop = viewer is not None and viewer.stop
        if it % cfg.save_every == 0 or stop or (viewer is not None and viewer.save_now):
            save_checkpoint(ckpt, policy, opt, cfg, it, env_steps)
            if viewer is not None and viewer.save_now:
                viewer.save_now = False
                log(f"saved {ckpt}")
        if stop:
            break
    save_checkpoint(ckpt, policy, opt, cfg, it, env_steps)
    log_f.close()
    log(f"done: {env_steps:,} env steps in {time.perf_counter() - t_start:.0f}s; checkpoint {ckpt}")
    return ckpt


def watch(path: str, device: str = "auto") -> None:
    """Show a trained policy playing (no training)."""
    from .live import LiveView

    cfg, level, policy = load_policy(path, device)
    viewer = LiveView(level, policy, next(policy.parameters()).device, cfg.max_steps,
                      f"{cfg.algo} PPO - level {cfg.level + 1} (watching {Path(path).parent.name})")
    viewer.status = {"iter": None}
    while not viewer.stop:
        viewer.tick()
        time.sleep(0.002)
