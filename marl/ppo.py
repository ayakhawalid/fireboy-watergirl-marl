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
    level_file: str = ""  # a file in levels/ (e.g. "tut1_walk.txt"); used instead of `level` when given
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
    # Exploration bonus. 0.02 kept the choices almost random (entropy ~1.7 of 1.79), so the agents could
    # never hold still on a button for the 16 steps the solution needs; the curriculum explores instead.
    ent_coef: float = 0.01  # between 0.02 (too random) and 0.005 (froze on the spot)
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    max_steps: int = 500  # episode time limit in grid steps
    # Pull toward the doors. Its distance ignores gravity (as if heroes could fly), so a strong pull
    # makes agents hug walls below their door; 0.2 did exactly that, so it is kept weak and the
    # reverse curriculum does the guiding.
    # Off: it paid each hero for nearing its OWN door, which pays the hero holding a button for its
    # partner to walk away (and its gravity-free distance made agents hug walls).
    shaping: float = 0.0
    # Was +2 (the game's default) for entering your own door: on the elevator lesson Dude rode up and
    # walked straight into his door for the +2, leaving Pink stranded. Only the team win pays now.
    door_reward: float = 0.0
    ride_reward: float = 2.0
    board_reward: float = 1.0
    box_shaping: float = 0.0  # pull boxes towards where the level's solution puts them (see RewardConfig)  # first time a hero gets onto a moved elevator (e.g. one the partner holds down)  # first time each moving platform carries a hero in a game: a successful handoff
    first_use_reward: float = 0.0  # was +1 per first touch of a button/lever: taught "tap and leave"
    gem_reward: float = 0.0  # was +0.5: detours that do not help to win (gems are still counted)
    death_penalty: float = -1.0  # dying already costs the win; a big penalty taught "never move near fire"
    collect_gems: bool = False  # gem lessons: the curriculum solution and the pass test include all gems
    pass_gems: float = 0.9  # ... the test's games must collect this share of the gems on average
    # Rehearsal: earlier lessons (level files, comma-separated) played in rehearse_share of the training
    # games, so the network keeps them while it learns this one. Training one level at a time made it
    # lose skills the new level did not use (no jumping after the flat lesson 1).
    rehearse: str = ""
    rehearse_share: float = 0.25
    random_start: float = 0.3  # share of games that start the heroes at random spots (see GridGame.random_start)
    # ... and the share of THOSE whose doors also move. With fixed doors, random starts only taught
    # "the door is at column 10" (lesson 0a); the next lesson's doors elsewhere were ignored.
    random_door: float = 0.5
    explore_bonus: float = 0.1  # count-based bonus for entering a tile for the first time in a game
    # Time pressure. With only -0.001 per step, a 40-step walk done in 350 random steps lost almost
    # nothing, so lesson 1 "passed" with a policy that wandered. Dying is charged these costs for
    # every step left, so it never pays to die early.
    step_penalty: float = -0.005  # every step of the game
    idle_penalty: float = -0.005  # each hero that did not move (holding a button is free)
    reverse_penalty: float = -0.02  # each hero that walks left within reverse_window steps of walking right (or vice versa)
    reverse_window: int = 8
    jump_penalty: float = -0.03  # each jump started; useless jumps (e.g. next to the door) cost something
    curriculum: bool = True  # reverse curriculum: start games along a known solution, from the end backwards
    curriculum_start: int = 10  # games first start at most this many steps before the end
    curriculum_grow: int = 10  # ... and this much further back each time they succeed
    curriculum_threshold: float = 0.6  # smoothed success rate (of curriculum games) needed to move further back
    curriculum_drop: float = 0.2  # ... and below which the start moves forward again
    curriculum_patience: int = 3  # updates the rate must hold before the start moves
    curriculum_p_full: float = 0.2  # share of games that always start from the real level start
    desync: bool = True  # random start times, so the games do not all end at the same moment
    stop_at_win: float = 0.0  # stop early once a test from the real start reaches this win rate (0 = off)
    pass_len_ratio: float = 2.0
    # ... and (if > 0) a second test where every game starts at random spots with moved doors must
    # reach this win rate. The real start alone can be passed by memorising one route.
    pass_random: float = 0.0  # ... and the won games are at most this many times the shortest solution
    eval_games: int = 256  # games in that test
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


def level_name(cfg: PPOConfig) -> str:
    return cfg.level_file[:-4] if cfg.level_file else f"level {cfg.level + 1}"


def _load_level(file: str, index: int = 0) -> GridLevel:
    if file:
        from fbwg.config import LEVELS_DIR
        from fbwg.level import load_level

        return GridLevel.from_grid(load_level(LEVELS_DIR / file))
    return GridLevel.from_index(index)


def rehearsal_files(cfg: PPOConfig) -> list[str]:
    return [f for f in cfg.rehearse.split(",") if f and f != cfg.level_file]


class MultiGame:
    """Several GridGames (the lesson first, then the rehearsed ones) behind the GridGame interface
    the training loop uses. level_ids says which level each game is (index into policy.static)."""

    def __init__(self, games: list):
        self.games = games
        self.n = sum(g.n for g in games)
        self.H, self.W = games[0].H, games[0].W
        self.dev = games[0].dev
        self.level_ids = torch.cat([torch.full((g.n,), k, dtype=torch.long, device=self.dev)
                                    for k, g in enumerate(games)])
        self.cuts = [g.n for g in games]

    def static_obs(self):
        return torch.stack([g.static_obs() for g in self.games])

    def reset(self):
        for g in self.games:
            g.reset()

    def desync(self, max_steps: int):
        for g in self.games:
            g.t[:] = torch.randint(0, max_steps, (g.n,), device=self.dev)

    def obs(self):
        parts = [g.obs() for g in self.games]
        return torch.cat([m for m, _ in parts]), torch.cat([v for _, v in parts])

    def step(self, actions):
        outs = [g.step(a) for g, a in zip(self.games, actions.split(self.cuts))]
        info = {k: torch.cat([o[2][k] for o in outs]) for k in outs[0][2]}
        info["start_idx"] = torch.where(self.level_ids > 0, torch.full_like(info["start_idx"], -3),
                                        info["start_idx"])
        return torch.cat([o[0] for o in outs]), torch.cat([o[1] for o in outs]), info


def build(cfg: PPOConfig, device: torch.device, n_envs: int):
    """Returns (the lesson's level, the games, the policy). With cfg.rehearse, the games are a MultiGame
    (lesson first) and the policy holds every level's layout; level 0 is always the lesson."""
    level = _load_level(cfg.level_file, cfg.level)
    rw = RewardConfig(shaping=cfg.shaping, gamma=cfg.gamma, death=cfg.death_penalty, ride=cfg.ride_reward,
                      door=cfg.door_reward, board=cfg.board_reward, first_use=cfg.first_use_reward,
                      gem=cfg.gem_reward, explore=cfg.explore_bonus, step=cfg.step_penalty, idle=cfg.idle_penalty,
                      reverse=cfg.reverse_penalty, reverse_window=cfg.reverse_window, jump=cfg.jump_penalty,
                      box_shaping=cfg.box_shaping)
    extra = [_load_level(f) for f in rehearsal_files(cfg)]
    if extra and n_envs >= 4 * (len(extra) + 1):
        n_main = max(1, round(n_envs * (1 - cfg.rehearse_share)))
        # tensor_split gives exactly len(extra) parts (chunk() can give fewer and silently drop the last
        # lessons: 512 games over 28 lessons came out as 27 groups)
        sizes = [n_main] + [len(c) for c in torch.arange(n_envs - n_main).tensor_split(len(extra))]
        games = [GridGame(lv, n, device, cfg.max_steps, rw) for lv, n in zip([level] + extra, sizes)]
        games[0].random_start, games[0].random_door = cfg.random_start, cfg.random_door
        for g in games[1:]:
            # rehearsed lessons keep the usual amount of random starts / moved doors: a lesson that
            # randomises heavily (e.g. the multi-floor ones) should not change the old lessons' task
            g.random_start, g.random_door = min(cfg.random_start, 0.3), min(cfg.random_door, 0.5)
        env = MultiGame(games)
        static = env.static_obs()
    else:
        env = GridGame(level, n_envs, device, cfg.max_steps, rw)
        env.random_start = cfg.random_start
        env.random_door = cfg.random_door
        static = torch.stack([env.static_obs()]
                             + [GridGame(lv, 1, device, cfg.max_steps).static_obs() for lv in extra])
    if cfg.box_shaping and n_envs > 1:
        for g in (env.games if isinstance(env, MultiGame) else [env]):
            set_box_target(g)
    policy = MultiAgentPolicy(cfg.algo, static, len(DYN_CHANNELS), len(VEC_FEATURES), N_ACTIONS,
                              cfg.hidden).to(device)
    return level, env, policy


def set_box_target(game: GridGame) -> None:
    """Box target = where the level's (cached) solver solution leaves each box."""
    if not game.level.boxes:
        return
    from .curriculum import solution_for, solution_states

    acts = solution_for(game.level, log=lambda *a: None)
    game.box_target = solution_states(game.level, acts, game.dev)["box"][-1].clone()


def save_checkpoint(path: Path, policy, opt, cfg: PPOConfig, it: int, env_steps: int, extra=None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save({"policy": policy.state_dict(), "opt": opt.state_dict(), "config": asdict(cfg), "iter": it,
                "env_steps": env_steps, **(extra or {})}, tmp)
    tmp.replace(path)


def load_policy(path: str | Path, device: str = "auto", level_file: str = ""):
    """Load a checkpoint for watching. Returns (cfg, level, policy). With
    `level_file`, the network plays that level instead of the one it trained on."""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cfg = PPOConfig(**ck["config"])
    if level_file:
        cfg.level_file = level_file
    dev = pick_device(device)
    level, env, policy = build(cfg, dev, 1)
    load_weights(policy, ck, cfg, policy.static)
    policy.eval()
    return cfg, level, policy


@torch.no_grad()
def evaluate(policy, level: GridLevel, cfg: PPOConfig, device: torch.device, n: int = 256,
             greedy: bool = False, random_start: float = 0.0, random_door: float = 0.0) -> dict:
    """Play n complete games from the real level start (no curriculum), or with
    random_start / random_door from random spots and with moved doors, and report
    how they ended. Every game runs to its end, so slow games count too."""
    env = GridGame(level, n, device, cfg.max_steps, auto_reset=False)
    if random_start:
        env.random_start, env.random_door = random_start, random_door
        env.reset()
    was_training = policy.training
    policy.eval()
    done = torch.zeros(n, dtype=torch.bool, device=device)
    won = torch.zeros_like(done)
    died = torch.zeros_like(done)
    length = torch.zeros(n, dtype=torch.long, device=device)
    gems = torch.zeros(n, dtype=torch.long, device=device)
    while not bool(done.all()):
        maps, vec = env.obs()
        a, _, _ = policy.act_env(maps, vec, greedy=greedy)
        _, d, info = env.step(a)
        new = d & ~done
        won |= new & info["won"]
        died |= new & (info["died_pink"] | info["died_dude"])
        length = torch.where(new, info["ep_len"], length)
        gems = torch.where(new, info["ep_gems"], gems)
        done |= d
    policy.train(was_training)
    wl = length[won].float()
    return {"win_rate": float(won.float().mean()), "death_rate": float(died.float().mean()),
            "win_len": float(wl.mean()) if wl.numel() else float("nan"),
            "mean_len": float(length.float().mean()),
            "gem_share": float(gems.float().mean()) / len(level.crystals) if level.crystals else float("nan")}


def shortest_solution(level: GridLevel, device, gems: bool = False) -> int | None:
    """Steps of the shortest game with both heroes moving at once. The curriculum's
    solution moves one hero at a time, so it counts both walks (40 instead of 21 on
    lesson 1) and would make a slow game look fast. Falls back to it for big levels."""
    from fbwg.solver import solve

    from .curriculum import solution_for

    res = solve(level, str(device), chunk=2048, max_states=5_000_000, log=None, both=True, gems=gems)
    if res["solvable"]:
        return res["steps"]
    acts = solution_for(level, log=lambda *a: None, gems=gems)
    return len(acts) if acts else None


def load_weights(policy, ck: dict, cfg: PPOConfig, static_obs: torch.Tensor) -> None:
    """Load a checkpoint's network into `policy`, keeping the CURRENT level's
    layout. The level layout (walls, fires, doors) is stored in the network as
    `static`; a checkpoint from another level would otherwise bring its old
    layout along and the agents would see the wrong level."""
    old = ck["config"]
    if old["algo"] != cfg.algo or old["hidden"] != cfg.hidden:
        raise ValueError(f"checkpoint is {old['algo']} with hidden={old['hidden']}, "
                         f"but this run is {cfg.algo} with hidden={cfg.hidden}")
    state = ck["policy"]
    own = policy.state_dict()
    for name, old in list(state.items()):
        new = own.get(name)
        if new is not None and old.dim() == 2 and new.dim() == 2 and old.shape[0] == new.shape[0]                 and old.shape[1] < new.shape[1]:
            # a network from before new inputs were added at the END of the input vector: keep its
            # weights and give the new inputs zero weight, so it behaves exactly as before at first
            grown = torch.zeros_like(new)
            grown[:, :old.shape[1]] = old
            state = {**state, name: grown}
    # the level layouts always come from THIS run's levels, never from the checkpoint
    static_obs = static_obs.clone()
    state = {**state, "static": own["static"]}
    policy.load_state_dict(state)
    if static_obs.dim() == 4:
        static_obs = static_obs[None]
    policy.static.copy_(static_obs)


def train(cfg: PPOConfig, view: bool = True, resume: str | None = None, log=print,
          init_from: str | None = None) -> Path:
    """resume: continue the same run (counters, optimizer, curriculum).
    init_from: start a new run (e.g. the next tutorial lesson) from a trained
    network, with fresh counters and optimizer."""
    torch.manual_seed(cfg.seed)
    torch.backends.cudnn.benchmark = True
    dev = pick_device(cfg.device)
    amp = cfg.amp and dev.type == "cuda"
    level, env, policy = build(cfg, dev, cfg.envs)
    main = env.games[0] if isinstance(env, MultiGame) else env  # the lesson's own games
    lvl_ids = env.level_ids if isinstance(env, MultiGame) else None
    if lvl_ids is not None:
        log(f"rehearsal: {len(env.games) - 1} earlier lessons in {env.n - main.n} of {env.n} games: "
            + ", ".join(rehearsal_files(cfg)))
    opt = torch.optim.Adam(policy.parameters(), lr=cfg.lr, eps=1e-5)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    it, env_steps = 0, 0
    cur = None
    if cfg.curriculum:
        from .curriculum import ReverseCurriculum, solution_for, solution_states

        actions = solution_for(level, log=log, gems=cfg.collect_gems)
        main.start_bank = solution_states(level, actions, dev)
        cur = ReverseCurriculum(len(actions) + 1, cfg.curriculum_start, cfg.curriculum_grow,
                                cfg.curriculum_threshold, cfg.curriculum_p_full, dev,
                                drop=cfg.curriculum_drop, patience=cfg.curriculum_patience)
        main.start_sampler = cur.sample
        log(f"reverse curriculum: solution of {len(actions)} steps; games start up to {cur.window} steps before the end")
    if resume:
        ck = torch.load(resume, map_location=dev, weights_only=False)
        load_weights(policy, ck, cfg, policy.static)
        opt_state = ck["opt"]
        for i, prm in enumerate(p for g in opt.param_groups for p in g["params"]):
            st = opt_state["state"].get(i, {})
            for key in ("exp_avg", "exp_avg_sq"):
                t = st.get(key)
                if t is not None and t.dim() == 2 and t.shape != prm.shape:  # grown inputs (see load_weights)
                    grown = torch.zeros(prm.shape, dtype=t.dtype)
                    grown[:, :t.shape[1]] = t
                    st[key] = grown
        opt.load_state_dict(opt_state)
        it, env_steps = ck["iter"], ck["env_steps"]
        if cur is not None and "curriculum_window" in ck:
            cur.window = ck["curriculum_window"]
        log(f"resumed from {resume} at iteration {it}, {env_steps:,} env steps")
    env.reset()
    if cfg.desync:
        if isinstance(env, MultiGame):
            env.desync(cfg.max_steps)
        else:
            env.t[:] = torch.randint(0, cfg.max_steps, (cfg.envs,), device=dev)

    if init_from and not resume:
        ck = torch.load(init_from, map_location=dev, weights_only=False)
        load_weights(policy, ck, cfg, policy.static)
        log(f"network initialised from {init_from} (trained on {PPOConfig(**ck['config']).level_file or 'level ' + str(ck['config']['level'] + 1)})")
    tag = cfg.level_file[:-4] if cfg.level_file else f"level{cfg.level + 1}"
    name = cfg.run_name or f"{cfg.algo}_{tag}_{time.strftime('%Y%m%d-%H%M%S')}"
    run_dir = ROOT / "runs" / name
    ckpt = ROOT / "checkpoints" / name / "latest.pt"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2))
    log_f = open(run_dir / "log.csv", "a", newline="")
    writer = None

    viewer = None
    if view:
        from .live import LiveProcess

        # the window runs in its own process and starts with the mosaic of training duos
        viewer = LiveProcess(cfg, level, cfg.max_steps, f"{cfg.algo} PPO - {level_name(cfg)}", main, policy)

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
    recent_full: list[float] = []  # real-start win rates of the last updates (for stop_at_win)
    last_eval, opt_len = -10**9, None
    passed = False

    def extra_state():
        return {"curriculum_window": cur.window} if cur is not None else {}
    episodes_total = 0
    t_start = time.perf_counter()
    maps, vec = env.obs()
    log(f"training {cfg.algo} on {level_name(cfg)}: {N} envs x {T} steps per update, device {dev}, "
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
        acc = {k: torch.zeros((), device=dev) for k in keys + ["ret", "len", "gems", "n", "n_full", "won_full", "n_cur", "won_cur", "n_reh", "won_reh"]}
        policy.eval()
        for t in range(T):
            with torch.no_grad(), torch.autocast("cuda", enabled=amp):
                a, logp, val = policy.act_env(maps, vec, lvl=lvl_ids)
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
            full = df * (info["start_idx"] == -1).float()  # games that started from the real level start
            acc["n_full"] += full.sum()
            acc["won_full"] += (info["won"].float() * full).sum()
            cur_g = df * (info["start_idx"] >= 0).float()  # games that started from the curriculum bank
            acc["n_cur"] += cur_g.sum()
            acc["won_cur"] += (info["won"].float() * cur_g).sum()
            reh = df * (info["start_idx"] == -3).float()  # rehearsal games (earlier lessons)
            acc["n_reh"] += reh.sum()
            acc["won_reh"] += (info["won"].float() * reh).sum()
            maps, vec = env.obs()
            if viewer is not None:
                viewer.step_done()
                wait_if_paused()
        env_steps += T * N
        with torch.no_grad(), torch.autocast("cuda", enabled=amp):
            _, _, last_val = policy.act_env(maps, vec, lvl=lvl_ids)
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
                    lv = None if lvl_ids is None else lvl_ids[tn % N]
                    logits, value = policy(f_maps[tn, h], f_vec[tn, h], h, f_maps[tn, 1 - h], f_vec[tn, 1 - h], lv)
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
            "win_rate_full": float(acc["won_full"]) / float(acc["n_full"]) if float(acc["n_full"]) else nan,
            "win_rate_rehearse": float(acc["won_reh"]) / float(acc["n_reh"]) if float(acc["n_reh"]) else nan,
            "curriculum": cur.progress if cur is not None else nan,
            "lr": opt.param_groups[0]["lr"],
            **stats,
        }
        if cur is not None:
            n_cur = float(acc["n_cur"])
            if n_cur >= 20:
                rate = float(acc["won_cur"]) / n_cur
                change = cur.update(rate)
                if change:
                    log(f"curriculum {'back' if change == 'grow' else 'FORWARD again'}: games now start up to "
                        f"{cur.window} steps before the end ({cur.progress:.0%} of the solution)")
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
            wf = "-" if math.isnan(row["win_rate_full"]) else f"{row['win_rate_full']:.1%}"
            cp = "" if cur is None else f"  curriculum {cur.progress:4.0%}"
            if lvl_ids is not None and not math.isnan(row["win_rate_rehearse"]):
                cp += f"  earlier lessons {row['win_rate_rehearse']:.0%}"
            log(f"it {it:5d}  steps {env_steps:>11,}  {row['sps']:>7,.0f}/s  win {wr:>6} (real start {wf:>6}){cp}  "
                f"return {row['mean_return']:7.2f}  len {row['mean_len']:5.0f}  ent {row['entropy']:.2f}")
        if not math.isnan(row["win_rate_full"]):
            recent_full = (recent_full + [row["win_rate_full"]])[-5:]
        # The rolling rate only counts games that FINISHED in recent updates; early in training those are
        # mostly quick wins (lost games have not reached the time limit yet), so it is only a trigger for
        # a real test: full games from the real start, which must be won often AND quickly.
        if (cfg.stop_at_win > 0 and len(recent_full) == 5 and sum(recent_full) / 5 >= cfg.stop_at_win
                and it - last_eval >= 5):
            last_eval = it
            ev = evaluate(policy, level, cfg, dev, cfg.eval_games)
            if opt_len is None:
                opt_len = shortest_solution(level, dev, cfg.collect_gems) or 0
            limit = cfg.pass_len_ratio * opt_len
            fast = opt_len > 0 and ev["win_len"] <= limit
            gem_txt = f", gems {ev['gem_share']:.0%} (need {cfg.pass_gems:.0%})" if cfg.collect_gems else ""
            log(f"TEST ({cfg.eval_games} games from the real start): win {ev['win_rate']:.0%}, won games take "
                f"{ev['win_len']:.0f} steps (shortest {opt_len}, limit {limit:.0f}), died {ev['death_rate']:.0%}{gem_txt}")
            with open(run_dir / "tests.csv", "a", newline="") as f:
                if f.tell() == 0:
                    f.write("iter,env_steps,win_rate,win_len,shortest,death_rate\n")
                f.write(f"{it},{env_steps},{ev['win_rate']},{ev['win_len']},{opt_len},{ev['death_rate']}\n")
            gems_ok = not cfg.collect_gems or ev["gem_share"] >= cfg.pass_gems
            random_ok = True
            if cfg.pass_random > 0 and ev["win_rate"] >= cfg.stop_at_win and fast and gems_ok:
                evr = evaluate(policy, level, cfg, dev, cfg.eval_games, random_start=1.0, random_door=1.0)
                random_ok = evr["win_rate"] >= cfg.pass_random
                log(f"TEST random starts + moved doors ({cfg.eval_games} games): win {evr['win_rate']:.0%} "
                    f"(need {cfg.pass_random:.0%}), died {evr['death_rate']:.0%}")
            if ev["win_rate"] >= cfg.stop_at_win and fast and gems_ok and random_ok:
                passed = True
                log(f"PASSED after {env_steps:,} steps")
        stop = (viewer is not None and viewer.stop) or passed
        if it % cfg.save_every == 0 or stop or (viewer is not None and viewer.save_now):
            save_checkpoint(ckpt, policy, opt, cfg, it, env_steps, extra_state())
            if viewer is not None and viewer.save_now:
                viewer.save_now = False
                log(f"saved {ckpt}")
        if stop:
            break
    save_checkpoint(ckpt, policy, opt, cfg, it, env_steps, extra_state())
    log_f.close()
    if viewer is not None:
        viewer.close()
    log(f"done: {env_steps:,} env steps in {time.perf_counter() - t_start:.0f}s; checkpoint {ckpt}")
    return ckpt


def watch(path: str, device: str = "auto", level_file: str = "", greedy: bool = False) -> None:
    """Show a trained policy playing (no training), on its own level or on `level_file`."""
    from .live import LiveView

    cfg, level, policy = load_policy(path, device, level_file)
    viewer = LiveView(level, policy, next(policy.parameters()).device, cfg.max_steps,
                      f"{cfg.algo} PPO - {level_name(cfg)} (watching {Path(path).parent.name})")
    viewer.status = {"iter": None}
    viewer.greedy = greedy  # G still switches
    while not viewer.stop:
        viewer.tick()
        time.sleep(0.002)
