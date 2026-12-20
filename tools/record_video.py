"""Demo videos (plan task T14): a trained network plays levels, saved as MP4 (and GIF for the slides).

    python tools/record_video.py checkpoints/BEST_level2/latest.pt
    python tools/record_video.py CHECKPOINT --levels 01,02 --gif      only these levels, with GIFs
    python tools/record_video.py CHECKPOINT --montage                  every lesson in one video

Each level is played from its real start with greedy actions (the network's most likely move; that is
how the final tests are scored). If the greedy game is not won, sampled games are tried (seeds 0, 1, ...)
and the first won one is kept; the caption always says which. Runs on the CPU (no window), so it can run
while training uses the GPU. Output: videos/<checkpoint name>/.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
import cv2  # noqa: E402
import numpy as np  # noqa: E402
import pygame  # noqa: E402
import torch  # noqa: E402

PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT))
from fbwg.grid import GridGame  # noqa: E402
from fbwg.gridrender import GridRenderer  # noqa: E402
from marl.ppo import load_policy  # noqa: E402

sys.path.insert(0, str(PROJECT / "tools"))
from showcase import ORDER  # noqa: E402  (lesson files and their titles, in course order)

TITLES = {f: t.split("(")[0].strip() for f, t in ORDER}
TITLES.update({"01": "Level 1", "02": "Level 2"})
FPS = 12  # game steps per second of video
W, H, BAR = 1000, 640, 70
BG, GREY, WHITE, GREEN, RED, YELLOW = (14, 14, 20), (150, 150, 160), (235, 235, 240), (120, 230, 140), (255, 120, 120), (255, 220, 120)


@torch.no_grad()
def play(ck: str, name: str, tries: int) -> tuple[list[dict], str, str, object]:
    """One game from the real start; greedy first, then sampled seeds until one is won."""
    cfg, level, policy = load_policy(ck, "cpu", name + ".txt")
    best = None
    for k in range(-1, tries):
        greedy = k < 0
        if not greedy:
            torch.manual_seed(k)
        game = GridGame(level, 1, torch.device("cpu"), max_steps=cfg.max_steps, auto_reset=False)
        snaps = [game.snapshot(0)]
        while True:
            maps, vec = game.obs()
            a, _, _ = policy.act_env(maps, vec, greedy=greedy)
            _, done, info = game.step(a)
            snaps.append(game.snapshot(0))
            if bool(done[0]):
                break
        if bool(info["won"][0]):
            outcome = f"WON in {len(snaps) - 1} steps"
        elif bool(info["died_pink"][0]) or bool(info["died_dude"][0]):
            outcome = ("Pink" if bool(info["died_pink"][0]) else "Dude") + " died"
        else:
            outcome = "time up"
        mode = "greedy" if greedy else f"sampled (seed {k})"
        best = best or (snaps, outcome, mode, level)
        if outcome.startswith("WON"):
            return snaps, outcome, mode, level
    return best


def frames(name: str, snaps, outcome: str, mode: str, level, ck_name: str):
    pygame.init()
    if not pygame.display.get_surface():
        pygame.display.set_mode((1, 1))
    font, big = pygame.font.Font(None, 24), pygame.font.Font(None, 34)
    cell = max(8, min(W // level.cols, H // level.rows, 40))
    rend = GridRenderer(level, cell)
    surf = pygame.Surface((W, H + BAR))
    title = TITLES.get(name, name)
    n = len(snaps) - 1
    for t, snap in enumerate(snaps):
        surf.fill(BG)
        mw, mh = rend.size
        rend.draw(surf, snap, offset=((W - mw) // 2, (H - mh) // 2))
        surf.blit(big.render(title, True, WHITE), (14, H + 8))
        surf.blit(font.render(f"step {t}/{n}   {mode}   network: {ck_name}", True, GREY), (14, H + 42))
        if t == n:
            col = GREEN if outcome.startswith("WON") else RED
            surf.blit(big.render(outcome, True, col), (W - 320, H + 8))
        img = pygame.surfarray.array3d(surf).swapaxes(0, 1)  # (h, w, rgb)
        reps = FPS if t == 0 else (2 * FPS if t == n else 1)  # hold the start 1 s and the end 2 s
        for _ in range(reps):
            yield img


def write_mp4(path: Path, imgs) -> None:
    out = None
    for img in imgs:
        if out is None:
            out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (img.shape[1], img.shape[0]))
        out.write(cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    out.release()


def write_gif(path: Path, imgs) -> None:
    from PIL import Image
    pics = [Image.fromarray(i).resize((i.shape[1] // 2, i.shape[0] // 2)) for i in imgs]
    pics[0].save(path, save_all=True, append_images=pics[1:], duration=int(1000 / FPS), loop=0, optimize=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("checkpoint")
    p.add_argument("--levels", default="01,02", help="comma-separated level names (default: 01,02)")
    p.add_argument("--gif", action="store_true", help="also save half-size GIFs")
    p.add_argument("--montage", action="store_true", help="also one video of every lesson in course order")
    p.add_argument("--tries", type=int, default=10, help="sampled games to try if the greedy one is not won")
    a = p.parse_args()
    torch.set_num_threads(2)  # leave the CPU to the training
    ck_name = Path(a.checkpoint).parent.name
    out = PROJECT / "videos" / ck_name
    out.mkdir(parents=True, exist_ok=True)
    for name in [n.removesuffix(".txt") for n in a.levels.split(",") if n]:
        snaps, outcome, mode, level = play(a.checkpoint, name, a.tries)
        imgs = list(frames(name, snaps, outcome, mode, level, ck_name))
        write_mp4(out / f"{name}.mp4", imgs)
        if a.gif:
            write_gif(out / f"{name}.gif", imgs)
        print(f"{name}: {outcome} ({mode}) -> {(out / (name + '.mp4')).relative_to(PROJECT)}", flush=True)
    if a.montage:
        def all_lessons():
            for name, _ in ORDER:
                snaps, outcome, mode, level = play(a.checkpoint, name, a.tries)
                print(f"montage {name}: {outcome} ({mode})", flush=True)
                yield from frames(name, snaps, outcome, mode, level, ck_name)
        write_mp4(out / "all_lessons.mp4", all_lessons())
        print(f"montage -> {(out / 'all_lessons.mp4').relative_to(PROJECT)}")


if __name__ == "__main__":
    main()
