"""
Record a closed-loop game on the simulated hand as a GIF (hand on the left, the machine's
belief on the right), plus still frames at every step for the paper's filmstrip figure and
a JSON log of the game.

    python3 hand/record.py --scene free --goal 3            # media/hand_free_goal75.gif
    python3 hand/record.py --scene bar  --goal 4            # media/hand_bar_goal100.gif
"""

import argparse
import json
import os

import imageio.v2 as imageio
import mujoco
from PIL import Image, ImageDraw, ImageFont

from hand_sim import ROOT, ClosedLoopGame, HandSim, grip_percent, model, play

W, H, PANEL = 480, 400, 260
FPS = 20


def font(size):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # Pillow < 10.1
        return ImageFont.load_default()


F_TITLE, F_BODY, F_SMALL = font(15), font(13), font(11)


def panel(game, k):
    """The belief bar chart and step caption for step k."""
    img = Image.new("RGB", (PANEL, H), (250, 250, 250))
    d = ImageDraw.Draw(img)
    b = game.beliefs[k]
    d.text((12, 10), "machine's belief", fill=(25, 25, 25), font=F_TITLE)
    d.text((12, 30), "about the goal grip", fill=(100, 100, 100), font=F_SMALL)
    top, bottom, x0, bw = 70, 300, 18, 40
    for g in model.GOALS:
        x = x0 + g * (bw + 7)
        hgt = (bottom - top) * float(b[g])
        color = (37, 125, 224) if g == game.goal else (170, 170, 170)
        d.rounded_rectangle([x, bottom - max(hgt, 2), x + bw, bottom], radius=3, fill=color)
        d.text((x + bw / 2, bottom - hgt - 4), f"{b[g]:.2f}", fill=(25, 25, 25), font=F_SMALL, anchor="mb")
        d.text((x + bw / 2, bottom + 6), f"{grip_percent(g):.0f}%", fill=(60, 60, 60), font=F_SMALL, anchor="mt")
    d.text((12, bottom + 24), "blue = person's goal (hidden from machine)", fill=(37, 125, 224), font=F_SMALL)
    grip = grip_percent(game.tiles[k])
    d.text((12, bottom + 44), f"hand grip now: {grip:.0f}%", fill=(25, 25, 25), font=F_BODY)
    if k and game.readout == "force":
        d.text((12, bottom + 64), f"touch force: {game.steps[k - 1]['touch_force']:.0f} N", fill=(100, 100, 100), font=F_SMALL)
    return img


def caption(game, k):
    if k == 0:
        return "start: hand open, machine has no idea what grip the person wants", (25, 25, 25)
    st = game.steps[k - 1]
    verb = {-1: "open more", 0: "hold", 1: "close more"}[st["action"]]
    stuck = "  (blocked!)" if model.clamp(st["tile"] + st["action"]) != st["landed"] else ""
    if k == game.T:
        guess = int(game.beliefs[k].argmax())
        return (f"done: person wanted {grip_percent(game.goal):.0f}%, machine's guess {grip_percent(guess):.0f}%, "
                f"hand at {grip_percent(game.tiles[k]):.0f}%"), (25, 25, 25)
    person = "person: ERROR" if st["error"] else "person: ok"
    return (f"step {k}/{game.T}: {verb} -> {grip_percent(st['landed']):.0f}%{stuck}   {person}",
            (236, 70, 71) if st["error"] else (25, 25, 25))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--scene", default="free", choices=["free", "bar"])
    p.add_argument("--goal", type=int, default=3)
    p.add_argument("--method", default="thompson", choices=["thompson", "qmdp"])
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--T", type=int, default=20)
    p.add_argument("--eps", type=float, default=0.05)
    p.add_argument("--readout", default="angle", choices=["angle", "force"],
                   help="how the grip level is read from the hand (force: touch sensors count too)")
    args = p.parse_args()

    tag = f"hand_{args.scene}_goal{int(grip_percent(args.goal))}" + ("_force" if args.readout == "force" else "")
    media = os.path.join(ROOT, "media")
    stills = os.path.join(media, "frames", tag)
    os.makedirs(stills, exist_ok=True)

    sim = HandSim(args.scene)
    game = ClosedLoopGame(args.goal, T=args.T, eps=args.eps, method=args.method, seed=args.seed,
                          readout=args.readout)
    renderer = mujoco.Renderer(sim.model, H, W)
    cam = mujoco.MjvCamera()
    mujoco.mjv_defaultFreeCamera(sim.model, cam)
    cam.lookat[:] = [0, 0.01, 0.09]
    cam.distance, cam.azimuth, cam.elevation = 0.34, 300, -20

    frames, state = [], {"k": 0, "next": 0.0}

    def hand_image():
        renderer.update_scene(sim.data, camera=cam)
        return Image.fromarray(renderer.render())

    def tick():
        if sim.data.time >= state["next"]:
            state["next"] += 1 / FPS
            canvas = Image.new("RGB", (W + PANEL, H + 30), (255, 255, 255))
            canvas.paste(hand_image(), (0, 30))
            canvas.paste(panel(game, state["k"]), (W, 30))
            text, color = caption(game, state["k"])
            ImageDraw.Draw(canvas).text((10, 8), text, fill=color, font=F_BODY)
            frames.append(canvas)

    def on_step(k):
        state["k"] = k
        hand_image().save(os.path.join(stills, f"step{k:02d}.png"))

    try:
        play(sim, game, settle=0.5, hold=0.5, tick=tick, on_step=on_step)
    finally:
        renderer.close()
        sim.close()

    gif = os.path.join(media, f"{tag}.gif")
    imageio.mimsave(gif, frames[::2], duration=2000 / FPS, loop=0)  # every 2nd frame keeps the file small
    log = {"readout": args.readout, "scene": args.scene, "goal": args.goal, "method": args.method, "seed": args.seed, "eps": args.eps,
           "tiles": game.tiles, "beliefs": [b.tolist() for b in game.beliefs], "steps": game.steps}
    with open(os.path.join(ROOT, "results", f"{tag}.json"), "w") as f:
        json.dump(log, f, indent=1)
    print(f"saved {gif} ({len(frames) // 2} frames), stills in {stills}")
    print("grip levels:", game.tiles, " errors:", sum(s["error"] for s in game.steps))


if __name__ == "__main__":
    main()
