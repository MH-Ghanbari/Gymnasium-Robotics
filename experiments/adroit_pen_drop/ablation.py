"""Pilot for Farama-Foundation/Gymnasium-Robotics#112.

Compare identical PPO settings with and without termination at the existing
dense-reward drop threshold. Evaluation always uses the unchanged environment.
"""
import argparse
import importlib.metadata
import json
import time
from pathlib import Path

import gymnasium as gym
import gymnasium_robotics
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback

THRESHOLD = 0.075
ENV_ID = "AdroitHandPen-v2"


def pen_height(env):
    base = env.unwrapped
    return float(base.data.xpos[base.obj_body_id, 2])


class DropTermination(gym.Wrapper):
    def __init__(self, env, enabled):
        super().__init__(env)
        self.enabled = enabled
        self.dropped = False

    def reset(self, **kwargs):
        self.dropped = False
        return self.env.reset(**kwargs)

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        already_dropped = self.dropped
        below = pen_height(self) < THRESHOLD
        self.dropped |= below
        info = dict(info, pen_below_threshold=below, post_drop_step=already_dropped)
        return obs, reward, bool(terminated or (self.enabled and below)), truncated, info


class DropCounts(BaseCallback):
    def __init__(self):
        super().__init__()
        self.post_drop = 0
        self.transitions = 0

    def _on_step(self):
        infos = self.locals["infos"]
        self.post_drop += sum(int(i["post_drop_step"]) for i in infos)
        self.transitions += len(infos)
        return True


def make_env(enabled, render_mode=None):
    return DropTermination(
        gym.make(ENV_ID, reward_type="dense", render_mode=render_mode), enabled
    )


def evaluate(model, seeds, frame_dir=None):
    env = make_env(False, "rgb_array" if frame_dir else None)
    if frame_dir:
        import imageio.v3 as iio

        frame_dir.mkdir(parents=True, exist_ok=True)
    records = []
    try:
        for seed in seeds:
            obs, _ = env.reset(seed=seed)
            total = 0.0
            steps = 0
            success_steps = 0
            ever_success = False
            first_drop = None
            success_after_drop = False
            height_recovery = False
            done = False
            while not done:
                action, _ = model.predict(obs, deterministic=True)
                obs, reward, term, trunc, info = env.step(action)
                steps += 1
                total += float(reward)
                success = bool(info["success"])
                success_steps += int(success)
                ever_success |= success
                if first_drop is None and info["pen_below_threshold"]:
                    first_drop = steps
                    if frame_dir and not (frame_dir / "first_drop.png").exists():
                        iio.imwrite(frame_dir / "first_drop.png", env.render())
                elif first_drop is not None:
                    success_after_drop |= success
                    height_recovery |= not info["pen_below_threshold"]
                done = term or trunc
            records.append(dict(seed=seed, return_=total, steps=steps,
                                ever_success=ever_success, success_steps=success_steps,
                                first_drop=first_drop, success_after_drop=success_after_drop,
                                height_recovery=height_recovery))
    finally:
        env.close()
    dropped = [r for r in records if r["first_drop"] is not None]
    return dict(
        episodes=records,
        mean_return=float(np.mean([r["return_"] for r in records])),
        ever_success_rate=float(np.mean([r["ever_success"] for r in records])),
        success_step_fraction=sum(r["success_steps"] for r in records) / sum(r["steps"] for r in records),
        drop_rate=len(dropped) / len(records),
        successes_after_drop=sum(r["success_after_drop"] for r in dropped),
        height_recoveries=sum(r["height_recovery"] for r in dropped),
    )


def smoke():
    # Paired environments should produce identical transitions until the
    # first drop, and the intervention should terminate exactly there.
    a, b = make_env(False), make_env(True)
    rng = np.random.default_rng(42)
    drops = 0
    try:
        for seed in range(10):
            x, _ = a.reset(seed=seed)
            y, _ = b.reset(seed=seed)
            np.testing.assert_allclose(x, y)
            for _ in range(500):
                action = rng.uniform(-1, 1, a.action_space.shape).astype(np.float32)
                x, rx, tx, ux, ix = a.step(action)
                y, ry, ty, uy, iy = b.step(action)
                np.testing.assert_allclose(x, y, rtol=1e-6, atol=1e-7)
                np.testing.assert_allclose(rx, ry)
                assert ux == uy
                assert not tx
                assert ty == iy["pen_below_threshold"]
                assert ix["pen_below_threshold"] == iy["pen_below_threshold"]
                if ty:
                    drops += 1
                if ty or ux:
                    break
        assert drops > 0, "Smoke test never exercised the intervention"
        print(f"Paired smoke test passed; {drops} drop events")
    finally:
        a.close()
        b.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--condition", choices=["baseline", "terminate"])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, default=100_000)
    parser.add_argument("--eval-episodes", type=int, default=30)
    parser.add_argument("--output", type=Path, default=Path("pen-results.json"))
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--frames", action="store_true")
    args = parser.parse_args()
    gym.register_envs(gymnasium_robotics)
    if args.smoke:
        smoke()
        return
    if not args.condition or args.steps <= 0 or args.eval_episodes <= 0:
        parser.error("Provide a condition and positive step/episode counts")
    env = make_env(args.condition == "terminate")
    counts = DropCounts()
    try:
        model = PPO("MlpPolicy", env, seed=args.seed, device="cpu",
                    n_steps=1024, batch_size=64, verbose=0)
        start = time.monotonic()
        model.learn(total_timesteps=args.steps, callback=counts)
        elapsed = time.monotonic() - start
        result = dict(
            condition=args.condition, seed=args.seed, requested_steps=args.steps,
            actual_steps=counts.transitions, post_drop_steps=counts.post_drop,
            training_seconds=elapsed, threshold=THRESHOLD, env=ENV_ID,
            versions={p: importlib.metadata.version(p) for p in
                      ["gymnasium", "gymnasium-robotics", "mujoco", "stable-baselines3", "torch", "numpy"]},
            evaluation=evaluate(model, range(10000, 10000 + args.eval_episodes),
                                args.output.parent / "frames" if args.frames else None),
        )
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps({k: v for k, v in result.items() if k != "evaluation"}, indent=2))
    finally:
        env.close()


if __name__ == "__main__":
    main()
