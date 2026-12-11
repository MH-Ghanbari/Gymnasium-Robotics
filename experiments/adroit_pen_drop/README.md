# AdroitHandPen termination pilot (issue #112)

The existing dense reward penalizes a pen body height below 0.075 m. This
experiment uses that exact threshold, rather than the ambiguous decimal in
the historical issue discussion. An opt-in wrapper changes termination only;
the registered environment, rewards, observations, and time limits are unchanged.

Run with Python 3.11 or 3.12:

```bash
pip install -e .
pip install stable-baselines3==2.7.1
python experiments/adroit_pen_drop/ablation.py --smoke
python experiments/adroit_pen_drop/ablation.py --condition baseline --seed 0 --steps 100000 --output results/baseline-0.json
python experiments/adroit_pen_drop/ablation.py --condition terminate --seed 0 --steps 100000 --output results/terminate-0.json
```

Repeat both conditions for seeds 0, 1, 2. Compare equal interaction budgets,
identical PPO hyperparameters, deterministic evaluation on identical held-out
reset seeds, and the original non-terminating environment for both policies.
This avoids giving the intervention a different evaluation horizon or reward
definition. Record ever-success, success-step fraction, full-horizon return,
drop rate, recovery/success after first drop, and fraction of training
transitions spent after a drop. Report individual paired seeds, not just
a pooled mean. Height recovery alone does not demonstrate a recovered grasp.

Optional `--frames` saves the first observed drop frame during evaluation
(requires a working MuJoCo offscreen rendering backend, e.g. MUJOCO_GL=egl).
Inspect actual images before claiming the pen cannot be recovered.

The 100k-step run is only a pilot; a null result does not establish equivalence
or justify changing a public environment. If learning is poor, increase the
budget and number of seeds. Report package versions and actual transition
counts. This experiment is AI-assisted and requires human review before upstream
submission. No numerical results have yet been established.
