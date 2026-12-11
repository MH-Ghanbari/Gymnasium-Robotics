# AdroitHandPen-v2: preliminary PPO termination ablation

Related upstream discussion: https://github.com/Farama-Foundation/Gymnasium-Robotics/issues/112

## Method

The existing dense-reward drop threshold (0.075 m) was used in an opt-in wrapper; registered environment behavior was not changed. PPO hyperparameters and interaction budgets were matched between conditions, with three paired training seeds and 100,352 actual transitions per run. Both policies were evaluated deterministically for 30 episodes per seed on identical held-out reset seeds in the original non-terminating environment. The paired smoke test passed on 10 drop events.

## Results

| Seed | Baseline ever-success | Terminate ever-success | Baseline mean return | Terminate mean return | Baseline post-drop training steps |
|---|---:|---:|---:|---:|---:|
| 0 | 0/30 | 3/30 | -257.11 | -29.78 | 66,988 |
| 1 | 0/30 | 12/30 | 8.28 | -149.80 | 60,402 |
| 2 | 4/30 | 6/30 | 43.73 | -642.78 | 68,811 |

| Aggregate metric | Baseline | Termination |
|---|---:|---:|
| Ever-success | 4/90 (4.44%) | 21/90 (23.33%) |
| Success-step fraction | 0.23% | 1.71% |
| Mean full-horizon return | -68.37 | -274.12 |
| Evaluation drop rate | 19/90 (21.11%) | 70/90 (77.78%) |
| Post-drop training transitions | 196,201 / 301,056 (65.17%) | 0 / 301,056 |
| Episodes with later success after drop | 0 | 0 |
| Episodes with height recovery after drop | 0 | 0 |

## Interpretation

The intervention eliminated post-drop training transitions by construction and improved ever-success in this pilot, but full-horizon return declined and drops became more frequent. These mixed results do not justify changing the default environment or establish that recovery is impossible. Early termination changes the training objective by removing future rewards and penalties. Only three seeds, a short training budget, and no new terminal-frame evidence are available. Longer training, more seeds, and visual inspection would be useful follow-up work.

## Reproduction and provenance

- [Experiment source](https://github.com/MH-Ghanbari/Gymnasium-Robotics/tree/f3e8d297795154d4628d85dc97a62be52d3a400c/experiments/adroit_pen_drop)
- [CI run and six JSON artifacts](https://github.com/MH-Ghanbari/Gymnasium-Robotics/actions/runs/48895987225) (artifacts have limited retention)
- Gymnasium 1.2.3; Gymnasium-Robotics 1.4.2; MuJoCo 3.3.7; SB3 2.7.1; PyTorch 2.15.0+cpu; NumPy 2.4.6.

The experimental implementation and report were prepared with ChatGPT assistance. Numerical results were calculated from the actual CI artifacts. This is a preliminary report, not a peer-reviewed result or a proposed change to the default environment.
