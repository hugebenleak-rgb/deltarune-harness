# dodge_model evaluation report

Generated: 2026-12-22 10:29:03

## Setup

- Environment: `dodge_model.env.DodgeEnv` box=[86.0, 87.0], grid=43x43 (2 px cells), 30 fps, 1 step = 1 frame.
- Episodes: all 10 patterns x 6 seeds = **60 episodes per agent**, max_frames=600, no i-frames.
- Seeds: `[100, 101, 102, 103, 104, 105]` (not used for training / validation).
- Reward: +1 / surviving frame, -10 on hit; episode ends on hit. Survival rate = fraction of episodes reaching max_frames, mean frames = frames survived.
- Policy: greedy argmax of the 9 logits; Expert: `expert.expert_action(env.get_state())` per frame (no hysteresis); Random: uniform over 9 actions (fixed RNG).
- Policy checkpoint: `<HARNESS_ROOT>\dodge_model\out\policy.pt`
- Training: BC+DAgger steps=332290, epochs=7, held-out BC val_acc=0.8625555555555555, train loss=0.5883, DAgger frames=32290, PPO iterations=82, PPO steps=335872, chosen stage=bc (select seeds [100, 101, 102, 103], survival 0.925).
- Model: arch channels=[24, 32, 48, 48], params=65266, device=cuda, torch=2.7.0+cu128.

## Overall

| agent | survival rate | survives | collisions | mean survived frames | mean return |
|---|---|---|---|---|---|
| policy | **90.0%** | 54/60 | 6 | 586.8 | 585.7 |
| expert | **98.3%** | 59/60 | 1 | 595.5 | 595.3 |
| random | **6.7%** | 4/60 | 56 | 154.2 | 143.9 |

## Per pattern

Survival rate (survives/n) and mean survived frames:

| pattern | policy survival | expert survival | random survival | policy mean frames | expert mean frames | random mean frames |
|---|---|---|---|---|---|---|
| horizontal_wall | 100.0% (6/6) | 83.3% (5/6) | 0.0% (0/6) | 600.0 | 554.5 | 168.2 |
| corner_spread | 100.0% (6/6) | 100.0% (6/6) | 0.0% (0/6) | 600.0 | 600.0 | 52.7 |
| ring_burst | 100.0% (6/6) | 100.0% (6/6) | 50.0% (3/6) | 600.0 | 600.0 | 365.8 |
| spiral | 66.7% (4/6) | 100.0% (6/6) | 0.0% (0/6) | 566.5 | 600.0 | 135.5 |
| checker_sweep | 100.0% (6/6) | 100.0% (6/6) | 0.0% (0/6) | 600.0 | 600.0 | 14.7 |
| homing | 100.0% (6/6) | 100.0% (6/6) | 16.7% (1/6) | 600.0 | 600.0 | 246.2 |
| vertical_columns | 83.3% (5/6) | 100.0% (6/6) | 0.0% (0/6) | 598.0 | 600.0 | 44.0 |
| bouncers | 50.0% (3/6) | 100.0% (6/6) | 0.0% (0/6) | 503.2 | 600.0 | 189.7 |
| scythe | 100.0% (6/6) | 100.0% (6/6) | 0.0% (0/6) | 600.0 | 600.0 | 188.0 |
| mixed | 100.0% (6/6) | 100.0% (6/6) | 0.0% (0/6) | 600.0 | 600.0 | 137.5 |

Collisions (hit count per pattern):

| pattern | policy collisions | expert collisions | random collisions |
|---|---|---|---|
| horizontal_wall | 0 | 1 | 6 |
| corner_spread | 0 | 0 | 6 |
| ring_burst | 0 | 0 | 3 |
| spiral | 2 | 0 | 6 |
| checker_sweep | 0 | 0 | 6 |
| homing | 0 | 0 | 5 |
| vertical_columns | 1 | 0 | 6 |
| bouncers | 3 | 0 | 6 |
| scythe | 0 | 0 | 6 |
| mixed | 0 | 0 | 6 |

## Inference latency (single observation, batch=1)

- policy_forward_torch: device=cuda, mean_ms=2.2, batch=1
- policy_forward_numpy_cpu: mean_ms=6.246, batch=1

## Notes / caveats

- Simulator-only numbers: the pattern library is a parametric approximation of DELTARUNE ch1 attacks and was tuned so the hand-written max-min planner (expert) can survive; the real game has faster bullets (e.g. 7 px/f drops), bullets that do not expire, and a 149x149 box in the Rabbick fight. Treat this as a BC benchmark, not a sim2real guarantee.
- ring_burst is degenerate in the simulator: the expert always stays at the centre (a lane is kept open near the heart), so any policy that learns 'stay' survives it. A high survival rate there does not mean the policy learned to dodge rings.
- Random-policy survival is non-trivial (especially ring_burst), so 'survival rate' alone overstates skill; compare against the random column.
- Caveat from the env author: the expert itself dies ~10% on bouncers (no bounce prediction) and ~2-3% on mixed/horizontal_wall; those episodes were dropped from BC data.
- Ablation (same 6 seeds, local): BC-only checkpoint 81.7% (49/60, 11 collisions, mean 540.5 frames) vs final BC+DAgger 90.0% (54/60, 6 collisions, mean 586.8) -> the DAgger round (+32k expert-labelled policy-visited frames) added +8.3 pp. PPO fine-tune (82 iters / 335,872 env steps, 150 s) DEGRADED the policy: 60.0% (24/40) vs 92.5% (37/40) for BC+DAgger on the 4 select seeds, so it was not used; final weights = BC+DAgger.

