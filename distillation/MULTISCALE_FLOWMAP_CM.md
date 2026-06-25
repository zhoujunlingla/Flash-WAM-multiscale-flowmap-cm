# Multi-scale Teacher Flow-map Consistency

This branch starts from the official Flash-WAM code and only strengthens the
consistency-distillation target.  It does not add fake scores, DMD, JVP, score
regularization, or any inference-time change.

## Motivation

Original Flash-WAM builds one consistency pair per sample:

```text
x_sigma_start -- teacher one-step Euler --> x_sigma_end
online_student(start) ~= EMA_target_student(end)
```

This is stable but single-scale.  The new branch turns that into dual/multi-scale
teacher flow-map consistency:

```text
x_sigma_start -> x_sigma_short
x_sigma_start -> x_sigma_deploy
```

The short target stabilizes local teacher-flow learning, while the deploy target
matches the actual one-step/few-step sampling stride.

## Relation to rCM and FastGen

- rCM shows that long-skip regularization helps overcome local consistency
  quality bottlenecks.  This branch borrows only the long-skip idea.
- FastGen treats consistency models as flow-map learners over variable
  probability-flow intervals.  This branch borrows that variable-interval view.
- We deliberately do not add score regularization, DMD, fake scores, GAN, or
  f-divergence in this branch.

## Enable

The change is disabled by default so the official Flash-WAM baseline remains
reproducible.  Enable it with:

```bash
MULTI_SCALE_CM=1
```

Default scales:

```text
MS_STRIDE_RATIOS=0.25,1.0
MS_LOSS_WEIGHTS=0.3,1.0
MS_LONG_WARMUP_STEPS=2000
MS_TEACHER_FLOW_MODE=single_euler
```

The largest stride is warm-started because it is the aggressive deploy target.

## Loss

The online student is evaluated once at the original noisy state.  The frozen
teacher is also evaluated once at the original noisy state.  Different teacher
flow-map endpoints are obtained by changing the Euler `delta sigma`.

For each scale `m`:

```text
x_end_T[m] = x_start + v_teacher(x_start, sigma_start) *
             (sigma_end[m] - sigma_start)

target[m] = EMA_target_student(x_end_T[m], sigma_end[m])
loss[m] = rho(online_student(x_start, sigma_start), stopgrad(target[m]))
```

The final video/action losses are weighted sums:

```text
L_video_ms = sum_m gamma_m * L_video[m]
L_action_ms = sum_m gamma_m * L_action[m]
```

Video and action still use their original Flash-WAM modality-aware consistency
functions:

```text
video:  Karras/LCM boundary consistency
action: linear x0 consistency
```

## Suggested Ablation Order

1. Official Flash-WAM baseline, `MULTI_SCALE_CM=0`.
2. Dual-scale short/deploy, `0.25,1.0`, weights `0.3,1.0`.
3. Remove warmup, `MS_LONG_WARMUP_STEPS=0`.
4. Add middle scale only if dual-scale helps: `0.25,0.5,1.0`.
5. Later, compare `single_euler` with a chained/RK teacher target if long-skip
   endpoint bias becomes visible.
