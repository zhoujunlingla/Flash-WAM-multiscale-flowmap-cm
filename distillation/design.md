# Multiscale v2 Design

This experiment is official Flash-WAM consistency-model (CM) distillation plus
one short-stride auxiliary CM target. It is not an AnyFlow implementation.

The ratio-1 target is always built first with the unchanged single-Euler teacher
endpoint. Its complete official objective is

```text
L_official_ratio1 = L_official_video_raw
                  + action_loss_weight * L_official_action_raw
                  + action_aware_weight * L_action_aware
```

When enabled, the ratio-0.25 auxiliary uses the same teacher and online-student
start forwards:

```text
L_short_ratio0.25 = L_short_video_raw
                  + action_loss_weight * L_short_action_raw

L = 1.0 * L_official_ratio1
  + current_short_weight * L_short_ratio0.25
```

There is no loss-weight normalization. `current_short_weight` ramps from 0 to
0.1 over 500 optimizer steps relative to `self.ms_warmup_origin_step`, which is
set to `self.step` after resume handling. At weight 0, the short endpoint and
short target-student forward are skipped entirely, preserving the official
numerics and gradients.

The model, single-Euler construction, and inference path are unchanged. No
target-time input is added.
