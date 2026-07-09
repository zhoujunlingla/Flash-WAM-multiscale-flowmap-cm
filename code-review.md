# Code Review: Additive Short-Stride Multiscale v2

## Scope

Keep the complete official ratio-1 Flash-WAM consistency objective at weight
1.0 and add one conservative ratio-0.25 auxiliary consistency target.

## Reviewed Changes

1. The official ratio-1 video, action, and action-aware objective is unchanged
   and is never normalized against the auxiliary loss.
2. The ratio-0.25 teacher endpoint uses the existing single-Euler construction
   and is additive with maximum weight 0.1.
3. Auxiliary weight ramps from 0 to 0.1 over 500 optimizer steps relative to
   the current run origin. At weight zero the short endpoint and its extra
   target-student forward are not built.
4. Raw official/short video and action losses, effective short weight, total
   loss, grad norm, learning rate, and optimizer step are written to W&B.
5. Model inputs and inference are unchanged. This is not an AnyFlow claim and
   does not add target-time conditioning.

## Findings

No blocking issue remains after two independent reviews. The operational launch
must explicitly use `CONFIG_FILE=config_robotwin_1v2a`, start without any
`RESUME_FROM_*`, and set `MAX_TRAIN_STEPS=2000`.

## Checks

Passed in the same A800 Python dependency environment used by training:

```text
python3 -m pytest -q distillation/test_multiscale_consistency.py
3 passed
python3 -m py_compile ...
git diff --check
config import: max_train_steps=2000, enable_wandb=True
```

## Runtime Gate

ACP submission is accepted only after four ranks are alive, optimizer step is
increasing, loss/grad_norm/lr are finite, and an offline W&B run is writing to
the shared run directory for later sync to the configured local W&B server.
