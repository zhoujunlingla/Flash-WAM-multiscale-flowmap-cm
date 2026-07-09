"""Consistency-function scalings (Karras boundary conditions)."""


def scalings_for_boundary_conditions(sigma, sigma_data=0.5):
    """
    Consistency boundary condition: f(x, 0) = x.
    c_skip(0)=1, c_out(0)=0 → identity at sigma=0.
    """
    c_skip = sigma_data ** 2 / (sigma ** 2 + sigma_data ** 2)
    c_out = sigma * sigma_data / (sigma ** 2 + sigma_data ** 2) ** 0.5
    return c_skip, c_out


def cm_scales(enabled, step, origin_step, short_ratio, short_weight, warmup_steps):
    """Return official ratio-1 CM first, plus the active short auxiliary."""
    scales = [("official", 1.0, 1.0)]
    if not enabled:
        return scales

    elapsed = max(step - origin_step, 0)
    ramp = 1.0 if warmup_steps <= 0 else min(elapsed / warmup_steps, 1.0)
    current_short_weight = short_weight * ramp
    if current_short_weight > 0:
        scales.append(("short", short_ratio, current_short_weight))
    return scales


def end_ids_from_ratio(start_ids, base_k, ratio, max_id):
    stride = max(1, int(round(float(base_k) * float(ratio))))
    return (start_ids + stride).clamp(max=max_id)
