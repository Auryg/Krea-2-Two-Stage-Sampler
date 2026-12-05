"""Empirical residual calibration and DCT SPEED transitions for flow sampling."""

import json
import math

import torch


def _basis(size, device):
    position = torch.arange(size, device=device, dtype=torch.float32) + 0.5
    frequency = torch.arange(size, device=device, dtype=torch.float32).unsqueeze(1)
    basis = torch.cos(position * frequency * (math.pi / size)) * math.sqrt(2 / size)
    basis[0] *= math.sqrt(0.5)
    return basis


def dct2(value, inverse=False):
    height = _basis(value.shape[-2], value.device)
    width = _basis(value.shape[-1], value.device)
    if inverse:
        return height.T @ value.float() @ width
    return height @ value.float() @ width.T


def expand(value, target_hw, sigma, seed, batch_indices=None):
    """SPEED equations 5–6, on the normalized noisy flow state x_t."""
    h, w = value.shape[-2:]
    th, tw = target_hw
    if th < h or tw < w:
        raise ValueError("SPEED resolution levels must grow in both dimensions.")
    if target_hw == (h, w):
        return value, sigma
    if not 0 < sigma < 1:
        raise ValueError("SPEED expansion needs a non-terminal flow sigma between 0 and 1.")
    generator = torch.Generator(device=value.device).manual_seed(seed)
    shape = value.shape[:-2] + (th, tw)
    if batch_indices is None:
        coefficients = torch.randn(shape, generator=generator, device=value.device)
    else:
        # Preserve ComfyUI's duplicate batch-index noise semantics.
        coefficients = torch.empty(shape, device=value.device, dtype=torch.float32)
        for index in range(max(batch_indices) + 1):
            noise = torch.randn((1,) + shape[1:], generator=generator, device=value.device)
            for batch, requested in enumerate(batch_indices):
                if requested == index:
                    coefficients[batch:batch + 1] = noise
    coefficients *= sigma
    coefficients[..., :h, :w] = dct2(value)
    ratio = math.sqrt(th * tw / (h * w))
    kappa = ratio / (1 + (ratio - 1) * sigma)
    return (dct2(coefficients, inverse=True) * kappa).to(value.dtype), sigma * kappa


class ResidualMeasurement:
    def __init__(self):
        self.power = None
        self.count = 0

    def __call__(self, step, denoised, x, total_steps):
        coefficients = dct2(x - denoised)
        power = coefficients.square().mean(dim=tuple(range(coefficients.ndim - 2))).cpu()
        self.power = power if self.power is None else self.power + power
        self.count += 1

    def fit(self):
        if self.count == 0:
            raise ValueError("The selected sampler produced no measurement callbacks.")
        power = self.power / self.count
        h, w = power.shape
        yy = torch.arange(h, dtype=torch.float32)[:, None]
        xx = torch.arange(w, dtype=torch.float32)[None, :]
        radial = (yy.square() + xx.square()).sqrt().round().long().flatten()
        counts = torch.bincount(radial)
        sums = torch.bincount(radial, weights=power.flatten())
        frequency = torch.arange(len(counts), dtype=torch.float64)
        valid = (counts > 0) & (sums > 0) & (frequency > 0)
        x = frequency[valid].log()
        y = (sums[valid].double() / counts[valid]).log()
        if len(x) < 3 or not torch.isfinite(y).all():
            raise ValueError("Not enough finite residual power to calibrate SPEED.")
        centered = x - x.mean()
        slope = (centered * (y - y.mean())).sum() / centered.square().sum()
        intercept = y.mean() - slope * x.mean()
        error = (y - (intercept + slope * x)).square().sum()
        variance = (y - y.mean()).square().sum()
        return {"A": math.exp(float(intercept)), "beta": -float(slope),
                "r_squared": float(1 - error / variance) if variance > 0 else 0.0,
                "captures": self.count}


def threshold(fit, source_hw, delta):
    omega = min(source_hw) / 2
    power = fit["A"] * omega ** (-fit["beta"])
    if not math.isfinite(power) or power <= 0:
        raise ValueError("Calibration must have finite positive spectral power. Rerun measure mode.")
    return 1 / (1 + math.sqrt(delta / (power * (1 + power - delta))))


def resolution_levels(source_hw, target_hw, count):
    if any(target < source for source, target in zip(source_hw, target_hw)):
        raise ValueError("SPEED final dimensions cannot be smaller than the input latent.")
    levels = [source_hw]
    for i in range(1, count):
        fraction = i / (count - 1)
        size = tuple(round(source * (target / source) ** fraction)
                     for source, target in zip(source_hw, target_hw))
        if size != levels[-1]:
            levels.append(size)
    return levels


def run(stages, latent, seed, target_hw, levels_count, mode, calibration, delta, sample):
    levels = resolution_levels(tuple(latent["samples"].shape[-2:]), target_hw, levels_count)
    settings = {"target_hw": list(target_hw), "stages": [
        {"sampler": stage["sampler_name"], "scheduler": stage["scheduler"],
         "cfg": stage["cfg"], "sigmas": stage["sigmas"].tolist()}
        for stage in stages]}
    if mode == "calibrated":
        data = json.loads(calibration)
        if data.get("schema") != "krea2_speed_residual_v1" or data.get("settings", {}).get("stages") != settings["stages"]:
            raise ValueError("SPEED calibration does not match these sampling settings. Rerun measure mode.")
        fits = data["fits"]
        if len(fits) != len(stages):
            raise ValueError("SPEED calibration is missing a stage fit. Rerun measure mode.")
    elif mode == "measure":
        data = {"schema": "krea2_speed_residual_v1", "settings": settings,
                "basis": "empirical_residual_x_minus_denoised", "fits": []}
        # Measure the exact two-model trajectory at full resolution.
        latent = latent.copy()
        latent["samples"] = torch.nn.functional.interpolate(
            latent["samples"].flatten(0, -3).unsqueeze(1), size=target_hw, mode="bilinear", align_corners=False
        ).reshape(*latent["samples"].shape[:-2], *target_hw)
    else:
        raise ValueError(f"Unknown SPEED mode: {mode}")

    transitions = []
    level = 0
    first = True
    for stage_index, stage in enumerate(stages):
        sigmas = stage["sigmas"].clone()
        args = {key: value for key, value in stage.items() if key != "sigmas"}
        if mode == "measure":
            measurement = ResidualMeasurement()
            latent = sample(**args, seed=seed, latent=latent, sigmas=sigmas,
                            disable_noise=not first, observer=measurement)
            data["fits"].append(measurement.fit())
            first = False
            continue

        start = 0
        while start < len(sigmas) - 1:
            if stage_index == len(stages) - 1 and start == len(sigmas) - 2 and level < len(levels) - 1:
                if first:
                    # A one-step trajectory has no noisy intermediate to expand.
                    raise ValueError("SPEED needs at least two denoising steps when growing resolution.")
                level = len(levels) - 1
                latent, aligned = expand_latent(latent, stage["model"], levels[level], float(sigmas[start]), (seed + level) % (2**64))
                transitions.append({"stage": stage_index + 1, "step": start, "size": list(levels[level]),
                                    "sigma": float(sigmas[start]), "aligned_sigma": aligned})
                sigmas[start] = aligned
            end = len(sigmas) - 1
            if level < len(levels) - 1:
                activation = threshold(fits[stage_index], levels[level], delta)
                # Keep at least one denoising step between resolution changes.
                end = next((i for i in range(start + 1, len(sigmas) - 1)
                            if float(sigmas[i]) <= activation), end)
                if stage_index == len(stages) - 1:
                    end = min(end, max(start + 1, len(sigmas) - 2))
            latent = sample(**args, seed=seed, latent=latent, sigmas=sigmas[start:end + 1], disable_noise=not first)
            first = False
            if end == len(sigmas) - 1:
                break
            next_level = level + 1
            if stage_index == len(stages) - 1 and end == len(sigmas) - 2:
                next_level = len(levels) - 1
            sigma = float(sigmas[end])
            latent, aligned = expand_latent(latent, stage["model"], levels[next_level], sigma, (seed + next_level) % (2**64))
            sigmas[end] = aligned
            transitions.append({"stage": stage_index + 1, "step": end,
                                "size": list(levels[next_level]), "sigma": sigma, "aligned_sigma": aligned})
            level = next_level
            start = end
    data["transitions"] = transitions
    data["run_target_hw"] = list(target_hw)
    data["note"] = "Re-measure after changing checkpoints, LoRAs, conditioning, model sampling, sampler, scheduler, steps or CFG. Dimensions may change: thresholds use the current sizes, while spectrum reuse is approximate. Consider re-measuring for large resolution or aspect-ratio changes. Fits are empirical, not Krea-validated paper presets."
    return latent, json.dumps(data, indent=2, allow_nan=False)


def expand_latent(latent, model, target_hw, sigma, seed):
    latent_format = model.get_model_object("latent_format")
    # ComfyUI returns VAE-space x_t/(1-t); expand in normalized x_t space.
    state = latent_format.process_in(latent["samples"]) * (1 - sigma)
    state, aligned = expand(state, target_hw, sigma, seed, latent.get("batch_index"))
    result = latent.copy()
    result["samples"] = latent_format.process_out(state / (1 - aligned))
    return result, aligned
