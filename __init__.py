import importlib
import math
import random
from pathlib import Path

import torch

import comfy.latent_formats
import comfy.model_management
import comfy.model_patcher
import comfy.model_sampling
import comfy.sample
import comfy.samplers
import comfy.utils
import latent_preview
import nodes

from .wildcards import AshenWildcard
from . import speed


FIXED_ASPECT_RATIOS = {
    "1:1": (1.0, 1.0),
    "4:5": (4.0, 5.0),
    "5:4": (5.0, 4.0),
    "2:3": (2.0, 3.0),
    "3:2": (3.0, 2.0),
    "3:4": (3.0, 4.0),
    "4:3": (4.0, 3.0),
    "9:16": (9.0, 16.0),
    "16:9": (16.0, 9.0),
    "2.35:1": (2.35, 1.0),
    "21:9": (21.0, 9.0),
}


RANDOM_ASPECT_RATIO_MODES = {
    "Random": tuple(FIXED_ASPECT_RATIOS),
    "Random Vertical": tuple(
        name for name, (width, height) in FIXED_ASPECT_RATIOS.items() if height > width
    ),
    "Random Horizontal": tuple(
        name for name, (width, height) in FIXED_ASPECT_RATIOS.items() if width > height
    ),
    "Random Constrained": ("1:1", "4:5", "5:4", "2:3", "3:2", "3:4", "4:3"),
}

ASPECT_RATIOS = {
    "Auto": None,
    **dict.fromkeys(RANDOM_ASPECT_RATIO_MODES),
    **FIXED_ASPECT_RATIOS,
}

UPSCALE_METHODS = ["nearest-exact", "bilinear", "area", "bicubic", "bislerp", "sesquilsr_wan21"]


def _round_to_multiple(value, multiple):
    if multiple <= 1:
        return int(round(value))
    return int(round(value / multiple) * multiple)


def _resolve_aspect_ratio(aspect_ratio, random_seed):
    if aspect_ratio not in RANDOM_ASPECT_RATIO_MODES:
        return aspect_ratio

    aspect_names = RANDOM_ASPECT_RATIO_MODES[aspect_ratio]
    return aspect_names[random.Random(random_seed).randrange(len(aspect_names))]


def _dimensions_for(aspect_ratio, megapixels, multiple, random_seed=0):
    selected_aspect_ratio = _resolve_aspect_ratio(aspect_ratio, random_seed)
    ratio_w, ratio_h = FIXED_ASPECT_RATIOS[selected_aspect_ratio]
    total_pixels = megapixels * 1024 * 1024
    scale = math.sqrt(total_pixels / (ratio_w * ratio_h))
    width = max(multiple, _round_to_multiple(ratio_w * scale, multiple))
    height = max(multiple, _round_to_multiple(ratio_h * scale, multiple))
    return width, height


def _closest_aspect_ratio(width, height):
    if width <= 0 or height <= 0:
        raise ValueError("Width and height must be positive.")

    target_ratio = width / height

    return min(
        FIXED_ASPECT_RATIOS,
        key=lambda name: abs(
            math.log(target_ratio / (
                FIXED_ASPECT_RATIOS[name][0] /
                FIXED_ASPECT_RATIOS[name][1]
            ))
        ),
    )


def _krea2_raw_shift(width, height):
    min_tokens = 256
    max_tokens = 6400
    min_shift = 0.5
    max_shift = 1.15
    sampling_width = math.ceil(width / 16) * 16
    sampling_height = math.ceil(height / 16) * 16
    image_tokens = sampling_width * sampling_height / (8 * 8 * 2 * 2)
    slope = (max_shift - min_shift) / (max_tokens - min_tokens)
    return slope * image_tokens + (min_shift - slope * min_tokens)


def _sigma_schedule(model, steps, sampler_name, scheduler):
    device = getattr(model, "load_device", comfy.model_management.get_torch_device())
    sampler = comfy.samplers.KSampler(
        model,
        steps=steps,
        device=device,
        sampler=sampler_name,
        scheduler=scheduler,
        denoise=1.0,
        model_options=model.model_options,
    )
    return sampler.sigmas.detach().cpu()


def _clamp(value, low, high):
    return max(low, min(high, value))


def _percent_schedule_index(steps, sigmas, handoff_percent, stage_name):
    max_index = len(sigmas) - 2
    if max_index < 1:
        raise ValueError(
            f"{stage_name} must produce at least one non-terminal handoff sigma."
        )
    requested = round(steps * handoff_percent / 100.0)
    return _clamp(requested, 1, max_index)


def _nearest_schedule_index(
    sigmas,
    boundary_sigma,
    minimum_index,
    stage_name,
):
    max_index = len(sigmas) - 2
    if max_index < minimum_index:
        raise ValueError(
            f"{stage_name} does not have enough non-terminal sigmas for this handoff."
        )

    boundary = float(boundary_sigma)
    if boundary <= 0.0:
        raise ValueError("The handoff sigma must be greater than zero.")
    if boundary >= float(sigmas[0]):
        raise ValueError(
            f"The handoff sigma is outside the {stage_name} schedule. "
            "Use compatible model sampling settings or move the handoff later."
        )

    candidates = [
        idx
        for idx in range(minimum_index, max_index + 1)
        if float(sigmas[idx - 1]) > boundary
    ]
    if not candidates:
        raise ValueError(
            f"Could not find a valid {stage_name} handoff step. "
            "Use compatible model sampling settings or move the handoffs farther apart."
        )

    return min(candidates, key=lambda idx: abs(float(sigmas[idx]) - boundary))


def _build_sigma_pair(stage1_model, stage2_model, stage1_steps, stage2_steps, stage1_sampler, stage1_scheduler, stage2_sampler, stage2_scheduler, handoff_percent):
    stage1_sigmas = _sigma_schedule(stage1_model, stage1_steps, stage1_sampler, stage1_scheduler)
    stage2_sigmas = _sigma_schedule(stage2_model, stage2_steps, stage2_sampler, stage2_scheduler)

    stage1_end = _percent_schedule_index(
        stage1_steps,
        stage1_sigmas,
        handoff_percent,
        "stage 1",
    )
    boundary_sigma = stage1_sigmas[stage1_end].clone()
    stage2_start = _nearest_schedule_index(
        stage2_sigmas,
        boundary_sigma,
        1,
        "stage 2",
    )

    stage1_custom = stage1_sigmas[:stage1_end + 1].clone()
    stage2_custom = stage2_sigmas[stage2_start:].clone()
    stage2_custom[0] = boundary_sigma

    return stage1_custom, stage2_custom, stage1_end, stage2_start, float(boundary_sigma)


def _build_sigma_triplet(
    stage1_model,
    stage2_model,
    stage1_steps,
    stage2_steps,
    stage1_sampler,
    stage1_scheduler,
    stage2_sampler,
    stage2_scheduler,
    handoff_percent,
    stage3_handoff_percent,
):
    stage1_full = _sigma_schedule(
        stage1_model,
        stage1_steps,
        stage1_sampler,
        stage1_scheduler,
    )
    stage2_full = _sigma_schedule(
        stage2_model,
        stage2_steps,
        stage2_sampler,
        stage2_scheduler,
    )

    stage3_start = _percent_schedule_index(
        stage1_steps,
        stage1_full,
        stage3_handoff_percent,
        "stage 1",
    )
    stage2_end_sigma = stage1_full[stage3_start].clone()

    stage1_custom = None
    stage1_end = None
    stage1_end_sigma = None
    if handoff_percent <= 0.0:
        stage2_start = 0
    else:
        stage1_end = _percent_schedule_index(
            stage1_steps,
            stage1_full,
            handoff_percent,
            "stage 1",
        )
        stage1_end_sigma = stage1_full[stage1_end].clone()
        stage1_custom = stage1_full[:stage1_end + 1].clone()
        stage2_start = _nearest_schedule_index(
            stage2_full,
            stage1_end_sigma,
            1,
            "stage 2",
        )

        if float(stage2_end_sigma) >= float(stage1_end_sigma):
            raise ValueError(
                "stage3_handoff_percent must produce a later denoising sigma than "
                "handoff_percent. Move the handoffs farther apart or use compatible "
                "model sampling settings."
            )

    stage2_end = _nearest_schedule_index(
        stage2_full,
        stage2_end_sigma,
        stage2_start + 1,
        "stage 2",
    )
    stage2_custom = torch.cat(
        (stage2_full[stage2_start:stage2_end], stage2_end_sigma.reshape(1))
    )
    if stage1_end_sigma is not None:
        stage2_custom[0] = stage1_end_sigma

    stage3_custom = stage1_full[stage3_start:].clone()
    stage3_custom[0] = stage2_end_sigma

    return (
        stage1_custom,
        stage2_custom,
        stage3_custom,
        stage1_end,
        stage2_start,
        stage2_end,
        stage3_start,
        None if stage1_end_sigma is None else float(stage1_end_sigma),
        float(stage2_end_sigma),
    )


def _continuation_seed(seed, offset):
    # Stochastic samplers restart their RNG on each call; ComfyUI also adds one to CPU sampler seeds.
    return (seed + offset) % (2**64 - 1)


def _sample_with_sigmas(model, seed, cfg, sampler_name, scheduler, positive, negative, latent, sigmas, disable_noise, observer=None):
    latent_image = latent["samples"]
    latent_image = comfy.sample.fix_empty_latent_channels(
        model,
        latent_image,
        latent.get("downscale_ratio_spacial", None),
        latent.get("downscale_ratio_temporal", None),
    )

    if disable_noise:
        noise = torch.zeros(latent_image.size(), dtype=latent_image.dtype, layout=latent_image.layout, device="cpu")
    else:
        batch_inds = latent["batch_index"] if "batch_index" in latent else None
        noise = comfy.sample.prepare_noise(latent_image, seed, batch_inds)

    noise_mask = latent.get("noise_mask", None)
    steps = max(1, len(sigmas) - 1)
    preview_callback = latent_preview.prepare_callback(model, steps)
    def callback(step, denoised, x, total_steps):
        if observer is not None:
            observer(step, denoised, x, total_steps)
        if preview_callback is not None:
            preview_callback(step, denoised, x, total_steps)
    disable_pbar = not comfy.utils.PROGRESS_BAR_ENABLED
    device = getattr(model, "load_device", comfy.model_management.get_torch_device())

    samples = comfy.sample.sample(
        model,
        noise,
        steps,
        cfg,
        sampler_name,
        scheduler,
        positive,
        negative,
        latent_image,
        denoise=1.0,
        disable_noise=disable_noise,
        force_full_denoise=False,
        noise_mask=noise_mask,
        sigmas=sigmas.to(device),
        callback=callback,
        disable_pbar=disable_pbar,
        seed=seed,
    )

    out = latent.copy()
    out.pop("downscale_ratio_spacial", None)
    out.pop("downscale_ratio_temporal", None)
    out["samples"] = samples
    return out


def _zero_out_conditioning(conditioning):
    out = []
    for item in conditioning:
        metadata = item[1].copy()
        pooled_output = metadata.get("pooled_output", None)
        if pooled_output is not None:
            metadata["pooled_output"] = torch.zeros_like(pooled_output)
        conditioning_lyrics = metadata.get("conditioning_lyrics", None)
        if conditioning_lyrics is not None:
            metadata["conditioning_lyrics"] = torch.zeros_like(conditioning_lyrics)
        out.append([torch.zeros_like(item[0]), metadata])
    return out


def _latent_spatial_downscale(model):
    latent_format = model.get_model_object("latent_format")
    return getattr(latent_format, "spacial_downscale_ratio", 8)


def _target_latent_size(latent_hw, model, final_width, final_height):
    latent_height, latent_width = latent_hw
    downscale = _latent_spatial_downscale(model)
    current_width = latent_width * downscale
    current_height = latent_height * downscale

    if final_width == 0:
        final_width = max(64, round(current_width * final_height / current_height))
    elif final_height == 0:
        final_height = max(64, round(current_height * final_width / current_width))

    final_width = max(64, int(final_width))
    final_height = max(64, int(final_height))

    target_latent_width = max(1, round(final_width / downscale))
    target_latent_height = max(1, round(final_height / downscale))
    return target_latent_width, target_latent_height


def _will_upscale_latent(latent, source_model, target_model, final_width, final_height):
    if final_width == 0 and final_height == 0:
        return False

    samples = latent["samples"]
    height, width = samples.shape[-2:]
    input_downscale = latent.get("downscale_ratio_spacial")
    source_downscale = _latent_spatial_downscale(source_model)
    # Match the spatial conversion in fix_empty_latent_channels before choosing the handoff sigma.
    if input_downscale is not None and input_downscale != source_downscale and torch.count_nonzero(samples) == 0:
        ratio = input_downscale / source_downscale
        height, width = round(height * ratio), round(width * ratio)

    target_size = _target_latent_size((height, width), target_model, final_width, final_height)
    return target_size != (width, height)


def _sesqui_upscale(samples, model, target_width, target_height):
    if not isinstance(model.get_model_object("latent_format"), comfy.latent_formats.Wan21):
        raise ValueError("sesquilsr_wan21 requires a Wan 2.1 VAE latent format, such as Krea 2.")
    if "SesquiLatentUpscale" not in nodes.NODE_CLASS_MAPPINGS:
        raise RuntimeError("Install SesquiLSR in custom_nodes and restart ComfyUI to use sesquilsr_wan21.")
    if samples.ndim not in (4, 5) or samples.shape[1] != 16:
        raise ValueError("sesquilsr_wan21 expects [B, 16, H, W] or [B, 16, T, H, W] latents.")

    # SesquiLSR adds its package to sys.path when its custom node is loaded.
    sesqui = importlib.import_module("sesqui_lsr")
    weights = Path(sesqui.__file__).resolve().parent.parent / "models" / "upscaler_Wan21.safetensors"
    upscaler = sesqui.LatentUpscaler(in_channels=16)
    upscaler.load_state_dict(comfy.utils.load_torch_file(str(weights), safe_load=True))
    upscaler.eval()
    device = comfy.model_management.get_torch_device()
    patcher = comfy.model_patcher.CoreModelPatcher(upscaler, load_device=device, offload_device=torch.device("cpu"))
    working_pixels = max(4 * samples.shape[-2] * samples.shape[-1], target_height * target_width)
    # Sampler outputs are already in raw VAE space; do not apply Wan normalization again.
    frames = samples.movedim(1, -3).reshape(-1, 16, *samples.shape[-2:])
    result = torch.empty((frames.shape[0], 16, target_height, target_width), device=samples.device, dtype=samples.dtype)
    try:
        comfy.model_management.load_models_gpu([patcher], memory_required=working_pixels * 128 * 4 * 16, force_full_load=True)
        for index in range(frames.shape[0]):
            frame = frames[index:index + 1].to(device=device, dtype=torch.float32)
            result[index:index + 1] = upscaler(frame, (target_height, target_width)).to(device=samples.device, dtype=samples.dtype)
    finally:
        patcher.detach()
    if samples.ndim == 5:
        result = result.reshape(samples.shape[0], samples.shape[2], 16, target_height, target_width).movedim(2, 1)
    return result


def _upscale_latent_if_needed(latent, model, final_width, final_height, upscale_method):
    if final_width == 0 and final_height == 0:
        return latent, False

    samples = latent["samples"]
    target_latent_width, target_latent_height = _target_latent_size(samples.shape[-2:], model, final_width, final_height)

    if target_latent_width == samples.shape[-1] and target_latent_height == samples.shape[-2]:
        return latent, False

    out = latent.copy()
    if upscale_method == "sesquilsr_wan21":
        out["samples"] = _sesqui_upscale(samples, model, target_latent_width, target_latent_height)
        return out, True
    out["samples"] = comfy.utils.common_upscale(
        samples,
        target_latent_width,
        target_latent_height,
        upscale_method,
        "disabled",
    )
    return out, True


class KreaDualResolutionSelector:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "aspect_ratio": (
                    list(ASPECT_RATIOS.keys()),
                    {"default": "1:1"},
                ),
                "base_megapixels": (
                    "FLOAT",
                    {"default": 1.0, "min": 0.1, "max": 16.0, "step": 0.1},
                ),
                "final_megapixels": (
                    "FLOAT",
                    {"default": 2.0, "min": 0.1, "max": 16.0, "step": 0.1},
                ),
                "multiple": (
                    "INT",
                    {"default": 16, "min": 8, "max": 128, "step": 8},
                ),
                "random_seed": (
                    "INT",
                    {
                        "default": 0,
                        "min": 0,
                        "max": 0xffffffffffffffff,
                        "control_after_generate": True,
                        "advanced": True,
                    },
                ),
            },
            "optional": {
                "width": ("INT", {"forceInput": True}),
                "height": ("INT", {"forceInput": True}),
            },
        }

    RETURN_TYPES = ("INT", "INT", "INT", "INT", "FLOAT", "INT")
    RETURN_NAMES = (
        "base_width",
        "base_height",
        "final_width",
        "final_height",
        "scale_by",
        "seed",
    )
    FUNCTION = "execute"
    CATEGORY = "Ashen3"

    def execute(
        self,
        aspect_ratio,
        base_megapixels,
        final_megapixels,
        multiple,
        random_seed=0,
        width=None,
        height=None,
    ):
        if aspect_ratio == "Auto":
            if width is None or height is None:
                raise ValueError(
                    "Auto aspect ratio requires width and height inputs."
                )

            aspect_ratio = _closest_aspect_ratio(width, height)

        aspect_ratio = _resolve_aspect_ratio(
            aspect_ratio, random_seed
        )

        base_width, base_height = _dimensions_for(
            aspect_ratio, base_megapixels, multiple
        )

        final_width, final_height = _dimensions_for(
            aspect_ratio, final_megapixels, multiple
        )

        scale_by = math.sqrt(
            (final_width * final_height) /
            (base_width * base_height)
        )

        return (
            base_width,
            base_height,
            final_width,
            final_height,
            scale_by,
            random_seed,
        )


class Krea2ModelSampling:
    MODES = ["raw_dynamic", "turbo_fixed", "manual"]

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "sampling_mode": (
                    cls.MODES,
                    {
                        "default": "raw_dynamic",
                        "tooltip": (
                            "Raw uses Krea 2's official resolution-dependent shift. "
                            "Turbo pins the shift to 1.15. Manual uses manual_shift."
                        ),
                    },
                ),
                "width": (
                    "INT",
                    {
                        "default": 1024,
                        "min": 16,
                        "max": nodes.MAX_RESOLUTION,
                        "step": 8,
                        "tooltip": "Sampling width; used only by raw_dynamic.",
                    },
                ),
                "height": (
                    "INT",
                    {
                        "default": 1024,
                        "min": 16,
                        "max": nodes.MAX_RESOLUTION,
                        "step": 8,
                        "tooltip": "Sampling height; used only by raw_dynamic.",
                    },
                ),
                "manual_shift": (
                    "FLOAT",
                    {
                        "default": 1.15,
                        "min": 0.0,
                        "max": 100.0,
                        "step": 0.01,
                        "round": False,
                        "advanced": True,
                        "tooltip": "Constant shift used only by manual mode.",
                    },
                ),
            }
        }

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "patch"
    CATEGORY = "Ashen3"

    def patch(self, model, sampling_mode, width, height, manual_shift=1.15):
        if sampling_mode == "raw_dynamic":
            shift = _krea2_raw_shift(width, height)
        elif sampling_mode == "turbo_fixed":
            shift = 1.15
        elif sampling_mode == "manual":
            shift = manual_shift
        else:
            raise ValueError(f"Unknown Krea 2 sampling mode: {sampling_mode}")

        class ModelSamplingKrea2(
            comfy.model_sampling.ModelSamplingFlux,
            comfy.model_sampling.CONST,
        ):
            pass

        model_sampling = ModelSamplingKrea2(model.model.model_config)
        model_sampling.set_parameters(shift=shift)
        patched_model = model.clone()
        patched_model.add_object_patch("model_sampling", model_sampling)

        print(
            "Krea 2 Model Sampling: "
            f"mode={sampling_mode}, shift={shift:.8f}, width={width}, height={height}"
        )
        return (patched_model,)


class KreaTwoStageSampler:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "stage1_model": ("MODEL",),
                "stage2_model": ("MODEL",),
                "positive": ("CONDITIONING",),
                "negative": ("CONDITIONING",),
                "latent_image": ("LATENT",),
                "seed": ("INT", {"default": 0, "min": 0, "max": 0xffffffffffffffff, "control_after_generate": True}),
                "handoff_percent": (
                    "FLOAT",
                    {
                        "default": 16.67,
                        "min": 0.0,
                        "max": 100.0,
                        "step": 0.01,
                        "round": 0.01,
                        "tooltip": (
                            "Point in the denoising process where stage 1 hands off to stage 2. "
                            "0% uses only stage 2; 100% uses only stage 1."
                        ),
                    },
                ),
                "stage1_steps": ("INT", {"default": 52, "min": 2, "max": 10000}),
                "stage1_cfg": ("FLOAT", {"default": 4.0, "min": 0.0, "max": 100.0, "step": 0.1, "round": 0.01}),
                "stage1_sampler_name": (comfy.samplers.KSampler.SAMPLERS,),
                "stage1_scheduler": (comfy.samplers.KSampler.SCHEDULERS,),
                "stage2_steps": ("INT", {"default": 12, "min": 2, "max": 10000}),
                "stage2_cfg": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 100.0, "step": 0.1, "round": 0.01}),
                "stage2_sampler_name": (comfy.samplers.KSampler.SAMPLERS,),
                "stage2_scheduler": (comfy.samplers.KSampler.SCHEDULERS,),
                "final_width": ("INT", {"default": 0, "min": 0, "max": nodes.MAX_RESOLUTION, "step": 8}),
                "final_height": ("INT", {"default": 0, "min": 0, "max": nodes.MAX_RESOLUTION, "step": 8}),
                "upscale_method": (UPSCALE_METHODS, {"default": "bislerp", "advanced": True}),
            },
            "optional": {
                "stage2_positive_optional": ("CONDITIONING", {"tooltip": "Stage 2 positive conditioning. Uses positive when unconnected."}),
                "stage2_negative_optional": ("CONDITIONING", {"tooltip": "Stage 2 negative conditioning. Uses negative when unconnected; zeroed at stage 2 CFG 1."}),
            },
        }

    RETURN_TYPES = ("LATENT",)
    RETURN_NAMES = ("latent",)
    FUNCTION = "sample"
    CATEGORY = "Ashen3"

    def sample(
        self,
        stage1_model,
        stage2_model,
        positive,
        negative,
        latent_image,
        seed,
        handoff_percent,
        stage1_steps,
        stage1_cfg,
        stage1_sampler_name,
        stage1_scheduler,
        stage2_steps,
        stage2_cfg,
        stage2_sampler_name,
        stage2_scheduler,
        final_width,
        final_height,
        upscale_method="bislerp",
        stage2_positive_optional=None,
        stage2_negative_optional=None,
    ):
        stage2_positive = positive if stage2_positive_optional is None else stage2_positive_optional
        stage2_negative = negative if stage2_negative_optional is None else stage2_negative_optional
        if handoff_percent <= 0.0:
            stage2_sigmas = _sigma_schedule(
                stage2_model,
                stage2_steps,
                stage2_sampler_name,
                stage2_scheduler,
            )
            stage2_input, did_upscale = _upscale_latent_if_needed(
                latent_image,
                stage2_model,
                final_width,
                final_height,
                upscale_method,
            )
            stage2_negative = (
                _zero_out_conditioning(stage2_negative)
                if math.isclose(stage2_cfg, 1.0, rel_tol=0.0, abs_tol=1e-6)
                else stage2_negative
            )
            print(
                "Krea Two-Stage Sampler: "
                f"stage2_only=true, stage2_steps={len(stage2_sigmas) - 1}, "
                f"resized_input={str(did_upscale).lower()}"
            )
            stage2 = _sample_with_sigmas(
                stage2_model,
                seed,
                stage2_cfg,
                stage2_sampler_name,
                stage2_scheduler,
                stage2_positive,
                stage2_negative,
                stage2_input,
                stage2_sigmas,
                disable_noise=False,
            )
            return (stage2,)

        if handoff_percent >= 100.0:
            stage1_sigmas = _sigma_schedule(
                stage1_model,
                stage1_steps,
                stage1_sampler_name,
                stage1_scheduler,
            )
            print(
                "Krea Two-Stage Sampler: "
                f"stage1_only=true, stage1_steps={len(stage1_sigmas) - 1}"
            )
            stage1 = _sample_with_sigmas(
                stage1_model,
                seed,
                stage1_cfg,
                stage1_sampler_name,
                stage1_scheduler,
                positive,
                negative,
                latent_image,
                stage1_sigmas,
                disable_noise=False,
            )
            return (stage1,)

        stage1_sigmas, stage2_sigmas, stage1_end, stage2_start, boundary_sigma = _build_sigma_pair(
            stage1_model,
            stage2_model,
            stage1_steps,
            stage2_steps,
            stage1_sampler_name,
            stage1_scheduler,
            stage2_sampler_name,
            stage2_scheduler,
            handoff_percent,
        )
        upscale_requested = _will_upscale_latent(latent_image, stage1_model, stage2_model, final_width, final_height)
        stage1_run_sigmas = stage1_sigmas.clone()
        if upscale_requested:
            stage1_run_sigmas[-1] = 0.0

        print(
            "Krea Two-Stage Sampler: "
            f"stage1_end={stage1_end}, stage2_start={stage2_start}, boundary_sigma={boundary_sigma:.8f}, "
            f"noise_mode={'fresh_high_res' if upscale_requested else 'carry_leftover'}"
        )

        stage1 = _sample_with_sigmas(
            stage1_model,
            seed,
            stage1_cfg,
            stage1_sampler_name,
            stage1_scheduler,
            positive,
            negative,
            latent_image,
            stage1_run_sigmas,
            disable_noise=False,
        )

        stage1, did_upscale = _upscale_latent_if_needed(stage1, stage2_model, final_width, final_height, upscale_method)
        stage2_negative = _zero_out_conditioning(stage2_negative) if math.isclose(stage2_cfg, 1.0, rel_tol=0.0, abs_tol=1e-6) else stage2_negative

        stage2 = _sample_with_sigmas(
            stage2_model,
            seed if did_upscale else _continuation_seed(seed, 1),
            stage2_cfg,
            stage2_sampler_name,
            stage2_scheduler,
            stage2_positive,
            stage2_negative,
            stage1,
            stage2_sigmas,
            disable_noise=not did_upscale,
        )

        return (stage2,)


class KreaTwoStageSPEEDSampler(KreaTwoStageSampler):
    @classmethod
    def INPUT_TYPES(cls):
        inputs = super().INPUT_TYPES()
        inputs["required"].pop("upscale_method")
        inputs["required"].update({
            "speed_mode": (["measure", "calibrated"], {"default": "measure", "tooltip": "Measure runs both stages at full resolution. Paste its calibration output below, then select calibrated."}),
            "resolution_levels": ("INT", {"default": 4, "min": 2, "max": 64, "tooltip": "DCT resolution levels from input size to final size, independent of the model handoff. Short schedules may combine levels."}),
            "delta": ("FLOAT", {"default": 0.005, "min": 0.0001, "max": 0.5, "step": 0.001}),
            "calibration": ("STRING", {"default": "", "multiline": True, "dynamicPrompts": False, "tooltip": "JSON from measure mode with these models and sampling settings. Re-measure when models, LoRAs or conditioning change."}),
        })
        return inputs

    RETURN_TYPES = ("LATENT", "STRING")
    RETURN_NAMES = ("latent", "calibration")

    def sample(self, stage1_model, stage2_model, positive, negative, latent_image, seed,
               handoff_percent, stage1_steps, stage1_cfg, stage1_sampler_name, stage1_scheduler,
               stage2_steps, stage2_cfg, stage2_sampler_name, stage2_scheduler, final_width,
               final_height, speed_mode="measure", resolution_levels=4, delta=0.005,
               calibration="", stage2_positive_optional=None, stage2_negative_optional=None):
        stage2_positive = positive if stage2_positive_optional is None else stage2_positive_optional
        stage2_negative = negative if stage2_negative_optional is None else stage2_negative_optional
        if math.isclose(stage2_cfg, 1.0, rel_tol=0.0, abs_tol=1e-6):
            stage2_negative = _zero_out_conditioning(stage2_negative)
        stages = []
        if 0 < handoff_percent < 100:
            sigmas1, sigmas2, _, _, _ = _build_sigma_pair(
                stage1_model, stage2_model, stage1_steps, stage2_steps,
                stage1_sampler_name, stage1_scheduler, stage2_sampler_name, stage2_scheduler, handoff_percent)
        elif handoff_percent >= 100:
            sigmas1 = _sigma_schedule(stage1_model, stage1_steps, stage1_sampler_name, stage1_scheduler)
        else:
            sigmas2 = _sigma_schedule(stage2_model, stage2_steps, stage2_sampler_name, stage2_scheduler)
        if handoff_percent > 0:
            stages.append(dict(model=stage1_model, cfg=stage1_cfg, sampler_name=stage1_sampler_name,
                               scheduler=stage1_scheduler, positive=positive, negative=negative, sigmas=sigmas1))
        if handoff_percent < 100:
            stages.append(dict(model=stage2_model, cfg=stage2_cfg, sampler_name=stage2_sampler_name,
                               scheduler=stage2_scheduler, positive=stage2_positive, negative=stage2_negative, sigmas=sigmas2))
        for stage in stages:
            model = stage["model"]
            if not isinstance(model.get_model_object("latent_format"), comfy.latent_formats.Wan21):
                raise ValueError("Krea 2 SPEED requires Wan 2.1 VAE latents.")
            if not isinstance(model.get_model_object("model_sampling"), comfy.model_sampling.CONST):
                raise ValueError("Krea 2 SPEED requires flow-matching model sampling.")
            values = stage["sigmas"].tolist()
            if not all(0 <= value <= 1 for value in values) or not all(a > b for a, b in zip(values, values[1:])):
                raise ValueError("Krea 2 SPEED requires strictly descending flow sigmas in [0, 1].")
        if not 0 < delta < 1 or resolution_levels < 2:
            raise ValueError("SPEED requires 0 < delta < 1 and at least two resolution levels.")
        latent = latent_image.copy()
        latent["samples"] = comfy.sample.fix_empty_latent_channels(
            stages[0]["model"], latent["samples"], latent.get("downscale_ratio_spacial"), latent.get("downscale_ratio_temporal"))
        latent.pop("downscale_ratio_spacial", None)
        latent.pop("downscale_ratio_temporal", None)
        if final_width == 0 and final_height == 0:
            target_hw = tuple(latent["samples"].shape[-2:])
        else:
            width, height = _target_latent_size(latent["samples"].shape[-2:], stages[-1]["model"], final_width, final_height)
            target_hw = (height, width)
        return speed.run(stages, latent, seed, target_hw, resolution_levels, speed_mode,
                         calibration, delta, _sample_with_sigmas)


class KreaThreeStageSampler(KreaTwoStageSampler):
    @classmethod
    def INPUT_TYPES(cls):
        inputs = super().INPUT_TYPES()
        required = {}
        for name, definition in inputs["required"].items():
            required[name] = definition
            if name == "handoff_percent":
                required["stage3_handoff_percent"] = (
                    "FLOAT",
                    {
                        "default": 83.33,
                        "min": 0.0,
                        "max": 100.0,
                        "step": 0.01,
                        "round": 0.01,
                        "tooltip": (
                            "Point in the denoising process where stage 2 hands off "
                            "to stage 3. Stage 3 reuses all stage 1 settings. This "
                            "must be greater than or equal to handoff_percent."
                        ),
                    },
                )
        inputs["required"] = required
        return inputs

    def sample(
        self,
        stage1_model,
        stage2_model,
        positive,
        negative,
        latent_image,
        seed,
        handoff_percent,
        stage3_handoff_percent,
        stage1_steps,
        stage1_cfg,
        stage1_sampler_name,
        stage1_scheduler,
        stage2_steps,
        stage2_cfg,
        stage2_sampler_name,
        stage2_scheduler,
        final_width,
        final_height,
        upscale_method="bislerp",
        stage2_positive_optional=None,
        stage2_negative_optional=None,
    ):
        if stage3_handoff_percent < handoff_percent:
            raise ValueError(
                "stage3_handoff_percent must be greater than or equal to "
                "handoff_percent."
            )

        if stage3_handoff_percent >= 100.0:
            return super().sample(
                stage1_model,
                stage2_model,
                positive,
                negative,
                latent_image,
                seed,
                handoff_percent,
                stage1_steps,
                stage1_cfg,
                stage1_sampler_name,
                stage1_scheduler,
                stage2_steps,
                stage2_cfg,
                stage2_sampler_name,
                stage2_scheduler,
                final_width,
                final_height,
                upscale_method,
                stage2_positive_optional=stage2_positive_optional,
                stage2_negative_optional=stage2_negative_optional,
            )

        stage1_negative = negative

        if math.isclose(
            stage3_handoff_percent,
            handoff_percent,
            rel_tol=0.0,
            abs_tol=1e-9,
        ):
            if stage3_handoff_percent <= 0.0:
                stage3_sigmas = _sigma_schedule(
                    stage1_model,
                    stage1_steps,
                    stage1_sampler_name,
                    stage1_scheduler,
                )
                stage3_input, did_upscale = _upscale_latent_if_needed(
                    latent_image,
                    stage1_model,
                    final_width,
                    final_height,
                    upscale_method,
                )
                print(
                    "Krea Three-Stage Sampler: "
                    f"stage3_only=true, stage3_steps={len(stage3_sigmas) - 1}, "
                    f"resized_input={str(did_upscale).lower()}"
                )
                stage3 = _sample_with_sigmas(
                    stage1_model,
                    seed,
                    stage1_cfg,
                    stage1_sampler_name,
                    stage1_scheduler,
                    positive,
                    stage1_negative,
                    stage3_input,
                    stage3_sigmas,
                    disable_noise=False,
                )
                return (stage3,)

            stage1_full = _sigma_schedule(
                stage1_model,
                stage1_steps,
                stage1_sampler_name,
                stage1_scheduler,
            )
            stage3_start = _percent_schedule_index(
                stage1_steps,
                stage1_full,
                stage3_handoff_percent,
                "stage 1",
            )
            boundary_sigma = stage1_full[stage3_start].clone()
            stage1_sigmas = stage1_full[:stage3_start + 1].clone()
            stage3_sigmas = stage1_full[stage3_start:].clone()
            upscale_requested = _will_upscale_latent(
                latent_image,
                stage1_model,
                stage1_model,
                final_width,
                final_height,
            )
            stage1_run_sigmas = stage1_sigmas.clone()
            if upscale_requested:
                stage1_run_sigmas[-1] = 0.0

            print(
                "Krea Three-Stage Sampler: "
                f"stage2_skipped=true, stage1_end={stage3_start}, "
                f"stage3_start={stage3_start}, boundary_sigma={float(boundary_sigma):.8f}, "
                f"noise_mode={'fresh_high_res' if upscale_requested else 'carry_leftover'}"
            )
            stage1 = _sample_with_sigmas(
                stage1_model,
                seed,
                stage1_cfg,
                stage1_sampler_name,
                stage1_scheduler,
                positive,
                stage1_negative,
                latent_image,
                stage1_run_sigmas,
                disable_noise=False,
            )
            stage3_input, did_upscale = _upscale_latent_if_needed(
                stage1,
                stage1_model,
                final_width,
                final_height,
                upscale_method,
            )
            stage3 = _sample_with_sigmas(
                stage1_model,
                seed if did_upscale else _continuation_seed(seed, 2),
                stage1_cfg,
                stage1_sampler_name,
                stage1_scheduler,
                positive,
                stage1_negative,
                stage3_input,
                stage3_sigmas,
                disable_noise=not did_upscale,
            )
            return (stage3,)

        (
            stage1_sigmas,
            stage2_sigmas,
            stage3_sigmas,
            stage1_end,
            stage2_start,
            stage2_end,
            stage3_start,
            stage1_boundary_sigma,
            stage2_boundary_sigma,
        ) = _build_sigma_triplet(
            stage1_model,
            stage2_model,
            stage1_steps,
            stage2_steps,
            stage1_sampler_name,
            stage1_scheduler,
            stage2_sampler_name,
            stage2_scheduler,
            handoff_percent,
            stage3_handoff_percent,
        )

        if stage1_sigmas is None:
            stage2_input, did_upscale = _upscale_latent_if_needed(
                latent_image,
                stage2_model,
                final_width,
                final_height,
                upscale_method,
            )
            stage2_disable_noise = False
            stage1_log = "stage1_skipped=true"
        else:
            upscale_requested = _will_upscale_latent(
                latent_image,
                stage1_model,
                stage2_model,
                final_width,
                final_height,
            )
            stage1_run_sigmas = stage1_sigmas.clone()
            if upscale_requested:
                stage1_run_sigmas[-1] = 0.0
            stage1 = _sample_with_sigmas(
                stage1_model,
                seed,
                stage1_cfg,
                stage1_sampler_name,
                stage1_scheduler,
                positive,
                stage1_negative,
                latent_image,
                stage1_run_sigmas,
                disable_noise=False,
            )
            stage2_input, did_upscale = _upscale_latent_if_needed(
                stage1,
                stage2_model,
                final_width,
                final_height,
                upscale_method,
            )
            stage2_disable_noise = not did_upscale
            stage1_log = (
                f"stage1_end={stage1_end}, "
                f"stage1_boundary_sigma={stage1_boundary_sigma:.8f}"
            )

        stage2_positive = positive if stage2_positive_optional is None else stage2_positive_optional
        stage2_negative = negative if stage2_negative_optional is None else stage2_negative_optional
        stage2_negative = (
            _zero_out_conditioning(stage2_negative)
            if math.isclose(stage2_cfg, 1.0, rel_tol=0.0, abs_tol=1e-6)
            else stage2_negative
        )
        print(
            "Krea Three-Stage Sampler: "
            f"{stage1_log}, stage2_start={stage2_start}, stage2_end={stage2_end}, "
            f"stage3_start={stage3_start}, "
            f"stage2_boundary_sigma={stage2_boundary_sigma:.8f}, "
            f"noise_mode={'fresh_high_res' if not stage2_disable_noise else 'carry_leftover'}"
        )
        stage2 = _sample_with_sigmas(
            stage2_model,
            _continuation_seed(seed, 1) if stage2_disable_noise else seed,
            stage2_cfg,
            stage2_sampler_name,
            stage2_scheduler,
            stage2_positive,
            stage2_negative,
            stage2_input,
            stage2_sigmas,
            disable_noise=stage2_disable_noise,
        )
        stage3 = _sample_with_sigmas(
            stage1_model,
            _continuation_seed(seed, 2),
            stage1_cfg,
            stage1_sampler_name,
            stage1_scheduler,
            positive,
            stage1_negative,
            stage2,
            stage3_sigmas,
            disable_noise=True,
        )
        return (stage3,)

class SesquiLatentUpscaleWan21:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "latent": ("LATENT",),
                "width": (
                    "INT",
                    {"default": 1536, "min": 16, "max": 16384, "step": 16},
                ),
                "height": (
                    "INT",
                    {"default": 1536, "min": 16, "max": 16384, "step": 16},
                ),
            }
        }

    RETURN_TYPES = ("LATENT",)
    RETURN_NAMES = ("latent",)
    FUNCTION = "execute"
    CATEGORY = "Ashen3"

    def execute(self, model, latent, width, height):
        samples = latent["samples"]

        # Convert image dimensions to latent dimensions.
        target_width = width // 8
        target_height = height // 8

        result = latent.copy()

        result["samples"] = _sesqui_upscale(
            samples,
            model,
            target_width,
            target_height,
        )

        return (result,)

NODE_CLASS_MAPPINGS = {
    "AshenWildcard": AshenWildcard,
    "KreaDualResolutionSelector": KreaDualResolutionSelector,
    "Krea2ModelSampling": Krea2ModelSampling,
    "KreaTwoStageSampler": KreaTwoStageSampler,
    "KreaTwoStageSPEEDSampler": KreaTwoStageSPEEDSampler,
    "KreaThreeStageSampler": KreaThreeStageSampler,
    "SesquiLatentUpscaleWan21": SesquiLatentUpscaleWan21,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "AshenWildcard": "Ashen Wildcards",
    "KreaDualResolutionSelector": "Krea Dual Resolution Selector",
    "Krea2ModelSampling": "Krea 2 Model Sampling",
    "KreaTwoStageSampler": "Two-Stage Sampler",
    "KreaTwoStageSPEEDSampler": "Krea 2 Two-Stage SPEED Sampler",
    "KreaThreeStageSampler": "Three-Stage Sampler",
    "SesquiLatentUpscaleWan21": "Sesqui Latent Upscale (Wan 2.1)",
}

WEB_DIRECTORY = "./web"
