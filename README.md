# Krea 2 Two Stage Sampler (& More!)



This repo includes the following nodes for ComfyUI:



A Sigma-locked two-stage sampler with separate inputs for models for each.  The general thinking was to run several steps of a base/raw model for better variation between seeds, and then finish it off with an extracted turbo lora on the second stage for both speed and possibly higher quality. It also has support for running two resolutions, so you can run the first stage at a lower, faster resolution.  The neat thing is that you can choose a percentage and any amount of steps for the first and second stage and it will change over with the original noise (if not upscaling) at just the right sigma values.

I've also included a dual resolution node—select the aspect ratio and the base and final megapixels. It includes random modes covering all ratios, vertical ratios, horizontal ratios, or a constrained set (1:1, 4:5, 5:4, 2:3, 3:2, 3:4, and 4:3). The included aspect ratios are specifically tailored for Krea 2.

The three-stage sampler adds a final pass that reuses all of the stage 1 settings (including its model, steps, CFG, sampler, and scheduler). `handoff_percent` controls the stage 1 to stage 2 transition, while `stage3_handoff_percent` controls the later stage 2 to stage 3 transition.  This can be helpful if you want to apply negative conditioning to the beginning and end of a generation.

Both samplers accept `stage2_positive_optional` and `stage2_negative_optional` for separate stage 2 conditioning. Unconnected inputs reuse `positive` and `negative`; stages 1 and 3 use the original conditioning. At stage 2 CFG 1, the selected negative conditioning is zeroed.

The Krea 2 Model Sampling node provides `raw_dynamic`, `turbo_fixed`, and `manual` modes. `raw_dynamic` follows Krea 2's resolution-dependent Raw schedule (`0.5` at 256x256 through `1.15` at 1280x1280). `turbo_fixed` pins the shift to `1.15`, as expected by the distilled Turbo sampling regime.  ComfyUI doesn't set the shift correctly for non-turbo Krea 2, so it might be worth a shot to use this when not using the turbo model or checkpoint - like you might for stage one.


The main knob you'll want to play with is `handoff_percent`, which sets the point in the denoising process where stage 1 hands off to stage 2. For example, at 25%, stage 1 handles the first 25% and stage 2 handles the remaining 75%. At 0%, stage 2 performs the full generation; at 100%, stage 1 performs the full generation. There's no single right answer for where it should be set.  You can also set it to 0% or 100% to only to one stage or the other.  That can be a little confusing as to which one is 0% and which is 100% so there's a tooltip to help you.

Installation: Put in the custom_nodes folder or grab from ComfyUI manager. 

### Krea 2 Two-Stage SPEED Sampler (experimental)

Adds progressive **DCT spectral noise expansion** based on [SPEED](https://howardxiao.ca/speed/). The original samplers are unchanged. Separate models, CFG, step counts, samplers, schedulers, stage 2 conditioning and sigma-locked model handoff are retained. Resolution changes follow the measured spectrum independently of `handoff_percent`; the handoff itself does not request an upscale or fresh noise.

1. Connect the same inputs as Two-Stage Sampler. The input latent sets the starting resolution; `final_width` / `final_height` set the target. Zero dimensions behave as in the original sampler. Both zero means no growth.
2. Select `speed_mode = measure` and queue. This runs the selected two-stage trajectory at **full target resolution**, measures each stage separately and outputs a normal latent plus calibration JSON. Connect `calibration` to a text preview node to copy it.
3. Paste the JSON into the `calibration` input and select `calibrated`. `resolution_levels` defaults to four geometrically spaced sizes. `delta` controls activation timing; smaller values delay growth. Expansion preserves existing spectral coefficients, injects noise into new frequencies, rescales the flow state and aligns sigma before continuing.

Re-measure after changing checkpoints, LoRAs, conditioning, model sampling, samplers, schedulers, step counts or CFG. The node checks CFG, sampler/scheduler names and actual sigma schedules. It **cannot identify checkpoint or conditioning changes from pasted JSON**; those require a new measurement. Use representative prompts/seeds and compare against the measured full-resolution result.

Aspect ratio and resolution can change without a new measurement if the sampling settings still match. Transition thresholds are recomputed from the current latent dimensions; reusing the measured spectrum is an approximation. Consider re-measuring for large resolution or extreme aspect-ratio changes. The report keeps the original measurement size in `settings.target_hw` and records the current target in `run_target_hw`. A resolution-dependent model shift that changes the sigma schedule still requires remeasurement.

Calibration follows the MiniMax SPEED Harvest approach: a separate empirical power-law fit of `x - denoised` for each active stage, with `A`, `beta` and `r_squared` in the report. This differs from the paper's clean-data spectrum and is not a validated Krea 2 preset. No MiniMax or FLUX coefficients are built in. Low fit quality can produce poor transition timing.

Each transition restarts the chosen sampler's solver history, as in the reference segmented implementation. Short schedules can combine resolution levels to reach the target before the final denoising step. The report lists actual transitions; requested levels do not guarantee that many distinct sizes. DCT supports arbitrary growth ratios and rectangular sizes; this node does not use the original interpolation/SesquiLSR upscale menu. Measurement adds full-resolution work, and speed or image-quality improvements on Krea 2 are not established by the numerical tests.

### Ashen Wildcards

Put UTF-8 `.txt` files in `ComfyUI/wildcards`, with one choice per line. Use `__filename__` or `__subfolder/filename__` in the node's text, or pick a file from the dropdown to insert it at the cursor. Blank lines and lines starting with `#` are ignored. Each occurrence draws from a local seeded random generator. Set `seed` to `-1` (the default) to generate a new seed each run, or enter/connect a nonnegative seed to repeat choices with unchanged text, search, and files. The actual seed is shown in `used_seed`, returned through the `seed` output, and saved with the generated text in image metadata. The node reruns on every queued execution to pick up file edits.

`search` restricts each wildcard to lines containing the word or phrase, ignoring case. Leave it blank to use all lines. Nested wildcard references are supported; missing files, circular references, and searches with no matches report an error. Files are reread on every run. Use **Refresh wildcards** after adding or renaming files to update the dropdown without restarting ComfyUI.

The read-only `generated_text` field shows the expanded prompt. Connect the STRING output to your text encoder. When saving images with ComfyUI workflow metadata enabled, the expanded text is embedded in the image and restored in the node when you drag that image back into ComfyUI.



### SesquiLSR latent upscaling

Install [SesquiLSR](https://github.com/LoganBooker/SesquiLSR) alongside this node pack and restart ComfyUI. In either sampler, select `sesquilsr_wan21` under the advanced `upscale_method` setting and set `final_width` / `final_height` as usual. It uses SesquiLSR's bundled `models/upscaler_Wan21.safetensors` for Krea 2's VAE, with exact target dimensions and no VAE round-trip. This option is for Wan 2.1 VAE latents, not Flux latents.

The resize happens after stage 1 produces a clean latent estimate, before stage 2 adds fresh noise at the handoff sigma. The three-stage sampler uses the same resize; stage 3 continues at the final resolution. Existing interpolation options and defaults are unchanged.

SesquiLSR is trained for 1–2x scaling per spatial dimension (1 MP to 2 MP is about 1.41x). Larger or smaller targets are passed through but are outside that training range. An extremely early handoff still starts from an immature image estimate, so compare several handoff settings with the same seed. Learned upscaling can preserve detail better but cannot guarantee detail that the first stage has not developed.

Here's an image with a sample workflow embedded:

![Krea 2 raw-to-turbo LoRA workflow](images/TwoStageKrea.png)
