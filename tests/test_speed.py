import importlib.util
import json
import unittest
from pathlib import Path

import torch
from scipy.fft import dctn, idctn


spec = importlib.util.spec_from_file_location("krea_speed", Path(__file__).parents[1] / "speed.py")
speed = importlib.util.module_from_spec(spec)
spec.loader.exec_module(speed)


class LatentFormat:
    def process_in(self, x):
        return (x - 0.75) / 2.5

    def process_out(self, x):
        return x * 2.5 + 0.75


class Model:
    def get_model_object(self, name):
        return LatentFormat()


class SpeedTests(unittest.TestCase):
    def test_dct_matches_scipy_and_roundtrips(self):
        for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
            x = torch.randn(2, 3, 1, 13, 18, device=device)
            expected = torch.from_numpy(dctn(x.cpu().numpy(), axes=(-2, -1), norm="ortho"))
            torch.testing.assert_close(speed.dct2(x).cpu(), expected, atol=2e-5, rtol=2e-5)
            torch.testing.assert_close(speed.dct2(speed.dct2(x), inverse=True), x, atol=2e-5, rtol=2e-5)

    def test_expansion_preserves_low_band_and_noise_variance(self):
        x = torch.randn(64, 2, 1, 8, 10)
        result, sigma = speed.expand(x, (16, 20), 0.6, 7)
        kappa = 2 / 1.6
        self.assertAlmostEqual(sigma, 0.6 * kappa)
        coefficients = speed.dct2(result) / kappa
        torch.testing.assert_close(coefficients[..., :8, :10], speed.dct2(x), atol=3e-5, rtol=3e-5)
        self.assertAlmostEqual(float(coefficients[..., 8:, :].var()), 0.6**2, delta=0.015)
        self.assertTrue(torch.equal(result, speed.expand(x, (16, 20), 0.6, 7)[0]))
        self.assertFalse(torch.equal(result, speed.expand(x, (16, 20), 0.6, 8)[0]))

    def test_constant_signal_amplitude_after_alignment(self):
        result, sigma = speed.expand(torch.ones(1, 1, 8, 8) * 0.4, (16, 16), 0.6, 2)
        self.assertAlmostEqual(float(result.mean()), 1 - sigma, places=5)

    def test_vae_space_continuation_and_batch_indices(self):
        latent = {"samples": torch.ones(2, 2, 1, 8, 8), "batch_index": [3, 3]}
        result, sigma = speed.expand_latent(latent, Model(), (16, 16), 0.5, 3)
        state = LatentFormat().process_in(result["samples"]) * (1 - sigma)
        expected, _ = speed.expand(LatentFormat().process_in(latent["samples"]) * 0.5,
                                   (16, 16), 0.5, 3, [3, 3])
        torch.testing.assert_close(state, expected)
        self.assertTrue(torch.equal(state[0], state[1]))
        self.assertEqual(latent["samples"].shape[-2:], (8, 8))

    def test_measurement_recovers_known_power_law(self):
        h, w = 32, 48
        yy = torch.arange(h)[:, None]
        xx = torch.arange(w)[None, :]
        radius = (yy.square() + xx.square()).float().sqrt().round().clamp(min=1)
        coefficients = (4 * radius.pow(-1.2)).sqrt()
        residual = torch.from_numpy(idctn(coefficients.numpy(), norm="ortho"))[None, None]
        measurement = speed.ResidualMeasurement()
        measurement(0, torch.zeros_like(residual), residual, 1)
        fit = measurement.fit()
        self.assertAlmostEqual(fit["A"], 4, places=3)
        self.assertAlmostEqual(fit["beta"], 1.2, places=3)
        self.assertGreater(fit["r_squared"], 0.999)

    def stages(self, short=False):
        return [dict(model=Model(), cfg=cfg, sampler_name="euler", scheduler="simple",
                     positive="positive", negative="negative", sigmas=torch.tensor(sigmas))
                for cfg, sigmas in [(4, [1, .8, .6]), (1, [.6, 0] if short else [.6, .4, .2, 0])]]

    def run_measure(self, stages):
        calls = []
        def sample(**kwargs):
            calls.append(kwargs)
            latent = kwargs["latent"].copy()
            latent["samples"] = torch.randn_like(latent["samples"])
            if kwargs.get("observer") is not None:
                x = latent["samples"]
                kwargs["observer"](0, x * .5, x, len(kwargs["sigmas"]) - 1)
            return latent
        latent = {"samples": torch.zeros(1, 2, 1, 8, 8)}
        result, report = speed.run(stages, latent, 3, (16, 16), 4, "measure", "", .005, sample)
        return latent, result, report, calls, sample

    def test_measure_uses_both_native_full_resolution_stages(self):
        _, result, report, calls, _ = self.run_measure(self.stages())
        self.assertEqual(result["samples"].shape[-2:], (16, 16))
        self.assertEqual(len(calls), 2)
        self.assertEqual([c["disable_noise"] for c in calls], [False, True])
        self.assertEqual([c["cfg"] for c in calls], [4, 1])
        self.assertEqual(len(json.loads(report)["fits"]), 2)

    def test_calibrated_growth_and_short_final_stage(self):
        for short in (False, True):
            stages = self.stages(short)
            latent, _, report, calls, sample = self.run_measure(stages)
            data = json.loads(report)
            # A late activation exercises the forced full-resolution final step.
            data["fits"] = [{"A": 1e-9, "beta": 1} for _ in stages]
            calls.clear()
            result, report = speed.run(stages, latent, 3, (16, 16), 4, "calibrated", json.dumps(data), .005, sample)
            self.assertEqual(result["samples"].shape[-2:], (16, 16))
            self.assertFalse(calls[0]["disable_noise"])
            self.assertTrue(all(c["disable_noise"] for c in calls[1:]))
            self.assertEqual(calls[-1]["latent"]["samples"].shape[-2:], (16, 16))
            self.assertTrue(json.loads(report)["transitions"])
            for call in calls:
                values = call["sigmas"].tolist()
                self.assertTrue(all(a > b for a, b in zip(values, values[1:])))

    def test_no_growth_preserves_native_schedule(self):
        stages = self.stages()
        latent, _, report, calls, sample = self.run_measure(stages)
        latent["samples"] = torch.zeros(1, 2, 1, 16, 16)
        calls.clear()
        _, report = speed.run(stages, latent, 3, (16, 16), 4, "calibrated", report, .005, sample)
        self.assertEqual(len(calls), 2)
        self.assertEqual(json.loads(report)["transitions"], [])
        for call, stage in zip(calls, stages):
            torch.testing.assert_close(call["sigmas"], stage["sigmas"])

    def test_multiple_levels_are_independent_of_model_handoff(self):
        stages = self.stages()
        stages[0]["sigmas"] = torch.tensor([1, .95, .9, .8, .7, .6])
        latent, _, report, calls, sample = self.run_measure(stages)
        data = json.loads(report)
        data["fits"] = [{"A": 100, "beta": 1} for _ in stages]
        calls.clear()
        result, report = speed.run(stages, latent, 3, (16, 16), 4, "calibrated", json.dumps(data), .005, sample)
        transitions = json.loads(report)["transitions"]
        self.assertEqual(len(transitions), 3)
        self.assertTrue(all(t["stage"] == 1 for t in transitions))
        self.assertEqual(result["samples"].shape[-2:], (16, 16))
        self.assertEqual(float(calls[-2]["sigmas"][-1]), float(calls[-1]["sigmas"][0]))
        self.assertEqual(calls[-2]["latent"]["samples"].shape, calls[-1]["latent"]["samples"].shape)

    def test_half_precision_expansion_preserves_dtype_and_device(self):
        for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
            for dtype in (torch.float16, torch.bfloat16):
                x = torch.randn(1, 2, 1, 7, 9, device=device, dtype=dtype)
                result, _ = speed.expand(x, (11, 15), .4, 5)
                self.assertEqual(result.dtype, x.dtype)
                self.assertEqual(result.device, x.device)
                self.assertTrue(torch.isfinite(result).all())

    def test_reuses_calibration_at_new_dimensions_without_relabeling_measurement(self):
        stages = self.stages()
        _, _, report, calls, sample = self.run_measure(stages)
        original = json.loads(report)
        for source, target in [((4, 16), (8, 32)), ((12, 12), (24, 24))]:
            calls.clear()
            latent = {"samples": torch.zeros(1, 2, 1, *source)}
            result, updated = speed.run(stages, latent, 3, target, 4, "calibrated", report, .005, sample)
            updated = json.loads(updated)
            self.assertEqual(result["samples"].shape[-2:], target)
            self.assertEqual(updated["settings"], original["settings"])
            self.assertEqual(updated["fits"], original["fits"])
            self.assertEqual(updated["run_target_hw"], list(target))
            self.assertEqual(updated["transitions"][-1]["size"], list(target))
            self.assertTrue(all(c.get("observer") is None for c in calls))

    def test_rejects_calibration_for_changed_sampling_settings(self):
        for key, value in [("sampler_name", "heun"), ("scheduler", "normal"),
                           ("cfg", 2), ("sigmas", torch.tensor([.6, .3, .1, 0]))]:
            with self.subTest(key=key):
                stages = self.stages()
                latent, _, report, _, sample = self.run_measure(stages)
                stages[1][key] = value
                with self.assertRaisesRegex(ValueError, "does not match"):
                    speed.run(stages, latent, 3, (16, 16), 4, "calibrated", report, .005, sample)


if __name__ == "__main__":
    unittest.main()
