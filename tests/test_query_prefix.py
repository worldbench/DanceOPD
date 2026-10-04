import random
import unittest
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import torch

from danceopd.backends.sd35_diffusers import SD35Backend
from danceopd.backends.zimage_diffsynth import ZImageBackend
from danceopd.core.config import apply_overrides, load_config, print_config_summary, validate_config
from danceopd.core.timestep import sample_query_indices
from danceopd.data import Sample


class CountingField(torch.nn.Module):
    def __init__(self, weight: float):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor(weight))
        self.calls: list[tuple[bool, torch.Tensor, torch.Tensor]] = []

    def forward(self, latents, timestep, condition):
        self.calls.append((torch.is_grad_enabled(), latents.detach().clone(), timestep.detach().clone()))
        return self.weight * latents + timestep / 1000.0 + condition


class Scheduler:
    def __init__(self, kind: str, extra_boundaries: int = 0):
        self.kind = kind
        self.extra_boundaries = extra_boundaries
        self.requested_steps: list[int] = []

    def set_timesteps(self, steps: int, device=None):
        self.requested_steps.append(steps)
        self.sigmas = torch.linspace(1.0, 0.0, steps + 1, device=device).square()
        if self.kind == "sd35" or self.extra_boundaries == 0:
            self.timesteps = self.sigmas[:-1] * 1000.0
        else:
            self.timesteps = torch.linspace(1.0, 0.0, steps + self.extra_boundaries, device=device).square() * 1000.0


def make_backend(kind: str, steps: int = 4, extra_boundaries: int = 0):
    cfg = load_config(None)
    cfg.backend = kind
    cfg.training.rollout_steps = steps
    cfg.training.flowopd_group_size = 1
    accelerator = SimpleNamespace(device=torch.device("cpu"), unwrap_model=lambda model: model, num_processes=1)
    backend = (SD35Backend if kind == "sd35" else ZImageBackend)(cfg, accelerator)
    backend.torch_dtype = torch.float32
    backend.student = CountingField(0.3)
    backend.teachers = {"default": CountingField(0.6).requires_grad_(False)}
    backend._latent_shape = lambda *args: (1, 2, 3, 3)
    scheduler = Scheduler(kind, extra_boundaries)
    if kind == "sd35":
        backend.scheduler = scheduler
        backend._encode_prompt = lambda text: (torch.tensor(float(bool(text))), torch.tensor(0.25))

        def velocity(self, model, latents, timestep, prompt_embeds, pooled):
            return model(latents, timestep, prompt_embeds + pooled)

        backend._model_velocity = MethodType(velocity, backend)
    else:
        backend.pipe = SimpleNamespace(scheduler=scheduler)
        backend._encode_prompt = lambda text, edit_image=None: torch.tensor(float(bool(text)))
        backend._preprocess_image = lambda source: source
        backend._encode_preprocessed_image = lambda image: torch.ones(1, 2, 3, 3)

        def velocity(self, model, latents, timestep, prompt_embeds, image_latents=None):
            image_condition = sum(image.mean() for image in image_latents) if image_latents else 0.0
            return model(latents, timestep, prompt_embeds + image_condition)

        backend._velocity = MethodType(velocity, backend)
    return backend, scheduler


class QueryPrefixTests(unittest.TestCase):
    def setUp(self):
        random.seed(123)
        torch.manual_seed(123)

    def test_selected_states_match_full_rollout_on_the_original_grid(self):
        for kind in ("sd35", "zimage"):
            for steps in (1, 4, 16):
                boundaries = (0,) if kind == "sd35" else (0, 1, 4)
                for extra in boundaries:
                    backend, scheduler = make_backend(kind, steps, extra)
                    args = (torch.tensor(1.0), torch.tensor(0.25)) if kind == "sd35" else (torch.tensor(1.0),)
                    selections = ([0], [steps - 1], sorted({0, steps // 2, steps - 1}), list(range(steps)))
                    for selected in selections:
                        with self.subTest(kind=kind, steps=steps, extra=extra, selected=selected):
                            torch.manual_seed(123)
                            backend.student.calls.clear()
                            full, _ = backend._rollout(backend.student, *args)
                            self.assertEqual(len(backend.student.calls), steps)
                            torch.manual_seed(123)
                            backend.student.calls.clear()
                            prefix, stopped = backend._rollout(backend.student, *args, selected_indices=selected)
                            self.assertEqual(len(backend.student.calls), max(selected))
                            self.assertEqual(len(prefix), len(selected))
                            self.assertEqual(scheduler.requested_steps[-2:], [steps, steps])
                            for state, index in zip(prefix, selected):
                                torch.testing.assert_close(state.latents, full[index].latents, rtol=0, atol=0)
                                torch.testing.assert_close(state.timestep, full[index].timestep, rtol=0, atol=0)
                                self.assertFalse(state.latents.requires_grad)
                            torch.testing.assert_close(stopped, full[max(selected)].latents, rtol=0, atol=0)

    def test_compute_loss_and_gradient_match_full_with_cfg_and_edit_conditioning(self):
        for kind in ("sd35", "zimage"):
            for bias in ("low_t", "mid_t", "high_t", "uniform", "stratified"):
                for k in (1, 3, 16):
                    with self.subTest(kind=kind, bias=bias, k=k):
                        backend, scheduler = make_backend(kind, steps=16)
                        backend.cfg.training.k = k
                        backend.cfg.training.query_bias = bias
                        backend.cfg.training.student_cfg_scale = 1.5
                        backend.cfg.training.teacher_cfg_scale = 2.0
                        sample = Sample("test", source_image="edit-source" if kind == "zimage" else None)
                        route = SimpleNamespace(teacher="default")
                        random.seed(123)
                        selected = sample_query_indices(16, k, bias)
                        results = []
                        for mode in ("full", "query_prefix"):
                            backend.cfg.training.rollout_mode = mode
                            backend.student.calls.clear()
                            backend.teachers["default"].calls.clear()
                            backend.student.zero_grad(set_to_none=True)
                            random.seed(123)
                            torch.manual_seed(123)
                            loss = backend.compute_loss(sample, route)
                            loss.backward()
                            queries = [(z, t) for enabled, z, t in backend.student.calls if enabled]
                            results.append((loss.detach(), backend.student.weight.grad.clone(), queries))
                            rollout_calls = sum(not enabled for enabled, _, _ in backend.student.calls)
                            self.assertEqual(rollout_calls, 2 * (16 if mode == "full" else max(selected)))
                            self.assertEqual(len(queries), 2 * len(selected))
                            self.assertEqual(len(backend.teachers["default"].calls), 2 * len(selected))
                            self.assertTrue(all(not enabled for enabled, _, _ in backend.teachers["default"].calls))
                            self.assertEqual(scheduler.requested_steps[-1], 16)
                        torch.testing.assert_close(results[0][0], results[1][0], rtol=0, atol=0)
                        torch.testing.assert_close(results[0][1], results[1][1], rtol=0, atol=0)
                        for full_query, prefix_query in zip(results[0][2], results[1][2]):
                            for full_tensor, prefix_tensor in zip(full_query, prefix_query):
                                torch.testing.assert_close(full_tensor, prefix_tensor, rtol=0, atol=0)

    def test_other_methods_keep_their_existing_rollout_paths(self):
        for kind in ("sd35", "zimage"):
            for method in ("diffusionopd", "flowopd", "offpolicy"):
                with self.subTest(kind=kind, method=method):
                    backend, _ = make_backend(kind)
                    backend.cfg.training.method = method
                    results = []
                    for mode in ("full", "query_prefix"):
                        backend.cfg.training.rollout_mode = mode
                        backend.student.zero_grad(set_to_none=True)
                        backend.student.calls.clear()
                        random.seed(123)
                        torch.manual_seed(123)
                        with patch.object(backend, "_rollout", wraps=backend._rollout) as rollout:
                            loss = backend.compute_loss(Sample("test"), SimpleNamespace(teacher="default"))
                        if method == "offpolicy":
                            rollout.assert_not_called()
                        else:
                            rollout.assert_called_once()
                            self.assertIsNone(rollout.call_args.kwargs.get("selected_indices"))
                            self.assertEqual(sum(not enabled for enabled, _, _ in backend.student.calls), 4)
                        loss.backward()
                        results.append((loss.detach(), backend.student.weight.grad.clone()))
                    for full_tensor, prefix_tensor in zip(*results):
                        torch.testing.assert_close(full_tensor, prefix_tensor, rtol=0, atol=0)

    def test_invalid_query_selection_is_rejected(self):
        for kind in ("sd35", "zimage"):
            backend, scheduler = make_backend(kind)
            args = (torch.tensor(1.0), torch.tensor(0.25)) if kind == "sd35" else (torch.tensor(1.0),)
            for selected in ([], [-1], [4], [0, 4]):
                with self.subTest(kind=kind, selected=selected), self.assertRaisesRegex(ValueError, "Query indices"):
                    backend._rollout(backend.student, *args, selected_indices=selected)
            with self.assertRaisesRegex(ValueError, "deterministic ODE"):
                backend._rollout(backend.student, *args, stochastic=True, selected_indices=[0])
            self.assertEqual(scheduler.requested_steps, [])

    def test_mode_defaults_override_validation_and_effective_summary(self):
        cfg = load_config(None)
        self.assertEqual(cfg.training.rollout_mode, "query_prefix")
        validate_config(cfg)
        self.assertIn("rollout_mode=query_prefix", print_config_summary(cfg))
        cfg = apply_overrides(cfg, ["training.rollout_mode=full"])
        validate_config(cfg)
        self.assertIn("rollout_mode=full", print_config_summary(cfg))
        for method in ("diffusionopd", "flowopd", "offpolicy"):
            cfg.training.method = method
            cfg.training.rollout_mode = "query_prefix"
            validate_config(cfg)
            self.assertIn("rollout_mode=full", print_config_summary(cfg))
        for invalid in ("prefix", None, ["full"]):
            cfg.training.rollout_mode = invalid
            with self.assertRaisesRegex(ValueError, "rollout_mode"):
                validate_config(cfg)


if __name__ == "__main__":
    unittest.main()
