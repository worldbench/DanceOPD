import unittest

import torch

try:
    from PIL import Image, ImageDraw
except ImportError:  # Pillow is an optional Z-Image/data dependency.
    Image = ImageDraw = None

from danceopd.backends.zimage_diffsynth import ZImageBackend
from danceopd.core.config import load_config
from danceopd.core.methods import get_method


class ZImagePreprocessingTests(unittest.TestCase):
    @unittest.skipIf(Image is None, "Pillow is not installed")
    def test_dynamic_resolution_is_aligned_bounded_and_aspect_preserving(self):
        image = Image.new("RGB", (1200, 600), "white")
        backend = self._backend()

        output = backend._preprocess_image(image)

        self.assertEqual(output.width % 16, 0)
        self.assertEqual(output.height % 16, 0)
        self.assertLessEqual(output.width * output.height, 589824)
        self.assertAlmostEqual(output.width / output.height, image.width / image.height, delta=0.05)

    @unittest.skipIf(Image is None, "Pillow is not installed")
    def test_explicit_size_uses_aspect_preserving_center_crop(self):
        image = Image.new("RGB", (400, 200), "black")
        draw = ImageDraw.Draw(image)
        draw.rectangle((160, 60, 239, 139), fill="white")
        backend = self._backend()
        backend.cfg.training.height = 160
        backend.cfg.training.width = 160

        output = backend._preprocess_image(image)
        foreground = output.convert("L").point(lambda value: 255 if value > 200 else 0)
        left, top, right, bottom = foreground.getbbox()

        self.assertEqual(output.size, (160, 160))
        self.assertLessEqual(abs((right - left) - (bottom - top)), 2)

    @staticmethod
    def _backend():
        backend = object.__new__(ZImageBackend)
        backend.cfg = load_config(None)
        backend.device = torch.device("cpu")
        backend.torch_dtype = torch.float32
        backend._image_processor = None
        return backend

    def test_source_and_offpolicy_target_share_preprocessor(self):
        backend = self._backend()
        seen = []
        backend._preprocess_image = lambda value: seen.append(value) or value
        backend._encode_preprocessed_image = lambda value: f"latent:{value}"

        source = backend._encode_source_image("source.jpg")
        target = backend._encode_image("target.jpg")

        self.assertEqual(seen, ["source.jpg", "target.jpg"])
        self.assertEqual((source, target), ("latent:source.jpg", "latent:target.jpg"))

    def test_t2i_latent_stays_128_square(self):
        backend = self._backend()
        self.assertEqual(backend._latent_shape(), (1, 16, 128, 128))

    def test_all_edit_rollouts_inherit_source_latent_shape(self):
        backend = self._backend()
        backend.cfg.training.rollout_steps = 2
        backend._timesteps = lambda: torch.tensor([1000.0, 500.0])
        backend._cfg_velocity = lambda model, latents, *args, **kwargs: torch.zeros_like(latents)
        source_latent = torch.zeros(1, 16, 48, 80)

        for name in ("danceopd", "diffusionopd", "flowopd"):
            method = get_method(name)
            with self.subTest(method=name):
                trajectory, endpoint = backend._rollout(
                    None,
                    None,
                    [source_latent],
                    stochastic=method.stochastic_rollout,
                )
                self.assertEqual(tuple(endpoint.shape), tuple(source_latent.shape))
                self.assertTrue(all(tuple(state.latents.shape) == tuple(source_latent.shape) for state in trajectory))

if __name__ == "__main__":
    unittest.main()
