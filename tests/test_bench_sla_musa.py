"""CPU checks for the external-input boundary; no GPU or checkpoint required."""
import importlib.util
from pathlib import Path
import tempfile
import unittest
import numpy as np

spec = importlib.util.spec_from_file_location('bench_sla', Path(__file__).resolve().parents[1] / 'scripts/bench_sla_musa.py')
bench = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bench)


class InputsTest(unittest.TestCase):
    def test_l0_patch_layout(self):
        rgb = np.arange(2 * 4 * 4 * 3, dtype=np.uint8).reshape(2, 4, 4, 3)
        patches = bench.patches_from_rgb(rgb, 2)
        self.assertEqual(patches.shape, (8, 12))
        expected = []
        for view in range(2):
            for y in range(0, 4, 2):
                for x in range(0, 4, 2):
                    tile = rgb[view, y:y+2, x:x+2].transpose(2, 0, 1).astype(np.float32)
                    expected.append((tile / 255 * 2 - 1).ravel())
        np.testing.assert_array_equal(patches, expected)
        self.assertTrue(patches.flags.c_contiguous)

    def test_bundle_contract_and_rgb_rounding(self):
        config = dict(num_views=2, action_horizon=10, action_dim=32)
        values = dict(images=np.zeros((2, 3, 224, 224), np.float32),
                      token_ids=np.array([1, 2], np.int64), noise=np.zeros((10, 32), np.float32),
                      num_flow_steps=10, flow_start_time=1., dt=-.1)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'inputs.npz'
            np.savez(path, **values)
            rgb, tokens, noise = bench.load_inputs(path, config)
            self.assertEqual(rgb.shape, (2, 224, 224, 3))
            self.assertTrue((rgb == 128).all())
            self.assertEqual(tokens.tolist(), [1, 2])
            self.assertEqual(noise.shape, (10, 32))
            for key, bad in [('token_ids', np.array([-1])), ('noise', np.zeros((50, 32))),
                             ('dt', -.2), ('images', np.full((2, 3, 224, 224), np.nan))]:
                with self.subTest(key=key):
                    np.savez(path, **dict(values, **{key: bad}))
                    with self.assertRaises(ValueError):
                        bench.load_inputs(path, config)


if __name__ == '__main__':
    unittest.main()
