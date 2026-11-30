import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np


class QwenTopFiveTest(unittest.TestCase):
    def test_export_native_image_and_text(self):
        script = Path(__file__).resolve().parents[1] / 'scripts/check_qwen3vl_musa.py'
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = root / 'fixtures'
            fields = dict(tokens=[1], greedy_tokens=[2], logits_last=np.array([1.25, -2.5], dtype='>f4'))
            for mode in ('text', 'image'):
                if mode == 'image':
                    fields.update(image_pixel_values=[[3., 4.]], image_grid_thw=[[1, 1, 1]],
                                  vision_primary=[[5.]], **{f'vision_deepstack_{i}': [[i]] for i in range(3)})
                ref = root / f'{mode}.npz'
                np.savez(ref, **fields)
                result = subprocess.run([sys.executable, str(script), str(ref), '--export-native', str(out)], capture_output=True, text=True)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual((out / f'{mode}.logits').read_bytes(), np.array([1.25, -2.5], dtype='<f4').tobytes())
                self.assertEqual(json.loads((out / f'{mode}.json').read_text())['tokens'], [1])
            self.assertEqual(json.loads((out / 'vision/input.json').read_text())['pixels'], [3., 4.])
            for name in ('vision_primary', *(f'vision_deepstack_{i}' for i in range(3))):
                self.assertEqual((out / 'vision' / f'{name}.f32').read_bytes(), np.asarray(fields[name], dtype='<f4').tobytes())

    def test_cutoff_tie_prefers_lower_token_id(self):
        script = Path(__file__).resolve().parents[1] / 'scripts/check_qwen3vl_musa.py'
        with tempfile.TemporaryDirectory() as tmp:
            ref = Path(tmp) / 'reference.npz'
            result = Path(tmp) / 'result.json'
            np.savez(ref, logits_last=[9., 8., 7., 6., 5., 4.], greedy_tokens=[0])
            # IDs 4 and 5 tie for the fifth place; only ID 4 is in the reference top five.
            result.write_text(json.dumps(dict(logits_last=[9., 8., 7., 6., 5., 5.],
                                              generated=[0], prefill_ms=1, decode_ms=[1])))
            run = subprocess.run([sys.executable, str(script), str(ref), '--result', str(result)],
                                 capture_output=True, text=True)
            self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
            self.assertEqual(json.loads(run.stdout)['top5_overlap'], 5)


if __name__ == '__main__':
    unittest.main()
