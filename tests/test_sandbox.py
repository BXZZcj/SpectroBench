"""CPU checks of the drawing sandbox. Run with: python -m unittest discover tests"""
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "spectrobench"))
from sandbox import audit_zero_dsp_ast, execute_paint_code, griffin_lim_from_db, shuffle_freq_rows  # noqa: E402

GOOD = """
import numpy as np
def paint_spectrogram():
    S = np.full((513, 100), -80.0)
    S[20:24, 10:90] = 0.0
    return S
"""


class TestSandbox(unittest.TestCase):
    def test_accepts_plain_numpy_canvas(self):
        ok, viol = audit_zero_dsp_ast(GOOD)
        self.assertTrue(ok, viol)
        S, err = execute_paint_code(GOOD)
        self.assertEqual(err, "")
        self.assertEqual(S.shape, (513, 100))

    def test_rejects_fourier_transform(self):
        bad = GOOD.replace("return S", "return np.abs(np.fft.rfft(np.zeros(1024)))[:, None] + S")
        ok, viol = audit_zero_dsp_ast(bad)
        self.assertFalse(ok)

    def test_rejects_audio_library(self):
        ok, _ = audit_zero_dsp_ast("import librosa\n" + GOOD)
        self.assertFalse(ok)

    def test_griffin_lim_and_shuffle(self):
        S, _ = execute_paint_code(GOOD)
        y = griffin_lim_from_db(S, n_iter=4)
        self.assertGreater(len(y), 0)
        self.assertEqual(shuffle_freq_rows(S).shape, S.shape)


if __name__ == "__main__":
    unittest.main()
