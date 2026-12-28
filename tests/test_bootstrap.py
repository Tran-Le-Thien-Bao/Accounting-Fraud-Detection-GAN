"""Khoảng tin cậy rút theo công ty: ba nơi cài đặt (step3b, step3e, step7b) phải cho cùng một kết quả."""

import sys
import unittest
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "multimodal")]
import step3b_robustness as s3b  # noqa: E402
import step3e_weight_control as s3e  # noqa: E402
import step7b_matched_fusion as s7b  # noqa: E402

N_BOOT = 200


class FirmBootstrapTest(unittest.TestCase):
    def setUp(self):
        """150 công ty × 4 năm; nhãn và phần lớn điểm số giống nhau giữa các năm của một công ty."""
        rng = np.random.default_rng(0)
        fraud = rng.random(150) < 0.25
        scores = np.repeat(rng.normal(size=(2, 150)) + fraud * np.array([[1.2], [0.9]]), 4, axis=1) + rng.normal(size=(2, 600)) * 0.1
        order = rng.permutation(600)                       # các năm của một công ty không nằm cạnh nhau
        self.firms = (np.repeat(np.arange(150), 4) * 7 + 1000)[order]
        self.y, (self.new, self.ref) = np.repeat(fraud, 4).astype(int)[order], scores[:, order]

    def test_years_of_a_firm_are_drawn_together(self):
        for times in s7b.firm_draws(self.firms, n_boot=20):
            self.assertEqual(times.sum(), 600)             # 150 lượt rút × 4 năm
            for firm in np.unique(self.firms):
                self.assertEqual(len(set(times[self.firms == firm])), 1)

    def test_three_implementations_agree(self):
        # Lần hai bỏ bớt dòng để các công ty có số năm khác nhau: mỗi mẫu rút khi đó không còn đúng n dòng
        for keep in (np.ones(600, bool), np.arange(600) % 5 != 0):
            y, new, ref, firms = (a[keep] for a in (self.y, self.new, self.ref, self.firms))
            auc, ap = s3b.paired_boot(y, new, ref, firms, n_boot=N_BOOT)
            boot = s3e.boot_scores(y, {"new": new, "ref": ref}, firms, n_boot=N_BOOT)
            np.testing.assert_allclose(np.percentile(boot["new"] - boot["ref"], [2.5, 97.5], axis=0).T, [auc, ap], atol=1e-9)
            ci = s7b.paired_bootstrap_delta(y, new, ref, firms, n_boot=N_BOOT)
            np.testing.assert_allclose(ci["auc_ci"], auc, atol=1e-9)
            # AP lệch nhẹ vì step7b gộp các dòng trùng điểm như sklearn, còn step3b xét lần lượt từng dòng
            np.testing.assert_allclose(ci["ap_ci"], ap, atol=0.01)

    def test_step7b_equals_sklearn_on_each_resample(self):
        ref = np.round(self.ref, 1)                         # nhiều dòng cùng điểm
        delta = []
        for times in s7b.firm_draws(self.firms, N_BOOT):
            i = np.repeat(np.arange(600), times)
            delta.append([f(self.y[i], self.new[i]) - f(self.y[i], ref[i]) for f in (roc_auc_score, average_precision_score)])
        ci = s7b.paired_bootstrap_delta(self.y, self.new, ref, self.firms, n_boot=N_BOOT)
        np.testing.assert_allclose([ci["auc_ci"], ci["ap_ci"]], np.percentile(delta, [2.5, 97.5], axis=0).T, atol=1e-12)


if __name__ == "__main__":
    unittest.main()
