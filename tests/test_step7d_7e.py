"""Mốc học toàn bộ train (step7d), chấm cuốn theo năm (step7e) và học PU (step7f), trên dữ liệu nhỏ tự sinh."""

import pickle
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import RobustScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "multimodal")]
import step7b_matched_fusion as s7b  # noqa: E402
import step7d_serial_check as s7d  # noqa: E402
import step7e_rolling_text as s7e  # noqa: E402
import step7f_pu_learning as s7f  # noqa: E402

YEARS = s7e.MAIN["cả 8 năm"]


class FullTrainTest(unittest.TestCase):
    def test_uses_every_train_year_and_marks_cases_that_continue_into_test(self):
        rows = [(1, 1992, 0, None), (2, 1993, 1, 10), (3, 2001, 1, 11), (4, 2002, 1, 12), (3, 2003, 1, 11), (5, 2009, 1, 10)]
        data = pd.DataFrame(rows, columns=["gvkey", "fyear", "misstate", "p_aaer"])
        for k, name in enumerate(s7b.ALL_FEATURES):
            data[name] = np.arange(len(data)) + k
        with tempfile.TemporaryDirectory() as tmp:
            data.to_csv(Path(tmp) / "data.csv", index=False)
            scaler = RobustScaler().fit(data[s7b.ALL_FEATURES])
            with open(Path(tmp) / "scaler.pkl", "wb") as f:
                pickle.dump({"scaler": scaler, "medians": data[s7b.FEATURES_14].median()}, f)
            with mock.patch.object(s7d, "DATA_PATH", Path(tmp) / "data.csv"), mock.patch.object(s7b, "TAB_OUT_DIR", Path(tmp)):
                X, y, recode = s7d.full_train()
        self.assertEqual(X.shape, (3, 42))                       # 2002 và 2009 không thuộc train
        self.assertEqual(y.tolist(), [0, 1, 1])
        self.assertEqual(recode.tolist(), [False, False, True])  # vụ 11 còn ở 2003; vụ 10 chỉ còn ở 2009


class RollingTest(unittest.TestCase):
    """40 công ty mỗi năm 1996–2008; từ 'restated' cho biết dòng nào gian lận."""

    def setUp(self):
        self.rng = np.random.default_rng(3)
        self.year = np.repeat(np.arange(1996, 2009), 40)
        n = len(self.year)
        self.firm, self.y = np.tile(np.arange(40), 13), (self.rng.random(n) < 0.3).astype(int)
        words = self.rng.choice("alpha beta gamma delta epsilon zeta eta theta".split(), (n, 12))
        self.noise = [" ".join(w) for w in words]
        self.texts = [t + (" restated" if f else "") for t, f in zip(self.noise, self.y)]

    def scores(self, texts, y=None):
        counts = s7e.count_words(texts)
        return s7e.text_scores(lambda f: s7e.tfidf(counts, f), "liblinear", [1.0], self.y if y is None else y,
                               self.firm, self.year, YEARS)

    def gains(self, tab, size, texts):
        """Bảng ΔAUC của mọi vụ trong cả 8 năm, tra theo (nền, phần ghép thêm)."""
        times = np.vstack([np.ones(len(self.y), int), s7b.firm_draws(self.firm, 200)])
        table = s7e.evaluate(self.y, self.year, {"mọi vụ": self.y >= 0}, tab, size, texts, times, {"cả 8 năm": YEARS})
        return table.set_index(["Nền", "Ghép thêm"])

    def test_new_case_means_not_known_two_years_before(self):
        full = pd.DataFrame([(1, 2001, 1, 7), (1, 2002, 1, 7), (1, 2003, 1, 7), (2, 2003, 0, 7), (3, 2003, 1, None)],
                            columns=["gvkey", "fyear", "misstate", "p_aaer"])
        # Vụ 7 bắt đầu năm 2001: chưa biết khi chấm 2001 và 2002, đã biết khi chấm 2003
        self.assertEqual(s7e.is_new_case(full, full).tolist(), [True, True, False, True, True])
        # Holdout 2002: vụ 7 đã được chấm ở 2001, 2003; dòng thiếu mã vụ thì không loại
        self.assertEqual(s7e.is_unscored_case(full, YEARS).tolist(), [False, False, False, True, True])

    def test_yearly_auc_is_weighted_by_frauds_and_skips_years_without_any(self):
        year = np.repeat([2000, 2001, 2003], 10)
        y = np.r_[np.arange(10) < 3, np.arange(10) < 1, np.zeros(10)].astype(int)
        score = np.round(self.rng.random(30), 1)                 # làm tròn để có dòng bằng điểm nhau
        parts = [roc_auc_score(y[year == t], score[year == t]) for t in (2000, 2001)]
        got = s7e.mean_yearly_auc(y, score, year, (2000, 2001, 2003), np.ones((1, 30), int))
        np.testing.assert_allclose(got, [(3 * parts[0] + parts[1]) / 4])

    def test_text_model_never_uses_years_after_t_minus_2(self):
        before, later = self.scores(self.texts), self.year > 1999  # chấm 2001 chỉ được học tới 1999
        texts = ["changed words only " * 4 if late and t != 2001 else x for late, t, x in zip(later, self.year, self.texts)]
        after = self.scores(texts, np.where(later, 1 - self.y, self.y))
        np.testing.assert_allclose(before[self.year == 2001], after[self.year == 2001])
        self.assertFalse(np.allclose(before[self.year == 2004], after[self.year == 2004]))

    def test_tabular_model_never_uses_years_after_t_minus_2(self):
        full = pd.DataFrame({"gvkey": self.firm, "fyear": self.year, "misstate": self.y})
        full = full.assign(**dict.fromkeys(s7e.FEATURES_28, self.year))   # biến số chính là năm nên lộ ngay nếu học lố
        seen, fit = [], s7e.XGBClassifier.fit

        def spy(model, X, y, **kwargs):
            seen.append(int(X.to_numpy().max()))
            return fit(model.set_params(n_estimators=2), X, y, **kwargs)

        with mock.patch.object(s7e.XGBClassifier, "fit", spy), mock.patch.object(s7e, "SEEDS", [0]):
            out = s7e.tabular_scores(full, full, YEARS)
        self.assertEqual(seen, [t - 2 for t in YEARS])
        self.assertTrue(np.isfinite(out[np.isin(self.year, YEARS)]).all())

    def test_real_text_signal_is_found_and_noise_is_not(self):
        tab, size = self.rng.random((2, len(self.y)))            # mô hình số và quy mô đều đoán bừa
        got = self.gains(tab, size, {"thật": self.scores(self.texts), "nhiễu": self.scores(self.noise)})
        for base in ("số liệu", "số liệu + tổng tài sản"):
            self.assertGreater(got.loc[(base, "thật"), "ΔAUC_CI_lo"], 0.1)
            self.assertLess(got.loc[(base, "nhiễu"), "ΔAUC_CI_lo"], 0)

    def test_text_that_only_reveals_size_adds_nothing_once_size_is_known(self):
        size = self.y + self.rng.normal(size=len(self.y))        # công ty gian lận lớn hơn
        got = self.gains(self.rng.random(len(self.y)), size, {"chỉ lộ quy mô": size + self.rng.normal(size=len(size))})
        self.assertGreater(got.loc[("số liệu", "chỉ lộ quy mô"), "ΔAUC_CI_lo"], 0)
        self.assertLess(got.loc[("số liệu + tổng tài sản", "chỉ lộ quy mô"), "ΔAUC_CI_lo"], 0)


class PuLearningTest(unittest.TestCase):
    def test_delayed_labels_hide_cases_that_are_still_running(self):
        rows = [(1997, 1, 7), (1998, 1, 7), (1998, 1, 8), (1999, 1, 8), (1998, 1, None), (1998, 0, None)]
        full = pd.DataFrame(rows, columns=["fyear", "misstate", "p_aaer"])
        # Chấm 2000: vụ 7 đã xong năm 1998 nên đã biết, vụ 8 còn kéo sang 1999 nên chưa; thiếu mã vụ thì giữ nhãn
        self.assertEqual(s7f.known_labels(full, 2000, "delayed").tolist(), [1, 1, 0, 0, 1, 0])
        self.assertEqual(s7f.known_labels(full, 2000, "standard").tolist(), [1, 1, 1, 1, 1, 0])

    def test_soft_labels_follow_elkan_noto(self):
        # c = 0,5 nên nhãn mềm = g/(1−g), không quá 1; dòng đã có nhãn luôn là 1
        got = s7f.soft_labels(np.array([1, 1, 0, 0]), np.array([0.4, 0.6, 0.2, 0.9]))
        np.testing.assert_allclose(got, [1, 1, 0.25, 1])

    def test_top_share_is_computed_within_each_year(self):
        year, score = np.repeat([2000, 2001], 200), np.tile(np.arange(200.0), 2)
        y = np.zeros(400, int)
        y[[199, 0, 398]] = 1                      # 2000: một ca đứng đầu, một ca cuối bảng; 2001: ca đứng thứ hai
        ndcg, sens = s7f.top_share(y, score, year, (2000, 2001))         # 1% của 200 dòng là 2 dòng
        second = 1 / np.log2(3)
        self.assertAlmostEqual(ndcg, (2 * 1 / (1 + second) + second) / 3)
        self.assertAlmostEqual(sens, (2 * 0.5 + 1) / 3)

    def test_rolling_scores_learn_only_from_years_before_and_resume(self):
        year = np.repeat(np.arange(1991, 2001), 3)
        full = pd.DataFrame({"gvkey": np.arange(30), "fyear": year, "misstate": np.tile([1, 0, 0], 10), "p_aaer": np.nan})
        full = full.assign(**dict.fromkeys(s7f.FEATURES_28, year.astype(float)))
        seen = []

        def fake(X, s, firm, X_now, models):
            seen.append((X.max(), models))
            return {"PU-EN": X_now[:, 0]}

        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(s7f, "CACHE", Path(tmp) / "pu.npz"), \
                mock.patch.object(s7f, "score_year", fake), mock.patch.object(s7f, "Parallel", lambda *_, **__: lambda jobs: [
                    f(*a, **k) for f, a, k in jobs]):
            for _ in range(2):                    # lần hai đọc lại từ tệp, không học nữa
                out = s7f.rolling_scores(full, [1999, 2000], ["standard"])
        self.assertEqual(seen, [(1997, s7f.CONFIRM), (1998, s7f.MODELS)])     # 1999 không thuộc tám năm chính
        self.assertEqual(out["standard_2000_PU-EN"].tolist(), [2000] * 3)


if __name__ == "__main__":
    unittest.main()
