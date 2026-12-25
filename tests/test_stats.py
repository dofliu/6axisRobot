import numpy as np
import pytest
from scipy import stats

from sixaxis.stats import paired_diff_ci, seed_summary, welch, wilson


def test_wilson_known_values():
    # k = 0, n = 10：上界 z²/(n + z²) = 3.8415/13.8415 = 0.2775（Brown et al. 2001 表列 0.278）
    lo, hi = wilson(0, 10)
    assert lo == 0.0 and hi == pytest.approx(3.8415 / 13.8415, abs=1e-4)
    # 對稱性：k ↔ n−k
    lo1, hi1 = wilson(3, 20)
    lo2, hi2 = wilson(17, 20)
    assert lo1 == pytest.approx(1 - hi2) and hi1 == pytest.approx(1 - lo2)
    # 含 p̂ 且在 [0, 1] 內；n 增加區間變窄
    for k, n in ((1, 7), (50, 100), (199, 200)):
        lo, hi = wilson(k, n)
        assert 0 <= lo <= k / n <= hi <= 1
    assert np.diff(wilson(100, 200)) < np.diff(wilson(10, 20))


def test_wilson_coverage_monte_carlo():
    # 涵蓋率檢驗：p = 0.9、n = 200，Wilson 95 % 區間實際涵蓋率應接近 0.95（容許 ±0.02）
    rng = np.random.default_rng(0)
    p, n = 0.9, 200
    ks = rng.binomial(n, p, size=4000)
    cover = np.mean([lo <= p <= hi for lo, hi in (wilson(int(k), n) for k in ks)])
    assert abs(cover - 0.95) < 0.02


def test_seed_summary_t_interval():
    x = [0.40, 0.34, 0.55]
    s = seed_summary(x)
    assert s["mean"] == pytest.approx(np.mean(x))
    assert s["std"] == pytest.approx(np.std(x, ddof=1))
    h = stats.t.ppf(0.975, 2) * np.std(x, ddof=1) / np.sqrt(3)
    assert s["ci"][1] - s["mean"] == pytest.approx(h)
    assert stats.t.ppf(0.975, 2) == pytest.approx(4.303, abs=1e-3)
    one = seed_summary([0.5])
    assert one["std"] is None and one["ci"] is None


def test_welch_detects_difference():
    assert welch([0.9, 0.92, 0.88], [0.3, 0.35, 0.32])["p"] < 0.01
    assert welch([0.5, 0.6, 0.4], [0.5, 0.45, 0.55])["p"] > 0.5


def test_welch_zero_variance_is_degenerate_not_significant():
    """QA 2026-12-01：兩組皆零變異（例 [1 %]×3 vs [0 %]×3）時 scipy 給 t=∞、p=0，不得被當成顯著。"""
    import math

    r = welch([0.01, 0.01, 0.01], [0.0, 0.0, 0.0])
    assert r["degenerate"] and math.isnan(r["p"]) and r["diff"] == pytest.approx(0.01)
    assert welch([0.0] * 3, [0.0] * 3)["degenerate"]
    # 只有一組零變異仍可檢定（與 scipy 一致）
    r1 = welch([0.25, 0.25], [0.5, 0.75])
    assert not r1["degenerate"] and r1["p"] == pytest.approx(stats.ttest_ind([0.25, 0.25], [0.5, 0.75],
                                                                             equal_var=False).pvalue)


def test_paired_diff_ci_hand_value_symmetry_and_degenerate():
    """Agresti & Min 2005：每格 +0.5。n10 = 11、n01 = 17、n = 200（T602 第 5 輪 place_s1 best≤t）手算：
    δ̃ = 6/202 = 0.029703、se = √(29 − 36/202)/202 = 0.026577，區間 δ̃ ± 1.95996·se。"""
    r = paired_diff_ci(11, 17, 200)
    se = np.sqrt(29 - 36 / 202) / 202
    assert r["diff"] == pytest.approx(0.03)
    assert (r["lo"], r["hi"]) == pytest.approx((6 / 202 - 1.959964 * se, 6 / 202 + 1.959964 * se), abs=1e-6)
    q = paired_diff_ci(17, 11, 200)  # A、B 對調
    assert (q["lo"], q["hi"]) == pytest.approx((-r["hi"], -r["lo"]))
    z = paired_diff_ci(0, 0, 200)  # 完全一致的成敗仍有不確定度（Wald 會給寬度 0）
    assert z["diff"] == 0 and z["lo"] < 0 < z["hi"]
    with pytest.raises(ValueError):
        paired_diff_ci(5, 6, 10)


def test_paired_diff_ci_coverage_and_not_equivalence():
    """涵蓋率：不一致機率 (0.06, 0.09)、n = 200 → 95 % 區間實際涵蓋 0.95 ± 0.02。
    另檢驗「p ≥ 0.05 不代表不劣於」：真差 −5 個百分點時，McNemar 常不顯著而區間下界仍低於 −5 個百分點。"""
    rng = np.random.default_rng(0)
    N, n = 4000, 200
    k = rng.multinomial(n, [0.06, 0.09, 0.85], size=N)
    c = [paired_diff_ci(a, b, n) for a, b, _ in k]
    assert abs(np.mean([r["lo"] <= 0.03 <= r["hi"] for r in c]) - 0.95) < 0.02
    k = rng.multinomial(n, [0.12, 0.07, 0.81], size=500)
    ns = [(a, b) for a, b, _ in k if stats.binomtest(int(a), int(a + b), 0.5).pvalue >= 0.05]
    assert len(ns) > 250  # 檢定力不足：真的較差卻多半「無顯著差異」
    assert np.mean([paired_diff_ci(a, b, n)["lo"] < -0.05 for a, b in ns]) > 0.8


def test_cluster_diff_ci_vs_naive_and_coverage():
    """情境群集區間：m = 1 時等於配對 t；同一情境重複 m 次（完全相關）時區間不變窄——把重複當獨立則會窄 √m 倍；
    帶情境隨機效應的模擬涵蓋率 ≈ 95 %。"""
    from scipy import stats as sst

    from sixaxis.stats import cluster_diff_ci, paired_diff_ci

    rng = np.random.default_rng(3)
    a, b = (rng.random((200, 1)) < p for p in (0.5, 0.6))
    r = cluster_diff_ci(a, b)
    t = sst.ttest_rel(b[:, 0].astype(float), a[:, 0].astype(float)).confidence_interval()
    assert np.allclose((r["lo"], r["hi"]), (t.low, t.high)) and r["n_clusters"] == 200
    rep = cluster_diff_ci(np.repeat(a, 7, 1), np.repeat(b, 7, 1))
    assert np.allclose([rep[k] for k in ("diff", "lo", "hi")], [r[k] for k in ("diff", "lo", "hi")])
    A, B = np.repeat(a, 7, 1).ravel(), np.repeat(b, 7, 1).ravel()
    naive = paired_diff_ci(int((A & ~B).sum()), int((~A & B).sum()), A.size)
    assert (naive["hi"] - naive["lo"]) < 0.5 * (r["hi"] - r["lo"])
    hit = 0
    for _ in range(400):
        u = rng.normal(size=(200, 1))  # 情境難度（兩組共用）與情境 × 組別效應，使同一情境的各次評估相關
        v = rng.normal(size=(200, 1))
        x = rng.random((200, 7)) < 1 / (1 + np.exp(-u))
        y = rng.random((200, 7)) < 1 / (1 + np.exp(-(u + 0.4 + v)))
        c = cluster_diff_ci(x, y)
        hit += c["lo"] <= TRUE_D <= c["hi"]
    assert 0.92 <= hit / 400 <= 0.98


def _true_d() -> float:
    """上述模擬的真值 E[σ(u + 0.4 + v)] − E[σ(u)]（Gauss–Hermite 積分；u + v ~ N(0, 2)）。"""
    x, w = np.polynomial.hermite_e.hermegauss(60)
    w = w / w.sum()
    return float((w / (1 + np.exp(-(np.sqrt(2) * x + 0.4)))).sum() - 0.5)


TRUE_D = _true_d()
