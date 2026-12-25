"""RL 多種子評估用的統計工具（T205 起：成功率 Wilson 區間、種子間平均 ± 標準差與 t 信賴區間）。

* Wilson score 區間（Wilson 1927；Brown, Cai & DasGupta 2001
  "Interval Estimation for a Binomial Proportion"）：
  p̂ = k/n，z = Φ⁻¹(1 − α/2)，
  center = (p̂ + z²/(2n)) / (1 + z²/n)，half = z √(p̂(1−p̂)/n + z²/(4n²)) / (1 + z²/n)。
  比常態近似（Wald）在 p̂ 接近 0/1 或 n 小時涵蓋率正確，且區間不會超出 [0, 1]。
* 種子間：把每個種子的成功率視為一個樣本 x_i（i = 1..m），平均 x̄、樣本標準差 s（ddof = 1），
  95 % 信賴區間 x̄ ± t_{m−1, 0.975} s/√m（Student t；m = 3 時 t = 4.303，區間很寬——種子數少是主要不確定來源，
  Henderson et al. 2018 "Deep RL that Matters"；
  Agarwal et al. 2021 "Deep RL at the Edge of the Statistical Precipice"）。
* Welch t 檢定（不假設等變異）比較兩組種子平均。
* 配對成功率差的信賴區間（Agresti & Min 2005, Statistics in Medicine 24:729–740，"Wald + 0.5 於每格"）：
  McNemar 只檢定「有沒有差」，p ≥ 0.05 不代表等價；「不劣於」須看差值區間的下界（QA 2026-12-23）。
* 以情境為群集的配對差區間（F008c）：同一情境在多個時間點／多條鏈重複評估時各次成敗彼此相關，
  不能把所有配對當獨立樣本；先對每個情境取平均差 d_i，再以 n 個 d_i 做單樣本 t 區間。
"""

from __future__ import annotations

import numpy as np
from scipy import stats


def wilson(k: int, n: int, conf: float = 0.95) -> tuple[float, float]:
    """成功 k 次 / n 次的 Wilson score 信賴區間 (lo, hi)。"""
    if n <= 0:
        raise ValueError("n must be positive")
    if not 0 <= k <= n:
        raise ValueError("need 0 <= k <= n")
    z = stats.norm.ppf(0.5 + conf / 2)
    p = k / n
    den = 1 + z * z / n
    center = (p + z * z / (2 * n)) / den
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return float(max(0.0, center - half)), float(min(1.0, center + half))


def paired_diff_ci(n10: int, n01: int, n: int, conf: float = 0.95) -> dict:
    """同情境配對的成功率差 δ = p_B − p_A 與其信賴區間（Agresti & Min 2005）。

    n10＝A 成 B 敗、n01＝A 敗 B 成、n＝情境數。2×2 表每格加 0.5：b = n10 + ½、c = n01 + ½、N = n + 2，
    δ̃ = (c − b)/N，se = √(b + c − (c − b)²/N)/N，區間 δ̃ ± z·se（截到 [−1, 1]）；
    點估計 diff 用原始 (n01 − n10)/n。
    只含情境的抽樣誤差：條件於這兩個已訓練完成的模型，不含訓練種子間的變異。
    """
    if n <= 0 or n10 < 0 or n01 < 0 or n10 + n01 > n:
        raise ValueError("need n > 0, n10, n01 >= 0, n10 + n01 <= n")
    b, c, N = n10 + 0.5, n01 + 0.5, n + 2.0
    d = (c - b) / N
    h = float(stats.norm.ppf(0.5 + conf / 2)) * np.sqrt(b + c - (c - b) ** 2 / N) / N
    return {"diff": (n01 - n10) / n, "lo": float(max(-1.0, d - h)), "hi": float(min(1.0, d + h))}


def cluster_diff_ci(a, b, conf: float = 0.95) -> dict:
    """群集（情境）配對差 B − A 的平均與 t 區間。a、b：形狀 (n 情境, m 次評估) 的成敗或數值。

    d_i ＝ mean_j(b_ij − a_ij)，區間 d̄ ± t_{n−1}·s_d/√n。群集內 m 次評估可任意相關；
    只含情境的抽樣誤差，不含訓練種子間的變異（同 `paired_diff_ci`）。"""
    a, b = np.asarray(a, float), np.asarray(b, float)
    if a.shape != b.shape or a.ndim != 2 or a.shape[0] < 2:
        raise ValueError("need two (n >= 2, m) arrays of equal shape")
    d = (b - a).mean(axis=1)
    n, m = len(d), float(d.mean())
    h = float(stats.t.ppf(0.5 + conf / 2, n - 1) * d.std(ddof=1) / np.sqrt(n))
    return {"diff": m, "lo": m - h, "hi": m + h, "n_clusters": n}


def seed_summary(x, conf: float = 0.95) -> dict:
    """種子間彙總：平均、樣本標準差（ddof=1）、Student t 信賴區間。m = 1 時標準差與區間為 None。"""
    x = np.asarray(x, float)
    m = len(x)
    out = {"n_seeds": m, "values": x.tolist(), "mean": float(x.mean()), "std": None, "ci": None}
    if m >= 2:
        s = float(x.std(ddof=1))
        h = float(stats.t.ppf(0.5 + conf / 2, m - 1) * s / np.sqrt(m))
        out.update(std=s, ci=(float(x.mean() - h), float(x.mean() + h)))
    return out


def welch(a, b) -> dict:
    """兩組種子平均的 Welch t 檢定（雙尾）。

    退化情形（QA 2026-12-01）：兩組樣本變異數皆為 0（例如各種子成功率都是 0 % 對都是 1 %）時，
    Welch 標準誤 √(s_a²/m_a + s_b²/m_b) = 0，scipy 回傳 t = ±∞、p = 0，會被誤讀成「極顯著」；
    但每個種子的成功率本身帶二項抽樣誤差，3 個相同值不代表沒有變異。
    此時回傳 t = p = NaN 並標 degenerate=True，由呼叫端改看合併 Wilson 區間。
    """
    a, b = np.asarray(a, float), np.asarray(b, float)
    diff = float(a.mean() - b.mean())
    if len(a) >= 2 and len(b) >= 2 and np.ptp(a) == 0 and np.ptp(b) == 0:
        return {"t": float("nan"), "p": float("nan"), "diff": diff, "degenerate": True}
    r = stats.ttest_ind(a, b, equal_var=False)
    return {"t": float(r.statistic), "p": float(r.pvalue), "diff": diff, "degenerate": False}
