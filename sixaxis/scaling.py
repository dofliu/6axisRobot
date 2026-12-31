"""T602 收尾：成功率對訓練預算的縮放曲線——擬合、外推、回溯檢驗與以情境／訓練鏈重抽的區間。

符號：m ＝ 訓練步數／B₁（B₁＝T207 採用模型的預算），s(m)＝成功率。候選曲線（`KINDS`）：
* plateau      s = s∞                          再加預算沒有作用
* exp          s = s∞ (1 − e^{−m/τ})            指數飽和，0 ≤ s∞ ≤ 1
* power        1 − s = a m^{−b}                 失敗率呈冪律；漸近值 1，是最樂觀的一種
* power_floor  1 − s = c + a m^{−b}，b > 0       冪律加上降不下去的失敗率 c

依據：Viering & Loog 2021「The Shape of Learning Curves: a Review」（arXiv:2103.10948）整理的經驗曲線
以冪律與指數為主，但也有資料變多、表現反而變差的例子，而且沒有通用的模型；
Hestness et al. 2017（arXiv:1712.00409）的誤差冪律；
Hilton et al. 2023（arXiv:2301.13442）的單代理 RL 縮放律，用的是「內在效能」而不是成功率，
所以冪律在這裡只是候選之一。

擬合：加權最小平方。非線性參數（τ、b）取網格，其餘參數在每個網格點有封閉解（一元：s∞ 或 a；二元：(c, a)，
落在可行域外時取邊界解），所以沒有起始值與收斂的問題，也可以一次處理全部重抽樣本。
模型比較用 AICc ＝ N ln(RSS/N) + 2K + 2K(K+1)/(N−K−1)，K 含誤差變異數。

外推：`budget_for(fit, p)` ＝ 曲線達到成功率 p 所需的 m；漸近值不到 p（或冪律 b ≤ 0）時為 ∞。
重抽（`bootstrap`）：每次先重抽訓練鏈、再重抽情境（各鏈、各時間點用同一批情境，所以共用同一組重抽）。
鏈只有 3 條時，重抽會低估鏈間的變異，區間偏窄，只能當下限看。
"""

from __future__ import annotations

import numpy as np

KINDS = ("plateau", "exp", "power", "power_floor")
N_PAR = {"plateau": 1, "exp": 2, "power": 2, "power_floor": 3}
TAU = np.geomspace(0.02, 200.0, 2401)
B_POW = np.linspace(-2.0, 5.0, 1401)
B_FLOOR = B_POW[B_POW > 0.02]


def _one(X, f, w, hi: float):
    """min_a Σ w (f − a x)²，0 ≤ a ≤ hi，對每一列 f（R×P）與每個網格列 X（G×P）→ (a, RSS)，皆 R×G。"""
    den = w @ (X * X).T
    num = (w * f) @ X.T
    a = np.clip(num / np.maximum(den, 1e-300), 0.0, hi)
    rss = (w * f * f).sum(1)[:, None] - 2 * a * num + a * a * den
    return a, rss


def _floor(X, f, w):
    """min Σ w (f − c − a x)²，c ∈ [0, 1]、a ≥ 0 → (c, a, RSS)，皆 R×G。"""
    W, Wf, Wff = w.sum(1)[:, None], (w * f).sum(1)[:, None], (w * f * f).sum(1)[:, None]
    Wx, Wxx, Wxf = w @ X.T, w @ (X * X).T, (w * f) @ X.T
    det = W * Wxx - Wx * Wx
    ok = det > 1e-9 * W * Wxx
    a = np.where(ok, (W * Wxf - Wx * Wf) / np.where(ok, det, 1.0), 0.0)
    c = (Wf - a * Wx) / W
    c1, a1 = np.zeros_like(a), np.maximum(Wxf / Wxx, 0.0)  # 邊界 c = 0
    c2, a2 = np.broadcast_to(np.clip(Wf / W, 0.0, 1.0), a.shape), np.zeros_like(a)  # 邊界 a = 0
    rss = lambda c, a: Wff + c * c * W + a * a * Wxx - 2 * c * Wf - 2 * a * Wxf + 2 * a * c * Wx  # noqa: E731
    r = np.stack([np.where((a >= 0) & (c >= 0) & (c <= 1), rss(c, a), np.inf), rss(c1, a1), rss(c2, a2)])
    k = r.argmin(0)[None]
    pick = lambda *v: np.take_along_axis(np.stack(v), k, 0)[0]  # noqa: E731
    return pick(c, c1, c2), pick(a, a1, a2), pick(*r)


def fit_many(kind: str, m, s, w=None) -> dict:
    """m：P 個預算倍數；s：R×P 的成功率（或 P）；w：同形狀的權重。回傳各列的參數與 RSS（長度 R 的陣列）。"""
    m = np.asarray(m, float)
    s = np.atleast_2d(np.asarray(s, float))
    w = np.ones_like(s) if w is None else np.broadcast_to(np.asarray(w, float), s.shape)
    if m.ndim != 1 or s.shape[1] != len(m) or np.any(m <= 0):
        raise ValueError("need P positive budgets and an (R, P) array")
    row = np.arange(len(s))
    if kind == "plateau":
        a, rss = _one(np.ones((1, len(m))), s, w, 1.0)
        return {"kind": kind, "s_inf": a[:, 0], "rss": rss[:, 0]}
    if kind == "exp":
        a, rss = _one(1.0 - np.exp(-m[None] / TAU[:, None]), s, w, 1.0)
        j = rss.argmin(1)
        return {"kind": kind, "s_inf": a[row, j], "tau": TAU[j], "rss": rss[row, j]}
    if kind == "power":
        a, rss = _one(m[None] ** -B_POW[:, None], 1.0 - s, w, np.inf)
        j = rss.argmin(1)
        return {"kind": kind, "a": a[row, j], "b": B_POW[j], "c": np.zeros(len(s)), "rss": rss[row, j]}
    if kind == "power_floor":
        c, a, rss = _floor(m[None] ** -B_FLOOR[:, None], 1.0 - s, w)
        j = rss.argmin(1)
        return {"kind": kind, "a": a[row, j], "b": B_FLOOR[j], "c": c[row, j], "rss": rss[row, j]}
    raise ValueError(kind)


def predict(fit: dict, m) -> np.ndarray:
    """R×P 的預測成功率（截到 [0, 1]）。"""
    m = np.atleast_1d(np.asarray(m, float))[None]
    k = fit["kind"]
    if k == "plateau":
        y = np.repeat(fit["s_inf"][:, None], m.shape[1], 1)
    elif k == "exp":
        y = fit["s_inf"][:, None] * (1.0 - np.exp(-m / fit["tau"][:, None]))
    else:
        y = 1.0 - fit["c"][:, None] - fit["a"][:, None] * m ** -fit["b"][:, None]
    return np.clip(y, 0.0, 1.0)


def asymptote(fit: dict) -> np.ndarray:
    """m → ∞ 的成功率；冪律 b ≤ 0 時失敗率不下降，以 NaN 表示沒有上升的漸近值。"""
    if fit["kind"] in ("plateau", "exp"):
        return np.asarray(fit["s_inf"], float)
    return np.where((fit["b"] > 0) | (fit["a"] == 0), 1.0 - fit["c"], np.nan)


def budget_for(fit: dict, p: float) -> np.ndarray:
    """曲線達到成功率 p 所需的預算倍數 m；達不到為 ∞。"""
    q, k = 1.0 - p, fit["kind"]
    if k == "plateau":
        return np.where(fit["s_inf"] >= p, 0.0, np.inf)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        if k == "exp":
            return np.where(fit["s_inf"] > p, -fit["tau"] * np.log(1.0 - p / fit["s_inf"]), np.inf)
        room = q - fit["c"]
        ok = (room > 0) & ((fit["b"] > 0) | (fit["a"] == 0))
        b = np.where(ok, np.maximum(fit["b"], 1e-9), 1.0)
        return np.where(ok, (fit["a"] / np.where(ok, room, 1.0)) ** (1.0 / b), np.inf)


def aicc(rss: float, n: int, kind: str) -> float:
    """最小平方的 AICc；參數含誤差變異數。樣本太少（N ≤ K + 1）時為 ∞。"""
    k = N_PAR[kind] + 1
    if n <= k + 1:
        return float("inf")
    return float(n * np.log(max(rss, 1e-12) / n) + 2 * k + 2 * k * (k + 1) / (n - k - 1))


class Points:
    """量測點：chain[i]、m[i]、succ[i]（情境成敗 0/1）。各點的情境順序相同。"""

    def __init__(self, chain, m, succ):
        self.chain, self.m, self.succ = list(chain), np.asarray(m, float), np.asarray(succ, float)
        if self.succ.ndim != 2 or not len(self.chain) == len(self.m) == len(self.succ):
            raise ValueError("need P chains, P budgets and a (P, n) success array")
        self.names = sorted(set(self.chain))
        self.rate = self.succ.mean(1)

    def select(self, mask) -> Points:
        i = np.flatnonzero(mask)
        return Points([self.chain[k] for k in i], self.m[i], self.succ[i])

    def group_mean(self) -> list[tuple[float, float, int]]:
        """依 m 彙整：(m, 各鏈平均成功率, 鏈數)。"""
        at = [(v, self.m == v) for v in np.unique(self.m)]
        return [(float(v), float(self.rate[i].mean()), int(i.sum())) for v, i in at]

    def resample(self, n_boot: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
        """(成功率 R×P, 鏈權重 R×P)：重抽情境（各點共用）與訓練鏈（權重＝被抽到的次數）。"""
        rng, n, c = np.random.default_rng(seed), self.succ.shape[1], len(self.names)
        cs = rng.multinomial(n, np.full(n, 1.0 / n), size=n_boot).astype(float)
        cw = rng.multinomial(c, np.full(c, 1.0 / c), size=n_boot).astype(float)
        return cs @ self.succ.T / n, cw[:, [self.names.index(k) for k in self.chain]]


def _q(x) -> list[float]:
    """2.5、50、97.5 百分位；含 ∞ 時以排序值計（不內插）。"""
    x = np.sort(np.asarray(x, float))
    return [float(x[min(int(np.ceil(q * len(x))) - 1, len(x) - 1)]) for q in (0.025, 0.5, 0.975)]


def analyse(pts: Points, p: float = 0.99, n_boot: int = 4000, seed: int = 0) -> dict:
    """四種曲線的擬合、AICc、達到 p 的預算，以及重抽區間。"""
    out = {"n_points": len(pts.m), "p": p, "models": {}}
    S, W = pts.resample(n_boot, seed)
    for k in KINDS:
        if len(np.unique(pts.m)) < N_PAR[k]:
            continue
        f, b = fit_many(k, pts.m, pts.rate), fit_many(k, pts.m, S, W)
        par = {q: float(f[q][0]) for q in ("s_inf", "tau", "a", "b", "c") if q in f}
        need, rss = budget_for(b, p), float(f["rss"][0])
        out["models"][k] = {
            "par": par, "rmse": float(np.sqrt(rss / len(pts.m))), "aicc": aicc(rss, len(pts.m), k),
            "asymptote": float(asymptote(f)[0]),
            "asymptote_ci": _q(np.nan_to_num(asymptote(b), nan=-np.inf)),
            "budget": float(budget_for(f, p)[0]), "budget_ci": _q(need),
            "p_reach": float(np.isfinite(need).mean()), "b_ci": _q(b["b"]) if "b" in b else None}
    lo = min(v["aicc"] for v in out["models"].values())
    for v in out["models"].values():
        v["d_aicc"] = v["aicc"] - lo
    out["best"] = min(out["models"], key=lambda k: out["models"][k]["aicc"])
    return out


def hindcast(pts: Points, m_split: float) -> dict:
    """回溯檢驗：只用 m ≤ m_split 的點擬合，預測之後各點的成功率。err ＝ 預測 − 實測（各 m 的鏈平均）。"""
    a, b = pts.select(pts.m <= m_split), pts.select(pts.m > m_split)
    out = {"m_split": m_split, "n_fit": len(a.m), "n_test": len(b.m), "models": {}}
    for k in KINDS:
        if len(np.unique(a.m)) < N_PAR[k]:
            continue
        f = fit_many(k, a.m, a.rate)
        g = [{"m": m, "obs": o, "n_chain": n, "pred": float(predict(f, m)[0, 0])}
             for m, o, n in b.group_mean()]
        e = [x["pred"] - x["obs"] for x in g]
        for x, v in zip(g, e, strict=True):
            x["err"] = v
        out["models"][k] = {"points": g, "mean_err": float(np.mean(e)), "max_abs": float(np.max(np.abs(e)))}
    return out


def can_extrapolate(fit: dict, hind: dict, tol: float = 0.05) -> dict:
    """能不能引用「達到 p 所需預算」的數字。三個條件都要成立：
    E1 AICc 最佳的曲線，漸近值達到 p；E2 同一種曲線的回溯檢驗，平均誤差 ≤ tol；
    E3 重抽的 97.5 百分位是有限值。"""
    k = fit["best"]
    M, h = fit["models"][k], hind["models"].get(k)
    E1 = bool(np.isfinite(M["budget"]))
    E2 = bool(h is not None and abs(h["mean_err"]) <= tol)
    E3 = bool(np.isfinite(M["budget_ci"][2]))
    return {"model": k, "E1": E1, "E2": E2, "E3": E3, "ok": E1 and E2 and E3}


def verdict(diff: dict, margin: float = 0.05) -> str:
    """配對差區間的讀法：up／down（不含 0）、flat（含 0，且整個在 ±margin 內）、open（其餘，無法判定）。"""
    if diff["lo"] > 0:
        return "up"
    if diff["hi"] < 0:
        return "down"
    return "flat" if -margin <= diff["lo"] and diff["hi"] <= margin else "open"
