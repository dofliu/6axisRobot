"""T605 學習式失敗偵測器：以 T208b 的只讀感測訊號訓練分類器，與門檻法在同一批回合上比較。

平台、故障注入、真值與門檻法全部沿用 `detect.py`（T208b）；本模組只加三件事：
1. `SignalTap`：掛在 `FailureMonitor.tap`，記錄偵測器看得到的訊號（不讀真值、不動監測器的亂數）；
2. 事件偵測的計分方式（門檻法與學習法共用，`outcomes`/`roc`/`match_threshold`）；
3. 三種模型：邏輯迴歸、梯度提升樹、小型 1D-CNN。

訊號（感測器雜訊沿用 `SensorModel`；記錄器自己的亂數 default_rng([seed, 605])）
----------------------------------------------------------------------
* `SIG`（100 Hz，5 個 2 ms 子步平均，CNN 輸入）；
* `FRAME`（20 Hz，一個控制步 25 個子步的彙整，LR／GBT 的特徵來源與課程資料集）。
門檻法在 500 Hz 判斷；這裡把它的統計量取每個控制步內的最大值（`THR`），
因此「統計量 > 1」與原偵測器在該控制步報警等價。
兩種方法都在控制步末（20 Hz）給出報警：恢復策略本來就只能在控制步動作。

特徵集 A＝T208b 門檻法讀得到的訊號；特徵集 B＝A＋夾爪驅動器出力（T208d 才使用的感測器）。

事件計分
--------
每回合每一類（grasp／slip／collision）至多一個真值事件 t_e（T208b 的 `GroundTruth`，第一次發生）。
偵測器的第一次報警 t_a：
* 命中 hit：t_a ≥ t_e − ε_k（報警早於事件不超過 ε_k）；
* 誤報 false：回合沒有事件卻報警，或 t_a < t_e − ε_k（過早：報警當時還沒有發生任何事）；
* 漏報 miss：有事件但沒有命中。
命中率＝hit／有事件的回合；誤報率＝false／全部回合（每個回合都有「事件之前」的曝險時間）。
T208b 的回合層定義（不看先後）另外以 `outcomes(..., strict=False)` 給出，只供與舊報告對照。

門檻的選法（Neyman–Pearson：固定誤報預算、最大化命中率）：以訓練種子的交叉驗證（out-of-fold）分數找出
誤報率不超過預算 α 的最低門檻（`match_threshold`），再原樣用到測試種子。

模型
----
* LR：標準化＋L2 邏輯迴歸，P(y=1|x) = σ(wᵀx + b)。
* GBT：直方圖梯度提升樹（Friedman 2001；scikit-learn `HistGradientBoostingClassifier`），log-loss。
* CNN：100 Hz 訊號最近 0.4 s 的 1D 卷積網路，三個輸出共用特徵。
訓練標籤（逐控制步）：t_e ≤ t ≤ t_e + `T_POS` 為正；t < t_e − ε_k 與沒有事件的回合為負；其餘不參與訓練。
切分一律以情境種子為單位（同一種子的 2 策略 × 6 條件必在同一折）。
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import detect as D
from .rlpick import TABLE_TOP

# saturation 可由控制器直接計算、offset 由回合末相機量測，都不是時間序列分類問題
KINDS = ("grasp", "slip", "collision")
DT_C = 0.05  # 控制步 [s]
N_SUB = 25
DEC = 5  # 100 Hz 訊號的子步抽取數
T_POS = 0.3  # 事件後多久內為正樣本 [s]
K_WIN = 8  # 特徵窗（控制步）＝0.4 s
L_WIN = 40  # CNN 窗（100 Hz）＝0.4 s
FZ_MAX = 200.0  # 末端外力估測的夾限 [× m g]：腕部奇異附近 J⁻ᵀ r 會發散
SIGMA_DRV = 0.2  # 夾爪驅動器出力雜訊 [N]（假設值：40 N 的 0.5 %，與關節力矩同一比例）
EPS = {"grasp": 0.25, "slip": 0.25, "collision": 0.10}  # 允許的提早量 [s]（評估前訂定）

J6 = range(1, 7)
FRAME = (*[f"pk{i}" for i in J6], *[f"mr{i}" for i in J6], *[f"qd{i}" for i in J6],
         "util", "sat", "w", "z", "vz", "az", "fz", "grip", "hold", "tc", "drv")
SIG = (*[f"r{i}" for i in J6], *[f"qd{i}" for i in J6],
       "util", "w", "z", "vz", "az", "fz", "grip", "hold", "drv")
THR = ("rho", "load", "dw", "gw")
G = D.G


# ---------------------------------------------------------------------- 記錄器
class SignalTap:
    """掛在 `FailureMonitor.tap`：逐子步／逐控制步只讀監測器已經算好的量。"""

    def __init__(self, mon: D.FailureMonitor):
        self.mon = mon
        mon.tap = self
        self.reset(0)

    def detach(self):
        self.mon.tap = None

    def reset(self, seed: int):
        self.rng = np.random.default_rng([int(seed), 605])
        self._sub: list = []
        self._fz: list = []
        self._thr: list = []
        self.sig: list = []
        self.frames: list = []
        self.thr: list = []
        self._n_dec = 0  # 已處理的抓取判定次數（`FailureMonitor.w_dec` 的長度）

    def substep(self, m, js, qd8, tau_m, tau, r, rc, J, T, vz):
        tmax = np.asarray(m.env.robot.tau_max, float)
        k = len(self._sub)
        if k % DEC == DEC - 1:  # 末端外力（100 Hz 計算一次；觀測器本身是 25 rad/s 低通）
            self._fz.append(m.wrench(None, r, J)[2] / (m.cfg.m_obj * G))
        s = 0.5 * (js[6][0] + js[7][0])
        f = 0.5 * (abs(js[6][3]) + abs(js[7][3]))
        self._sub.append((*(rc / m.th), *qd8[:6], float(np.max(np.abs(tau_m) / tmax)),
                          float(np.any(np.abs(tau) >= tmax * (1 - 1e-9))), s, T[2, 3], vz, m.az_f, f))
        rho = min(m._win) if len(m._win) == m.cfg.n_db else 0.0
        self._thr.append((rho, m.load_now))

    def frame(self, m):
        if not self._sub:
            return
        X = np.asarray(self._sub, float)
        fz = np.clip(self._fz, -FZ_MAX, FZ_MAX).astype(np.float16).astype(float)  # 與儲存的 100 Hz 訊號同精度
        n = len(X) // DEC
        X5 = X[:n * DEC].reshape(n, DEC, -1).mean(axis=1)
        w = D.W_OPEN - 2 * X5[:, 14] + self.rng.normal(0.0, m.sm.sigma_w, n)
        drv = X5[:, 18] + self.rng.normal(0.0, SIGMA_DRV, n)
        z = X5[:, 15] - TABLE_TOP
        grip, hold = float(m.grip > 0), float(m.state == "holding")
        one = np.ones(n)
        self.sig.append(np.c_[X5[:, :6], X5[:, 6:12], X5[:, 12], w * 1e3, z, X5[:, 16], X5[:, 17], fz[:n],
                              grip * one, hold * one, drv].astype(np.float32))
        tc = m.t - m.t_close if grip and m.t_close is not None else -1.0
        self.frames.append((*np.abs(X[:, :6]).max(0), *X[:, :6].mean(0), *X[:, 6:12].mean(0),
                            X[:, 12].max(), X[:, 13].mean(), w[-1] * 1e3, z[-1], X[-1, 16], X[-1, 17],
                            fz.mean(), grip, hold, tc, drv.mean()))
        thr = np.asarray(self._thr, float)
        c = m.cfg
        gw = dw = -np.inf
        if m.w_now is not None:
            if len(m.w_dec) != self._n_dec:
                gw = (c.w_obj - m.w_now) / c.delta_g  # 閉合判定：> 1 即「抓取失敗」
            elif m.state == "holding":
                dw = (m.w_ref - m.w_now) / c.delta_s  # 持握中開口縮小：> 1 即「滑落」
        self._n_dec = len(m.w_dec)
        self.thr.append((thr[:, 0].max(), thr[:, 1].max() / 0.5, dw, gw))
        self._sub, self._fz, self._thr = [], [], []

    def arrays(self) -> dict:
        thr = np.maximum(np.asarray(self.thr, float), -9.0)
        return {"frames": np.asarray(self.frames, np.float32), "thr": thr.astype(np.float32),
                "sig": np.concatenate(self.sig).astype(np.float16)}


# ---------------------------------------------------------------------- 特徵
_I = {n: i for i, n in enumerate(FRAME)}
FEATS_A = (*[f"pk{i}" for i in J6], *[f"pk{i}_max" for i in J6], "pk_all", "pk_all_max", "pk_all_rise",
           *[f"mr{i}" for i in J6], "qd_abs", "qd_abs_max", "qd_jump", "util", "util_max", "sat_mean",
           "w", "w_d1", "w_d2", "w_dK", "w_rel", "z", "z_rise", "vz", "az",
           "fz", "fz_min", "fz_max", "fz_mean", "load", "load_mean", "grip", "hold", "tc")
FEATS_B = (*FEATS_A, "drv", "drv_min")
GROUPS = {
    "觀測器殘差": [f for f in FEATS_A if f.startswith(("pk", "mr"))],
    "末端外力與負載": ["fz", "fz_min", "fz_max", "fz_mean", "load", "load_mean"],
    "指開口": ["w", "w_d1", "w_d2", "w_dK", "w_rel"],
    "手臂運動": ["qd_abs", "qd_abs_max", "qd_jump", "z", "z_rise", "vz", "az"],
    "驅動器電流": ["util", "util_max", "sat_mean"],
    "夾爪指令與階段": ["grip", "hold", "tc"],
    "夾爪驅動器出力": ["drv", "drv_min"],
}


def _lag(x: np.ndarray, k: int) -> np.ndarray:
    return x[np.maximum(np.arange(len(x)) - k, 0)]


def _roll(x: np.ndarray, k: int, fn) -> np.ndarray:
    """最近 k 個控制步（含本步，開頭不足者重複第一步）的 fn；沿第 0 軸。"""
    idx = np.maximum(np.arange(len(x))[:, None] - np.arange(k)[None, :], 0)
    return fn(x[idx], axis=1)


def window_features(F: np.ndarray, k: int = K_WIN) -> np.ndarray:
    """(n 控制步, len(FRAME)) → (n, len(FEATS_B))；第 t 列只用到 ≤ t 的資料（因果，測試檢查）。"""
    F = np.asarray(F, np.float64)
    n = len(F)
    pk, mr, qd = F[:, :6], F[:, 6:12], F[:, 12:18]
    c = {name: F[:, i] for name, i in _I.items()}
    pa, qa = pk.max(1), np.abs(qd).max(1)
    closed = c["grip"] > 0
    w_ref, z_ref = np.full(n, np.nan), np.full(n, np.nan)
    wr = zr = np.nan
    for t in range(n):  # 參考值：本次閉合後的判定時刻（tc ≥ T_s）的開口、閉合開始時的高度
        if not closed[t]:
            wr = zr = np.nan
        else:
            if np.isnan(zr):
                zr = c["z"][t]
            if np.isnan(wr) and c["tc"][t] >= 0.25 - 1e-6:
                wr = c["w"][t]
        w_ref[t], z_ref[t] = wr, zr
    load = np.where(closed, c["fz"] + 1.0 + c["az"] / G, 0.0)
    out = {
        **{f"pk{i}": pk[:, i - 1] for i in J6}, "pk_all": pa, "pk_all_max": _roll(pa, k, np.max),
        "pk_all_rise": pa - _roll(pa, k, np.min), **{f"mr{i}": mr[:, i - 1] for i in J6},
        "qd_abs": qa, "qd_abs_max": _roll(qa, k, np.max), "qd_jump": np.abs(qd - _lag(qd, 1)).max(1),
        "util": c["util"], "util_max": _roll(c["util"], k, np.max), "sat_mean": _roll(c["sat"], k, np.mean),
        "w": c["w"], "w_d1": c["w"] - _lag(c["w"], 1), "w_d2": c["w"] - _lag(c["w"], 2),
        "w_dK": c["w"] - _lag(c["w"], k), "w_rel": np.nan_to_num(c["w"] - w_ref), "z": c["z"],
        "z_rise": np.nan_to_num(c["z"] - z_ref), "vz": c["vz"], "az": c["az"], "fz": c["fz"],
        "fz_min": _roll(c["fz"], k, np.min), "fz_max": _roll(c["fz"], k, np.max),
        "fz_mean": _roll(c["fz"], k, np.mean),
        "load": load, "load_mean": _roll(load, 3, np.mean), "grip": c["grip"], "hold": c["hold"],
        "tc": np.minimum(c["tc"], 2.0), "drv": c["drv"], "drv_min": _roll(c["drv"], k, np.min),
    }
    pm = _roll(pk, k, np.max)
    out.update({f"pk{i}_max": pm[:, i - 1] for i in J6})
    return np.stack([out[f] for f in FEATS_B], axis=1).astype(np.float32)


# ---------------------------------------------------------------------- 標籤
def event_frame(t_e: float | None) -> float:
    """事件時刻所在的控制步（第 i 步涵蓋 (0.05 i, 0.05(i+1)]，其報警時刻為 0.05(i+1)）；沒有事件 → inf。"""
    return np.inf if t_e is None or not np.isfinite(t_e) else float(np.ceil(t_e / DT_C - 1e-6) - 1)


def frame_labels(t_e: float | None, n: int, eps: float, t_pos: float = T_POS) -> np.ndarray:
    """逐控制步標籤：1 正、0 負、−1 不參與訓練。"""
    t = (np.arange(n) + 1) * DT_C
    if t_e is None or not np.isfinite(t_e):
        return np.zeros(n, np.int8)
    y = np.full(n, -1, np.int8)
    y[t < t_e - eps - 1e-9] = 0
    y[(t >= t_e - 1e-9) & (np.arange(n) <= event_frame(t_e) + round(t_pos / DT_C))] = 1
    return y


# ---------------------------------------------------------------------- 計分
@dataclass
class Scores:
    """一個偵測器、一類事件在一批回合上的逐控制步分數（以回合攤平）。"""

    s: np.ndarray  # (總控制步,)
    start: np.ndarray  # 各回合起點 (n_ep + 1,)
    t_e: np.ndarray  # (n_ep,) 事件時刻，沒有 → inf
    eps: float

    def _cum(self) -> np.ndarray:
        """（回合, 控制步）的累積最大值，尾端以 NaN 補齊；第一次越過門檻的時刻＝累積最大值首次越過。"""
        if not hasattr(self, "_c"):
            n = np.diff(self.start)
            k = np.arange(n.max())
            m = k[None, :] < n[:, None]
            c = np.full(m.shape, np.nan)
            c[m] = self.s
            self._c, self._n = np.fmax.accumulate(c, axis=1), n
            self._c[~m] = np.nan
        return self._c

    def first(self, thr: float) -> np.ndarray:
        """各回合第一次報警時刻（控制步末）；沒有 → inf。"""
        c = self._cum()
        k = (c <= thr).sum(1)  # 累積最大值不遞減：≤ thr 的控制步數＝第一次越過的索引
        return np.where(k < self._n, (k + 1) * DT_C, np.inf)


def outcomes(sc: Scores, thr: float, strict: bool = True) -> dict:
    """門檻 thr 下的逐回合結果（bool 陣列 hit／false／event 與報警時刻 t_a）。"""
    ta = sc.first(thr)
    ev = np.isfinite(sc.t_e)
    al = np.isfinite(ta)
    early = np.zeros(len(ev), bool)
    if strict:
        early[ev] = ta[ev] < sc.t_e[ev] - sc.eps - 1e-9
    return {"event": ev, "hit": ev & al & ~early, "false": al & (~ev | early), "t_a": ta}


def rates(o: dict, strict: bool = True) -> dict:
    ev = o["event"]
    n_f = len(ev) if strict else int((~ev).sum())
    return {"hit": int(o["hit"].sum()), "n_event": int(ev.sum()), "false": int(o["false"].sum()),
            "n": int(n_f), "tpr": float(o["hit"].sum() / max(ev.sum(), 1)),
            "fpr": float(o["false"].sum() / max(n_f, 1))}


def thresholds(sc: Scores, n: int = 400) -> np.ndarray:
    """候選門檻：各回合最大分數與過早段最大分數（誤報率只在這些值改變）的分位格點，由大到小。"""
    v = np.unique(np.concatenate([np.nanmax(sc._cum(), axis=1), pre_event_max(sc)]))
    v = v[np.isfinite(v)]
    if len(v) > n:
        v = np.unique(np.quantile(v, np.linspace(0, 1, n)))
    return np.r_[np.inf, v[::-1], -np.inf]


def pre_event_max(sc: Scores) -> np.ndarray:
    """各回合「事件之前」（t < t_e − ε，沒有事件則整回合）的最大分數：thr < 此值 ⇔ 該回合計為誤報。"""
    c = sc._cum()
    t = (np.arange(c.shape[1]) + 1) * DT_C
    m = (t[None, :] < sc.t_e[:, None] - sc.eps - 1e-9) & (np.arange(len(t))[None, :] < sc._n[:, None])
    k = m.sum(1)
    return np.where(k > 0, c[np.arange(len(k)), np.maximum(k - 1, 0)], -np.inf)


def match_threshold(sc: Scores, alpha: float) -> float:
    """誤報率 ≤ α 的最低門檻（報警條件 s > thr）。
    誤報回合 ⇔ 事件前最大分數 > thr，故取其由大到小第 ⌊αn⌋+1 個值。"""
    v = np.sort(pre_event_max(sc))[::-1]
    k = int(np.floor(alpha * len(v) + 1e-9))
    return -np.inf if k >= len(v) else float(v[k])


def roc(sc: Scores, n: int = 400) -> dict:
    """事件層 ROC：門檻由大到小的（誤報率, 命中率）。命中率可能因報警變得過早而下降，不強制單調。"""
    th = thresholds(sc, n)
    r = [rates(outcomes(sc, t)) for t in th]
    return {"thr": th, "fpr": np.array([x["fpr"] for x in r]), "tpr": np.array([x["tpr"] for x in r])}


def pauc(sc: Scores, fmax: float = 0.1, n: int = 400) -> float:
    """誤報率 0–fmax 的平均命中率（命中率取該誤報率以內的最大值＝可選門檻的上包絡）；範圍 0–1。"""
    c = roc(sc, n)
    grid = np.linspace(0, fmax, 101)
    o = np.argsort(c["fpr"], kind="stable")
    f, t = c["fpr"][o], np.maximum.accumulate(c["tpr"][o])
    i = np.searchsorted(f, grid, side="right") - 1
    return float(np.mean(t[i]))


# ---------------------------------------------------------------------- 資料集
@dataclass
class Episodes:
    """回合集合：逐回合中繼資料＋攤平的控制步資料。"""

    meta: list
    frames: np.ndarray  # (N, len(FRAME))
    thr: np.ndarray  # (N, 4)
    start: np.ndarray  # (n_ep + 1,)
    sig: np.ndarray | None = None  # (5N, len(SIG)) 100 Hz
    X: np.ndarray | None = field(default=None, repr=False)

    def __len__(self):
        return len(self.meta)

    def features(self) -> np.ndarray:
        if self.X is None:
            self.X = np.concatenate([window_features(self.frames[a:b])
                                     for a, b in zip(self.start[:-1], self.start[1:], strict=True)])
        return self.X

    def col(self, key) -> np.ndarray:
        return np.array([m[key] for m in self.meta])

    def t_e(self, kind: str) -> np.ndarray:
        return np.array([np.inf if m["t_gt"][kind] is None else m["t_gt"][kind] for m in self.meta], float)

    def labels(self, kind: str) -> np.ndarray:
        n = np.diff(self.start)
        return np.concatenate([frame_labels(t, k, EPS[kind]) for t, k in zip(self.t_e(kind), n, strict=True)])

    def ep_index(self) -> np.ndarray:
        return np.repeat(np.arange(len(self)), np.diff(self.start))

    def subset(self, mask) -> Episodes:
        ix = np.flatnonzero(mask)
        fr = np.concatenate([np.zeros(0, int), *[np.arange(self.start[i], self.start[i + 1]) for i in ix]])
        n = np.diff(self.start)[ix]
        sg = None if self.sig is None else self.sig[(fr[:, None] * DEC + np.arange(DEC)).ravel()]
        return Episodes([self.meta[i] for i in ix], self.frames[fr], self.thr[fr], np.r_[0, np.cumsum(n)], sg,
                        None if self.X is None else self.X[fr])

    def scores(self, kind: str, s: np.ndarray) -> Scores:
        return Scores(np.asarray(s, float), self.start, self.t_e(kind), EPS[kind])


def concat(parts: list) -> Episodes:
    n = np.concatenate([[0], np.cumsum([p.start[-1] for p in parts])])
    start = np.concatenate([[0], *[p.start[1:] + n[i] for i, p in enumerate(parts)]]).astype(int)
    sig = None if any(p.sig is None for p in parts) else np.concatenate([p.sig for p in parts])
    return Episodes([m for p in parts for m in p.meta], np.concatenate([p.frames for p in parts]),
                    np.concatenate([p.thr for p in parts]), start, sig)


def threshold_scores(ep: Episodes, kind: str, a_w: float = 1.0, a_load: float = 1.0) -> np.ndarray:
    """T208b 門檻法的逐控制步統計量（> 1 即報警）。slip 為兩個判據取大：a_w·(w_ref − w)/δ_s、a_load·Δ/0.5。"""
    rho, load, dw, gw = ep.thr.T
    if kind == "collision":
        return rho.astype(float)
    if kind == "grasp":
        return gw.astype(float)
    return np.maximum(a_w * dw.astype(float), a_load * load.astype(float))


def drive_rule(ep: Episodes, mu: float = 0.8, m_obj: float = 0.2) -> np.ndarray:
    """夾爪驅動器出力的 Coulomb 規則（特徵集 B 的物理基準）：持握中的 F_min/F，F_min = m(g + a_z)/(2μ)；
    > 1 即夾持力不足。"""
    f = np.maximum(ep.frames[:, _I["drv"]].astype(float), 1e-3)
    a = np.maximum(ep.frames[:, _I["az"]].astype(float), -G)
    s = m_obj * (G + a) / (2 * mu) / f
    return np.where(ep.frames[:, _I["hold"]] > 0, s, -9.0)


# ---------------------------------------------------------------------- 模型
FEATURE_SETS = {"A": FEATS_A, "B": FEATS_B}
# 超參數取自訓練種子 CV 平均 pAUC 最高的設定（試過的組合見 t605_report.py 檔頭）
GBT_HP = {"max_iter": 400, "learning_rate": 0.04, "max_leaf_nodes": 15, "min_samples_leaf": 60,
          "l2_regularization": 1.0, "max_features": 0.5}
CNN_HP = {"width": 32, "epochs": 20, "batch": 512, "lr": 2e-3, "weight_decay": 1e-4, "neg_keep": 0.25,
          "pos_weight": 5.0}
Z_CLIP = 8.0
# 重尾的殘差／外力類：先取 asinh 再標準化
HEAVY = ("pk", "mr", "fz", "load", "r1", "r2", "r3", "r4", "r5", "r6")


def _asinh(X: np.ndarray, names) -> np.ndarray:
    """重尾通道取 asinh（小值近似線性、大值近似對數）；LR 與 CNN 用，樹模型對單調變換不敏感。"""
    X = np.array(X, np.float32)
    j = [i for i, n in enumerate(names) if n.startswith(HEAVY)]
    X[:, j] = np.arcsinh(X[:, j])
    return X


class LR:
    """標準化（截到 ±Z_CLIP）＋L2 邏輯迴歸（類別平衡權重）；分數為 logit。"""

    def __init__(self, feats: str = "A", C: float = 1.0, seed: int = 0):
        self.feats, self.C, self.seed = feats, C, seed

    def fit(self, ep: Episodes, kinds=KINDS):
        from sklearn.linear_model import LogisticRegression

        X = _asinh(ep.features()[:, : len(FEATURE_SETS[self.feats])], FEATS_B)
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-6
        Z = self._z(X)
        self.w = {}
        for k in kinds:
            y = ep.labels(k)
            m = y >= 0
            c = LogisticRegression(alpha=1.0 / self.C, max_iter=400, class_weight="balanced").fit(Z[m], y[m])
            self.w[k] = np.r_[c.coef_[0], c.intercept_[0]]
        return self

    def _z(self, X):
        return np.clip((X - self.mu) / self.sd, -Z_CLIP, Z_CLIP)

    def score(self, ep: Episodes, X: np.ndarray | None = None) -> dict:
        X = ep.features() if X is None else X
        Z = self._z(_asinh(X[:, : len(FEATURE_SETS[self.feats])], FEATS_B))
        return {k: Z @ w[:-1] + w[-1] for k, w in self.w.items()}


class GBT:
    """直方圖梯度提升樹（每類一個二元分類器）；分數為 logit。"""

    def __init__(self, feats: str = "A", seed: int = 0, **hp):
        self.feats, self.seed, self.hp = feats, seed, {**GBT_HP, **hp}

    def fit(self, ep: Episodes, kinds=KINDS):
        from sklearn.ensemble import HistGradientBoostingClassifier as H

        X = ep.features()[:, : len(FEATURE_SETS[self.feats])]
        self.m = {}
        for k in kinds:
            y = ep.labels(k)
            m = y >= 0
            self.m[k] = H(early_stopping=False, random_state=self.seed, **self.hp).fit(X[m], y[m])
        return self

    def score(self, ep: Episodes, X: np.ndarray | None = None) -> dict:
        X = ep.features() if X is None else X
        X = X[:, : len(FEATURE_SETS[self.feats])]
        return {k: c.decision_function(X) for k, c in self.m.items()}


def _net(n_ch: int, width: int, n_out: int):
    import torch.nn as nn

    class Net(nn.Module):
        """Conv(5, s2) → Conv(5, s2) → Conv(3) → 平均＋最大池化＋最後一格 → 線性；參數約 1.1 萬個。"""

        def __init__(self):
            super().__init__()
            self.c = nn.Sequential(nn.Conv1d(n_ch, width, 5, 2, 2), nn.ReLU(),
                                   nn.Conv1d(width, width, 5, 2, 2), nn.ReLU(),
                                   nn.Conv1d(width, width, 3, 1, 1), nn.ReLU())
            self.out = nn.Linear(3 * width, n_out)

        def forward(self, x):
            import torch

            h = self.c(x)
            return self.out(torch.cat([h.mean(2), h.amax(2), h[:, :, -1]], 1))

    return Net()


class CNN:
    """100 Hz 訊號最近 0.4 s → 三個 logit（共用卷積特徵）；BCE（不參與的類別／控制步以遮罩排除）。"""

    def __init__(self, feats: str = "A", seed: int = 0, **hp):
        self.feats, self.seed, self.hp = feats, seed, {**CNN_HP, **hp}
        self.ch = [i for i, c in enumerate(SIG) if feats == "B" or c != "drv"]

    def _index(self, ep: Episodes) -> np.ndarray:
        """每個控制步對應的 L_WIN 個 100 Hz 樣本索引（不跨回合，開頭重複第一個樣本）。"""
        q = N_SUB // DEC
        end = (np.arange(ep.start[-1]) + 1) * q
        first = ep.start[ep.ep_index()] * q
        return np.maximum(end[:, None] - L_WIN + np.arange(L_WIN)[None, :], first[:, None])

    def _sig(self, ep: Episodes) -> np.ndarray:
        return _asinh(ep.sig, SIG)[:, self.ch]

    def _batch(self, sig, idx):
        import torch

        x = np.clip((sig[idx] - self.mu) / self.sd, -Z_CLIP, Z_CLIP)
        return torch.from_numpy(np.transpose(x, (0, 2, 1)).copy())

    def fit(self, ep: Episodes, kinds=KINDS):
        import torch

        hp = self.hp
        torch.manual_seed(self.seed)
        rng = np.random.default_rng([self.seed, 6051])
        s = self._sig(ep)
        self.mu, self.sd = s.mean(0), s.std(0) + 1e-6
        self.kinds = tuple(kinds)
        Y = np.stack([ep.labels(k) for k in kinds], 1)
        idx = self._index(ep)
        use = (Y >= 0).any(1)
        pos = np.flatnonzero(use & (Y == 1).any(1))
        neg = np.flatnonzero(use & ~(Y == 1).any(1))
        self.net = _net(len(self.ch), hp["width"], len(kinds))
        opt = torch.optim.AdamW(self.net.parameters(), lr=hp["lr"], weight_decay=hp["weight_decay"])
        n_neg = int(hp["neg_keep"] * len(neg))
        steps = hp["epochs"] * int(np.ceil((len(pos) + n_neg) / hp["batch"]))
        sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=hp["lr"], total_steps=steps)
        pw = torch.tensor(hp["pos_weight"])
        self.net.train()
        for _ in range(hp["epochs"]):
            o = rng.permutation(np.r_[pos, rng.choice(neg, n_neg, replace=False)])
            for i in range(0, len(o), hp["batch"]):
                b = np.sort(o[i:i + hp["batch"]])
                y = torch.from_numpy(Y[b].astype(np.float32))
                z = self.net(self._batch(s, idx[b]))
                m = (y >= 0).float()
                ls = torch.nn.functional.binary_cross_entropy_with_logits(z, y.clamp(min=0), pos_weight=pw,
                                                                          reduction="none")
                loss = (ls * m).sum() / m.sum()
                opt.zero_grad()
                loss.backward()
                opt.step()
                sch.step()
        self.net.eval()
        return self

    def score(self, ep: Episodes, X=None) -> dict:
        import torch

        idx, s = self._index(ep), self._sig(ep)
        out = []
        with torch.no_grad():
            for i in range(0, len(idx), 8192):
                out.append(self.net(self._batch(s, idx[i:i + 8192])).numpy())
        z = np.concatenate(out).astype(float)
        return {k: z[:, j] for j, k in enumerate(self.kinds)}


MODELS = {"lr": LR, "gbt": GBT, "cnn": CNN}


def folds(ep: Episodes, n: int = 5) -> np.ndarray:
    """逐回合的折號：由情境種子決定（同一種子的所有策略／條件在同一折）。"""
    s = ep.col("seed")
    u = np.unique(s)
    rank = np.random.default_rng(6050).permutation(len(u))
    return rank[np.searchsorted(u, s)] % n


def oof_fold(ep: Episodes, fold: np.ndarray, j: int, name: str, kinds=KINDS, **kw) -> tuple:
    """第 j 折的 out-of-fold 分數：（該折控制步索引, {kind: 分數}）。"""
    tr, va = ep.subset(fold != j), ep.subset(fold == j)
    s = MODELS[name](**kw).fit(tr, kinds).score(va)
    return np.flatnonzero((fold == j)[ep.ep_index()]), s


# ---------------------------------------------------------------------- 配對統計
def boot_diff(a: dict, b: dict, seeds: np.ndarray, n: int = 4000, conf: float = 0.95) -> dict:
    """命中率與誤報率的配對差 b − a，以情境種子為群集的拔靴法百分位區間。

    同一種子的多個回合（策略 × 條件）彼此相關，所以重抽種子而不是回合；
    命中率是比值（分母＝重抽到的事件數）。"""
    u, inv = np.unique(seeds, return_inverse=True)
    f = lambda v: np.bincount(inv, v.astype(float), len(u))  # noqa: E731
    ev, one = f(a["event"]), f(np.ones(len(inv)))
    ha, hb, fa, fb = f(a["hit"]), f(b["hit"]), f(a["false"]), f(b["false"])
    W = np.random.default_rng(6052).multinomial(len(u), np.full(len(u), 1 / len(u)), n).astype(float)
    q = [100 * (0.5 - conf / 2), 100 * (0.5 + conf / 2)]
    out = {}
    for key, x, y, d in (("tpr", ha, hb, ev), ("fpr", fa, fb, one)):
        den = np.maximum(W @ d, 1.0)
        lo, hi = np.percentile((W @ (y - x)) / den, q)
        out[key] = {"diff": float((y - x).sum() / max(d.sum(), 1)), "lo": float(lo), "hi": float(hi)}
    e = a["event"]
    out["n01"], out["n10"] = int((e & ~a["hit"] & b["hit"]).sum()), int((e & a["hit"] & ~b["hit"]).sum())
    return out


# ---------------------------------------------------------------------- 線上版
class OnlineDetector:
    """線上執行：每個控制步以 `SignalTap` 到目前為止的訊號算分數；第一次越過門檻即報警。

    與離線計分逐控制步一致（特徵只看過去；測試檢查）。模型＝同一設定、不同訓練種子的 logit 平均。"""

    def __init__(self, tap: SignalTap, models: list, thr: dict):
        self.tap, self.models, self.thr = tap, models, thr
        self.reset()

    def reset(self):
        self.t_alarm: dict = {}
        self.trace: list = []

    def step(self) -> dict:
        F = np.asarray(self.tap.frames, np.float32)
        n = len(F)
        sig = np.concatenate(self.tap.sig).astype(np.float16)
        ep = Episodes([{}], F, np.zeros((n, 4)), np.array([0, n]), sig)
        X = window_features(F)
        ss = [m.score(ep, X) for m in self.models]
        s = {k: float(np.mean([x[k][-1] for x in ss])) for k in ss[0]}
        for k, v in s.items():
            if v > self.thr[k] and k not in self.t_alarm:
                self.t_alarm[k] = n * DT_C
        self.trace.append(s)
        return s


# ---------------------------------------------------------------------- 資料集檔（課程 T703 用）
# 每個通道的量化步長：約為感測器雜訊或有意義解析度的一半，int16 儲存（重建誤差 ≤ 半步）
QUANT = {**dict.fromkeys([f"pk{i}" for i in J6], 0.01), **dict.fromkeys([f"mr{i}" for i in J6], 0.01),
         **dict.fromkeys([f"qd{i}" for i in J6], 0.002), "util": 0.005, "sat": 0.04, "w": 0.05, "z": 0.0005,
         "vz": 0.002, "az": 0.05, "fz": 0.02, "grip": 1.0, "hold": 1.0, "tc": 0.05, "drv": 0.05}


Q_THR = 0.01


def _q16(x: np.ndarray, step) -> np.ndarray:
    """量化成 int16 並轉成（通道, 控制步）的 C 順序（只取 .T 仍是原本的記憶體排列，壓縮不會變好）。"""
    return np.ascontiguousarray(np.clip(np.rint(x / step), -32767, 32767).astype(np.int16).T)


def write_dataset(path, parts: dict) -> None:
    """parts＝{"train": Episodes, "test": Episodes}；逐控制步通道量化成 int16，附事件時刻與中繼資料。

    frames、thr 以（通道, 控制步）排列：同一通道相鄰存放，壓縮後約為（控制步, 通道）的一半。"""
    ep = concat(list(parts.values()))
    q = np.array([QUANT[c] for c in FRAME])
    pol, flt = sorted(set(ep.col("policy"))), list(D.FAULTS)
    np.savez_compressed(
        path, frames=_q16(ep.frames, q), scale=q, channels=np.array(FRAME), thr=_q16(ep.thr, Q_THR),
        thr_names=np.array(THR), start=ep.start.astype(np.int32), kinds=np.array(KINDS),
        t_event=np.stack([ep.t_e(k) for k in KINDS], 1).astype(np.float32),
        eps=np.array([EPS[k] for k in KINDS]), seed=ep.col("seed").astype(np.int16),
        policy=np.array([pol.index(p) for p in ep.col("policy")], np.int8), policies=np.array(pol),
        fault=np.array([flt.index(f) for f in ep.col("fault")], np.int8), faults=np.array(flt),
        level=np.array([np.nan if m["level"] is None else m["level"] for m in ep.meta], np.float32),
        success=ep.col("success").astype(bool),
        split=np.repeat(np.arange(len(parts), dtype=np.int8), [len(p) for p in parts.values()]),
        splits=np.array(list(parts)))


def read_dataset(path) -> dict:
    """讀回 {split 名: Episodes}（沒有 100 Hz 訊號；LR／GBT 可直接訓練、門檻法可直接計分）。"""
    z = np.load(path)
    F = z["frames"].T.astype(np.float32) * z["scale"].astype(np.float32)
    names = {k: z[k] for k in ("policies", "faults", "kinds", "splits")}
    te = z["t_event"].astype(float)
    meta = [{"seed": int(z["seed"][i]), "policy": str(names["policies"][z["policy"][i]]),
             "fault": str(names["faults"][z["fault"][i]]), "level": float(z["level"][i]),
             "success": bool(z["success"][i]),
             "t_gt": {str(k): None if np.isinf(te[i, j]) else round(float(te[i, j]), 4)
                      for j, k in enumerate(names["kinds"])}} for i in range(len(z["seed"]))]
    ep = Episodes(meta, F, z["thr"].T.astype(np.float32) * Q_THR, z["start"].astype(int))
    return {str(n): ep.subset(z["split"] == i) for i, n in enumerate(names["splits"])}
