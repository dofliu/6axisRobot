"""T607 工作站數位分身 what-if 工具：T305/T306 班次的三層模型與參數掃描。

使用者改一個或多個班次參數（來料間隔、加工時間、料箱容量、換箱批量、故障率、人員回應時間、人員站位），
工具回答：產出、可用率、瓶頸在哪裡、相對基準差多少，並可用物理模擬複核。

三層模型（由快到慢）
1. `closed_form`：解析瓶頸式。以 T305a `shift.throughput_model`（TH = min(到達率, 機台上限, 手臂上限)；
   Hopp & Spearman, *Factory Physics*）為核心，加上
   * 停機：可用率 A = 1 − λ_f Σ p_k P(人員｜k) D_k（Ebeling ch. 9–10，同 T305b §5.5）；
   * 換棧板來不及時機台等待 max(0, T_pallet − T_free)/8；
   * SSM 損失時間：每次人員進場的平均損失 L_k 攤到每件（換箱 L/(bin_cap·swap_batch)、換棧板 L/8）。
2. `fast_shift`：事件式快速模型（約 0.05 s/班次）。**決策邏輯與物理班次相同**（T305a 行為樹：下料 > 上料 >
   加工中放得進的補料 > 分類 > 等待 0.5 s；`fits` 的前瞻 W > K；靜止確認要兩張影像），
   來料與故障序列用**同一組亂數**（`arrival_schedule`、`fault_schedule`），但技能只以平均耗時表示，沒有動力學、接觸與影像。
   輸送帶為一維先進先出佇列（帶速 0.1 m/s、ZPA 間隙 20 mm、入口區佔用、手臂取料時互鎖）。
   只有「掉落後遺失」「推移後死結」兩個機率事件需要另外抽樣（`[seed, 607, rep]`），取 `reps` 次平均。
3. `run_physics`：T305b `ShiftFaultCell`／T306b `CobotShiftCell` 物理模擬（約 15–20 分鐘/班次），
   作為對照的「真值」。

元件參數（`Components`，`data/T607_components.json`）只取自基準條件的班次：技能耗時來自種子 0 的校正班次，
故障後果的機率與耗時來自 T305b／F007／T606 的既有紀錄，SSM 每次進場的損失由校正班次的關節路徑以 T606 的
`KinCase.replay`（沒有物理的控制律重播）計算 → 改變站位不需要重跑物理。

情境參數的意義（實作在 `ssmshift.CrewConfig`）
* `swap_batch` k：料箱滿後自動換上空箱（流利架，時間仍為 T_bin_swap），人員每 k 箱才走入一次取走滿箱。
  k = 1 為 T306b（每箱都走入）。物理料箱只有 2 格，`bin_cap` 只能是 1 或 2；「更大的料箱」以 k 表示。
* `stand_off` δ：所有站位沿原路線往外移 δ（以加長滑軌／拉出式料架取放），換箱時間不變。

不在模型內：抓取角被鄰件擋住、相機誤判、技能失敗重試的個別差異、SSM 停止後的事件分歧。
"""

from __future__ import annotations

import json
import math
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import scene as S
from .shift import (
    BELT_ROI,
    DEFAULT_MIX,
    ENTRY_GAP,
    ENTRY_X,
    PALLET_N,
    STILL_TOL,
    ZPA_GAP,
    ShiftConfig,
    arrival_schedule,
    footprint_half_x,
    throughput_model,
)
from .shiftfault import FAULT_MIX, fault_schedule, window_downtime
from .sorting import CLASSES
from .taskcell import DEST, WAIT_DT

V_MAX = 1.60  # 固定保護區設計速度（T306b 校正值）[m/s]
REC_DT = 0.01  # 關節路徑記錄間隔 [s]
COMP_FILE = Path(__file__).resolve().parent.parent / "data" / "T607_components.json"
BELT_DT = 0.05  # 快速模型的輸送帶步長 [s]
SAFETY = ("timer", "none", "ssm")


# ====================================================================== 情境
@dataclass(frozen=True)
class Scenario:
    """一個 what-if 情境。預設＝T305b 的飽和班次、無故障、換箱與介入以計時器表示。"""

    name: str = "base"
    T_shift: float = 1800.0
    T_a: float = 15.0  # 平均來料間隔 [s]
    T_m: float = 30.0  # 加工時間 [s]
    jitter: float = 0.5
    mix: tuple = DEFAULT_MIX
    n_tray: int = 2
    bin_cap: int = 2  # 料箱格數（1 或 2；物理料箱只有 2 格）
    T_bin_swap: float = 10.0
    T_pallet_swap: float = 20.0
    rate_h: float = 0.0  # 故障到達率 [次/h]
    t_response: float = 60.0  # 人員反應時間 [s]
    safety: str = "timer"  # timer：T305b（無人員、介入全線停止）；none：人員走入不減速；ssm：T306b
    swap_batch: int = 1  # 人員每 k 箱走入一次（safety ≠ timer 才有作用）
    stand_off: float = 0.0  # 人員站位外移 [m]（同上）

    def __post_init__(self):
        if self.safety not in SAFETY:
            raise ValueError(f"safety 須為 {SAFETY}")
        if self.bin_cap not in (1, 2):
            raise ValueError("bin_cap 只能是 1 或 2（物理料箱 2 格；更大容量用 swap_batch）")
        if self.swap_batch < 1 or self.stand_off < 0 or min(self.T_a, self.T_m, self.T_shift) <= 0:
            raise ValueError("參數超出範圍")
        if self.safety == "timer" and (self.swap_batch != 1 or self.stand_off):
            raise ValueError("swap_batch／stand_off 需要 safety = none 或 ssm（計時器模式沒有人員走入）")


def parse_set(text: str) -> dict:
    """'T_m=20,T_a=12' → {欄位: 值}（型別依 `Scenario` 預設值；未知欄位即錯）。"""
    base = Scenario()
    out = {}
    for item in filter(None, (s.strip() for s in text.split(","))):
        k, eq, v = item.partition("=")
        k = k.strip()
        if not eq or k not in Scenario.__dataclass_fields__ or k in ("mix", "name"):
            raise ValueError(f"未知的參數 {item!r}")
        out[k] = type(getattr(base, k))(v)
    return out


def shift_config(sc: Scenario, seed: int, **kw) -> ShiftConfig:
    return ShiftConfig(seed=seed, T_shift=sc.T_shift, T_a=sc.T_a, jitter=sc.jitter, mix=sc.mix, T_m=sc.T_m,
                       n_tray=sc.n_tray, bin_cap=sc.bin_cap, T_bin_swap=sc.T_bin_swap,
                       T_pallet_swap=sc.T_pallet_swap, **kw)


# ====================================================================== 物理模擬
def physics_cell(sc: Scenario, seed: int, **kw):
    """kw：另外覆寫 `ShiftConfig` 的欄位（例：`contact_fix=False` 重現 T607 報告）。"""
    from .shiftfault import FaultConfig, OperatorModel, ShiftFaultCell

    fc = FaultConfig(rate_h=sc.rate_h, operator=OperatorModel(t_response=sc.t_response))
    if sc.safety == "timer":
        return ShiftFaultCell(scfg=shift_config(sc, seed, **kw), fcfg=fc)
    from .ssm import SSMConfig
    from .ssmshift import CobotShiftCell, CrewConfig

    return CobotShiftCell(scfg=shift_config(sc, seed, **kw), fcfg=fc,
                          crew=CrewConfig(policy=sc.safety, ssm=SSMConfig(v_max=V_MAX),
                                          swap_batch=sc.swap_batch, stand_off=sc.stand_off))


def run_physics(sc: Scenario, seed: int, record: bool = False, **kw) -> dict:
    """物理模擬一個班次；record=True 時另以 100 Hz 只讀記錄關節角（元件校正用）。"""
    w = time.time()
    c = physics_cell(sc, seed, **kw)
    q_log: list = []
    try:
        if record:
            n = int(round(REC_DT / c.s.dt))
            inner, k = c.s.wc.pre_step, [0]

            def pre():
                if k[0] % n == 0:
                    q_log.append(np.asarray(c.s.sim.get_state()[0], np.float32))
                k[0] += 1
                inner()

            c.s.wc.pre_step = pre
            t_rec0 = c.t
        m = c.run()
        if record:
            m["_rec"] = {"t0": t_rec0, "dt": REC_DT, "q": np.array(q_log)}
    finally:
        c.close()
    m.update(scenario=sc.name, wall=time.time() - w, numpy=np.__version__)
    return m


# ====================================================================== 元件參數
@dataclass
class Components:
    """基準條件量到的元件參數（時間 [s]、機率）。"""

    t: dict = field(default_factory=dict)  # load_tray/load_bench/unload/refill/sort_blue/sort_green
    t_fin: float = 1.03  # 成品放上棧板 → 下料技能結束
    t_door: float = 1.6333333333333333
    extra: dict = field(default_factory=dict)  # 自動恢復的額外耗時：no_close/no_open/drop/move
    t_abort: float = 7.0  # 永久 no_close：技能開始 → 升級
    t_retreat: float = 1.2  # 計時器模式：處置後退到門外
    p_lost: float = 0.0  # P(遺失並封鎖機台｜下料時掉落)（快速模型）
    p_lost_any: float = 0.0  # P(遺失並封鎖機台｜任一次掉落)（解析式；掉落多半不在下料時）
    p_dead: float = 0.0  # P(抓取死結｜推移)
    t_dead: float = 60.0  # 死結升級前的持續時間（`deadlock.DL_ESC`）
    t_fix: dict = field(default_factory=lambda: {"gripper": 120.0, "lost": 90.0, "dead": 30.0})
    ssm: dict = field(default_factory=dict)  # {"stand_off": [...], "L": {站位: [...]}}：每次進場的平均損失

    def loss(self, kind: str, stand_off: float) -> float:
        """SSM 每次人員進場的平均損失時間（手臂在場期間有動作時）；站位外移以線性內插。"""
        if not self.ssm:
            return 0.0
        return float(np.interp(stand_off, self.ssm["stand_off"], self.ssm["L"][kind]))

    def save(self, path=COMP_FILE):
        txt = json.dumps(self.__dict__, indent=1, ensure_ascii=False)
        Path(path).write_text(txt + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path=COMP_FILE) -> Components:
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


# ---------------------------------------------------------------------- SSM 每次進場的損失（沒有物理的重播）
STAND_OFFS = (0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50)
Q_MOVE = 1e-3  # 關節速度 > 此值視為運動中 [rad/s]


def motion_segments(q: np.ndarray, dt: float, t0: float = 0.0) -> list[dict]:
    """100 Hz 關節角紀錄 → 逐段運動 {t0, T, q, qd}（相鄰停頓 ≥ 30 ms 才分段）。"""
    q = np.asarray(q, float)
    qd = np.gradient(q, dt, axis=0)
    mv = np.max(np.abs(qd), axis=1) > Q_MOVE
    idx = np.flatnonzero(mv)
    if not len(idx):
        return []
    cut = np.flatnonzero(np.diff(idx) > round(0.03 / dt))
    a, b = np.r_[idx[0], idx[cut + 1]], np.r_[idx[cut], idx[-1]]
    return [{"t0": t0 + i * dt, "T": (j - i) * dt, "q": q[i:j + 1], "qd": qd[i:j + 1]}
            for i, j in zip(a, b, strict=True) if j - i >= 3]


class VisitReplay:
    """把人員進場加到一段已記錄的標稱班次運動上，以 T606 `KinCase.replay`（T306a 連續 SSM 控制律、
    同樣的感測取樣／延遲／雜訊，沒有物理）逐段累計手臂多花的時間。後面的運動順延，人員時刻不變。"""

    def __init__(self, segs: list[dict], rho, cfg):
        from .robot import SixAxisRobot

        self.segs, self.rho, self.cfg, self.r = segs, rho, cfg, SixAxisRobot()
        self._k: dict = {}

    def _case(self, i: int):
        if i not in self._k:
            from .ssmdir import KinCase
            from .ssmshift import PART_HALF

            g = self.segs[i]
            x = np.linspace(0.0, g["T"], len(g["q"]))

            def traj(ts, g=g, x=x):
                f = [np.stack([np.interp(ts, x, g[k][:, j]) for j in range(6)], -1) for k in ("q", "qd")]
                return f[0], f[1], None

            self._k[i] = KinCase(self.r, traj, g["T"], self.rho, self.cfg, PART_HALF)
        return self._k[i]

    def loss(self, path, t_in: float, t_out: float, seed) -> dict:
        far = np.array([20.0, 20.0])

        def pos(t):
            return path.pos(t) if t_in <= t < t_out else far

        lag, n = 0.0, 0
        for i, g in enumerate(self.segs):
            a = g["t0"] + lag
            if a + g["T"] < t_in - 0.1:
                continue
            if a > t_out:
                break
            lag += self._case(i).replay("ssm", [pos], a, np.random.default_rng([*seed, i, 607]))["lost"]
            n += 1
        return {"lost": lag, "n": n}


def visit_paths(kind: str, t_call: float, stand_off: float, dwell: float | None = None):
    """(HumanPath, 出現, 離開)：換箱／換棧板同 `CobotShiftCell._service`；belt＝在站位停留 dwell。"""
    from .ssmshift import ACCESS, V_WALK, job_path, moved, walk_time

    acc = moved(ACCESS[kind], stand_off)
    Tw = walk_time(acc, V_WALK)
    if dwell is None:
        dwell = (20.0 if kind == "pallet" else 10.0) - Tw
    return job_path(acc, t_call, dwell), t_call, t_call + 2 * Tw + dwell


# ====================================================================== 1. 解析式
def closed_form(sc: Scenario, c: Components) -> dict:
    """解析瓶頸式：期望產出、可用率、瓶頸。時間都用平均值，不看單一來料／故障序列。"""
    p = dict(sc.mix)
    tot = sum(p.values())
    pr, pb_, pg = (p.get(k, 0.0) / tot for k in ("red", "blue", "green"))
    ps = pb_ + pg
    look = WAIT_DT  # 每次由輸送帶取料後，補位的零件要再拍一張影像確認靜止
    t_sort = (pb_ * c.t["sort_blue"] + pg * c.t["sort_green"]) / max(ps, 1e-9) + look
    t_unload, t_load = c.t["unload"], c.t["load_tray"]
    per_visit = sc.bin_cap * sc.swap_batch
    mixf = dict(FAULT_MIX)
    lam = sc.rate_h / 3600.0
    D = {"no_close_perm": sc.t_response + c.t_fix["gripper"],
         "drop": c.p_lost_any * (sc.t_response + c.t_fix["lost"]),
         "move": c.p_dead * (sc.t_response + c.t_fix["dead"])}
    if sc.safety == "timer":
        down = lam * sum(mixf[k] * v for k, v in D.items())
    else:  # 人員走入：手臂只在夾爪故障時等待
        down = lam * mixf["no_close_perm"] * D["no_close_perm"]
    A = max(0.0, 1.0 - down)
    ssm = sc.safety == "ssm"
    Lb = 0.5 * (c.loss("binA", sc.stand_off) + c.loss("binB", sc.stand_off)) / per_visit if ssm else 0.0
    Lp = c.loss("pallet", sc.stand_off) / PALLET_N if ssm else 0.0
    # 換棧板在滿板後開始；機台要等到下一件完工才需要棧板
    free = t_load + c.t_door + sc.T_m
    pal = max(0.0, sc.T_pallet_swap - free) / PALLET_N
    T_c = sc.T_m + c.t_door + t_unload + t_load + pal + Lp
    # 換箱進場的損失落在上下料（關鍵路徑）的比例 ≈ 上下料佔週期的時間比；每週期分類 ps/pr 件
    T_c += Lb * min(ps / max(pr, 1e-9), sc.T_m / t_sort) * (t_load + t_unload) / T_c
    t_arm = {"load": t_load, "unload": t_unload + Lp, "refill": c.t["refill"] + look, "sort": t_sort + Lb}
    # 停機以可用率折減機台與手臂的速率（等效：單位時間工作量除以 A）
    a = max(A, 1e-6)
    m = throughput_model(sc.T_a, sc.mix, T_c / a, {k: v / a for k, v in t_arm.items()}, sc.T_shift)
    return {"finished": m["finished_pred"], "sorted": m["sorted_pred"],
            "output": m["finished_pred"] + m["sorted_pred"], "availability": A, "bottleneck": m["bottleneck"],
            "T_c": T_c, "rho_arm": m["rho_arm"], "util_machine": m["X_r"] * sc.T_m}


# ====================================================================== 2. 事件式快速模型
class _Belt:
    """一維先進先出輸送帶（前 → 後）。每件 [前緣 x, 沿 x 長度, 類別, 編號, 上一張影像的前緣, 死結時刻]。"""

    def __init__(self, sched):
        self.items: list[list] = []
        self.sched, self.i = sched, 0
        self.t = 0.0
        self.n_blocked = 0

    def advance(self, t1: float, frozen=(math.inf, math.inf)):
        x_stop = S.STOP_X - ZPA_GAP
        while self.t < t1 - 1e-9:
            dt = min(BELT_DT, t1 - self.t)
            if not frozen[0] <= self.t < frozen[1]:
                lim = x_stop
                for it in self.items:
                    if it[0] < lim:
                        it[0] = min(lim, it[0] + S.BELT_SPEED * dt)
                    lim = it[0] - it[1] - ZPA_GAP
            self.t += dt
            if self.i < len(self.sched) and self.sched[self.i]["t"] <= self.t:
                a = self.sched[self.i]
                h = footprint_half_x(CLASSES[a["cls"]].spec, a["yaw"])
                if not self.items or self.items[-1][0] - self.items[-1][1] >= ENTRY_X + h + ENTRY_GAP:
                    self.n_blocked += self.t - a["t"] > 2 * BELT_DT
                    self.items.append([ENTRY_X + h, 2 * h, a["cls"], self.i, None, None])
                    self.i += 1

    def look(self) -> list:
        """拍一張影像：回傳可取的零件（完整在相機視野內、已累積、與上一張影像位置相同、沒有死結）。"""
        out, lim = [], S.STOP_X - ZPA_GAP
        for it in self.items:
            if it[0] - it[1] < BELT_ROI[0] + 0.003:
                it[4] = None
                continue
            still = it[4] is not None and abs(it[0] - it[4]) <= STILL_TOL
            it[4] = it[0]
            if still and it[0] >= lim - 1e-6 and it[5] is None:
                out.append(it)
            lim = it[0] - it[1] - ZPA_GAP
        return out


def fast_shift(sc: Scenario, seed: int, c: Components, rep: int = 0) -> dict:
    """事件式快速模型的一個班次（與物理班次同一組來料、故障序列）。"""
    T = sc.T_shift
    rng = np.random.default_rng([seed, 607, rep])
    belt = _Belt(arrival_schedule(seed, T, sc.T_a, sc.jitter, sc.mix))
    faults = {"no_close": [], "no_open": [], "drop": [], "move": []}
    for f in fault_schedule(seed, T, sc.rate_h):
        k = f["kind"]
        faults["no_close" if k.startswith("no_close") else "no_open" if k == "no_open_tr" else k].append(
            (f["t"], k == "no_close_perm"))
    walk = sc.safety != "timer"
    t = 0.0
    tray, busy_from, vise = sc.n_tray, None, False  # busy_from：循環開始時刻
    blocked_until = -1.0  # 機台封鎖（遺失件）到此時刻
    used, swap = {"binA": 0, "binB": 0}, {"binA": None, "binB": None}
    n_swap = Counter()
    pal, pal_swap = 0, None
    fin, srt, scrap = [], [], []
    down, busy, lost = [], 0.0, 0.0
    visits: list[dict] = []  # 人員在場 [出現, 離開]、尚未計入的損失
    calls: list = []  # 走入模式：非夾爪介入 (處置時刻, 動作)
    t_sk = Counter()
    n_iv = n_drop = n_lost = 0
    dead_since: list = []

    def visit(kind, t_in, t_out):
        L = c.loss(kind, sc.stand_off) if sc.safety == "ssm" else 0.0
        visits.append({"kind": kind, "a": t_in, "b": t_out, "L": L})

    def stop_line(D, why):
        """計時器模式：全線保護停止 D ＋退到門外。"""
        nonlocal t, n_iv
        down.append({"t0": t, "t1": t + D + c.t_retreat, "D": D, "why": why})
        n_iv += 1
        t += D + c.t_retreat
        belt.advance(t)

    def due(kind, applicable=True):
        q = faults[kind]
        if applicable and q and q[0][0] <= t:
            return q.pop(0)
        return None

    def run_skill(kind, dur, item=None) -> str:
        """執行一個技能（推進時間與輸送帶）；回傳 ok / gripper / lost。item＝由輸送帶取走的零件。"""
        nonlocal t, lost, n_drop, n_lost
        t0 = t
        res = "ok"
        nc = due("no_close")
        if nc and nc[1]:
            res, dur = "gripper", c.t_abort
        else:
            dur += c.extra["no_close"] if nc else 0.0
            dur += c.extra["no_open"] if due("no_open") else 0.0
            if item is not None and due("move"):
                dur += c.extra["move"]
                if rng.random() < c.p_dead:  # 推移後與鄰件互相擋住
                    item[5] = t
                    dead_since.append(item)
                    res, dur = "dead", c.t_abort / 2
            if res == "ok" and due("drop"):
                dur += c.extra["drop"]
                n_drop += 1
                if kind == "unload" and rng.random() < c.p_lost:
                    n_lost += 1
                    res = "lost"
        for v in visits:  # 人員在場：本技能多花其尚未計入的平均損失
            if v["L"] and v["b"] > t and v["a"] <= t + dur:
                dur, lost, v["L"] = dur + v["L"], lost + v["L"], 0.0
        t1 = t + dur
        if item is not None:
            tp = t + min(2.5, dur / 2)  # 取料時刻：手臂在帶上方時全線互鎖
            belt.advance(tp, (t + 1.0, math.inf))
            if res == "ok":
                belt.items.remove(item)
            belt.advance(t1, (tp, tp + 0.7))
        else:
            belt.advance(t1)
        t = t1
        t_sk[kind] += min(t, T) - t0
        return res

    def gripper_down():
        nonlocal t, n_iv
        D = sc.t_response + c.t_fix["gripper"]
        if not walk:
            return stop_line(D, "gripper")
        down.append({"t0": t, "t1": t + D, "D": D, "why": "gripper"})
        n_iv += 1
        t += D + 0.5
        belt.advance(t)

    def call(D, why, act):
        """非夾爪介入：計時器模式全線停止後處置；走入模式手臂繼續，D 後處置。"""
        nonlocal n_iv
        if not walk:
            stop_line(D, why)
            act()
            return
        n_iv += 1
        calls.append((t + D, act))
        if why == "dead":
            visit("belt", t + sc.t_response - 2.6, t + D + 2.6)

    while t < T - 1e-9:
        # --- 換箱／換棧板（行為樹 tick 前）
        for b in used:
            if swap[b] is None and used[b] >= sc.bin_cap:
                swap[b] = t + sc.T_bin_swap
                n_swap[b] += 1
                if walk and n_swap[b] % sc.swap_batch == 0:
                    visit(b, t, t + sc.T_bin_swap + 2.7)
            elif swap[b] is not None and t >= swap[b] - 1e-9:
                used[b], swap[b] = 0, None
        if pal_swap is None and pal >= PALLET_N:
            pal_swap = t + sc.T_pallet_swap
            n_swap["pallet"] += 1
            if walk:
                visit("pallet", t, t + sc.T_pallet_swap + 2.6)
        elif pal_swap is not None and t >= pal_swap - 1e-9:
            pal, pal_swap = 0, None
        for x in [x for x in calls if x[0] <= t]:
            calls.remove(x)
            x[1]()
        for it in [it for it in dead_since if t - it[5] > c.t_dead]:
            dead_since.remove(it)

            def rm(it=it):
                belt.items.remove(it)
                scrap.append(t)

            call(sc.t_response + c.t_fix["dead"], "dead", rm)
        if t >= T:
            break
        # --- 觀測
        avail = belt.look()
        reds = [it for it in avail if it[2] == "red"]
        sortable = [it for it in avail if it[2] != "red" and swap[DEST[it[2]]] is None
                    and used[DEST[it[2]]] < sc.bin_cap]
        if vise:
            t_rem = busy_from + sc.T_m - t
            state = "DONE" if t_rem <= 0 else "BUSY"
        else:
            t_rem, state = 0.0, "EMPTY"

        def fits(est, t_rem=t_rem, state=state, reds=reds, sortable=sortable):
            if state != "BUSY" or est <= t_rem:
                return True
            W = sum(c.t["sort_" + it[2]] for it in sortable) + c.t["refill"] * min(len(reds), 4 - tray)
            return W > t_rem + (tray + len(reds)) * sc.T_m

        # --- 決策（T305a 行為樹優先序）
        if state == "DONE" and pal_swap is None and pal < PALLET_N:
            r = run_skill("unload", c.t["unload"])
            if r == "gripper":
                gripper_down()
            else:
                vise = False
                if r == "lost":
                    scrap.append(t)
                    blocked_until = math.inf

                    def unblock():
                        nonlocal blocked_until
                        blocked_until = t

                    call(sc.t_response + c.t_fix["lost"], "lost", unblock)
                else:
                    fin.append(t - c.t_fin)
                    pal += 1
        elif state == "EMPTY" and t >= blocked_until and (tray or reds):
            src = "tray" if tray else "bench"
            r = run_skill("load", c.t["load_" + src], None if tray else reds[0])
            if r == "ok":
                tray -= src == "tray"
                vise, busy_from = True, t + c.t_door
                busy += max(0.0, min(busy_from + sc.T_m, T) - min(busy_from, T))
            elif r == "gripper":
                gripper_down()
        elif state == "BUSY" and tray < 4 and reds and fits(c.t["refill"]):
            r = run_skill("refill", c.t["refill"], reds[0])
            tray += r == "ok"
            if r == "gripper":
                gripper_down()
        else:
            pick = next((it for it in sortable if fits(c.t["sort_" + it[2]])), None)
            if pick is not None:
                r = run_skill("sort", c.t["sort_" + pick[2]], pick)
                if r == "ok":
                    used[DEST[pick[2]]] += 1
                    srt.append(t)
                elif r == "gripper":
                    gripper_down()
            else:
                t += WAIT_DT
                belt.advance(t)
    d, _, _ = window_downtime(down, 0.0, T)
    nf, ns = sum(x <= T for x in fin), sum(x <= T for x in srt)
    return {"finished": nf, "sorted": ns, "output": nf + ns + sum(x <= T for x in scrap),
            "scrapped": sum(x <= T for x in scrap), "availability": 1.0 - d / T, "util_machine": busy / T,
            "arm_util": sum(t_sk.values()) / T, "t_lost": lost, "n_interventions": n_iv,
            "n_visits": sum(1 for v in visits if v["a"] <= T), "n_arrived": belt.i,
            "backlog_end": len(belt.sched) - belt.i, "n_blocked": belt.n_blocked,
            "wip_end": len(belt.items) + tray + int(vise),
            "n_drop": n_drop, "n_lost": n_lost, "fin_times": [x for x in fin if x <= T],
            "sort_times": [x for x in srt if x <= T]}


NUM = ("finished", "sorted", "output", "scrapped", "availability", "util_machine", "arm_util", "t_lost",
       "n_interventions", "n_visits", "backlog_end")


def fast_mean(sc: Scenario, seeds, c: Components, reps: int = 20) -> dict:
    """多種子平均（每個種子另對機率事件取 reps 次平均；沒有推移／掉落時 1 次即可）。"""
    n = reps if sc.rate_h > 0 else 1
    per = [{k: float(np.mean([r[k] for r in R])) for k in NUM}
           for R in ([fast_shift(sc, s, c, i) for i in range(n)] for s in seeds)]
    return {k: float(np.mean([x[k] for x in per])) for k in NUM} | {"per_seed": per, "seeds": list(seeds)}


def bottleneck(r: dict, sc: Scenario, tol: float = 0.05) -> str:
    """由班次結果判定瓶頸：輸送帶沒有積壓 → 來料；否則機台稼動（含上下料）與手臂利用率何者接近 1。"""
    if r["backlog_end"] <= 1.0 + tol:
        return "arrivals"
    return "arm" if r["arm_util"] / max(r["availability"], 1e-9) > 0.9 else "machine"


__all__ = ["COMP_FILE", "Components", "Scenario", "bottleneck", "closed_form", "fast_mean", "fast_shift",
           "motion_segments", "parse_set", "physics_cell", "run_physics", "shift_config", "visit_paths",
           "VisitReplay"]
