"""T208a 任務層：整合工作站（機台上下料＋分類揀選＋取放補料）與行為樹決策。

1. 工作站（以 T112 `TendCell` 為底）：CNC 加工機（自動門、虎鉗、主軸、PLC 信號）、料盤（胚料）、出料輸送帶，
   再加入 T111 的分類物件與俯視 RGB-D 相機：
   * 工作台取料區（T111 `ZONE`）散置紅色方塊（= 胚料，也要加工）、藍色長方柱（→ A 箱）、綠色圓柱（→ B 箱）。
   * 料箱移到手臂後方 / 側方（T111 原位置 y = −0.40 與加工機重疊）：`BINS`；
     相機改為天花板吊掛（不建立立柱障礙物）。
2. 觀測（`observe`，每次 tick 前更新黑板；不讀模擬真值決策）：
   * 加工機：PLC 信號（door_open/closed、cycle_busy、cycle_done）＋已知加工時間 T_m 推算剩餘時間 t_rem。
   * 料盤：每格一個由上往下的對射式存在感測器（`rayTestBatch`；光電感測器的等效量）。
   * 取料區：T111 `OverheadCamera` 偵測（類別＝色度最近、位置/方位＝頂面最小外接矩形）；
     手臂遮擋時退到觀測姿態重拍。
3. 技能（皆為阻塞呼叫，沿用既有程式）：`unload_to_belt`（T112 unload＋送輸送帶）、
   `load`（料盤或取料區胚料 → T112 load＋關門預約啟動）、`sort`（T111 抓取規劃 → 料箱）、
   `refill`（取料區紅色胚料 → 料盤空格，T102 式取放）、`wait`。
4. 決策（`build_tree`，反應式行為樹，Colledanchise & Ögren 2018）。優先序：
   完成？→ 加工完成就下料 → 機台空且有胚料就上料 →
   機台加工中做「放得進剩餘時間」的側工作（補料優先、其次分類）→ 到門外等待。
   「放得進」判據（機台中心派工 machine-centric dispatching）：側工作 j 使機台多閒置 max(0, T̂_j − t_rem)，
   其中 T̂_j = Σ 關節 PTP 最短時間（`move_time`，與執行器同速度上限）＋直線/夾放固定時間 C_kind，
   C_kind 以實測時間做指數平滑線上校正（`DurationModel`）。只做 T̂_j ≤ t_rem + margin 者 → 機台不因側工作而等待
   （Groover 工作單元週期 T_c = T_open + T_ex + max(T_close + T_m, T_side)：
   側工作只要 ≤ T_m 就不延長週期，見 T112）。
   `bt` 另加前瞻：剩餘側工作總量 W > 剩餘加工窗容量 K 時照做（手臂之後不會再等機台）；
   `bt_strict` 只用「放得進」；消融 `greedy`：拿掉條件（加工中有側工作就做）。
5. 固定順序基準（非反應式腳本）：`tend_first`（先把胚料全部加工完再分類，加工期間手臂等待）、
   `sort_first`（先分類完再上下料）。
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import NamedTuple

import numpy as np
import pybullet as pb

from . import bt
from . import scene as S
from .contactfix import ReleaseFix
from .graspsim import R_DOWN, WN
from .gripper import FINGER_LINKS, PAD_L
from .planning import Box, CollisionChecker
from .pretouch import (
    JAW_N,
    JAW_ZONE,
    PT_DEBOUNCE,
    PT_EVERY,
    PT_MARGIN,
    PT_MAX_ABORT,
    PT_ORIGIN,
    PT_SETTLE,
    PreTouch,
    PreTouchStop,
    jaw_verdict,
)
from .robot import rotz, wrap_pi
from .scenarios import workcell_boxes
from .sorting import (
    BIN_FLOOR,
    BIN_IN_X,
    BIN_IN_Y,
    BIN_PLATE_T,
    BIN_PSI,
    BIN_SLOT,
    BIN_WALL_H,
    BIN_WALL_T,
    BIN_WALL_TOP,
    CLASSES,
    OCCL_PX,
    STAND_TOP,
    Z_CLEAR,
    OverheadCamera,
    grasp_candidates,
    grasp_offset,
    home_q,
    ik_near,
    match,
    move_time,
    scatter,
)
from .tasks import Z_POCKET
from .tending import (
    P_OUT,
    PART_A,
    Part,
    TendCell,
    TendConfig,
    door_time,
    machine_boxes,
)

BINS = {"binA": (-0.06, 0.42), "binB": (-0.28, 0.30)}
DEST = {"blue": "binA", "green": "binB", "red": "machine"}
DEFAULT_MIX = (("red", 1), ("blue", 2), ("green", 2))
POCKET_FLOOR = Z_POCKET - PART_A / 2
WAIT_DT = 0.5  # 等待動作一次推進的模擬時間 [s]
# 直線/夾放等固定時間的先驗 [s]：校正情境（seed 0，不在評估集內）實測 C = 實測 − Σ move_time 的收斂值
# （sort 2.87–2.92、refill 4.72）；執行中再以指數平滑線上校正
C_PRIOR = {"sort": 2.9, "refill": 4.7}
# F001：置中檢查失敗（抓偏/傾斜）時的放回參數。物件最低點下降到台面上方 RELEASE_GAP 才張爪
# （落下 3 mm：v = √(2 g h) ≈ 0.24 m/s，取代在搬運高度 Z_CLEAR 張爪的 ≈ 10–20 cm 自由落下）；
# 指墊下緣至少高於台面 PAD_FLOOR，避免物件在指間上移時指尖撞台面
RELEASE_GAP = 0.003
PAD_FLOOR = 0.002
# F004：預觸中止的抓取角排除（ban）以「預觸看到的表面」為證據：
# 下降停止時，c_j < PT_MARGIN 的光束 j 命中點 p_j = o_j + d_j·u_j（o 起點、u 方向、d 量測距離）
# 即「指墊會落上的表面」。之後每張新的俯視深度影像查詢 p_j 周圍 BAN_R 內的最高點 z_cam：
# z_cam ≥ z_j − BAN_DZ（任一點）＝表面仍在 → 排除有效；全部低於 → 表面已移走（障礙被取走/移開）→ 排除失效。
# 只看物理證據，不看偵測清單：相機把相鄰兩件合併成一個偵測時障礙不在偵測清單中
# （T305b λ_f = 20 seed 1 的紅色件），以清單判斷「鄰域改變」會錯誤地解除排除。
# 命中點在影像外（無像素）→ 視為仍在（保守）。指間檢查拒絕（jaw_*）沒有障礙物命中點，
# 沿用 F002 規則（物件偵測位置不變即有效）。
BAN_R = 0.004  # 命中點周圍查詢半徑 [m]（≈ 5 像素）
BAN_DZ = 0.010  # 表面高度容差 [m]（深度量化 + 命中點測距雜訊 σ 1 mm 的 10 倍）
BAN_ESC = 60.0  # 物件只因排除而無抓取候選超過此時間 [s] → 升級 pretouch_blocked（GuardCell）


class PsiBan(NamedTuple):
    """F002/F004 被中止的抓取：偵測位置 (x, y)、抓取角 ψ；F004 另記中止時刻、預觸命中點（N×3）、階段。
    索引 [0:3] 與 F002 的 (x, y, ψ) 三元組相同。"""

    x: float
    y: float
    psi: float
    t: float = 0.0
    pts: tuple = ()
    why: str = ""


# ---------------------------------------------------------------------- 幾何
def lowest_offset(spec, R) -> float:
    """物件中心到最低點的鉛直距離（凸體支撐函數 h(−e_z)，R＝物件姿態矩陣）。
    長方體（半邊長 a_i）：Σ_i a_i |R_{z,i}|；
    圓柱（半徑 r、半長 l、軸 a = R e_z）：l |a_z| + r √(1 − a_z²)。"""
    R = np.asarray(R, float)
    if spec.shape == "box":
        return float(sum(spec.size[i] / 2 * abs(R[2, i]) for i in range(3)))
    r, half = spec.size[0], spec.size[1] / 2
    az = abs(float(R[2, 2]))
    return float(half * az + r * np.sqrt(max(1.0 - az * az, 0.0)))


# ---------------------------------------------------------------------- 料箱
def bin_boxes() -> list[Box]:
    out = []
    for nm, (cx, cy) in BINS.items():
        hx, hy = BIN_IN_X + BIN_WALL_T, BIN_IN_Y + BIN_WALL_T
        out.append(Box((cx, cy, STAND_TOP / 2), (hx + 0.004, hy + 0.004, STAND_TOP / 2), f"{nm}_stand"))
        out.append(Box((cx, cy, STAND_TOP + BIN_PLATE_T / 2), (hx, hy, BIN_PLATE_T / 2), f"{nm}_floor"))
        zc = BIN_FLOOR + BIN_WALL_H / 2
        ox, oy = BIN_IN_X + BIN_WALL_T / 2, BIN_IN_Y + BIN_WALL_T / 2
        walls = ((ox, 0, BIN_WALL_T / 2, hy), (-ox, 0, BIN_WALL_T / 2, hy),
                 (0, oy, BIN_IN_X, BIN_WALL_T / 2), (0, -oy, BIN_IN_X, BIN_WALL_T / 2))
        for k, (dx, dy, hx_, hy_) in enumerate(walls):
            out.append(Box((cx + dx, cy + dy, zc), (hx_, hy_, BIN_WALL_H / 2), f"{nm}_wall{k}"))
    return out


def bin_slot(name: str, k: int):
    cx, cy = BINS[name]
    return (cx, cy + (-BIN_SLOT if k % 2 == 0 else BIN_SLOT))


def where(pos) -> str:
    """物件所在區：binA/binB/belt/tray/vise/bench/floor/other。"""
    x, y, z = pos
    for nm, (cx, cy) in BINS.items():
        if abs(x - cx) < BIN_IN_X and abs(y - cy) < BIN_IN_Y and BIN_FLOOR < z < BIN_WALL_TOP + 0.05:
            return nm
    if S.BELT_X0 <= x <= S.BELT_X1 + 0.01 and S.BELT_Y0 <= y <= S.BELT_Y1 and z < S.BENCH_TOP + PART_A:
        return "belt"
    h = S.TRAY_PITCH / 2 + S.POCKET / 2
    if abs(x - S.TRAY_C[0]) < h and abs(y - S.TRAY_C[1]) < h and z < S.BENCH_TOP + 0.06:
        return "tray"
    if y < -0.37:
        return "machine"
    if z < 0.05:
        return "floor"
    if abs(x - S.BENCH_X) < S.BENCH_HX and abs(y) < S.BENCH_HY:
        return "bench"
    return "other"


# ---------------------------------------------------------------------- 時間估計
@dataclass
class DurationModel:
    """T̂ = Σ move_time(PTP 段) + C_kind；C_kind ← (1−α) C_kind + α (實測 − Σ move_time)。"""

    alpha: float = 0.5
    C: dict = field(default_factory=lambda: dict(C_PRIOR))
    log: list = field(default_factory=list)

    def estimate(self, kind: str, t_move: float) -> float:
        return t_move + self.C[kind]

    def update(self, kind: str, t_move: float, actual: float):
        est = self.estimate(kind, t_move)
        self.log.append({"kind": kind, "est": est, "actual": actual, "C_before": self.C[kind]})
        self.C[kind] = (1 - self.alpha) * self.C[kind] + self.alpha * (actual - t_move)


# ---------------------------------------------------------------------- 設定
@dataclass
class CellConfig:
    policy: str = "bt"  # bt / bt_strict / greedy / tend_first / sort_first
    seed: int = 0
    T_m: float = 15.0
    n_tray: int = 2  # 料盤上的胚料數（格 0..n−1）
    mix: tuple = DEFAULT_MIX  # 取料區散置
    force: float = 40.0
    t_limit: float = 900.0  # 模擬時間上限 [s]
    rrt_time: float = 20.0
    margin: float = 0.0  # 「放得進」判據餘裕 [s]
    max_fail: int = 2  # 同一物件技能失敗上限（之後放棄；偵測/恢復屬 T208b/c）
    # F001：抓取置中檢查失敗時先沿原路下降、物件最低點離台面 RELEASE_GAP 才張爪（True，預設）；
    # False＝T208a/T208d/T304 報告當時的行為（在搬運高度 Z_CLEAR 張爪，物件自由落下可能倒下/滾走）。
    # 標稱回合不經過此分支（T208a/T208d/T304 標稱 0 次置中失敗），兩者逐位元相同
    low_release: bool = True
    # F002：取料最後下降段以指尖預觸測距監控，預測指墊會落在物件/障礙上即停止、上升退離、重拍重規劃
    # （True，預設）；
    # False＝F001 之前各報告的行為（下降段不監控）。標稱回合不觸發（見 PT_* 說明），兩者逐位元相同
    pretouch: bool = True
    # F003：鬆爪指令前清除指墊上法向與指墊內面相反的過期接觸點（PyBullet 持久流形的法向不隨夾爪持物轉動更新，
    # 持物淨轉角 > 90° 後會把指墊拉回物件：兩指皆有＝鎖死、單指＝物件被拖走；見 `contactfix`）。
    # 只在偵測到反向點時重建指連桿接觸，其餘回合逐位元相同；False＝F003 之前各報告的接觸模型
    release_fix: bool = True
    # F004：預觸中止後的抓取角排除（1）以預觸命中點為證據、新深度影像顯示表面已移走即失效；
    # （2）選件（行為樹 first_fit／上料選件／側工作容量估計）與取料用同一排除；（3）所有候選都被排除＝暫不可抓
    # （等待場景改變，不計中止/失敗）；（4）中止後結束本次 tick
    # （下一次 tick 先重拍再決策，不以中止前的影像規劃下一個技能）。
    # 只在發生過預觸中止的物件上有作用：無中止的回合逐位元相同；False＝F002/F003/T305b 報告當時的行為
    ban_fix: bool = True
    # F006：俯視相機感知分層（`OverheadCamera.segment`，`sixaxis/segment.py`）——前景連通區含多個水平頂面核心／
    # 頂面大於單一零件／有輪廓外的未解釋區域時，分割成各零件偵測或標為「含未知零件」的障礙（不一致偵測）。
    # 未觸發合併判別的影像偵測結果逐位元相同；False＝F005 以前各報告的偵測
    seg_fix: bool = True
    # F013：(1) 抓取檢查納入指墊閉合掃過的區域（`grasp_candidates(sweep=)`）；(2) 運動因接觸中止後先放開、
    # 沿鉛直線退離再恢復（`GuardCell._contact_retreat`）；(3) 相機被手臂擋住時不清點。
    # 沒有上述事件的回合逐位元相同；False＝F012／T607 以前各報告的行為
    contact_fix: bool = True
    # F011：驅動系統選項（`sixaxis/drivetrain.py`）——關節轉子反射慣量、單指速度上限 [m/s]。
    # None＝原模型（所有既有報告）
    rotor: object = None
    finger_vmax: float | None = None
    # F012：馬達力矩夾限（× 額定 τ_max；None＝不夾限，所有既有報告）。用 rotor=1.0 時建議設 1.0
    tau_clip: float | None = None


@dataclass
class BenchItem:
    cls: str
    body: int
    xy0: tuple
    yaw0: float
    part: Part | None = None  # 紅色胚料的 T112 Part（加工追蹤）
    fails: int = 0
    done: bool = False
    aborts: int = 0  # F002 預觸中止次數（不計入 fails）
    bad_psi: list = field(default_factory=list)  # F002 被中止的 PsiBan（偵測 x, y, ψ, …）：重規劃時避開
    ban_since: float | None = None  # F004：開始「只因排除而無候選」的時刻


@dataclass
class TaskCell(TendCell):
    ccfg: CellConfig = field(default_factory=CellConfig)

    def __post_init__(self):
        c = self.ccfg
        self.cfg = TendConfig(strategy="serial", T_m=c.T_m, n_parts=c.n_tray, force=c.force,
                              rrt_time=c.rrt_time, rotor=c.rotor, finger_vmax=c.finger_vmax,
                              tau_clip=c.tau_clip)
        super().__post_init__()
        s = self.s
        if c.release_fix:
            s.g.release_fix = ReleaseFix(S.GROUPS["arm"], S.MASKS["arm"], clock=lambda: self.t)
        for b in bin_boxes():
            col = (0.35, 0.38, 0.42, 1) if "stand" in b.name else (
                (0.25, 0.45, 0.8, 1) if "binA" in b.name else (0.25, 0.65, 0.35, 1))
            s.wc._box(b.name, b.center, b.half, col)
        self.cc.close()
        static = [b for b in workcell_boxes() if b.name != "cube"] + machine_boxes("both") + bin_boxes()
        self.cc = CollisionChecker(static)
        self.cam = OverheadCamera(segment=c.seg_fix)
        self.cam.calibrate(s.cid)
        # 取料區散置
        self.items: list[BenchItem] = []
        for p in scatter(c.seed, c.mix):
            sp = p.cls.spec
            z = S.BENCH_TOP + sp.height / 2 + 1e-3
            b = s.g.spawn(sp, [p.xy[0], p.xy[1], z], [0, 0, np.sin(p.yaw / 2), np.cos(p.yaw / 2)])
            s.wc.add_part(b)
            it = BenchItem(p.cls.name, b, tuple(p.xy), float(p.yaw))
            if p.cls.name == "red":
                it.part = Part(b)
                self.parts.append(it.part)
            self.items.append(it)
        s.wait(0.3)
        self.ex.t = self.t
        self.dur = DurationModel()
        self.bin_used = {"binA": 0, "binB": 0}
        self.decisions: list = []  # {"t0","t1","action",...}
        self.skill_log: list = []
        self.dets = []
        self._dirty = True
        self.n_raw = len(self.parts)
        self.t_start = self.t
        self.t_done = None
        self.cam_ms: list = []
        self.pick_release: list = []  # F001 置中失敗放回紀錄
        # F002：預觸監控（只在 `_pick_bench` 最後下降段啟用；pretouch=False 時不安裝任何 hook）
        self.pretouch_log: list = []  # 每次受監控下降一筆（含標稱：最小預測間隙，供誤報餘裕統計）
        self._pt: dict | None = None
        self._aborted = False
        # F004：排除事件紀錄、最近一張深度影像（命中點查詢）、選件用的偵測→物件對應
        self.ban_log: list = []
        self._cam_img: dict | None = None
        self._assoc_last: dict = {}
        self._ban_skip = False
        self._end_tick = False
        self._ban_cache: dict = {}
        if c.pretouch:
            self.pt_sensor = PreTouch(s.cid, s.sim.id, np.random.default_rng([c.seed, 2002]))
            wc = s.wc
            self._pt_inner = wc.pre_step
            wc.pre_step = self._pre_pretouch

    # ------------------------------------------------------------ 觀測
    def tray_presence(self) -> list[bool]:
        """料盤每格存在感測器（垂直光束：格中心 z 0.30 → 0.105 的第一個命中物是否為零件）。"""
        cs = S.pocket_centers()
        fr = [[x, y, 0.30] for x, y in cs]
        to = [[x, y, S.BENCH_TOP + 0.005] for x, y in cs]
        res = pb.rayTestBatch(fr, to, physicsClientId=self.s.cid)
        parts = set(self.s.wc.parts)
        return [r[0] in parts for r in res]

    def _camera(self):
        w = time.perf_counter()
        info: dict = {}
        dets = self.cam.detect(self.s.cid, self.s.sim.id, out=info)
        if info["occluded_px"] > OCCL_PX:
            self.goto(home_q(), "observe")
            dets = self.cam.detect(self.s.cid, self.s.sim.id, out=info)
        self._cam_blocked = info["occluded_px"] > OCCL_PX  # F013：移動後仍被手臂擋住（清點不可信）
        self.cam_ms.append((time.perf_counter() - w) * 1e3)
        self.dets = dets
        self._dirty = False
        if self.ccfg.ban_fix and "P" in info:  # F004：保留深度反投影點（只讀，供預觸命中點查詢）
            self._cam_img = {"t": self.t, "P": info["P"], "robot": info.get("robot")}
            self._ban_cache = {}

    def machine_state(self) -> tuple[str, float]:
        """(狀態, 剩餘時間 t_rem)。狀態：EMPTY / STARTING（關門中，門全關後 PLC 自動啟動）/ BUSY / DONE。
        只用 PLC 信號（cycle_busy/done、door）與已知 T_m、門曲線；vise_part 為手臂側記憶（上料成功與否）。"""
        m = self.m
        if m.sig("cycle_done"):
            return "DONE", 0.0
        if m.sig("cycle_busy"):
            return "BUSY", max(self.cfg.T_m - (self.t - m.cycle), 0.0)
        if self.vise_part is not None and m.start_armed:
            t_door = max(door_time() - (self.t - m.door_t0), 0.0)
            return "STARTING", t_door + self.cfg.T_m
        return "EMPTY", 0.0

    def observe(self, bb: dict):
        if self._dirty:
            self._camera()
        st, t_rem = self.machine_state()
        tray = self.tray_presence()
        bench = [d for d in self.dets if d.consistent]
        live = {id(it): it for it in self.items if not it.done and it.fails < self.ccfg.max_fail}
        assoc = self._assoc(bench)
        self._assoc_last = assoc
        bb.update(
            t=self.t, machine=st, t_rem=t_rem, tray=tray, dets=bench, assoc=assoc,
            bench_red=[d for d in bench if d.cls == "red" and assoc.get(id(d)) in live],
            sortable=[d for d in bench if d.cls in ("blue", "green") and assoc.get(id(d)) in live],
            raws_left=self.n_raw - len([p for p in self.out_parts if p.finished]),
            holding=self.held is not None,
        )

    def _assoc(self, dets) -> dict:
        """偵測 → 真值物件（最近 xy；只做簿記：讓夾爪模型知道接觸對象，與 T111 `match` 相同）。"""
        items = [it for it in self.items if not it.done]
        pos = [pb.getBasePositionAndOrientation(it.body, physicsClientId=self.s.cid)[0][:2] for it in items]

        class _P:
            def __init__(self, xy):
                self.xy = xy

        idx = match(dets, [_P(p) for p in pos])
        return {id(d): id(items[j]) for d, j in zip(dets, idx, strict=True) if j >= 0}

    def _item(self, bb, det) -> BenchItem | None:
        k = bb["assoc"].get(id(det))
        return next((it for it in self.items if id(it) == k), None)

    # ------------------------------------------------------------ 時間估計
    def _q(self):
        return np.asarray(wrap_pi(self.s.sim.get_state()[0]), float)

    def est_side(self, kind: str, det, q_from=None) -> tuple[float, float]:
        """(T̂, Σ move_time)：目前姿態 → 物件上方 → 目的地上方 → 門外點 P_OUT 三段 PTP ＋ C_kind。"""
        q0 = self._q() if q_from is None else q_from
        psi = self._grasp_psi(det)
        q1 = ik_near((*det.xy, Z_CLEAR), psi, q0) if psi is not None else None
        if q1 is None:
            return np.inf, np.inf
        if kind == "sort":
            dest = bin_slot(self.dest_of(det.cls), self.bin_used[self.dest_of(det.cls)])
            q2 = ik_near((*dest, Z_CLEAR), BIN_PSI, q1)
        else:
            k = self._free_pocket()
            dest = S.pocket_centers()[k] if k is not None else S.TRAY_C
            q2 = ik_near((*dest, Z_CLEAR), 0.0, q1, sym=False)
        q3 = ik_near(P_OUT, 0.0, q2, sym=False)
        if q2 is None or q3 is None:
            return np.inf, np.inf
        tm = move_time(q0, q1) + move_time(q1, q2) + move_time(q2, q3)
        return self.dur.estimate(kind, tm), tm

    def dest_of(self, cls: str) -> str:
        """分類目的地（T208a 固定 DEST；T304 `orders.OrderCell` 依高階指令覆寫）。"""
        return DEST[cls]

    def _grasp_others(self, det) -> list:
        """抓取 2.5D 檢查的鄰近障礙（俯視多邊形, 頂面高度）：其餘偵測物件（T305 另加入輸送帶護欄/擋料板）。"""
        return [(o.poly, o.top) for o in self.dets if o is not det]

    def _grasp_psi(self, det):
        """第一個抓取候選的 ψ（無候選 → None）。F004：套用該物件的有效排除（與 `_pick_bench` 同一條件）。"""
        if self.ccfg.ban_fix:
            g = self._grasp_cands(det, self._item({"assoc": self._assoc_last}, det))
        else:
            g = self._geo_cands(det)
        return g[0].psi if g else None

    def _geo_cands(self, det) -> list:
        """幾何上可行的抓取（T111 2.5D 檢查；F013 另檢查閉合掃過的區域）。"""
        return grasp_candidates(det, self._grasp_others(det), sweep=self.ccfg.contact_fix)

    # ------------------------------------------------------------ F004 排除（ban）
    def _surface_present(self, p) -> bool:
        """最近一張深度影像中，命中點 p 周圍 BAN_R 內（不含手臂像素）是否仍有高度 ≥ p_z − BAN_DZ 的表面。
        無像素（影像外）→ True（保守）。"""
        P = self._cam_img["P"]
        m = (np.abs(P[..., 0] - p[0]) <= BAN_R) & (np.abs(P[..., 1] - p[1]) <= BAN_R)
        if self._cam_img.get("robot") is not None:
            m &= ~self._cam_img["robot"]
        if not m.any():
            return True
        return bool(P[..., 2][m].max() >= p[2] - BAN_DZ)

    def _ban_valid(self, it: BenchItem, b: PsiBan, det) -> bool:
        """排除 b 是否適用於此偵測：偵測位置與中止時相同（< 5 mm，F002）；F004 另要求預觸命中的表面仍在
        （以中止之後拍攝的影像判斷；尚無新影像時沿用）。表面已移走 → 自物件移除此排除並記錄。"""
        if np.hypot(det.xy[0] - b.x, det.xy[1] - b.y) >= 0.005:
            return False
        if not self.ccfg.ban_fix or not b.pts or self._cam_img is None or self._cam_img["t"] <= b.t:
            return True
        key = (b, self._cam_img["t"])
        if key not in self._ban_cache:
            self._ban_cache[key] = any(self._surface_present(p) for p in b.pts)
        if self._ban_cache[key]:
            return True
        it.bad_psi.remove(b)
        self.ban_log.append({"t": self.t, "ev": "expire", "cls": it.cls, "body": it.body, "psi": b.psi,
                             "t_ban": b.t, "why": "surface_gone"})
        return False

    def _banned(self, it: BenchItem | None, det, psi: float) -> bool:
        """ψ（mod π，±10°）是否被此物件的有效排除涵蓋。"""
        if it is None or not it.bad_psi:
            return False
        return any(self._ban_valid(it, b, det) and abs(wrap_pi(2 * (psi - b.psi))) < np.radians(20)
                   for b in list(it.bad_psi))

    def _grasp_cands(self, det, it: BenchItem | None):
        """F004：T111 抓取候選扣除有效排除（選件與取料共用）。"""
        gr = self._geo_cands(det)
        if self.ccfg.pretouch and it is not None and it.bad_psi:
            gr = [g for g in gr if not self._banned(it, det, g.psi)]
        return gr

    def _all_banned(self, det) -> bool:
        """F004：此偵測有幾何上可行的抓取，但全部被排除（暫不可抓，等待場景改變）。"""
        if not self.ccfg.ban_fix:
            return False
        it = self._item({"assoc": self._assoc_last}, det)
        if it is None or not it.bad_psi:
            return False
        return bool(self._geo_cands(det)) and not self._grasp_cands(det, it)

    def loadable(self, bb) -> list:
        """可上料的取料區紅色胚料（T208a：全部 `bench_red`；F004：扣除全部候選被排除者）。"""
        if not self.ccfg.ban_fix:
            return bb["bench_red"]
        return [d for d in bb["bench_red"] if not self._all_banned(d)]

    def raw_available(self, bb) -> bool:
        return any(bb["tray"]) or bool(self.loadable(bb))

    def _free_pocket(self):
        tray = self.tray_presence()
        return next((k for k in range(4) if not tray[k]), None)

    # ------------------------------------------------------------ 技能
    def _record(self, action, t0, ok, **kw):
        rec = {"action": action, "t0": t0, "t1": self.t, "ok": bool(ok), **kw}
        self.skill_log.append(rec)
        return rec

    def _lin_z(self, z, tag) -> bool:
        xy = self.tcp()[:2]
        return self.lin((float(xy[0]), float(xy[1]), float(z)), tag)

    # ------------------------------------------------------------ F002 預觸防護下降
    def _pre_pretouch(self):
        pt = self._pt
        if pt is not None and pt["hit"] is None:
            pt["k"] += 1
            if pt["k"] % PT_EVERY == 0:
                self._pt_sample(pt)
        self._pt_inner()

    def _pt_sample(self, pt: dict):
        """一次預觸取樣（200 Hz）。
        c_j = d_j − Δ + PT_ORIGIN 為「到達目標高度時指墊下緣離光束 j 所見表面」的預測間隙。"""
        d = self.pt_sensor.read()
        tcp = self.s.g.tcp_pos()
        rem = float(tcp[2] - pt["z_goal"])
        c = d - rem + PT_ORIGIN
        cmin = float(np.min(c))
        if np.isfinite(cmin):
            pt["c_min"] = min(pt["c_min"], cmin)
        pt["n_pos"] = pt["n_pos"] + 1 if cmin < PT_MARGIN else 0
        v = (pt["z_prev"] - float(tcp[2])) / (PT_EVERY * self.s.dt) if pt["z_prev"] is not None else 0.0
        pt["z_prev"] = float(tcp[2])
        if rem < JAW_ZONE:  # 閉合前指間檢查的取樣（只讀；保留最近 JAW_N 次）
            pt["jaw"] = (pt["jaw"] + [self.pt_sensor.read_jaw()])[-JAW_N:]
        if pt["n_pos"] >= PT_DEBOUNCE:
            if self.ccfg.ban_fix:  # F004：指墊會落上的表面點（光束命中點，只讀；最多 6 點，間隙最小者優先）
                P, D = self.pt_sensor.rays()
                sel = [k for k in np.argsort(c) if c[k] < PT_MARGIN and np.isfinite(d[k])][:6]
                pt["pts"] = tuple(tuple(float(v) for v in P[k] + d[k] * D[k]) for k in sel)
            j = int(np.argmin(c))
            pt["hit"] = {"t": self.t, "z_tcp": float(tcp[2]), "rem_mm": rem * 1e3, "v_tcp": v,
                         "c_mm": cmin * 1e3, "d_mm": float(d[j] * 1e3), "ray": j,
                         "finger": int(j // len(self.pt_sensor.local)), "n_rays": int(np.sum(c < PT_MARGIN))}
            q, qd = self.s.sim.get_state()
            # 停止：設定點＝前方 q̇/ω_n、零速度（臨界阻尼單調趨近、無超越；峰值減速度 ω_n|q̇|，
            # 為「設定點＝目前姿態」的一半——後者在 v = 0.5 m/s 時 J2 峰值力矩達額定 103 %）
            self.s._hold(np.asarray(q) + np.asarray(qd) / WN)
            raise PreTouchStop(f"預觸：指墊預測間隙 {cmin * 1e3:.1f} mm < {PT_MARGIN * 1e3:.0f} mm")

    def _pretouch_abort(self, it: BenchItem, det, hit: dict):
        """F002：下降中止 → 靜置 PT_SETTLE（量停止行程）→ 沿鉛直線上升回 Z_CLEAR；
        由呼叫端標記重拍（下一次 tick 以新偵測重規劃）。
        另記錄指墊–物件的真值最小距離（只讀，評估用：驗證「停在接觸之前」）。"""
        cid = self.s.cid
        z0, zmin = hit["z_tcp"], hit["z_tcp"]
        for _ in range(int(round(PT_SETTLE / self.s.dt))):
            self.s.step()
            zmin = min(zmin, float(self.s.g.tcp_pos()[2]))
        self.ex.t = self.t
        hit["travel_mm"] = (z0 - zmin) * 1e3  # 偵測後的停止行程
        hit["travel_pred_mm"] = hit["v_tcp"] / WN * 1e3  # 連續時間 v/ω_n
        rid = self.s.sim.id
        dist = [min((c[8] for c in pb.getClosestPoints(rid, o.body, 0.2, lk, -1, physicsClientId=cid)),
                    default=np.inf) for o in self.items if not o.done for lk in FINGER_LINKS]
        hit["gap_true_mm"] = float(min(dist, default=np.inf) * 1e3)
        hit.update(cls=it.cls, body=it.body, xy_det=[float(v) for v in det.xy])
        self._lin_z(Z_CLEAR, "pretouch_up")

    def _pick_bench(self, det, it: BenchItem) -> tuple[bool, float]:
        """T111 抓取：候選 ψ（鄰物 2.5D 檢查）→ 上方 → 下降 → 夾 → 抬升 → 置中檢查 → 夾持件併入碰撞幾何。
        F002（`pretouch`）：下降段以指尖預觸監控，預測指墊會落在表面上即停止並上升退離，
        回傳失敗且 `_aborted = True`（呼叫端以 `_pick_failed` 改記為中止、不計入 fails）。"""
        self._aborted = False
        self._target = it  # F013：接觸中止時的歸因（只記錄）
        gr = self._geo_cands(det)
        if self.ccfg.pretouch and it.bad_psi:
            # 重規劃：同一位置（偵測 xy 差 < 5 mm）上次被預觸/指間檢查中止的 ψ（mod π，±10°）不再使用
            # （F004：排除另以預觸命中表面是否仍在判定有效，見 `_ban_valid`）
            n_geo = len(gr)
            def _bad(psi):
                return any(np.hypot(det.xy[0] - b[0], det.xy[1] - b[1]) < 0.005
                           and abs(wrap_pi(2 * (psi - b[2]))) < np.radians(20) for b in it.bad_psi)
            gr = self._grasp_cands(det, it) if self.ccfg.ban_fix else [x for x in gr if not _bad(x.psi)]
            if self.ccfg.ban_fix and n_geo and not gr:
                # F004：全部候選被排除＝暫不可抓（選件已套用同一排除，正常不會走到這裡）→ 不計中止/失敗
                self._aborted = self._ban_skip = True
                self.ban_log.append({"t": self.t, "ev": "skip", "cls": it.cls, "body": it.body})
                return False, 0.0
        if not gr:
            return False, 0.0
        g = gr[0]
        self.cc.set_movable([o.box(f"d{k}") for k, o in enumerate(self.dets)])
        q_pre = ik_near((*det.xy, Z_CLEAR), g.psi, self._q(), cc=self.cc)
        if q_pre is None or not self.goto(q_pre, "approach"):
            return False, g.psi
        if self.ccfg.pretouch:
            self._pt = {"z_goal": float(g.z), "k": 0, "n_pos": 0, "c_min": np.inf, "z_prev": None,
                        "hit": None, "jaw": []}
        try:
            self._lin_z(g.z, "descend")
        finally:
            pt, self._pt = self._pt, None
        if pt is not None:
            rec = {"t": self.t, "cls": it.cls, "c_min_mm": pt["c_min"] * 1e3,
                   "stopped": pt["hit"] is not None, "psi": float(g.psi)}
            self.pretouch_log.append(rec)
            if pt["hit"] is not None:
                self._pretouch_abort(it, det, pt["hit"])
                rec.update(pt["hit"], stage="descent")
            else:  # 閉合前指間檢查（下降段最後 JAW_ZONE 的取樣平均；無取樣時當下讀一次，不推進模擬）
                jaw = np.mean(pt["jaw"], axis=0) if pt["jaw"] else self.pt_sensor.read_jaw()
                v = jaw_verdict(jaw)
                rec.update(jaw=v, n_jaw=len(pt["jaw"]))
                if not v["ok"]:
                    rec.update(stopped=True, stage=v["why"], cls=it.cls, body=it.body)
                    self._lin_z(Z_CLEAR, "jaw_up")
            if rec["stopped"]:
                ban = PsiBan(float(det.xy[0]), float(det.xy[1]), float(g.psi), float(self.t),
                             pt.get("pts", ()), str(rec.get("stage", "")))
                it.bad_psi.append(ban)
                if self.ccfg.ban_fix:
                    self.ban_log.append({"t": self.t, "ev": "add", "cls": it.cls, "body": it.body,
                                         "psi": ban.psi, "why": ban.why, "n_pts": len(ban.pts),
                                         "pts": [list(p) for p in ban.pts]})
                self._aborted = True
                return False, g.psi
        self.s.g.obj = it.body
        rep = self.ex.run([{"cmd": "grip", "force": self.ccfg.force, "id": "grip"}])
        cid = self.s.cid
        xy_grip = pb.getBasePositionAndOrientation(it.body, physicsClientId=cid)[0][:2]  # 只讀（紀錄用）
        self._lin_z(Z_CLEAR, "lift")
        pos, quat = pb.getBasePositionAndOrientation(it.body, physicsClientId=cid)
        tcp = self.tcp()
        dd = np.array(pos) - tcp
        R = np.array(pb.getMatrixFromQuaternion(quat)).reshape(3, 3)
        tilt = float(np.degrees(np.arccos(np.clip(R[2, 2], -1, 1))))
        ok = rep.ok and bool(np.hypot(dd[0], dd[1]) <= 0.003
                             and abs(dd[2] + grasp_offset(det.height)) <= 0.004 and tilt <= 5.0)
        self.cc.set_movable([o.box(f"d{k}") for k, o in enumerate(self.dets) if o is not det])
        if not ok:
            spec = CLASSES[it.cls].spec
            rec = {"t0": self.t, "cls": it.cls, "body": it.body, "grip_ok": bool(rep.ok),
                   "xy_grip": [float(v) for v in xy_grip], "off_xy_mm": float(np.hypot(dd[0], dd[1]) * 1e3),
                   "tilt_deg": tilt, "z_low_mm": float((pos[2] - lowest_offset(spec, R) - S.BENCH_TOP) * 1e3)}
            if self.ccfg.low_release and rep.ok:  # 物件在指間（閉合有接觸力）→ 放回原處
                rec["mode"] = "low"
                self._release_low(it, rec)
            else:  # 閉合落空（指間無物件）或舊行為：原地（搬運高度）張爪
                rec["mode"] = "clear"
                self.s.g.open()
                self.s.wait(0.3)
            rec["t1"] = self.t
            self.pick_release.append(rec)
            self.ex.holding = False
            self.ex.t = self.t
            return False, g.psi
        R_tcp = rotz(g.psi) @ R_DOWN
        T = np.eye(4)
        T[:3, :3] = R_tcp.T @ R
        T[:3, 3] = R_tcp.T @ dd
        sp = CLASSES[det.cls].spec
        half = [x / 2 for x in sp.size] if sp.shape == "box" else [sp.size[0], sp.size[0], sp.size[1] / 2]
        self.cc.attach(half, T)
        if it.part is not None:
            self.held = it.part
        return True, g.psi

    def _release_low(self, it: BenchItem, rec: dict):
        """F001：置中檢查失敗 → 沿抬升的同一條鉛直線下降，使物件最低點離台面 RELEASE_GAP 後張爪，
        再直線退回 Z_CLEAR。物件是從這個位置垂直抬起的（抬升前它就立在這裡，鄰物未動），
        所以原地放回不會壓到鄰物。
        最低點由置中檢查同一份物件位姿（等效手眼相機）與形狀以 `lowest_offset` 計算，
        物件在指間的偏移/傾斜都納入。退離後由 `_fail` 標記重拍，下一次 tick 以新的偵測更新黑板（重抓）。"""
        cid = self.s.cid
        spec = CLASSES[it.cls].spec
        z_min = S.BENCH_TOP + PAD_L / 2 + PAD_FLOOR
        gap = rec["z_low_mm"] * 1e-3
        rec["passes"] = 0
        # 傾斜夾持的物件在下降中可能繞指墊再轉動（最低點改變）：
        # 下降後重量，仍高於 RELEASE_GAP + 3 mm 就再補降（最多 3 段）
        for _ in range(3):
            z_tcp = float(self.tcp()[2])
            z_t = min(max(z_tcp - (gap - RELEASE_GAP), z_min), z_tcp)
            if z_tcp - z_t < 1e-4:
                break
            self._lin_z(z_t, "regrasp_down")
            rec["passes"] += 1
            p1, q1 = pb.getBasePositionAndOrientation(it.body, physicsClientId=cid)
            R1 = np.array(pb.getMatrixFromQuaternion(q1)).reshape(3, 3)
            gap = p1[2] - lowest_offset(spec, R1) - S.BENCH_TOP
            if gap <= RELEASE_GAP + 0.003:
                break
        rec["gap_mm"] = float(gap * 1e3)  # 張爪當下最低點離台面
        self.ex.run([{"cmd": "release", "id": "regrasp_release"}])
        self._lin_z(Z_CLEAR, "regrasp_up")

    def _fail(self, it: BenchItem):
        it.fails += 1
        self._dirty = True

    def _abort(self, it: BenchItem):
        """F002：預觸中止（物件未被碰到）。只標記重拍；同一物件中止超過 PT_MAX_ABORT 次才計為一次失敗。"""
        it.aborts += 1
        self._dirty = True
        if it.aborts > PT_MAX_ABORT:
            self._fail(it)

    def _pick_failed(self, it: BenchItem):
        """取料技能失敗的簿記：本次 `_pick_bench` 為預觸中止 → `_abort`，否則 `_fail`（T208a 原行為）。
        F004：全部候選被排除（`_ban_skip`）→ 只標記重拍；中止或排除時結束本次 tick（`_end_tick`）。"""
        if self.ccfg.ban_fix and self._aborted:
            self._end_tick = True
        if self._ban_skip:
            self._aborted = self._ban_skip = False
            self._dirty = True
        elif self._aborted:
            self._aborted = False
            self._abort(it)
        else:
            self._fail(it)

    def _skill_status(self, ok: bool):
        """技能回傳值：F004 中止/排除後回 RUNNING（結束本次 tick → 下一次 tick 先重拍再決策；
        T208a 回 FAILURE 時 Fallback 會在同一次 tick 以中止前的影像規劃下一個技能）。"""
        if not ok and self._end_tick:
            self._end_tick = False
            return bt.Status.RUNNING
        self._end_tick = False
        return ok

    def sk_sort(self, bb, det) -> bool:
        t0 = self.t
        it = self._item(bb, det)
        est, tm = self.est_side("sort", det)
        ok, _ = self._pick_bench(det, it)
        if ok:
            dest = self.dest_of(det.cls)
            slot = bin_slot(dest, self.bin_used[dest])
            q = ik_near((*slot, Z_CLEAR), BIN_PSI, self._q(), sym=True, cc=self.cc)
            ok = q is not None and self.goto(q, "to_bin")
            self.cc.detach()
            if ok:
                h = CLASSES[det.cls].spec.height
                self._lin_z(BIN_FLOOR + h / 2 + grasp_offset(h), "bin_down")
                self.ex.run([{"cmd": "release", "id": "bin_release"}])
                self._lin_z(Z_CLEAR, "bin_up")
                self.bin_used[dest] += 1
                it.done = True
            ok = ok and self.to_door()
        if not ok:
            self._pick_failed(it)
        self.cc.set_movable([])
        self._dirty = True
        actual = self.t - t0
        if ok and np.isfinite(tm):
            self.dur.update("sort", tm, actual)
        self._record("sort", t0, ok, cls=det.cls, est=est, t_move=tm, t_rem0=bb["t_rem"],
                     machine0=bb["machine"])
        return self._skill_status(ok)

    def sk_refill(self, bb, det) -> bool:
        t0 = self.t
        it = self._item(bb, det)
        est, tm = self.est_side("refill", det)
        k = self._free_pocket()
        ok = k is not None
        if ok:
            ok, _ = self._pick_bench(det, it)
        if ok:
            ok = self.place_at(S.pocket_centers()[k], POCKET_FLOOR, "refill")
            it.part.pocket = k
            self.held = None
            it.done = True  # 已進料盤（之後由料盤上料）
            ok = ok and self.to_door()
        if not ok:
            self._pick_failed(it)
        self.cc.set_movable([])
        self._dirty = True
        if ok and np.isfinite(tm):
            self.dur.update("refill", tm, self.t - t0)
        self._record("refill", t0, ok, est=est, t_move=tm, t_rem0=bb["t_rem"], machine0=bb["machine"],
                     pocket=k)
        return self._skill_status(ok)

    def _pick_pocket(self, k: int) -> Part | None:
        x, y = S.pocket_centers()[k]
        part = next((p for p in self.parts if p.pocket == k and not p.finished and p is not self.vise_part
                     and p not in self.out_parts), None)
        if part is None:
            return None
        z_g = Z_POCKET + grasp_offset(PART_A)
        if not self.goto_tcp((x, y, Z_CLEAR), "to_tray"):
            return None
        self.lin((x, y, z_g), "tray_down")
        if not self.grip(part, "grip_tray"):
            self.ex.run([{"cmd": "release", "id": "reopen"}])
            self.lin((x, y, Z_CLEAR), "tray_up")
            return None
        part.pocket = -1
        self.lin((x, y, Z_CLEAR), "tray_up")
        return part

    def sk_load(self, bb) -> bool:
        """胚料來源：料盤（存在感測器有料的第一格）優先，其次取料區紅色方塊；開門與取料重疊。"""
        t0 = self.t
        m = self.m
        if not m.sig("door_open") and not m.door_moving:
            m.open_door()
        part, src, it = None, None, None
        k = next((i for i, v in enumerate(bb["tray"]) if v), None)
        if k is not None:
            part, src = self._pick_pocket(k), f"tray{k}"
        elif self.loadable(bb):
            det = self.loadable(bb)[0]
            it = self._item(bb, det)
            ok, _ = self._pick_bench(det, it)
            if ok:
                part, src = it.part, "bench"
                it.done = True
            else:
                self._pick_failed(it)
        if part is None:
            self.cc.detach()
            self._dirty = True
            self._record("load", t0, False, src=src)
            return self._skill_status(False)
        self._dirty = src == "bench"
        self.to_door()
        rec = self.load(part)
        ok = rec["ok"] and self.close_and_start()
        self._record("load", t0, ok, src=src, err_x_mm=rec.get("err_x_mm"), err_y_mm=rec.get("err_y_mm"))
        return ok

    def sk_unload(self, bb) -> bool:
        t0 = self.t
        part = self.unload()
        ok = part is not None
        if ok:
            ok = self.to_belt(part)
            self.to_door()
        self._record("unload", t0, ok)
        return ok

    def sk_wait(self, bb) -> bt.Status:
        """到門外等待點（若不在）後推進 WAIT_DT。"""
        t0 = self.t
        if np.linalg.norm(self.tcp() - np.array(P_OUT)) > 0.01:
            self.to_door()
        self.s.step(int(round(WAIT_DT / self.s.dt)))
        self.ex.t = self.t
        self.seg("wait", t0)
        if self.skill_log and self.skill_log[-1]["action"] == "wait":
            self.skill_log[-1]["t1"] = self.t
        else:
            self._record("wait", t0, True, machine0=bb["machine"], t_rem0=bb["t_rem"])
        return bt.Status.RUNNING

    # ------------------------------------------------------------ 完成判定
    def all_done(self, bb) -> bool:
        st = bb["machine"]
        return (st == "EMPTY" and bb["raws_left"] <= 0 and not bb["sortable"] and not bb["holding"]) or (
            st == "EMPTY" and not any(bb["tray"]) and not bb["bench_red"] and not bb["sortable"])

    def side_capacity(self, bb) -> tuple[float, float]:
        """(W, K)：剩餘側工作總估計時間 W = Σ T̂_j（分類＋可補料），
        剩餘機台加工窗容量 K = t_rem + n_future·T_m（n_future = 尚未上料的胚料數）。"""
        # F004：全部候選被排除的物件暫不可抓，不計入側工作量（否則 T̂ = ∞ 使 W > K 恆成立）
        sortable = [d for d in bb["sortable"] if not self._all_banned(d)]
        W = sum(self.est_side("sort", d)[0] for d in sortable)
        n_free = sum(1 for v in bb["tray"] if not v)
        W += sum(self.est_side("refill", d)[0] for d in self.loadable(bb)[:n_free])
        n_future = sum(bb["tray"]) + len(bb["bench_red"])
        return float(W), float(bb["t_rem"] + n_future * self.cfg.T_m)

    def fits(self, bb, kind, det) -> bool:
        """側工作派工判據。
        strict（policy bt_strict）：T̂_j ≤ t_rem + margin（機台不因側工作等待）。
        lookahead（policy bt）：另外，若 W > K（側工作總量超過所有剩餘加工窗），手臂之後不會再因等機台而閒置，
        此時延誤機台不增加總完工時間（makespan = 手臂工作總量 + 手臂閒置；閒置只在等機台時發生），故照做。"""
        if bb["machine"] not in ("BUSY", "STARTING"):
            return True
        est, _ = self.est_side(kind, det)
        if est <= bb["t_rem"] + self.ccfg.margin:
            return True
        if self.ccfg.policy == "bt":
            W, K = self.side_capacity(bb)
            bb["W_K"] = (W, K)
            return W > K
        return False

    # ------------------------------------------------------------ 執行
    def run(self) -> dict:
        pol = self.ccfg.policy
        bb: dict = {}
        if pol in ("bt", "bt_strict", "greedy"):
            root = build_tree(self, fit_check=pol != "greedy")
            st, tr = bt.run_tree(root, bb, lambda: self.t, max_ticks=5000, before_tick=self.observe,
                                 t_limit=self.ccfg.t_limit)
            self.trace = tr
            ok_run = st is bt.Status.SUCCESS
        else:
            ok_run = self._run_fixed(pol, bb)
            self.trace = None
        self.t_done = self.t
        return self.cell_metrics(ok_run)

    def _run_fixed(self, pol: str, bb: dict) -> bool:
        """固定順序腳本（非反應式）。"""
        def tend_all():
            for _ in range(self.n_raw + 2):
                self.observe(bb)
                if self.m.sig("cycle_done"):
                    self.sk_unload(bb)
                    self.observe(bb)
                if not (any(bb["tray"]) or bb["bench_red"]):
                    break
                self.sk_load(bb)
                self.wait_until(lambda: self.m.sig("cycle_done") or self.m.trip, self.cfg.T_m + 30.0,
                                "wait_machine")
            self.observe(bb)
            if self.m.sig("cycle_done"):
                self.sk_unload(bb)

        def sort_all():
            for _ in range(20):
                self.observe(bb)
                # 與 T111 相同：只選目前可抓（夾爪 vs 鄰物 2.5D 檢查通過）的物件；被擋住者等鄰物取走後再抓
                cand = [d for d in bb["sortable"] if self._grasp_psi(d) is not None]
                if not cand:
                    break
                self.sk_sort(bb, cand[0])

        if pol == "tend_first":
            tend_all()
            sort_all()
        elif pol == "sort_first":
            sort_all()
            tend_all()
        else:
            raise ValueError(pol)
        self.observe(bb)
        return self.all_done(bb)

    # ------------------------------------------------------------ 量測
    def final_state(self) -> list[dict]:
        out = []
        cid = self.s.cid
        for it in self.items:
            if it.part is not None:
                continue
            pos = pb.getBasePositionAndOrientation(it.body, physicsClientId=cid)[0]
            w = where(pos)
            out.append({"cls": it.cls, "where": w, "correct": w == DEST[it.cls]})
        for p in self.parts:
            pos = self.part_pos(p)
            w = where(pos)
            out.append({"cls": "red", "where": w, "finished": p.finished,
                        "correct": bool(p.finished and w == "belt")})
        return out

    def cell_metrics(self, ok_run: bool) -> dict:
        fs = self.final_state()
        ev = self.m.events
        T = self.t_done - self.t_start
        dones = [e["t"] for e in ev if e["event"] == "CYCLE_DONE"]
        opens = [e["t"] for e in ev if e["event"] == "DOOR_OPEN_CMD"]
        starts = [e["t"] for e in ev if e["event"] == "CYCLE_START"]
        # 機台等待手臂（加工完成 → 下一次開門命令）
        starve = []
        for d in dones:
            nxt = [o for o in opens if o >= d - 1e-9]
            starve.append((nxt[0] if nxt else self.t_done) - d)
        # 機台閒置：未加工的時間（第一次啟動前＋各循環間）
        busy = len(dones) * self.cfg.T_m
        sk = [r for r in self.skill_log if r["action"] != "wait"]
        side = [r for r in sk if r["action"] in ("sort", "refill") and r["ok"]]
        mv = [r for m in self.motion_log for r in m.get("results", []) if r.get("status") == "ok"
              and r["cmd"].startswith("move")]
        ticks = self.trace.ticks if self.trace is not None else []
        return {
            "policy": self.ccfg.policy, "seed": self.ccfg.seed, "T_m": self.cfg.T_m,
            "success": bool(ok_run and all(f["correct"] for f in fs)), "tree_ok": bool(ok_run),
            "n_correct": sum(f["correct"] for f in fs), "n_items": len(fs), "final": fs,
            "makespan": T, "n_cycles": len(dones), "machine_busy": busy,
            "utilization": busy / T if T > 0 else 0.0,
            "starve": starve, "starve_total": float(sum(starve)),
            "first_start": (starts[0] - self.t_start) if starts else None,
            "arm_busy": float(sum(r["t1"] - r["t0"] for r in sk)),
            "arm_wait": float(sum(r["t1"] - r["t0"] for r in self.skill_log if r["action"] == "wait")
                              + sum(t1 - t0 for tag, t0, t1 in self.log if tag == "wait_machine")),
            "skills": self.skill_log,
            "side_overrun": [max(r["t1"] - r["t0"] - r["t_rem0"], 0.0) for r in side
                             if r["machine0"] in ("BUSY", "STARTING")],
            "est_log": self.dur.log, "C_final": dict(self.dur.C),
            "n_ticks": len(ticks), "tick_ms": [tk["dt_ms"] for tk in ticks if tk["path"]
                                               and not any(n.startswith("do_") for n, _ in tk["path"])],
            "decisions": bt.leaf_actions(self.trace) if self.trace is not None else [],
            "cam_ms": self.cam_ms,
            "pick_release": self.pick_release,
            "pretouch": self.pretouch_log,
            "bans": self.ban_log,
            "release_purges": list(self.s.g.release_fix.log) if self.s.g.release_fix is not None else [],
            "torque_util": max((r.get("torque_ratio", 0.0) for r in mv), default=0.0),
            "errors": [m.get("error") for m in self.motion_log if m.get("error")],
            "events": ev,
        }


# ---------------------------------------------------------------------- 行為樹
def build_tree(cell: TaskCell, fit_check: bool = True) -> bt.Node:
    C, Seq, Fb = bt.Condition, bt.Sequence, bt.Fallback

    def A(name, fn):
        return bt.Action(name, fn, progress=True)

    def first_fit(kind, key):
        def f(bb):
            for d in bb[key]:
                if cell._grasp_psi(d) is None:
                    continue
                if not fit_check or cell.fits(bb, kind, d):
                    bb[f"pick_{kind}"] = d
                    return True
            return False
        return f

    machine_busy = C("machine_busy", lambda bb: bb["machine"] in ("BUSY", "STARTING"))
    return Fb("root", [
        C("all_done", cell.all_done),
        Seq("tend_unload", [C("machine_done", lambda bb: bb["machine"] == "DONE"),
                            A("do_unload", cell.sk_unload)]),
        Seq("tend_load", [C("machine_empty", lambda bb: bb["machine"] == "EMPTY"),
                          C("raw_available", cell.raw_available),
                          A("do_load", cell.sk_load)]),
        Fb("side_work", [
            Seq("refill", [machine_busy,
                           C("tray_has_free", lambda bb: not all(bb["tray"])),
                           C("refill_fits" if fit_check else "refill_any", first_fit("refill", "bench_red")),
                           A("do_refill", lambda bb: cell.sk_refill(bb, bb["pick_refill"]))]),
            Seq("sort", [C("sort_fits" if fit_check else "sort_any", first_fit("sort", "sortable")),
                         A("do_sort", lambda bb: cell.sk_sort(bb, bb["pick_sort"]))]),
        ]),
        Seq("idle", [C("machine_not_empty", lambda bb: bb["machine"] != "EMPTY"),
                     A("do_wait", cell.sk_wait)]),
    ])


def run_cell(cfg: CellConfig, **kw) -> dict:
    c = TaskCell(ccfg=cfg, **kw)
    try:
        return c.run()
    finally:
        c.close()


__all__ = ["BINS", "CellConfig", "DEST", "DurationModel", "TaskCell", "bin_boxes", "bin_slot", "build_tree",
           "run_cell", "where"]
