"""T305 長時程工作站示範——a：班次工作站（輸送帶來料 → 分類 → 上下料 → 碼垛）與標稱班次 KPI。

以 T208d `GuardCell`（T208a 行為樹＋監控/恢復＋F001/F002 修正）為底，把「一次清空取料區」的單回合工作站
改成連續來料的班次：

1. 來料（輸送帶，T006 帶面＋擋料板改為入料）：
   * 到達過程 `arrival_schedule`：到達間隔 T_a·U(1 − j, 1 + j)、類別 i.i.d.（紅＝胚料、藍、綠），
     帶上橫向位置 ±8 mm、yaw ±10°；亂數 `default_rng([seed, 305])`，抽樣順序固定（間隔、類別、位置、yaw），
     不同 T_a 的條件共用同一類別序列（共同亂數）。
   * 入口區被前一件佔住時到達延後（上游阻塞，記錄延遲；先進先出）。
   * 零壓力累積（zero-pressure accumulation, ZPA）：每個零件前方間隙（到擋料板或前一件，俯視 AABB）
     < ZPA_GAP 時該區段停止驅動（帶速目標 0），零件間不互推（累積輸送帶的區段光電＋驅動切斷；
     否則 n 件排隊時第一件受 (n − 1) μ m g 的擠壓，抬升時被摩擦拖斜）。
     PLC 掃描 200 Hz；帶面模型仍為 T006 的庫侖限幅速度追隨（`Workcell.belt_target`）。
   * 機器人區域互鎖：TCP 在輸送帶上方且低於 INTERLOCK_Z 時所有區段停止（區域感測器；
     避免手臂下降/抬升中後方零件移入指墊下方）。
2. 感知：輸送帶末端俯視 RGB-D 相機（T111 `OverheadCamera`，ROI＝累積區），偵測只取「已累積」者：
   前緣抵擋料板，或抵前一件已累積零件的後緣（俯視多邊形 x 範圍，容差 ACC_TOL），且與上一張影像
   （間隔 ≥ 0.1 s）同類別位置差 ≤ STILL_TOL（兩張影像判靜止；未確認者標記下一次 tick 重拍）——只用影像，
   移動中的零件不會被選為抓取目標
   （只用間隙容差時，離停止點 ≈ 10 mm 內仍在移動的件曾被放行、抓偏 12 mm，實測）。
   手臂側簿記只把「看過的」物件計入清點（`_n_expect`）。
3. 技能與決策沿用 T208a/T208d：分類 → 料箱（每箱 2 格，滿箱觸發換箱 T_bin_swap，期間不可放）、
   紅色胚料：機台空 → 直接由輸送帶上料；加工中 → 補到料盤（緩衝 4 格）；下料成品 → 碼垛。
   行為樹最後一個分支改為「無事可做就等待」（等待來料是班次中的正常狀態，不升級）。
4. 碼垛：取料區改為棧板（2 × 2 每層、2 層 = 8 件，ψ = 90° 放置使指墊落在相鄰兩件之間 15 mm 的空隙外），
   滿板觸發換板 T_pallet_swap，期間下料分支不成立（機台等待）。放置高度 +1 mm 鬆爪（T103：抬高 1 mm
   釋放把下層擠動由 0.50 降到 0.01 mm）。已放置的件加入規劃器可移動障礙。
5. KPI（`shift_metrics`，班次窗 [0, T_shift]）：產出（成品碼垛數、分類數）、機台週期與稼動、手臂各技能時間、
   流程時間（到達 → 完成）、在製品（時間平均 L、Little 定律 L = λW 的有限時窗恆等式）、上游阻塞、
   換箱/換板次數、碼垛精度、警報/人員呼叫/恢復（標稱應為 0）。
   產能模型 `throughput_model`：產出率 = min(紅色到達率, 機台週期上限, 手臂工作量上限)
   （瓶頸分析；機台週期 T_c 依 T112 Groover 工作單元週期）。

故障注入、人員介入（MTTR）與可用率屬 T305b。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import pybullet as pb

from . import bt
from . import scene as S
from .deadlock import DL_ESC, analyse
from .guard import GuardCell
from .planning import Box, CollisionChecker
from .scenarios import workcell_boxes
from .sorting import CLASSES, OverheadCamera, grasp_offset, ik_near, rect_poly
from .taskcell import BenchItem, CellConfig, bin_boxes
from .tending import PART_A, Z_TRAVEL, Part, machine_boxes

# ---------------------------------------------------------------------- 輸送帶入料
ENTRY_X = 0.20  # 到達零件中心 x（帶起點 BELT_X0 = 0.15）
ENTRY_GAP = 0.02  # 入口區：既有零件後緣須在新零件前緣之後 ≥ 20 mm 才放入
BELT_YC = (S.BELT_Y0 + S.BELT_Y1) / 2
ARR_DY = 0.008  # 帶上橫向位置 ±8 mm
ARR_YAW = np.radians(10.0)
# 前方間隙（俯視 AABB）< ZPA_GAP → 區段停止。取 20 mm（累積輸送帶的區段間距）：3–6 mm 時相機透視使
# 高物件側面與相鄰件頂面在影像中相連（連通區合併、少偵測一件，實測），20 mm 時相機 70 mm 高物件側面投影 ≤ 9 mm
ZPA_GAP = 0.020
ZPA_EVERY = 5  # PLC 掃描週期 [子步] → 200 Hz
INTERLOCK_Z = 0.25  # TCP 低於此高度且在輸送帶上方 → 全線停止
BELT_ROI = (0.30, S.STOP_X, S.BELT_Y0, S.BELT_Y1)  # 末端相機 ROI（累積區）
BELT_CAM_EYE = (0.41, BELT_YC, 0.95)
BELT_CAM_TARGET = (0.41, BELT_YC, 0.10)
BELT_CAM_FOV, BELT_CAM_SIZE = 17.0, 320  # 桌面處 ≈ 0.79 mm/px
# 累積判定：前緣到擋料板/前一件後緣的真實間隙 ≤ ACC_TOL。
# 靜止時 ≈ ZPA_GAP − 1.5 mm（減速 v²/2μg ≈ 1 mm＋PLC 5 ms）＋兩側 AABB 邊界餘量（≈ 3 mm/件）
ACC_TOL = ZPA_GAP + 0.012
STILL_TOL = 0.002  # 兩張影像同一件的位置差上限 [m]（靜止判定；帶速 0.1 m/s 下 0.1 s 即移動 10 mm）
STILL_DT = 0.1  # 兩張影像最小間隔 [s]

# 輸送帶護欄、擋料板的俯視多邊形與頂面（抓取 2.5D 檢查用；與 scene.Workcell._build 相同幾何）
_CX, _HX = (S.BELT_X0 + S.BELT_X1) / 2, (S.BELT_X1 - S.BELT_X0) / 2
BELT_FP = [
    (rect_poly((S.STOP_X + 0.005, BELT_YC), 0.0, 0.005, (S.BELT_Y1 - S.BELT_Y0) / 2), S.BENCH_TOP + 0.04),
    (rect_poly((_CX, S.BELT_Y0 - 0.005), 0.0, _HX, 0.005), S.BENCH_TOP + 0.02),
    (rect_poly((_CX, S.BELT_Y1 + 0.005), 0.0, _HX, 0.005), S.BENCH_TOP + 0.02),
]

# ---------------------------------------------------------------------- 棧板（碼垛）
PALLET_C = (0.45, 0.01)
PALLET_PITCH = (0.09, 0.065)  # x：指墊方向（ψ = 90°），相鄰兩件面距 40 mm、指墊外緣餘裕 15 mm；y：面距 15 mm
PALLET_T = 0.010
PALLET_HALF = (0.10, 0.075)
PALLET_TOP = S.BENCH_TOP + PALLET_T
PALLET_LAYERS = 2
PALLET_N = 4 * PALLET_LAYERS
PALLET_ORDER = ((1, 0), (1, 1), (0, 0), (0, 1))  # 每層由遠（+x）而近
PALLET_PSI = np.pi / 2
REL_LIFT = 0.001  # 鬆爪時底面離支撐面 [m]


def pallet_slot(k: int) -> tuple[tuple[float, float], float]:
    """第 k 件（0 起）的 (中心 xy, 底面高度)。"""
    L, j = divmod(k, 4)
    ix, iy = PALLET_ORDER[j]
    x = PALLET_C[0] + (ix - 0.5) * PALLET_PITCH[0]
    y = PALLET_C[1] + (iy - 0.5) * PALLET_PITCH[1]
    return (x, y), PALLET_TOP + L * PART_A


def pallet_box() -> Box:
    return Box((PALLET_C[0], PALLET_C[1], S.BENCH_TOP + PALLET_T / 2),
               (PALLET_HALF[0], PALLET_HALF[1], PALLET_T / 2), "pallet")


# ---------------------------------------------------------------------- 到達過程
DEFAULT_MIX = (("red", 0.4), ("blue", 0.3), ("green", 0.3))


def arrival_schedule(seed: int, T: float, T_a: float, jitter: float = 0.5, mix=DEFAULT_MIX) -> list[dict]:
    """到達時刻（班次起點起算）與零件。間隔 T_a·U(1 − j, 1 + j)（j = 0 為等間隔），第一件在 T_a·U(0, 1)。
    每件依序抽 (類別, dy, yaw, 下一間隔)：不同 T_a/j 共用同一類別/位置序列。"""
    rng = np.random.default_rng([seed, 305])
    names = [n for n, _ in mix]
    p = np.array([w for _, w in mix], float)
    p /= p.sum()
    t = T_a * float(rng.uniform(0.0, 1.0))
    out = []
    while t < T:
        cls = names[int(rng.choice(len(names), p=p))]
        dy = float(rng.uniform(-ARR_DY, ARR_DY))
        yaw = float(rng.uniform(-ARR_YAW, ARR_YAW))
        out.append({"t": t, "cls": cls, "dy": dy, "yaw": yaw})
        t += T_a * float(rng.uniform(1.0 - jitter, 1.0 + jitter))
    return out


def footprint_half_x(spec, yaw: float) -> float:
    """零件俯視外形沿 x 的半寬（box：|cos|·a/2 + |sin|·b/2；圓柱：r）。"""
    if spec.shape == "box":
        return abs(math.cos(yaw)) * spec.size[0] / 2 + abs(math.sin(yaw)) * spec.size[1] / 2
    return spec.size[0]


# ---------------------------------------------------------------------- 產能模型
def throughput_model(T_a: float, mix, T_c: float, t_arm: dict, T: float, lam_r: float | None = None) -> dict:
    """瓶頸分析（穩態、忽略起訖暫態；Hopp & Spearman《Factory Physics》TH = min(到達率, 瓶頸速率)）：
    * 紅色胚料到達率 λ_r = p_r/T_a（`lam_r` 給定時改用實際到達序列的速率）；機台上限 1/T_c；
    * 手臂負荷（以到達率計）ρ = λ_r (t_refill + t_load + t_unload) + λ_s t_sort（λ_s = (1 − p_r)/T_a）；
    * 成品產出率 X_r = min(λ_r, 1/T_c, λ_r/ρ)；
    * 入料耦合：輸送帶先進先出、緩衝有限（料盤 4 格＋輸送帶），X_r < λ_r 時紅色件終將堆滿緩衝，
      之後每進一件紅色件須等機台消耗一件 → 入料率 λ_in = min(1/T_a, X_r/p_r)，分類產出 X_s = λ_in (1 − p_r)；
    * 有效手臂負荷 ρ_eff = X_r (t_refill + t_load + t_unload) + X_s t_sort（≤ 1 時手臂不是瓶頸）。
    t_arm：各技能平均時間 [s]（量測的元件時間，非產出）。"""
    p = dict(mix)
    tot = sum(p.values())
    p_r = p.get("red", 0.0) / tot
    lam_r = p_r / T_a if lam_r is None else lam_r
    lam_s = (1.0 - p_r) / T_a
    t_r = t_arm.get("refill", 0.0) + t_arm["load"] + t_arm["unload"]
    rho = lam_r * t_r + lam_s * t_arm["sort"]
    X_r = min(lam_r, 1.0 / T_c, lam_r / max(rho, 1e-9))
    lam_in = min(1.0 / T_a, X_r / p_r) if X_r < lam_r - 1e-12 else 1.0 / T_a
    X_s = lam_in * (1.0 - p_r)
    rho_eff = X_r * t_r + X_s * t_arm["sort"]
    bott = "arrivals" if X_r == lam_r else ("machine" if X_r == 1.0 / T_c else "arm")
    return {"lam_r": lam_r, "lam_s": lam_s, "rho_arm": rho, "rho_eff": rho_eff, "X_r": X_r, "X_s": X_s,
            "lam_in": lam_in, "bottleneck": bott, "finished_pred": X_r * T, "sorted_pred": X_s * T}


# ---------------------------------------------------------------------- 設定
@dataclass
class ShiftConfig:
    seed: int = 0
    T_shift: float = 1800.0
    T_a: float = 24.0  # 平均到達間隔 [s]
    jitter: float = 0.5
    mix: tuple = DEFAULT_MIX
    T_m: float = 30.0  # 加工時間 [s]
    n_tray: int = 2  # 班次開始時料盤胚料
    bin_cap: int = 2  # 料箱格數（滿箱換箱）
    T_bin_swap: float = 10.0
    T_pallet_swap: float = 20.0
    rrt_time: float = 20.0
    pretouch: bool = True
    low_release: bool = True
    # F003：鬆爪接觸修正（CellConfig.release_fix）與未張開原因判別（GuardConfig.jam_detect）；
    # False＝T305a 報告當時
    release_fix: bool = True
    jam_detect: bool = True
    # F004：預觸排除以命中表面為證據失效＋選件一致＋中止後結束 tick（CellConfig.ban_fix）；
    # False＝T305b 報告當時
    ban_fix: bool = True
    # F006：輸送帶末端相機感知分層（CellConfig.seg_fix）；False＝F005 以前（T305a/T305b/F004 報告）
    seg_fix: bool = True
    # F007：抓取幾何死結（`sixaxis/deadlock.py`）——一致、已累積且靜止的零件位於貪婪閉包不動點 R
    # （不論以何種順序取走可夾件都無法夾取）持續 > DL_ESC → 升級 grasp_deadlock（附建議移走的件）；
    # 上料選件排除無抓取候選者（與補料/分類的 first_fit 一致）；班末稽核另列死結件與相機看不見的滯留件。
    # 只讀（不推進模擬、不耗用亂數）：無死結、無「上料首選件無候選」的班次逐位元相同；False＝F006 以前
    deadlock_fix: bool = True
    # F013：閉合掃掠檢查、接觸中止後退離、相機被擋時不清點（CellConfig.contact_fix）；False＝T607 以前
    contact_fix: bool = True
    # F011：驅動系統選項（CellConfig.rotor／finger_vmax）；None＝原模型
    rotor: object = None
    finger_vmax: float | None = None
    tau_clip: float | None = None  # F012：馬達力矩夾限（CellConfig.tau_clip）；None＝不夾限


@dataclass
class ShiftCell(GuardCell):
    scfg: ShiftConfig = field(default_factory=ShiftConfig)
    series_dt: float = 5.0  # 狀態時間序列取樣間隔 [s]

    def __post_init__(self):
        sc = self.scfg
        self.ccfg = CellConfig(policy="bt", seed=sc.seed, T_m=sc.T_m, n_tray=sc.n_tray, mix=(),
                               t_limit=sc.T_shift + 300.0, rrt_time=sc.rrt_time, low_release=sc.low_release,
                               pretouch=sc.pretouch, release_fix=sc.release_fix, ban_fix=sc.ban_fix,
                               seg_fix=sc.seg_fix, contact_fix=sc.contact_fix, rotor=sc.rotor,
                               finger_vmax=sc.finger_vmax,
                               tau_clip=sc.tau_clip)
        self.gcfg.jam_detect = sc.jam_detect
        super().__post_init__()
        s = self.s
        cid = s.cid
        # 夾爪模型的「目前物件」需永遠指向有效 body（GraspScene.step 每步讀其位姿）：
        # 班次中物件會被移除（換箱/換板），以無碰撞形狀的靜態標記體代位
        self._marker = pb.createMultiBody(0, -1, -1, [0, 0, -1], physicsClientId=cid)
        # 棧板（取料區改為碼垛區）＋重建規劃器靜態障礙
        s.wc._box("pallet", pallet_box().center, pallet_box().half, (0.55, 0.4, 0.25, 1), friction=1.0)
        self.cc.close()
        static = ([b for b in workcell_boxes() if b.name != "cube"] + machine_boxes("both") + bin_boxes()
                  + [pallet_box()])
        self.cc = CollisionChecker(static)
        cc_set = self.cc.set_movable
        self.cc.set_movable = lambda boxes: cc_set(list(boxes) + self._pallet_boxes())
        # 輸送帶末端相機（取代取料區相機；背景＝空帶）
        self.cam = OverheadCamera(eye=BELT_CAM_EYE, target=BELT_CAM_TARGET, fov=BELT_CAM_FOV,
                                  size=BELT_CAM_SIZE, roi=BELT_ROI, roi_margin=0.0, segment=sc.seg_fix)
        self.cam.calibrate(cid)
        # 狀態
        self.schedule = arrival_schedule(sc.seed, sc.T_shift, sc.T_a, sc.jitter, sc.mix)
        self.arr_i = 0
        self.arr_log: list[dict] = []
        self.done_log: list[dict] = []
        self.belt_events = 0
        self._ev_seen = -1
        self._kb = 0
        self._acc: dict = {}
        self._belt_hold: dict = {}
        self.belt_interlock = False
        self.t_interlock = 0.0
        self.bin_bodies = {nm: [] for nm in self.bin_used}
        self.bin_swap = {nm: None for nm in self.bin_used}
        self.pallet_bodies: list[int] = []
        self.pallet_n = 0
        self.pallet_swap: float | None = None
        self.pallet_log: list[dict] = []
        self.exchanges: list[dict] = []
        self.series: list[dict] = []
        self._next_series = 0.0
        self._prev_dets: list = []
        self._t_cam = -np.inf
        # F007：死結事件紀錄、閉包分析快取（同一張影像＋同一可取集合不重算）、零件靜止起點（班末稽核）
        self.dl_log: list[dict] = []
        self._dl_cache = None
        self._dwell: dict = {}
        self.t0 = self.t
        # 班次開始時料盤上的胚料＝初始在製品（到達時刻 = 班次起點）
        for p in self.parts:
            p.arr = len(self.arr_log)
            self.arr_log.append({"i": p.arr, "cls": "red", "t_sched": self.t0, "t_enter": self.t0,
                                 "body": p.body, "initial": True})
        wc = s.wc
        wc.belt_target = self._belt_target
        self._pre_shift_inner = wc.pre_step
        wc.pre_step = self._pre_shift
        self.cc.set_movable([])

    # ------------------------------------------------------------ 輸送帶 PLC
    def _belt_target(self, b) -> float:
        return 0.0 if self._belt_hold.get(b, False) else S.BELT_SPEED

    def _pre_shift(self):
        self._kb += 1
        if self._kb % ZPA_EVERY == 0:
            self._belt_plc()
        self._pre_shift_inner()

    def _belt_boxes(self) -> dict:
        """帶面上的零件（底面在帶面高度、中心在帶上）→ 俯視 AABB。"""
        cid = self.s.cid
        out = {}
        for b in self.s.wc.parts:
            lo, hi = pb.getAABB(b, physicsClientId=cid)
            cx, cy = (lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2
            if lo[2] < S.BENCH_TOP + 0.01 and S.BELT_X0 - 0.01 <= cx <= S.BELT_X1 + 0.01 \
                    and S.BELT_Y0 <= cy <= S.BELT_Y1:
                out[b] = (lo, hi)
        return out

    def _belt_plc(self):
        tcp = self.s.g.tcp_pos()
        inter = bool(tcp[2] < INTERLOCK_Z and S.BELT_X0 - 0.06 <= tcp[0] <= S.BELT_X1 + 0.06
                     and S.BELT_Y0 - 0.08 <= tcp[1] <= S.BELT_Y1 + 0.08)
        if inter:
            self.t_interlock += ZPA_EVERY * self.s.dt
        self.belt_interlock = inter
        boxes = self._belt_boxes()
        hold = {}
        for b, (lo, hi) in boxes.items():
            gap = S.STOP_X - hi[0]
            for o, (lo2, hi2) in boxes.items():
                if o != b and lo2[0] > lo[0] and lo2[1] < hi[1] and hi2[1] > lo[1]:
                    gap = min(gap, lo2[0] - hi[0])
            acc = gap < ZPA_GAP
            if acc and not self._acc.get(b, False):
                self.belt_events += 1  # 區段由運轉轉為累積（光電感測器狀態變化）
            self._acc[b] = acc
            hold[b] = acc or inter
        self._belt_hold = hold
        self._arrive()

    def _entry_clear(self, front: float) -> bool:
        """入口區光電（俯視）：任何零件（不限帶面上，含傾倒/掉落者）的 AABB 與入口體積
        x < front + ENTRY_GAP、帶寬內、帶面上方 0.2 m 內相交 → 佔用。"""
        cid = self.s.cid
        for b in self.s.wc.parts:
            lo, hi = pb.getAABB(b, physicsClientId=cid)
            if lo[0] < front + ENTRY_GAP and hi[0] > S.BELT_X0 - 0.05 and hi[1] > S.BELT_Y0 - 0.01 \
                    and lo[1] < S.BELT_Y1 + 0.01 and lo[2] < S.BENCH_TOP + 0.2 and hi[2] > S.BENCH_TOP - 0.01:
                return False
        return True

    def _arrive(self):
        """每個 PLC 掃描最多放入一件（下一件要等本件進入佔用判定後再檢查）。
        曾在同一掃描內以掃描開始時的佔用資訊連續放入積壓的多件 → 同一位置重疊生成、
        接觸求解把零件彈飛（實測）。"""
        t = self.t
        if self.arr_i >= len(self.schedule) or self.t0 + self.schedule[self.arr_i]["t"] > t + 1e-9:
            return
        a = self.schedule[self.arr_i]
        spec = CLASSES[a["cls"]].spec
        if not self._entry_clear(ENTRY_X + footprint_half_x(spec, a["yaw"])):
            a.setdefault("t_block", t)  # 入口被佔：延後（上游阻塞）
            return
        self._spawn(a)
        self.arr_i += 1

    def _spawn(self, a: dict):
        s = self.s
        spec = CLASSES[a["cls"]].spec
        y = BELT_YC + a["dy"]
        z = S.BENCH_TOP + spec.height / 2 + 1e-3
        g = s.g
        keep = (g.obj, g.obj_spec)
        b = g.spawn(spec, [ENTRY_X, y, z], [0, 0, math.sin(a["yaw"] / 2), math.cos(a["yaw"] / 2)])
        g.obj, g.obj_spec = keep
        s.wc.add_part(b)
        idx = len(self.arr_log)
        it = BenchItem(a["cls"], b, (ENTRY_X, y), a["yaw"])
        it.arr, it.seen = idx, False
        if a["cls"] == "red":
            it.part = Part(b)
            it.part.arr = idx
            self.parts.append(it.part)
        self.items.append(it)
        self.arr_log.append({"i": idx, "cls": a["cls"], "t_sched": self.t0 + a["t"], "t_enter": self.t,
                             "body": b, "initial": False})

    def _despawn(self, b: int):
        g = self.s.g
        if g.obj == b:
            g.obj = self._marker
        pb.removeBody(b, physicsClientId=self.s.cid)
        if b in self.s.wc.parts:
            self.s.wc.parts.remove(b)
        self._acc.pop(b, None)
        self._belt_hold.pop(b, None)
        if hasattr(self, "_dwell"):
            self._dwell.pop(b, None)

    # ------------------------------------------------------------ 換箱／換板
    def _service(self):
        t = self.t
        for nm in self.bin_used:
            if self.bin_swap[nm] is None and self.bin_used[nm] >= self.scfg.bin_cap:
                self.bin_swap[nm] = t + self.scfg.T_bin_swap
                self.exchanges.append({"what": nm, "t_start": t})
            elif self.bin_swap[nm] is not None and t >= self.bin_swap[nm] - 1e-9:
                for b in self.bin_bodies[nm]:
                    self._despawn(b)
                self.bin_bodies[nm] = []
                self.bin_used[nm] = 0
                self.bin_swap[nm] = None
                self.exchanges[-1 - [e["what"] for e in reversed(self.exchanges)].index(nm)]["t_end"] = t
        if self.pallet_swap is None and self.pallet_n >= PALLET_N:
            self.pallet_swap = t + self.scfg.T_pallet_swap
            self.exchanges.append({"what": "pallet", "t_start": t})
        elif self.pallet_swap is not None and t >= self.pallet_swap - 1e-9:
            for b in self.pallet_bodies:
                self._despawn(b)
            self.pallet_bodies = []
            self.pallet_n = 0
            self.pallet_swap = None
            self.exchanges[-1 - [e["what"] for e in reversed(self.exchanges)].index("pallet")]["t_end"] = t
            self.cc.set_movable([])

    def _bin_ready(self, nm: str) -> bool:
        return self.bin_swap[nm] is None and self.bin_used[nm] < self.scfg.bin_cap

    def _pallet_boxes(self) -> list[Box]:
        out = []
        for k in range(len(self.pallet_bodies)):
            (x, y), zf = pallet_slot(k)
            h = PART_A / 2 + 0.002
            out.append(Box((x, y, zf + PART_A / 2), (h, h, h), f"pal{k}"))
        return out

    # ------------------------------------------------------------ 觀測
    def _accumulated(self, dets) -> set:
        """只用影像的累積判定：前緣（俯視多邊形最大 x）抵擋料板，或抵已累積零件的後緣（y 範圍重疊）。"""
        ext = {}
        for d in dets:
            P = d.poly
            ext[id(d)] = (float(P[:, 0].min()), float(P[:, 0].max()),
                          float(P[:, 1].min()), float(P[:, 1].max()))
        acc, rears = set(), []
        for k in sorted(ext, key=lambda k: -ext[k][1]):
            x0, x1, y0, y1 = ext[k]
            if x0 < BELT_ROI[0] + 0.003:  # 被 ROI 邊界截斷的影像（零件只有一部分在視野內）：幾何不可信
                continue
            ok = x1 >= S.STOP_X - ACC_TOL or any(0.0 <= rx - x1 <= ACC_TOL and y0 < ry1 and y1 > ry0
                                                 for rx, ry0, ry1 in rears)
            if ok:
                acc.add(k)
                rears.append((x0, y0, y1))
        return acc

    def _camera(self):
        prev, t_prev = self.dets, self._t_cam
        super()._camera()
        self._prev_dets = prev if self.t - t_prev >= STILL_DT else []
        self._t_cam = self.t

    def _still(self, dets) -> set:
        """與上一張影像（間隔 ≥ STILL_DT）同類別、位置差 ≤ STILL_TOL 的偵測 → 靜止。"""
        return {id(d) for d in dets if any(p.cls == d.cls and np.hypot(p.xy[0] - d.xy[0], p.xy[1] - d.xy[1])
                                           <= STILL_TOL for p in self._prev_dets)}

    def _sample_series(self, bb):
        if self.t - self.t0 + 1e-9 < self._next_series:
            return
        self._next_series += self.series_dt
        on_belt = len(self._belt_boxes())
        self.series.append({"t": self.t - self.t0, "belt": on_belt, "tray": int(sum(bb["tray"])),
                            "machine": bb["machine"], "wip": len(self.arr_log) - len(self.done_log),
                            "backlog": sum(1 for a in self.schedule[self.arr_i:]
                                           if self.t0 + a["t"] <= self.t),
                            "pallet": self.pallet_n, "binA": self.bin_used["binA"],
                            "binB": self.bin_used["binB"]})

    def observe(self, bb: dict):
        self.s.rec = {k: [] for k in self.s.rec}  # 班次很長：不保留逐步紀錄（記憶體）
        self._service()
        if self.belt_events != self._ev_seen:
            self._ev_seen = self.belt_events
            self._dirty = True
        super().observe(bb)
        for d in bb["dets"]:
            it = self._item(bb, d)
            if it is not None:
                it.seen = True
        still = self._still(bb["dets"])
        if len(still) < len(bb["dets"]):
            self._dirty = True  # 有未確認靜止的件（新到或移動中）：下一次 tick 重拍
        acc = self._accumulated(bb["dets"]) & still
        bb["acc"] = acc
        bb["bench_red"] = [d for d in bb["bench_red"] if id(d) in acc]
        bb["sortable"] = [d for d in bb["sortable"] if id(d) in acc and self._bin_ready(self.dest_of(d.cls))]
        bb["pallet_ready"] = self.pallet_swap is None and self.pallet_n < PALLET_N
        if self.scfg.deadlock_fix:
            self._track_dwell()
            self._check_deadlock(bb)
        self._sample_series(bb)

    # ------------------------------------------------------------ F007 抓取幾何死結
    def _static_fp(self) -> list:
        """抓取 2.5D 檢查的靜態俯視障礙（與 `_grasp_others` 加入的相同：輸送帶護欄/擋料板）。"""
        return BELT_FP

    def _dl_targets(self, bb) -> list:
        """機器人會取走的偵測：一致、已累積且靜止、對應到存活物件（未完成、未達失敗上限）。"""
        acc = bb.get("acc", set())
        out = []
        for d in bb["dets"]:
            if id(d) not in acc:
                continue
            it = self._item(bb, d)
            if it is None or it.done or it.fails >= self.ccfg.max_fail:
                continue
            out.append((d, it))
        return out

    def _check_deadlock(self, bb):
        """閉包分析（`deadlock.analyse`：可取＝`_dl_targets`，其餘偵測＝不可取障礙）。
        物件在 R 中的計時只在它被評估時更新：評估為不在 R → 歸零；暫時沒被評估（影像間隔太短判不出靜止、
        被遮擋）→ 保留。任一 R 成員連續 > DL_ESC 且本期間未升級 → 呼叫人員一次
        （列出全部 R 成員與建議移走者）。
        QA 2026-12-10：人員一次只移走建議件；介入結束後仍在 R 的已升級成員
        （例：兩件各自被護欄卡住、釋放數皆 0）由 `ShiftFaultCell` 設 `dl_rearm`＝介入結束時刻，
        自該時刻再連續 > DL_ESC 即再升級（修正前已升級旗標不重設 → 永不再升級，只在班末稽核標 deadlock）。
        `dl_since`/`dl_escalated` 與事件紀錄不變（離開 R 的 dur 照舊自進入起算）。"""
        tg = self._dl_targets(bb)
        key = (id(self.dets), tuple(id(d) for d, _ in tg))
        if self._dl_cache is None or self._dl_cache[0] != key:
            tid = {id(d) for d, _ in tg}
            obst = [d for d in self.dets if id(d) not in tid]
            self._dl_cache = (key, analyse([d for d, _ in tg], obst, self._static_fp(),
                                            self.scfg.contact_fix), self.dets)
        a = self._dl_cache[1]
        inR = {id(d) for d in a.R}
        for d, it in tg:
            since = getattr(it, "dl_since", None)
            if id(d) in inR:
                if since is None:
                    it.dl_since, it.dl_escalated, it.dl_rearm = self.t, False, None
                    self.dl_log.append({"t": self.t, "ev": "enter", "cls": it.cls, "body": it.body,
                                        "kind": a.status[id(d)], "xy": [float(v) for v in d.xy]})
            elif since is not None:
                self.dl_log.append({"t": self.t, "ev": "exit", "cls": it.cls, "body": it.body,
                                    "dur": self.t - since,
                                    "escalated": bool(getattr(it, "dl_escalated", False))})
                it.dl_since, it.dl_escalated, it.dl_rearm = None, False, None

        def _due(it):
            if not it.dl_escalated:
                return self.t - it.dl_since > DL_ESC
            rearm = getattr(it, "dl_rearm", None)
            return rearm is not None and self.t - rearm > DL_ESC

        due = [it for d, it in tg if id(d) in inR and _due(it)]
        if not due:
            return
        mem = [(d, it) for d, it in tg if id(d) in inR]
        for _, it in mem:
            it.dl_escalated, it.dl_rearm = True, None
        sg = a.suggest
        s_it = next((it for d, it in mem if d is sg), None)
        info = {"members": [{"cls": it.cls, "body": it.body, "xy": [float(v) for v in d.xy],
                             "kind": a.status[id(d)], "since": it.dl_since} for d, it in mem],
                "remove": {"cls": sg.cls, "body": s_it.body if s_it is not None else None,
                           "xy": [float(v) for v in sg.xy], "poly": sg.poly.tolist(),
                           "consistent": bool(sg.consistent), "source": sg.source},
                "freed": a.freed, "since": min(it.dl_since for _, it in mem)}
        self.dl_log.append({"t": self.t, "ev": "escalate", **{k: v for k, v in info.items() if k != "remove"},
                            "remove": {k: v for k, v in info["remove"].items() if k != "poly"}})
        self._call_operator("grasp_deadlock", **info)

    def _track_dwell(self):
        """每個零件的靜止起點（真值位置變化 > 2 mm 即重設；只讀，供班末稽核的滯留時間）。"""
        cid = self.s.cid
        for b in self.s.wc.parts:
            p = pb.getBasePositionAndOrientation(b, physicsClientId=cid)[0]
            a = self._dwell.get(b)
            if a is None or max(abs(p[0] - a[0][0]), abs(p[1] - a[0][1]), abs(p[2] - a[0][2])) > 0.002:
                self._dwell[b] = (p, self.t)

    def loadable(self, bb) -> list:
        """F007：上料選件只列有抓取候選者（補料/分類的 first_fit 已如此）。舊行為（False）：首選件無候選時
        `_pick_bench` 不動作即回傳失敗、計入 fails（暫時阻擋的胚料會被累計失敗 → pick_failed）。"""
        base = super().loadable(bb)
        if not self.scfg.deadlock_fix:
            return base
        return [d for d in base if self._grasp_psi(d) is not None]

    def _n_expect(self, cls: str) -> int:
        return sum(1 for x in self.items if x.cls == cls and not x.done and getattr(x, "seen", True)
                   and x.fails < self.ccfg.max_fail and not getattr(x, "lost", False))

    def _grasp_others(self, det) -> list:
        return super()._grasp_others(det) + BELT_FP

    def all_done(self, bb) -> bool:
        return self.t - self.t0 >= self.scfg.T_shift - 1e-9

    # ------------------------------------------------------------ 技能（KPI 紀錄）
    def _complete(self, arr: int | None, where: str):
        if arr is not None:
            self.done_log.append({"i": arr, "t": self.t, "where": where})

    def sk_sort(self, bb, det):
        it = self._item(bb, det)
        dest = self.dest_of(det.cls)
        n0 = self.bin_used[dest]
        r = super().sk_sort(bb, det)
        if self.bin_used[dest] > n0 and it is not None:
            self.bin_bodies[dest].append(it.body)
            self._complete(getattr(it, "arr", None), dest)
        return r

    def to_belt(self, part: Part) -> bool:
        """下料成品 → 碼垛（取代 T112 的出料輸送帶）。"""
        ok = self.place_pallet(part)
        self.out_parts.append(part)
        return ok

    def place_pallet(self, part: Part) -> bool:
        k = self.pallet_n
        xy, zf = pallet_slot(k)
        z_g = zf + PART_A / 2 + grasp_offset(PART_A) + REL_LIFT
        z_up = max(Z_TRAVEL, zf + 0.12)
        q = ik_near((*xy, z_up), PALLET_PSI, self._q(), sym=False, cc=self.cc)
        if q is None or not self.goto(q, "to_pallet"):
            return False
        ok = self.lin((*xy, z_g), "pallet_down")
        self.release("pallet_release")
        ok = self.lin((*xy, z_up), "pallet_up") and ok
        pc = self.part_pos(part)
        quat = pb.getBasePositionAndOrientation(part.body, physicsClientId=self.s.cid)[1]
        R = np.array(pb.getMatrixFromQuaternion(quat)).reshape(3, 3)
        self.pallet_log.append({"k": k, "t": self.t, "ok": bool(ok), "err_xy_mm": float(np.hypot(
            pc[0] - xy[0], pc[1] - xy[1]) * 1e3), "err_z_mm": float((pc[2] - zf - PART_A / 2) * 1e3),
            "tilt_deg": float(np.degrees(np.arccos(np.clip(R[2, 2], -1, 1))))})
        self.pallet_bodies.append(part.body)
        self.pallet_n += 1
        self._complete(getattr(part, "arr", None), "pallet")
        self.cc.set_movable([])
        return ok

    # ------------------------------------------------------------ 執行
    def run(self) -> dict:
        bb: dict = {}
        inner = build_shift_tree(self)
        root = bt.Sequence("guarded_root", [
            bt.Condition("gripper_ok", lambda b: self.gripper_fault is None),
            bt.Fallback("work_or_escalate", [inner, bt.Action("do_escalate", self._no_action)])])
        st, tr = bt.run_tree(root, bb, lambda: self.t, max_ticks=200000, before_tick=self.observe,
                             t_limit=self.ccfg.t_limit)
        self.trace = tr
        self.t_done = self.t
        self.tree_status = st.value
        return self.shift_metrics()

    # ------------------------------------------------------------ KPI
    def shift_metrics(self) -> dict:
        sc = self.scfg
        t0, T = self.t0, sc.T_shift
        t1 = t0 + T
        arr = {a["i"]: a for a in self.arr_log}
        done = [d for d in self.done_log if d["t"] <= t1 + 1e-9]
        done_i = {d["i"]: d for d in done}
        fin = [d for d in done if d["where"] == "pallet"]
        srt = [d for d in done if d["where"] in ("binA", "binB")]
        flow = {c: [done_i[i]["t"] - arr[i]["t_enter"] for i in done_i if arr[i]["cls"] == c
                    and not arr[i]["initial"]] for c in ("red", "blue", "green")}
        # 在製品 N(t) = 進入數 − 完成數；∫N dt = Σ_i [min(d_i, t1) − max(a_i, t0)]（有限時窗恆等式）
        a_in = [max(a["t_enter"], t0) for a in self.arr_log if a["t_enter"] <= t1]
        area = sum(min(done_i[a["i"]]["t"], t1) - max(a["t_enter"], t0) if a["i"] in done_i
                   else t1 - max(a["t_enter"], t0) for a in self.arr_log if a["t_enter"] <= t1)
        ev = sorted([(t, 1) for t in a_in] + [(min(d["t"], t1), -1) for d in done])
        area_ev, n, tp = 0.0, 0, t0
        for t, dn in ev:
            area_ev += n * (t - tp)
            n, tp = n + dn, t
        area_ev += n * (t1 - tp)
        W_done = [done_i[i]["t"] - max(arr[i]["t_enter"], t0) for i in done_i]
        lam = len(done) / T
        L = area / T
        # 機台
        mev = self.m.events
        cdone = [e["t"] for e in mev if e["event"] == "CYCLE_DONE" and t0 <= e["t"] <= t1]
        cstart = [e["t"] for e in mev if e["event"] == "CYCLE_START" and t0 <= e["t"] <= t1]
        busy = sum(min(s + sc.T_m, t1) - s for s in cstart)
        sk = [r for r in self.skill_log if r["t0"] <= t1]
        t_sk = {}
        for r in sk:
            t_sk.setdefault(r["action"], []).append(min(r["t1"], t1) - r["t0"])
        ok_sk = {k: [r["t1"] - r["t0"] for r in sk if r["action"] == k and r["ok"]]
                 for k in ("load", "unload", "sort", "refill")}
        mv = [r for m in self.motion_log for r in m.get("results", []) if r.get("status") == "ok"
              and r["cmd"].startswith("move")]
        # PLC 每 ZPA_EVERY 子步檢查一次到達：延遲 > 一個掃描週期才算被阻塞
        blocked = [a for a in self.arr_log if not a["initial"]
                   and a["t_enter"] - a["t_sched"] > ZPA_EVERY * self.s.dt + 1e-6]
        backlog = sum(1 for a in self.schedule[self.arr_i:] if t0 + a["t"] <= t1)
        sched_n = sum(1 for a in self.schedule if a["t"] <= T)
        pal = self.pallet_log
        return {
            "seed": sc.seed, "T_shift": T, "T_a": sc.T_a, "T_m": sc.T_m, "mix": [list(x) for x in sc.mix],
            "tree_status": self.tree_status, "t_end": self.t_done - t0,
            "n_sched": sched_n, "n_arrived": sum(1 for a in self.arr_log if not a["initial"]
                                                 and a["t_enter"] <= t1),
            "n_initial": sum(1 for a in self.arr_log if a["initial"]), "backlog_end": backlog,
            "n_blocked": len(blocked), "block_delay": [a["t_enter"] - a["t_sched"] for a in blocked],
            "finished": len(fin), "sorted": len(srt),
            "sorted_by": {nm: sum(1 for d in srt if d["where"] == nm) for nm in ("binA", "binB")},
            "output": len(done), "wip_end": len(a_in) - len(done),
            "fin_times": [d["t"] - t0 for d in fin],
            "fin_interval": float(np.mean(np.diff([d["t"] for d in fin]))) if len(fin) > 2 else None,
            "flow": flow, "flow_mean": {c: (float(np.mean(v)) if v else None) for c, v in flow.items()},
            "little": {"L": L, "lam": lam, "W": float(np.mean(W_done)) if W_done else None,
                       "lamW": lam * float(np.mean(W_done)) if W_done else None,
                       "area": area, "area_events": area_ev},
            "n_cycles": len(cdone), "machine_busy": busy, "machine_util": busy / T,
            "cycle_interval": float(np.mean(np.diff(cdone))) if len(cdone) > 2 else None,
            "cycle_done": [t - t0 for t in cdone],
            "skill_time": {k: float(sum(v)) for k, v in t_sk.items()},
            "skill_n": {k: len(v) for k, v in t_sk.items()},
            "skill_mean_ok": {k: (float(np.mean(v)) if v else None) for k, v in ok_sk.items()},
            "skill_fail": {k: sum(1 for r in sk if r["action"] == k and not r["ok"])
                           for k in ("load", "unload", "sort", "refill")},
            "arm_util": float(sum(v for k, v in ((k, sum(x)) for k, x in t_sk.items()) if k != "wait")) / T,
            "t_interlock": self.t_interlock,
            "exchanges": self.exchanges,
            "n_exchange": {w: sum(1 for e in self.exchanges if e["what"] == w and e["t_start"] <= t1)
                           for w in ("binA", "binB", "pallet")},
            "pallet": pal,
            "pallet_err_xy_max": max((p["err_xy_mm"] for p in pal), default=None),
            "pallet_tilt_max": max((p["tilt_deg"] for p in pal), default=None),
            "torque_util": max((r.get("torque_ratio", 0.0) for r in mv), default=0.0),
            "alarms": self.alarms, "operator": self.operator, "recoveries": self.recoveries,
            "pick_release": self.pick_release,
            "pretouch_stops": sum(1 for r in self.pretouch_log if r["stopped"]),
            "bans": self.ban_log,
            "deadlocks": self.dl_log,
            "pretouch_cmin_mm": min((r["c_min_mm"] for r in self.pretouch_log), default=None),
            "errors": [m.get("error") for m in self.motion_log if m.get("error")],
            "n_ticks": len(self.trace.ticks) if self.trace is not None else 0,
            "series": self.series,
            "cam_ms": float(np.mean(self.cam_ms)) if self.cam_ms else None,
            "n_cam": len(self.cam_ms),
        }


# ---------------------------------------------------------------------- 行為樹
def build_shift_tree(cell: ShiftCell) -> bt.Node:
    """T208a 優先序（下料 > 上料 > 加工中「放得進」的補料/分類）＋班次修改：
    下料須棧板可放（換板中機台等待）；分類只列料箱可放者（`observe` 已濾）；
    無事可做 → 等待（來料/機台），不升級。"""
    C, Seq, Fb = bt.Condition, bt.Sequence, bt.Fallback

    def A(name, fn):
        return bt.Action(name, fn, progress=True)

    def first_fit(kind, key):
        def f(bb):
            for d in bb[key]:
                if cell._grasp_psi(d) is None:
                    continue
                if cell.fits(bb, kind, d):
                    bb[f"pick_{kind}"] = d
                    return True
            return False
        return f

    machine_busy = C("machine_busy", lambda bb: bb["machine"] in ("BUSY", "STARTING"))
    return Fb("shift", [
        C("shift_over", cell.all_done),
        Seq("tend_unload", [C("machine_done", lambda bb: bb["machine"] == "DONE"),
                            C("pallet_ready", lambda bb: bb["pallet_ready"]),
                            A("do_unload", cell.sk_unload)]),
        Seq("tend_load", [C("machine_empty", lambda bb: bb["machine"] == "EMPTY"),
                          C("raw_available", cell.raw_available),
                          A("do_load", cell.sk_load)]),
        Fb("side_work", [
            Seq("refill", [machine_busy,
                           C("tray_has_free", lambda bb: not all(bb["tray"])),
                           C("refill_fits", first_fit("refill", "bench_red")),
                           A("do_refill", lambda bb: cell.sk_refill(bb, bb["pick_refill"]))]),
            Seq("sort", [C("sort_fits", first_fit("sort", "sortable")),
                         A("do_sort", lambda bb: cell.sk_sort(bb, bb["pick_sort"]))]),
        ]),
        A("do_wait", cell.sk_wait),
    ])


def run_shift(cfg: ShiftConfig, **kw) -> dict:
    c = ShiftCell(scfg=cfg, **kw)
    try:
        return c.run()
    finally:
        c.close()


__all__ = ["ShiftCell", "ShiftConfig", "arrival_schedule", "build_shift_tree", "pallet_slot", "run_shift",
           "throughput_model"]
