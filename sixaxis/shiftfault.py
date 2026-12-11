"""T305b 隨機故障班次與 KPI：在 T305a 班次工作站上以時間觸發注入 T208d 工作站故障，加入人員介入（MTTR）模型。

1. 故障到達（`fault_schedule`）：齊次 Poisson 過程，速率 λ_f [次/小時]；種類依 `FAULT_MIX` i.i.d.
   * 共同亂數：亂數 `default_rng([seed, 3051])` 依序抽「單位速率指數間隔 E_k、種類」，
     到達時刻 t_k = (Σ E)/λ_f，所以不同 λ_f 的班次共用同一種類序列（高故障率＝同一序列在時間上壓縮），
     第 i 個故障的持續時間/位移量沿用 T208d 的 `[seed, 301, i]`，與 λ_f 無關。
   * 時間觸發（`ShiftFaultInjector._due`）：故障在 t_k「到達」後於**下一個適用事件**發作——
     no_close：下一次閉合指令；no_open：下一次「由閉合轉張開」且指實際閉合（編碼器行程 > 2 mm）的張開指令
     （夾爪已張開時重下張開指令無物理效果，不算發作）；drop：下一次抬升（T208d 判據）；
     move：下一次最後下降段（T208d 判據）。
     未發作的故障保留到下一個適用事件（班末仍未發作者記為未發作）。
   * 輸送帶推移（`ShiftFaultInjector._displace`；T208d 的取料區推移不適用：以取料區 ZONE 判界、
     輸送帶上永遠「界外」）：方向 φ 起每 30° 試一次（12 個方向），候選落點須在帶寬內
     （俯視 AABB 離護欄 ≥ 2 mm、x 在帶起點與擋料板之間）
     且與其他零件的俯視 AABB 間隙 ≥ `MOVE_GAP`（12 mm：T305a 實測 3–6 mm 時相機透視使相鄰件連成一塊、20 mm 時
     70 mm 高物件側面投影 ≤ 9 mm；F003 seed 51 的剩餘失敗即零間隙合併）；
     全部不合格則本次不發作、等下一次下降段。
2. 人員介入（`OperatorModel`，可用度工程的 MTTR＝反應時間＋修復時間；Ebeling,
   *An Introduction to Reliability and Maintainability Engineering*, 2nd ed., ch. 9–10：
   A = MTBF/(MTBF + MTTR)、停機時間可加）：
   * 任何人員呼叫（T208d 升級：gripper_fault / part_jammed / part_lost / pick_failed / no_feasible_action）
     → 下一次 tick 的最高優先分支 `do_intervene`：手臂保護停止（設定點＝目前姿態）、經過
     D = t_response + Σ t_fix(原因) 的模擬時間（輸送帶照常來料/累積、機台完成目前循環後等待），
     之後依原因處置：重置夾爪（結束永久故障、移除指間零件）、移除偏離正常位置的零件（遺失/倒下/落帶/累計取料失敗達上限的件，
     以真值判定＝人員目視）、解除機台封鎖；最後手臂自行退到門外等待點（機台內先升到門洞高度）。
   * t_response、t_fix 為**假設值**（無工廠實測），停機時間對其為線性，報告以損失模型換算其他 MTTR。
3. KPI（`fault_metrics`，班次窗 [t0, t0 + T]）：T305a 指標＋故障（排程/發作/種類/參數）、警報、恢復、人員介入
   （次數、原因、停機時間）、可用率 A = 1 − Σ停機/T、報廢（人員移除）件數、換箱/換板時的料箱內容稽核
   （真值類別 vs 料箱）、班末稽核（每個到達零件的最終狀態）。故障歸因、自動恢復率、產出損失分解在報告腳本
   `scripts/t305b_report.py` 計算。
4. 損失模型（`loss_model`）：機台為瓶頸（飽和）時，一次停機 D 若開始時機台加工中、剩餘 r，
   機台在 r 後才開始等待，瓶頸損失時間 ≈ max(0, D − r)（停機前可先做完的加工不損失）；
   預測成品損失 ΔN ≈ Σ max(0, D_i − r_i)/T_c
   （T_c：標稱機台週期；約束理論：瓶頸損失的時間＝系統損失的產出，Goldratt & Cox《The Goal》）。
   自動恢復（重閉合/等張開/重抓/再定位）的耗時另以「受影響技能耗時 − 標稱同技能平均」估計。

無故障（λ_f = 0）時不安裝任何 hook，介入分支條件恆不成立：與 T305a `ShiftCell` 逐位元相同（測試驗證）。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import pybullet as pb

from . import bt
from . import scene as S
from .deadlock import DL_ESC, T_STALE, point_poly_dist
from .guard import CellFault, CellFaultInjector
from .shift import BELT_ROI, BELT_YC, PALLET_C, PALLET_HALF, ShiftCell, build_shift_tree
from .sorting import CLASSES, Z_CLEAR
from .taskcell import where
from .tending import P_OUT, Z_ENTRY

# 種類權重（每次故障到達的種類分佈）：暫態夾爪故障為主，永久閉合故障 10 %
FAULT_MIX = (("no_close_tr", 0.25), ("no_close_perm", 0.10), ("no_open_tr", 0.25), ("drop", 0.20),
             ("move", 0.20))
BASE_KIND = {"no_close_tr": ("no_close", False), "no_close_perm": ("no_close", True),
             "no_open_tr": ("no_open", False), "drop": ("drop", False), "move": ("move", False)}
MOVE_GAP = 0.012  # 推移落點與其他零件俯視 AABB 的最小間隙 [m]（相機可分辨）
MOVE_DIRS = 12
RAIL_MARGIN = 0.002
TILT_STRAY = 20.0  # 帶上零件傾斜超過此角度 [deg] → 人員視為異常件移除


@dataclass
class ShiftFault(CellFault):
    """時間觸發的工作站故障：t_on＝到達時刻（班次起點起算）。"""

    t_on: float = 0.0
    label: str = ""


def fault_schedule(seed: int, T: float, rate_h: float, mix=FAULT_MIX) -> list[dict]:
    """Poisson 故障到達（速率 rate_h 次/小時）。共同亂數：每個到達依序抽 (E_k ~ Exp(1), 種類)，t_k = ΣE/λ。"""
    if rate_h <= 0:
        return []
    rng = np.random.default_rng([seed, 3051])
    names = [n for n, _ in mix]
    p = np.array([w for _, w in mix], float)
    p /= p.sum()
    lam = rate_h / 3600.0
    u, out = 0.0, []
    while True:
        u += float(rng.exponential(1.0))
        kind = names[int(rng.choice(len(names), p=p))]
        t = u / lam
        if t >= T:
            break
        out.append({"t": t, "kind": kind})
    return out


def schedule_faults(sched: list[dict]) -> tuple:
    out = []
    for a in sched:
        base, perm = BASE_KIND[a["kind"]]
        out.append(ShiftFault(base, nth=1, perm=perm, t_on=float(a["t"]), label=a["kind"]))
    return tuple(out)


# ---------------------------------------------------------------------- 注入器
class ShiftFaultInjector(CellFaultInjector):
    """時間觸發＋輸送帶推移。`t_base`＝班次起點（ShiftCell 建構完成後設定；之前不觸發）。"""

    def __init__(self, cell, faults=(), seed: int = 0):
        self.t_base = math.inf
        self.move_skips = 0
        super().__init__(cell, faults, seed)

    def _due(self, s, n, prev=None) -> bool:
        t_on = getattr(s.spec, "t_on", None)
        if t_on is None:
            return super()._due(s, n, prev)
        if self.cell.t < self.t_base + t_on - 1e-9:
            return False
        # no_open：只在指實際閉合（指編碼器行程 > s_open）時的張開指令發作——夾爪已張開時（例如閉合指令被
        # no_close 忽略後守護者重下張開）張開指令沒有物理效果
        if s.spec.kind == "no_open" and (prev != "close" or self.cell.stroke() <= self.cell.gcfg.s_open):
            return False
        # 同類故障一次只發作一個（先到先發作；後到者等下一個事件）
        return not any(o is not s and o.spec.kind == s.spec.kind and o.active for o in self.states) and \
            s is next(o for o in self.states if o.spec.kind == s.spec.kind and not o.fired
                      and self.cell.t >= self.t_base + getattr(o.spec, "t_on", 0.0) - 1e-9)

    def _check_approach(self):
        if self.last_cmd[0] != "open" or not any(s.spec.kind == "move" and not s.fired for s in self.states):
            return
        c = self.cell
        cid = c.s.cid
        tcp = c.s.g.tcp_pos()
        from .gripper import PAD_L
        from .guard import CLEAR_HI, CLEAR_LO, LEAVE, NEAR_R
        pad_lo = tcp[2] - PAD_L / 2
        hit = None
        for it in self._bench_live():
            p = pb.getBasePositionAndOrientation(it.body, physicsClientId=cid)[0]
            top = p[2] + CLASSES[it.cls].spec.height / 2
            if self._appr_body == it.body and pad_lo > top + LEAVE:
                self._appr_body = None
            near = np.hypot(tcp[0] - p[0], tcp[1] - p[1]) < NEAR_R
            if near and top + CLEAR_LO <= pad_lo <= top + CLEAR_HI:
                hit = it
        if hit is None or hit.body == self._appr_body:
            return
        self._appr_body = hit.body
        self.n["approach"] += 1
        for s in self.states:
            if s.spec.kind == "move" and not s.fired and self._due(s, self.n["approach"]):
                info = self._displace(hit, s)
                if info is None:  # 帶上沒有合格落點：本次不發作
                    self.move_skips += 1
                    break
                self._fire(s, approach=self.n["approach"], cls=hit.cls)
                s.info.update(info)
                s.active = False
                s.t_end = self.cell.t
                break

    def _displace(self, it, s) -> dict | None:
        c = self.cell
        cid = c.s.cid
        pos, quat = pb.getBasePositionAndOrientation(it.body, physicsClientId=cid)
        lo, hi = pb.getAABB(it.body, physicsClientId=cid)
        hx, hy = (hi[0] - lo[0]) / 2, (hi[1] - lo[1]) / 2
        ox, oy = (lo[0] + hi[0]) / 2 - pos[0], (lo[1] + hi[1]) / 2 - pos[1]
        others = [pb.getAABB(b, physicsClientId=cid) for b in c.s.wc.parts if b != it.body]
        d = float(s.level)
        for j in range(MOVE_DIRS):
            ph = s.phi + j * 2 * np.pi / MOVE_DIRS
            x, y = pos[0] + d * np.cos(ph), pos[1] + d * np.sin(ph)
            x0, x1, y0, y1 = x + ox - hx, x + ox + hx, y + oy - hy, y + oy + hy
            if not (S.BELT_X0 + 0.01 <= x0 and x1 <= S.STOP_X - RAIL_MARGIN
                    and S.BELT_Y0 + RAIL_MARGIN <= y0 and y1 <= S.BELT_Y1 - RAIL_MARGIN):
                continue
            gmin = np.inf
            for lo2, hi2 in others:
                dx = max(lo2[0] - x1, x0 - hi2[0], 0.0)
                dy = max(lo2[1] - y1, y0 - hi2[1], 0.0)
                gmin = min(gmin, float(np.hypot(dx, dy)))
            if gmin < MOVE_GAP:
                continue
            pb.resetBasePositionAndOrientation(it.body, [float(x), float(y), pos[2]], quat,
                                              physicsClientId=cid)
            pb.resetBaseVelocity(it.body, [0, 0, 0], [0, 0, 0], physicsClientId=cid)
            return {"d": d, "phi": float(ph), "from": [float(v) for v in pos[:2]], "to": [float(x), float(y)],
                    "gap_min_mm": float(gmin * 1e3) if np.isfinite(gmin) else None, "dir_try": j}
        return None

    def stats(self) -> list[dict]:
        out = super().stats()
        for o, s in zip(out, self.states, strict=True):
            o.update(t_on=getattr(s.spec, "t_on", None), label=getattr(s.spec, "label", ""))
        return out


# ---------------------------------------------------------------------- 人員模型
@dataclass
class OperatorModel:
    """MTTR = t_response + Σ t_fix(原因)。假設值（無實測依據）：反應 60 s；夾爪重置/更換 120 s、
    取出卡件 60 s、取回遺失/倒下件 30 s、移除累計取料失敗件 30 s、清空並解除機台封鎖 60 s。"""

    t_response: float = 60.0
    t_fix: dict = field(default_factory=lambda: {"gripper_fault": 120.0, "part_jammed": 60.0,
                                                 "part_lost": 30.0, "pick_failed": 30.0,
                                                 "machine_blocked": 60.0})
    t_fix_default: float = 30.0

    def duration(self, causes: list[str]) -> float:
        return self.t_response + sum(self.t_fix.get(c, self.t_fix_default) for c in causes)


@dataclass
class FaultConfig:
    rate_h: float = 0.0  # 故障到達率 [次/小時]
    mix: tuple = FAULT_MIX
    operator: OperatorModel = field(default_factory=OperatorModel)


# ---------------------------------------------------------------------- 班次工作站
@dataclass
class ShiftFaultCell(ShiftCell):
    fcfg: FaultConfig = field(default_factory=FaultConfig)
    injector_cls = ShiftFaultInjector

    def __post_init__(self):
        sc = self.scfg
        self.fault_sched = fault_schedule(sc.seed, sc.T_shift, self.fcfg.rate_h, self.fcfg.mix)
        self.inject = schedule_faults(self.fault_sched)
        super().__post_init__()
        self.inj.t_base = self.t0
        # 存活物件登錄表 body → (BenchItem | None, Part | None)：班次中物件被移除
        # （換箱/換板/人員移除/加工換成品）後 PyBullet 會重用 body id，
        # 以 id 在 items/parts 清單中找第一個相符者可能找到早已移除的舊物件
        self._live: dict = {}
        for it in self.items:
            self._live[it.body] = (it, it.part)
        for p in self.parts:
            if p.body not in self._live:
                self._live[p.body] = (None, p)
        self.interventions: list[dict] = []
        self.audit: list[dict] = []
        self.removed: list[dict] = []
        self._op_seen = 0

    # ------------------------------------------------------------ 存活物件登錄
    def _spawn(self, a: dict):
        super()._spawn(a)
        it = self.items[-1]
        self._live[it.body] = (it, it.part)

    def _swap(self, m):
        p = self.vise_part
        old = p.body if p is not None else None
        super()._swap(m)
        if p is not None:
            self._live.pop(old, None)
            self._live[p.body] = (None, p)

    def _despawn(self, b: int):
        super()._despawn(b)
        if hasattr(self, "_live"):
            self._live.pop(b, None)

    def _owners(self, body):
        return self._live.get(body, (None, None))

    # ------------------------------------------------------------ 換箱稽核（料箱內容：真值類別 vs 料箱）
    def _service(self):
        t = self.t
        for nm in self.bin_used:
            if self.bin_swap[nm] is not None and t >= self.bin_swap[nm] - 1e-9:
                for b in self.bin_bodies[nm]:
                    self.audit.append(self._audit_body(b, nm))
        if self.pallet_swap is not None and t >= self.pallet_swap - 1e-9:
            for b in self.pallet_bodies:
                self.audit.append(self._audit_body(b, "pallet"))
        super()._service()

    def _cls_of(self, b: int) -> str | None:
        it, part = self._owners(b)
        if it is not None:
            return it.cls
        return "red" if part is not None else None

    def _audit_body(self, b: int, expect: str) -> dict:
        pos, quat = pb.getBasePositionAndOrientation(b, physicsClientId=self.s.cid)
        cls = self._cls_of(b)
        loc = where(pos)
        if expect == "pallet":
            ok = cls == "red" and abs(pos[0] - PALLET_C[0]) < PALLET_HALF[0] \
                and abs(pos[1] - PALLET_C[1]) < PALLET_HALF[1]
        else:
            ok = loc == expect and cls is not None and self.dest_of(cls) == expect
        return {"t": self.t - self.t0, "body": b, "cls": cls, "expect": expect, "where": loc, "ok": bool(ok)}

    # ------------------------------------------------------------ 人員介入
    def _pending(self, bb) -> bool:
        if self.t - self.t0 >= self.scfg.T_shift - 1e-9:
            return False
        return len(self.operator) > self._op_seen or self.gripper_fault is not None

    def _tilt(self, b: int) -> float:
        quat = pb.getBasePositionAndOrientation(b, physicsClientId=self.s.cid)[1]
        R = np.array(pb.getMatrixFromQuaternion(quat)).reshape(3, 3)
        return float(np.degrees(np.arccos(np.clip(R[2, 2], -1, 1))))

    def _expected_bodies(self) -> set:
        """正常位置的零件（人員不動）：料箱/棧板內、料盤格中、虎鉗中（手臂側記憶）。"""
        keep = {b for v in self.bin_bodies.values() for b in v} | set(self.pallet_bodies)
        for p in self.parts:
            if p.pocket is not None and p.pocket >= 0:
                keep.add(p.body)
        if self.vise_part is not None:
            keep.add(self.vise_part.body)
        return keep

    def _stray(self, b: int) -> str | None:
        """人員目視（真值）：零件不在正常位置的原因；None＝正常。"""
        it, part = self._owners(b)
        if getattr(it, "lost", False) or getattr(part, "lost", False):
            return "lost"
        if it is not None and not it.done and it.fails >= self.ccfg.max_fail:
            return "pick_failed"
        if part is not None and part.pocket == -2:
            return "lost"
        pos = pb.getBasePositionAndOrientation(b, physicsClientId=self.s.cid)[0]
        loc = where(pos)
        if loc == "belt":
            return "tilted" if self._tilt(b) > TILT_STRAY else None
        if loc in ("tray", "machine"):
            return None if b in self._expected_bodies() else "misplaced"
        return loc  # bench / floor / other / binA / binB（未登記）

    def _remove(self, b: int, why: str):
        it, part = self._owners(b)
        cls = self._cls_of(b)
        pos = pb.getBasePositionAndOrientation(b, physicsClientId=self.s.cid)[0]
        arr = getattr(it, "arr", None) if it is not None else getattr(part, "arr", None)
        if it is not None:
            it.done, it.lost = True, True
        if part is not None:
            part.lost = True
            part.pocket = -2
            if self.vise_part is part:
                self.vise_part = None
            if self.m.part == b:
                self.m.part = None
        self._despawn(b)
        if arr is not None and not any(d["i"] == arr for d in self.done_log):
            self._complete(arr, "scrap")
        self.removed.append({"t": self.t - self.t0, "body": b, "cls": cls, "why": why,
                             "where": where(pos), "pos": [float(v) for v in pos]})

    def _clear_blocker(self, call: dict, keep: set):
        """F004 `pretouch_blocked`：人員目視（真值）移除命中點所在的其他零件
        （俯視 AABB ± 3 mm 含任一命中點）；找不到（命中的就是目標本身）→ 移除目標件。"""
        cid = self.s.cid
        tgt = call.get("body")
        pts = call.get("pts") or []
        hit = []
        for b in list(self.s.wc.parts):
            if b == tgt or b in keep:
                continue
            lo, hi = pb.getAABB(b, physicsClientId=cid)
            if any(lo[0] - 0.003 <= p[0] <= hi[0] + 0.003 and lo[1] - 0.003 <= p[1] <= hi[1] + 0.003
                   and p[2] <= hi[2] + 0.01 for p in pts):
                hit.append(b)
        for b in hit:
            self._remove(b, "pretouch_obstacle")
        if not hit and tgt in self.s.wc.parts:
            self._remove(tgt, "pretouch_blocked")

    def _clear_deadlock(self, call: dict, keep: set):
        """F007 `grasp_deadlock`：人員移走呼叫中建議的那一件（`deadlock.suggest_removal`：釋放最多死結件者）。
        建議件有對應物件（body）且仍在場 → 移走它；否則（不一致偵測/未知障礙）以真值找俯視位置落在
        建議偵測輪廓 ± 3 mm 內的零件。"""
        rm = call.get("remove") or {}
        tgt = rm.get("body")
        parts = list(self.s.wc.parts)
        if tgt is not None and tgt in parts and tgt not in keep:
            self._remove(tgt, "grasp_deadlock")
            return
        poly = np.asarray(rm.get("poly") or [], float)
        if len(poly) < 3:
            return
        for b in parts:
            if b in keep:
                continue
            p = pb.getBasePositionAndOrientation(b, physicsClientId=self.s.cid)[0]
            if point_poly_dist(poly, p) <= 0.003:
                self._remove(b, "grasp_deadlock")
                return

    def _in_gripper(self) -> list[int]:
        g = self.s.g
        parts = set(self.s.wc.parts)
        out = set()
        for lk in g.fingers:
            for cp in pb.getContactPoints(bodyA=g.id, linkIndexA=lk, physicsClientId=self.s.cid):
                if cp[2] in parts and cp[9] > 0.5:
                    out.add(cp[2])
        if self.held is not None and self.held.body in parts:
            out.add(self.held.body)
        return sorted(out)

    def _wait_chunked(self, T: float):
        """長時間等待：每 1 s 清空逐步紀錄（班次不保留，記憶體）。"""
        n = int(round(T / self.s.dt))
        k = int(round(1.0 / self.s.dt))
        while n > 0:
            self.s.step(min(k, n))
            n -= k
            self.s.rec = {key: [] for key in self.s.rec}

    def sk_intervene(self, bb) -> bt.Status:
        s = self.s
        calls = self.operator[self._op_seen:]
        self._op_seen = len(self.operator)
        t_start = self.t
        q = s.sim.get_state()[0]
        s._hold(q)  # 保護停止
        self._hold_s = None
        st, t_rem = self.machine_state()
        causes = [c["why"] for c in calls]
        if self.gripper_fault is not None and "gripper_fault" not in causes and "part_jammed" not in causes:
            causes.append("gripper_fault")
        if self.blocked:
            causes.append("machine_blocked")
        D = self.fcfg.operator.duration(causes)
        tcp0 = [float(v) for v in self.tcp()]
        self._wait_chunked(D)
        # --- 處置（人員）
        rec = {"t0": t_start - self.t0, "D": D, "causes": causes, "calls": [dict(c) for c in calls],
               "machine": st, "t_rem": t_rem, "tcp": tcp0, "gripper_fault": self.gripper_fault,
               "removed": [], "unblocked": False}
        self._operator_fix(calls, causes, rec)
        self._wait_chunked(0.3)
        rec["t_op_done"] = self.t - self.t0
        # --- 手臂自行退到門外等待點（機台內先升到門洞高度）
        self._operator_retreat(rec)
        self._after_intervention()
        rec["t1"] = self.t - self.t0
        self.interventions.append(rec)
        self._record("intervene", t_start, True, causes=",".join(causes))
        return bt.Status.RUNNING

    def _operator_fix(self, calls: list, causes: list, rec: dict):
        """人員處置（T305b `sk_intervene` 的處置段；T306b 在人員作業停留結束時呼叫）：
        夾爪故障/卡件 → 移除指間零件、結束作用中故障、重置夾爪；依呼叫原因移除障礙/死結建議件；
        移除偏離正常位置的零件（真值＝人員目視）；解除機台封鎖。"""
        s = self.s
        n_rm0 = len(self.removed)
        if self.gripper_fault is not None or "part_jammed" in causes:
            for b in self._in_gripper():
                self._remove(b, "in_gripper")
            for fs in self.inj.states:
                if fs.active:
                    fs.active = False
                    fs.t_end = self.t
                    fs.info["cleared_by"] = "operator"
            g = s.g
            type(g).open(g)  # 直接驅動（不經注入器/守護者 hook）
            self.gripper_fault = None
            rec["gripper_reset"] = True
        self.ex.holding = False
        self.held = None
        self.cc.detach()
        keep = self._expected_bodies() | set(self._in_gripper())
        for c in calls:  # F004：預觸排除升級 → 人員依中止位置/命中點找出相機未分辨的障礙件並移除
            if c["why"] == "pretouch_blocked":
                self._clear_blocker(c, keep)
            elif c["why"] == "grasp_deadlock":  # F007
                self._clear_deadlock(c, keep)
        for b in list(s.wc.parts):
            if b in keep:
                continue
            why = self._stray(b)
            if why is not None:
                self._remove(b, why)
        if self.blocked:
            self.blocked = False
            m = self.m
            if m.part is not None and (self.vise_part is None or m.part != self.vise_part.body):
                m.part = None
            rec["unblocked"] = True
        self._missing_ack = {}
        rec["removed"] = self.removed[n_rm0:]

    def _operator_retreat(self, rec: dict):
        """手臂自行退到門外等待點（機台內先升到門洞高度）。"""
        tcp = self.tcp()
        self.ex.t = self.t
        try:
            if tcp[1] < -0.37:
                self.lin((float(tcp[0]), float(tcp[1]), Z_ENTRY), "op_up")
                self.lin(P_OUT, "op_exit")
            else:
                self.lin((float(tcp[0]), float(tcp[1]), max(float(tcp[2]), Z_CLEAR)), "op_up")
                self.to_door()
        except Exception as e:  # noqa: BLE001 — 退離失敗只記錄（下一個技能自行規劃）
            rec["retreat_error"] = repr(e)

    def _after_intervention(self):
        self.ex.t = self.t
        self.cc.set_movable([])
        self._dirty = True
        # QA 2026-12-10：已升級但介入後仍可能在 R 的死結件 → 自介入結束重新計時（`ShiftCell._check_deadlock`）
        for it in self.items:
            if getattr(it, "dl_escalated", False) and getattr(it, "dl_since", None) is not None:
                it.dl_rearm = self.t

    # ------------------------------------------------------------ 執行
    def run(self) -> dict:
        bb: dict = {}
        inner = build_shift_tree(self)
        root = bt.Fallback("shift_root", [
            bt.Sequence("intervene", [bt.Condition("operator_called", self._pending),
                                      bt.Action("do_intervene", self.sk_intervene)]),
            bt.Sequence("guarded_root", [
                bt.Condition("gripper_ok", lambda b: self.gripper_fault is None),
                bt.Fallback("work_or_escalate", [inner, bt.Action("do_escalate", self._no_action)])])])
        st, tr = bt.run_tree(root, bb, lambda: self.t, max_ticks=200000, before_tick=self.observe,
                             t_limit=self.ccfg.t_limit)
        self.trace = tr
        self.t_done = self.t
        self.tree_status = st.value
        return self.fault_metrics()

    def final_audit(self) -> dict:
        """班末每個仍在場上的零件：正常（帶上直立/料盤/虎鉗/料箱/棧板/手中）或異常（未經人員處置）。"""
        keep = self._expected_bodies()
        held = set(self._in_gripper())
        out = {"normal": 0, "abnormal": []}
        for b in self.s.wc.parts:
            if b in keep or b in held:
                out["normal"] += 1
                continue
            why = self._stray(b)
            if why is None and self.scfg.deadlock_fix:
                why = self._stuck(b)
            if why is None:
                out["normal"] += 1
            else:
                pos = pb.getBasePositionAndOrientation(b, physicsClientId=self.s.cid)[0]
                out["abnormal"].append({"body": b, "cls": self._cls_of(b), "why": why,
                                        "pos": [float(v) for v in pos]})
        return out

    def _stuck(self, b: int) -> str | None:
        """F007 班末稽核：帶上直立零件的滯留——死結件（R 成員連續 > DL_ESC、尚未被處置）或
        在末端相機 ROI 內靜止 > T_STALE 卻沒有任何一致偵測對應（相機看不見/不一致，機器人不會去取）。"""
        pos = pb.getBasePositionAndOrientation(b, physicsClientId=self.s.cid)[0]
        if where(pos) != "belt":
            return None
        it, _ = self._owners(b)
        since = getattr(it, "dl_since", None) if it is not None else None
        if since is not None and self.t - since > DL_ESC:
            return "deadlock"
        a = self._dwell.get(b)
        lo = pb.getAABB(b, physicsClientId=self.s.cid)[0]
        if a is None or self.t - a[1] <= T_STALE or lo[0] < BELT_ROI[0] + 0.003:
            return None
        seen = set(self._assoc_last.values())
        if it is not None and id(it) in seen:
            return None
        return "hidden"

    def fault_metrics(self) -> dict:
        m = self.shift_metrics()
        t0, T = self.t0, self.scfg.T_shift
        down, down_op, n_iv = window_downtime(self.interventions, t0, T)
        fin_audit = self.final_audit()
        for b in list(self.bin_bodies["binA"]) + list(self.bin_bodies["binB"]):
            nm = "binA" if b in self.bin_bodies["binA"] else "binB"
            self.audit.append(self._audit_body(b, nm))
        for b in self.pallet_bodies:
            self.audit.append(self._audit_body(b, "pallet"))
        m.update(
            rate_h=self.fcfg.rate_h, fault_sched=self.fault_sched, faults=self.inj.stats(),
            fault_counts=dict(self.inj.n),
            move_skips=getattr(self.inj, "move_skips", 0),
            interventions=self.interventions,
            n_interventions=n_iv,
            downtime=down, downtime_operator=down_op, availability=1.0 - down / T,
            scrapped=sum(1 for d in self.done_log if d["where"] == "scrap" and d["t"] <= t0 + T + 1e-9),
            removed=self.removed, audit=self.audit, audit_bad=[a for a in self.audit if not a["ok"]],
            final_audit=fin_audit, gripper_fault_end=self.gripper_fault, blocked_end=self.blocked,
            m_events=[dict(e) for e in self.m.events],
            skill_log=[{k: v for k, v in r.items() if isinstance(v, (int, float, str, bool, type(None)))}
                       for r in self.skill_log],
            t0=t0, operator_model={"t_response": self.fcfg.operator.t_response,
                                   "t_fix": dict(self.fcfg.operator.t_fix)},
        )
        return m


# ---------------------------------------------------------------------- 班次窗停機
def window_downtime(interventions: list[dict], t0: float, T: float) -> tuple[float, float, int]:
    """班次窗 [t0, t0 + T] 內的（停機總和、人員等待部分 D 的總和、介入次數）。
    介入紀錄的 t0/t1 是模擬絕對時間，跨過班末者截到 t0 + T（與 `shift_metrics` 的時窗相同；
    QA 2026-12-09 前誤截在絕對時間 T，差 t0 = 0.6 s）。"""
    t_end = t0 + T
    ivs = [r for r in interventions if r["t0"] < t_end]
    down = sum(max(0.0, min(r["t1"], t_end) - r["t0"]) for r in ivs)
    down_op = sum(max(0.0, min(r["t0"] + r["D"], t_end) - r["t0"]) for r in ivs)
    return down, down_op, len(ivs)


# ---------------------------------------------------------------------- 損失模型
def loss_model(interventions: list[dict], T_c: float, T: float, t0: float = 0.0) -> dict:
    """瓶頸時間損失：每次停機 D_i 開始時機台加工中（剩餘 r_i）→ 損失 max(0, D_i − r_i)，否則 D_i；
    （只計班次窗 [t0, t0 + T] 內部分；介入紀錄為模擬絕對時間，t0 為班次起點）。
    預測成品損失 ΔN = Σ 損失 / T_c。"""
    lost = 0.0
    per = []
    t_end = t0 + T
    for r in interventions:
        if r["t0"] >= t_end:
            continue
        D = min(r["t1"], t_end) - r["t0"]
        slack = r["t_rem"] if r["machine"] in ("BUSY", "STARTING") else 0.0
        x = max(0.0, D - slack)
        per.append(x)
        lost += x
    return {"t_lost": lost, "per": per, "dN_pred": lost / T_c}


def belt_cell(placements, T_shift: float = 300.0, T_m: float = 600.0, seed: int = 0, cell_cls=None,
              cell_kw: dict | None = None, **scfg_kw) -> ShiftFaultCell:
    """F007 受控試驗台：班次工作站（`ShiftFaultCell`，λ_f = 0、人員介入照常）清空到達排程，
    零件以指定俯視位姿 (cls, (x, y), yaw) 直接擺在輸送帶上（底面離帶面 1 mm，之後由模擬落下靜置）。
    預設 T_m = 600 s：機台在試驗期間一直加工（不會因料盤用完去取帶上胚料），只留分類/補料/等待。"""
    from .shift import ShiftConfig

    cls = ShiftFaultCell if cell_cls is None else cell_cls  # T306b：`CobotShiftCell`（cell_kw＝crew 等）
    c = cls(scfg=ShiftConfig(seed=seed, T_shift=T_shift, T_m=T_m, **scfg_kw), fcfg=FaultConfig(),
            **(cell_kw or {}))
    c.schedule = []
    for cls, xy, yaw in placements:
        c._spawn({"t": 0.0, "cls": cls, "dy": 0.0, "yaw": float(yaw)})
        it = c.items[-1]
        z = S.BENCH_TOP + CLASSES[cls].spec.height / 2 + 1e-3
        pb.resetBasePositionAndOrientation(it.body, [float(xy[0]), float(xy[1]), z],
                                           [0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2)],
                                           physicsClientId=c.s.cid)
        it.xy0 = (float(xy[0]), float(xy[1]))
    return c


def run_fault_shift(scfg, fcfg: FaultConfig, **kw) -> dict:
    c = ShiftFaultCell(scfg=scfg, fcfg=fcfg, **kw)
    try:
        return c.run()
    finally:
        c.close()


__all__ = ["BELT_YC", "FAULT_MIX", "FaultConfig", "OperatorModel", "ShiftFault", "ShiftFaultCell",
           "ShiftFaultInjector", "belt_cell", "fault_schedule", "loss_model", "run_fault_shift",
           "schedule_faults", "window_downtime"]
