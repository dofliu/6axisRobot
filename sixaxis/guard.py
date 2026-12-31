"""T208d 主動判斷整合：T208a 行為樹工作站 ＋ T208b 式感測器監控 ＋ T208c 式恢復 ＋ T301 式故障注入。

T208a（`taskcell.TaskCell`）在「全部正常」的前提下由觀測決定任務順序；T208b/T208c 在單一取放環境（`PlaceEnv`）
示範了偵測與恢復。本模組把三者接到**同一個工作站**：

1. 故障注入（`CellFaultInjector`，對應 T301 的 gripper/no_close、gripper/no_open、gripper/drop、move）：
   * no_close：第 n 次夾爪閉合指令起，閉合被忽略 D 秒（D 有限＝暫態；`perm=True`＝永久，代表驅動器故障）。
   * no_open：第 n 次張開指令起，張開被忽略 D 秒（卡爪）。
   * drop：第 n 次「抬升」（兩指接觸、夾爪閉合、物件比閉合當下高 ≥ 2 cm）後延遲 δ ∈ [0, 0.2] s 夾爪失電張開，
     失電 1 s 內閉合無效（T301 drop）。
   * move：第 n 次「最後下降段」（夾爪張開、TCP 與取料區某物件水平距 < 3 cm、指墊下緣在其頂面上 1–5 cm）時，
     把該物件水平推移 d ∈ [2, 6] cm（方向 φ ~ U[0, 2π)，依序轉 60° 找不與鄰物重疊且留在取料區的位置）。
     F005：落點另須與靜態場景體（治具後擋板等）不重疊（`injectgeom` 純幾何判定；舊規則落點不重疊時原樣採用），
     避免「瞬移進靜態體 → 接觸求解彈出」的注入假象；`GuardCell.inject_static=False` 為舊注入器。
   * 觸發條件讀模擬真值（平台具上帝視角，同 T301）；第 i 個故障亂數 `default_rng([seed, 301, i])`，
     不動情境亂數 → 有無故障時工作站情境逐位元相同；無故障時不安裝任何 hook。
   * 故障結束時重新套用控制器最後一次夾爪指令（T301 `_reapply_grip` 同義）。

2. 偵測（`GuardCell`，只讀感測器：指位置編碼器 s（單指閉合行程，0＝全開 80 mm）、指墊力感測、料盤存在感測器、
   俯視相機；同 T208b「指開口」偵測器，Siciliano 等《Robotics》ch. 7 抓持）：
   * 閉合後：Executor 原有 GRIP_EMPTY（行程到底或接觸力 < 0.2 F）之外，
     再以 s < s_stuck = 2 mm 區分「指根本沒動」與「閉合落空」（s → S_MAX，物件不在指間）；
     指沒動時再看指驅動器出力（電流）：> 0.5 F 為機構被擋（物件被推到指墊下），
     否則為驅動器無回應（no_close）。
   * 持握中：每 5 ms 讀 s，|s − s_hold| > s_tol = 4 mm（s_hold＝夾穩時行程）→「失手」（掉落/滑脫）。
     T208a 在 `_pick_bench` 抬升後另有置中檢查（讀物件位姿，等效手眼相機），本項保留。
   * 張開後：s > s_open = 2 mm → 未張開（no_open）。

3. 恢復（T208c 策略移植到工作站技能）：
   * no_close：張開 → 0.2 s → 重新閉合，最多 n_close = 6 次；指一直不動 → 夾爪故障升級（安全停止＋呼叫人員）。
     重試次數模型 `reclose_needed`：k* = ⌈(D − T_g + t_cl)/T_c⌉，T_g = 0.5 s（閉合等待）、T_c = T_g + 0.2 s。
   * no_open：原地（物件仍在放置點上）每 0.5 s 重下張開指令，最多等 4 s；張開後照常退離；逾時升級。
     等待時間模型 `open_wait`：⌈(D − 0.4 + t_op)/0.5⌉·0.5。
   * 失手：停止（設定點＝目前姿態）→ 張爪 → 直線上升離開（機台內則先升到門洞高度再退出）
     → 依「從哪裡夾起」定位：
     取料區 → 重拍相機，該類別一致偵測數 ≥ 未完成物件數 → 留給行為樹重抓；否則該物件升級（人員取回）。
     料盤 → 該格存在感測器有料 → 恢復料盤記錄供重抓；否則升級。
     機台內（下料抬升中掉回）→ 再夾緊，T112 鉗口位置窗＋座面檢知成立 → 恢復「待下料」重新下料；
     否則升級並封鎖機台（BLOCKED，其餘分類照做）。
   * 同一物件取料失敗達 T208a 上限（max_fail = 2）→ 明確升級（T208a 原本靜默略過）。
   * 完工前盤點：樹判定完成時取料區相機仍有任何偵測（含被推倒、高度不一致者）→ 升級。

4. 任務層：在 T208a 的樹外加一層 `Sequence(gripper_ok, T208a 樹)`——
   夾爪故障時整棵樹立即回傳 FAILURE（安全停止）；
   T208a 樹無可行動作（FAILURE）或逾時 → 呼叫人員並列出剩餘工作；
   機台封鎖時 `machine_state` 回報 BLOCKED，上下料分支不再成立，分類照常；`all_done` 納入封鎖情形。
   `guard=False` 時與 T208a `TaskCell` 行為逐位元相同（只多記錄目前技能名稱與故障統計）。

結果分類（`outcome`）：success（全部物件正確、無升級）／escalated（有明確人員呼叫或安全停止；物件可能部分完成）／
silent（行為樹回報完成但物件不全正確且無任何升級＝靜默失敗）／halted（樹回傳 FAILURE 或逾時，沒有診斷）。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import pybullet as pb

from . import bt
from . import scene as S
from .commands import CommandError
from .gripper import F_MAX, PAD_L
from .injectgeom import Z_TOL, hull2, poly_sdist, static_clearance, vertices
from .sorting import CLASSES, Z_CLEAR, ZONE
from .taskcell import BAN_ESC, CellConfig, TaskCell, build_tree
from .tending import P_OUT, Z_ENTRY

OPEN_FORCE = 50.0  # Gripper.open 預設張開馬達力 [N]（Executor release）

CELL_KINDS = ("no_close", "no_open", "drop", "move")
T301_EQUIV = {"no_close": "gripper/no_close", "no_open": "gripper/no_open", "drop": "gripper/drop",
              "move": "move"}
DEFAULT_NTH = {"no_close": (1, 11), "no_open": (1, 11), "drop": (1, 11), "move": (1, 5)}
DEFAULT_DUR = {"no_close": (0.5, 3.0), "no_open": (0.5, 3.0), "drop": 1.0, "move": None}
DEFAULT_LEVEL = {"no_close": None, "no_open": None, "drop": (0.0, 0.2), "move": (0.02, 0.06)}
CHECK = 5  # 故障觸發條件檢查週期（物理子步，dt = 1 ms）
NEAR_R, CLEAR_LO, CLEAR_HI, LEAVE = 0.03, 0.01, 0.05, 0.08  # move 觸發幾何（同 T301 最後下降段）
LIFT_DZ, F_TOUCH = 0.02, 1.0
T_GRIP_WAIT = 0.5  # Executor grip：閉合後等待 [s]
T_REL_WAIT = 0.4  # Executor release：張開後等待 [s]
# F001 清點：失敗物件「仍在抓取點附近」的半徑 [m]。F001 評估中放回後留在台面的落點離夾取點 ≤ 42 mm。
# 取大只會讓「無法指認是哪一件」的情形多一些（仍升級、不放棄物件），取小則可能把已放回的物件誤標遺失
RECOUNT_R = 0.06
SHRINK_STEP = 0.0005  # F005：替代落點縮短推移距離的搜尋步長 [m]
MOVE_MG = 0.035  # 推移落點中心須在 ZONE 內縮 35 mm 內（T208d 規則）


def _inside(xy) -> bool:
    return ZONE[0] + MOVE_MG <= xy[0] <= ZONE[1] - MOVE_MG and ZONE[2] + MOVE_MG <= xy[1] <= ZONE[3] - MOVE_MG


# ---------------------------------------------------------------------- 故障規格
@dataclass
class CellFault:
    """工作站故障。nth / duration / level 可為數值或 (lo, hi)（nth 為整數閉區間）。"""

    kind: str
    nth: int | tuple | None = None
    duration: float | tuple | None = None  # None → 依 kind 預設；perm=True 時忽略
    level: float | tuple | None = None
    perm: bool = False

    def __post_init__(self):
        if self.kind not in CELL_KINDS:
            raise ValueError(f"unknown cell fault {self.kind}")
        if self.nth is None:
            self.nth = DEFAULT_NTH[self.kind]
        if self.duration is None and not self.perm:
            self.duration = DEFAULT_DUR[self.kind]
        if self.level is None:
            self.level = DEFAULT_LEVEL[self.kind]


def _draw(rng, v):
    if v is None:
        return None
    if isinstance(v, (tuple, list)):
        return float(rng.uniform(float(v[0]), float(v[1])))
    return float(v)


def _draw_int(rng, v) -> int:
    if isinstance(v, (tuple, list)):
        return int(rng.integers(int(v[0]), int(v[1]) + 1))
    return int(v)


@dataclass
class _FState:
    spec: CellFault
    rng: np.random.Generator
    nth: int
    duration: float | None
    level: float | None
    phi: float
    fired: bool = False
    active: bool = False
    t_fire: float | None = None
    t_end: float | None = None
    t_arm: float | None = None  # drop：排定張開時刻
    info: dict = field(default_factory=dict)


class CellFaultInjector:
    """以實例屬性覆寫 `cell.s.g.close/open` 與串接 `cell.s.wc.pre_step` 安裝；`close()` 還原。

    `static_check`（F005，預設 True）：取料前推移的落點須與靜態場景體不重疊（見 `_displace`）；
    False＝T208d～F004 報告當時的注入器（`GuardCell.inject_static=False` 設定）。"""

    static_check = True
    _sboxes = None

    def __init__(self, cell: TaskCell, faults=(), seed: int = 0):
        self.cell = cell
        self.states: list[_FState] = []
        for i, f in enumerate(faults):
            rng = np.random.default_rng([seed, 301, i])
            nth = _draw_int(rng, f.nth)
            dur = None if f.perm else _draw(rng, f.duration)
            lvl = _draw(rng, f.level)
            phi = float(rng.uniform(0.0, 2 * np.pi))
            self.states.append(_FState(f, rng, nth, dur, lvl, phi))
        self.n = {"close": 0, "open": 0, "lift": 0, "approach": 0}
        self.installed = bool(self.states)
        if not self.installed:
            return
        g = cell.s.g
        self._oc, self._oo = g.close, g.open
        g.close, g.open = self._close, self._open
        self.last_cmd = ("open", 50.0)
        self._grip_body, self._grip_z, self._lifted = None, None, False
        self._appr_body = None
        self._k = 0
        wc = cell.s.wc
        self._pre = wc.pre_step
        wc.pre_step = self._pre_step

    # ------------------------------------------------------------ 觸發判定
    def _due(self, s: "_FState", n: int, prev: str | None = None) -> bool:
        """第 n 個該類事件是否觸發故障 s（T208d：事件序號 == nth）。T305b 的時間觸發版本覆寫此函式
        （prev：張開指令前一個夾爪指令，供「只在夾爪閉合時張開才算」的觸發條件使用）。"""
        return n == s.nth

    # ------------------------------------------------------------ 夾爪指令
    def _blocked(self, which: str) -> bool:
        for s in self.states:
            if s.active and ((which == "close" and s.spec.kind in ("no_close", "drop"))
                             or (which == "open" and s.spec.kind == "no_open")):
                return True
        return False

    def _close(self, force: float):
        self.n["close"] += 1
        self.last_cmd = ("close", force)
        g = self.cell.s.g
        self._grip_body = g.obj
        self._grip_z = (pb.getBasePositionAndOrientation(g.obj, physicsClientId=g.cid)[0][2]
                        if g.obj is not None else None)
        self._lifted = False
        for s in self.states:
            if s.spec.kind == "no_close" and not s.fired and self._due(s, self.n["close"]):
                self._fire(s, cmd=self.n["close"])
        if not self._blocked("close"):
            self._oc(force)

    def _open(self, force: float = 50.0):
        self.n["open"] += 1
        prev = self.last_cmd[0]
        self.last_cmd = ("open", force)
        self._grip_body = None
        for s in self.states:
            if s.spec.kind == "no_open" and not s.fired and self._due(s, self.n["open"], prev=prev):
                self._fire(s, cmd=self.n["open"])
        if not self._blocked("open"):
            self._oo(force)

    def _reapply(self):
        kind, f = self.last_cmd
        if kind == "close" and not self._blocked("close"):
            self._oc(f)
        elif kind == "open" and not self._blocked("open"):
            self._oo(f)

    # ------------------------------------------------------------ 觸發與時效
    def _fire(self, s: _FState, **info):
        s.fired = s.active = True
        s.t_fire = self.cell.t
        s.info.update(info, skill=getattr(self.cell, "_cur_skill", None))

    def _end(self, s: _FState):
        s.active = False
        s.t_end = self.cell.t
        self._reapply()

    def _pre_step(self):
        self._k += 1
        t = self.cell.t
        for s in self.states:
            if s.active and s.duration is not None and t >= s.t_fire + s.duration - 1e-9:
                self._end(s)
            if s.t_arm is not None and not s.fired and t >= s.t_arm - 1e-9:  # drop：失電張開
                self._fire(s, lift=self.n["lift"])
                self._oo(50.0)
        if self._k % CHECK == 0:
            self._check_lift()
            self._check_approach()
        self._pre()

    def _check_lift(self):
        if self.last_cmd[0] != "close" or self._grip_body is None or self._lifted or self._grip_z is None:
            return
        g = self.cell.s.g
        fl, fr = g.contact_forces()
        if min(fl, fr) < F_TOUCH:
            return
        z = pb.getBasePositionAndOrientation(self._grip_body, physicsClientId=g.cid)[0][2]
        if z < self._grip_z + LIFT_DZ:
            return
        self._lifted = True
        self.n["lift"] += 1
        for s in self.states:
            if s.spec.kind == "drop" and not s.fired and s.t_arm is None and self._due(s, self.n["lift"]):
                s.t_arm = self.cell.t + (s.level or 0.0)

    def _bench_live(self):
        return [it for it in self.cell.items if not it.done and it.fails < self.cell.ccfg.max_fail]

    def _check_approach(self):
        if self.last_cmd[0] != "open" or not any(s.spec.kind == "move" and not s.fired for s in self.states):
            return
        c = self.cell
        cid = c.s.cid
        tcp = c.s.g.tcp_pos()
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
                self._fire(s, approach=self.n["approach"], cls=hit.cls)
                s.info.update(self._displace(hit, s))
                s.active = False
                s.t_end = self.cell.t

    def _static_boxes(self) -> list:
        """靜態場景方塊（讀 PyBullet 碰撞形狀，唯讀；工作台由 `static_clearance` 以名稱排除）。"""
        if self._sboxes is None:
            from .planning import boxes_from_bodies

            self._sboxes = boxes_from_bodies(self.cell.s.cid, self.cell.s.wc.bodies)
        return self._sboxes

    def _displace(self, it, s: _FState) -> dict:
        """取料前推移的落點選擇。
        舊規則（T208d，`_legacy_target` 原樣保留）：方向 φ、φ + 60°、…依序取第一個「中心留在 ZONE 內縮 35 mm、
        與其他未完成物件中心距 ≥ 75 mm」者；皆不合格取評分最高者（評分＝最近中心距，出界再 −1）。
        F005（`static_check`，預設開）：舊規則的落點與靜態場景體不重疊（`injectgeom.static_clearance` ≥ 0，
        純幾何、不動 body）→ 原樣採用（所以無重疊的回合與舊注入器逐位元相同）；重疊 → 改選替代落點：
          1. accept：同一方向序列中第一個「合格（ZONE 內縮內、中心距 ≥ 75 mm）且靜態不重疊」者；
          2. best_clear：否則取「ZONE 內縮內、靜態不重疊、不與其他物件俯視輪廓重疊」者中中心距最大者；
          3. shrink：否則各方向以 0.5 mm 步長由 d 往下找最大的推移距離 d' 使落點仍滿足 2 的三個條件，
             取 d' 最大的方向（物理上＝推到被擋住為止；落點不出取料區，相機看得到整個物件）；
          4. blocked：任何方向都沒有合格落點 → 物件不動（d_eff = 0，仍記為已發作）。
        舊規則的落點與其靜態間隙記於 `legacy_*`（兩種模式都記，供統計「舊注入器會不會重疊」）。"""
        c = self.cell
        cid = c.s.cid
        pos, quat = pb.getBasePositionAndOrientation(it.body, physicsClientId=cid)
        oth = [o for o in c.items if o is not it and not o.done]
        others = [np.array(pb.getBasePositionAndOrientation(o.body, physicsClientId=cid)[0][:2]) for o in oth]
        d = float(s.level)
        cands = []
        for j in range(6):
            ph = s.phi + j * np.pi / 3
            xy = np.array(pos[:2]) + d * np.array([np.cos(ph), np.sin(ph)])
            inside = _inside(xy)
            m = min((float(np.linalg.norm(xy - o)) for o in others), default=1.0)
            cands.append((xy, ph, j, inside, m))
        jl = self._legacy_target(cands)
        spec = CLASSES[it.cls].spec
        boxes = self._static_boxes()

        def clear(xy) -> tuple[float, str | None]:
            return static_clearance(spec, (float(xy[0]), float(xy[1]), pos[2]), quat, boxes)

        V = [vertices(CLASSES[o.cls].spec, *pb.getBasePositionAndOrientation(o.body, physicsClientId=cid))
             for o in oth]

        def item_gap(xy) -> float:
            """與其他未完成物件俯視輪廓的最小有號距離（只計鉛直重疊者；< 0＝瞬移後互相穿透）。"""
            W = vertices(spec, (float(xy[0]), float(xy[1]), pos[2]), quat)
            A = hull2(W[:, :2])
            g = np.inf
            for P in V:
                if min(W[:, 2].max(), P[:, 2].max()) - max(W[:, 2].min(), P[:, 2].min()) > Z_TOL:
                    g = min(g, poly_sdist(A, hull2(P[:, :2])))
            return float(g)

        lc, lb = clear(cands[jl][0])
        info = {"legacy_to": [float(v) for v in cands[jl][0]], "legacy_dir": jl,
                "legacy_clear_mm": float(lc * 1e3) if np.isfinite(lc) else None, "legacy_body": lb,
                "static_check": bool(self.static_check)}
        jj, xy, ph, rule = jl, cands[jl][0], cands[jl][1], "legacy"
        if self.static_check and lc < 0.0:
            ok = [clear(cd[0])[0] >= 0.0 for cd in cands]
            acc = [k for k, cd in enumerate(cands) if ok[k] and cd[3] and cd[4] >= 0.075]
            pool = [k for k, cd in enumerate(cands) if ok[k] and cd[3] and item_gap(cd[0]) >= 0.0]
            if acc:
                jj, rule = acc[0], "accept"
            elif pool:
                jj, rule = max(pool, key=lambda k: (cands[k][4], -k)), "best_clear"
            else:
                rule = "blocked"
                d_eff = 0.0
                for k in range(6):  # 縮短推移：各方向取「留在 ZONE 內縮內、靜態與鄰物皆不重疊」的最大距離
                    u = np.array([np.cos(cands[k][1]), np.sin(cands[k][1])])
                    for i in range(int(d / SHRINK_STEP + 1e-9), 0, -1):
                        dd = i * SHRINK_STEP
                        q = np.array(pos[:2]) + dd * u
                        if dd <= d_eff + 1e-12:
                            break
                        if _inside(q) and clear(q)[0] >= 0.0 and item_gap(q) >= 0.0:
                            d_eff, jj, rule = dd, k, "shrink"
                            break
                info["d_eff"] = float(d_eff)
            if rule == "shrink":
                ph = cands[jj][1]
                xy = np.array(pos[:2]) + info["d_eff"] * np.array([np.cos(ph), np.sin(ph)])
            elif rule == "blocked":  # 沒有任何合格落點：推移被擋住，物件不動
                xy = np.array(pos[:2])
            else:
                xy, ph = cands[jj][0], cands[jj][1]
        cs, cb = clear(xy)
        ig = item_gap(xy)
        info.update(rule=rule, dir_try=int(jj), static_clear_mm=float(cs * 1e3) if np.isfinite(cs) else None,
                    static_body=cb, items_clear_mm=float(ig * 1e3) if np.isfinite(ig) else None)
        pb.resetBasePositionAndOrientation(it.body, [float(xy[0]), float(xy[1]), pos[2]], quat,
                                          physicsClientId=cid)
        pb.resetBaseVelocity(it.body, [0, 0, 0], [0, 0, 0], physicsClientId=cid)
        return {"d": d, "phi": float(ph), "from": [float(v) for v in pos[:2]], "to": [float(v) for v in xy],
                **info}

    @staticmethod
    def _legacy_target(cands) -> int:
        """T208d～F004 的落點規則（逐行等同舊 `_displace` 迴圈）：cands[j] = (xy, φ, j, inside, m)。"""
        best, best_m = None, -np.inf
        for xy, ph, j, inside, m in cands:
            score = m if inside else m - 1.0
            if inside and m >= 0.075:
                return j
            if score > best_m:
                best, best_m = j, score
        return best

    # ------------------------------------------------------------ 統計／還原
    def stats(self) -> list[dict]:
        return [{"kind": s.spec.kind, "perm": s.spec.perm, "nth": s.nth, "fired": s.fired, "t_fire": s.t_fire,
                 "t_end": s.t_end, "duration": s.duration, "level": s.level, **s.info} for s in self.states]

    def close(self):
        if not self.installed:
            return
        g = self.cell.s.g
        g.close, g.open = self._oc, self._oo
        self.cell.s.wc.pre_step = self._pre
        self.installed = False


# ---------------------------------------------------------------------- 理論模型
def reclose_needed(D: float, T_g: float = T_GRIP_WAIT, t_reopen: float = 0.2, t_cl: float = 0.006) -> int:
    """暫態 no_close（持續 D）下的失敗閉合次數。第 a 次閉合在 t_a = a·T_c（T_c = T_g + t_reopen）發出、
    t_a + T_g 檢查；故障在 D 結束時重新套用閉合指令，需 t_cl 才夾穩。
    成功的嘗試 a* = ⌈(D − T_g + t_cl)/T_c⌉（≥ 0）。t_cl = 6 ms 取自 T208c 實測閉合時間（40 N、無負載）；
    T208d 掃描中 D = 1.878 s 的回合在檢查前 22 ms 才結束故障仍夾穩，佐證 t_cl < 22 ms。"""
    T_c = T_g + t_reopen
    return max(0, math.ceil((D - T_g + t_cl) / T_c - 1e-9))


def open_wait(D: float, T_rel: float = T_REL_WAIT, t_poll: float = 0.5, t_op: float = 0.02) -> float:
    """暫態 no_open（持續 D，從張開指令起算）下守護者在放置點的額外等待：Executor 已等 T_rel，
    之後每 t_poll 檢查一次，故障結束重新套用張開、t_op 後指行程 < s_open。"""
    if D + t_op <= T_rel:
        return 0.0
    return math.ceil((D + t_op - T_rel) / t_poll - 1e-9) * t_poll


# ---------------------------------------------------------------------- 守護工作站
class PartLost(Exception):
    """持握中指行程異常（掉落/滑脫）。"""


class Escalated(Exception):
    """無法自動恢復、已升級（安全停止）。"""


class ContactStop(Exception):
    """F013：技能中的運動因接觸靜態體而中止，手臂已退離（object＝當時是否夾著物件）。"""

    def __init__(self, tag: str, holding: bool):
        super().__init__(tag)
        self.tag, self.holding = tag, holding


# F013 退離：放開前先沿原鉛直線降回離抓取高度 CONTACT_GAP 內（≤ CONTACT_LOW 才適用，更高則不放、升級），
# 張爪後以兩段直線上升：第一段 CONTACT_FREE 內容許原本的接觸（此時正在脫離），之後恢復碰撞檢查
CONTACT_GAP, CONTACT_LOW = 0.003, 0.05
CONTACT_FREE, CONTACT_V = 0.015, 0.05  # [m]、[m/s]
# 放置完成（已張爪）之後的鉛直上升：退離本身就到達搬運高度，等於完成這段運動，技能照常收尾記帳
# （若當成失敗，物件已不在取料區而下一次清點會誤報遺失——強制接觸試驗發現）
PLACED_UP = ("bin_up", "refill_up", "pallet_up", "belt_up", "vise_up", "vise_clear")


@dataclass
class GuardConfig:
    guard: bool = True
    s_tol: float = 0.004  # 持握中指行程偏離 [m]
    s_stuck: float = 0.002  # 閉合後行程 < 此值 → 指未動作
    eff_block: float = 0.5  # 指未動作且出力 > 0.5 F → 機構被擋（非驅動器故障）
    s_open: float = 0.002  # 張開後行程 > 此值 → 未張開
    n_close: int = 6  # 閉合嘗試上限（含第一次）
    t_reopen: float = 0.2
    t_wait_open: float = 4.0
    t_poll: float = 0.5
    check_every: int = 5  # 持握監控週期（子步）
    # F001：取料失敗（置中檢查失敗/閉合落空）後，下一次觀測（已重拍）清點該類別：一致偵測數 < 未完成數
    # → 物件離開相機視野（滾落）或倒下（高度不一致），標記遺失並升級，不再靜默從黑板消失。
    # False＝T208d/T304 報告當時的行為
    recount: bool = True
    # F003：未張開（s > s_open）時以指驅動器有號出力＋指墊力感測區分兩種原因——
    #   被物件卡住（jammed）：驅動器正朝張開方向出力 > eff_block·F_open（電流飽和）
    #   且兩指墊仍有接觸力 > f_jam；
    #   驅動器無回應（no_open，原 T208d 路徑）：張開指令沒有被執行（出力仍朝閉合方向或為零）。
    # 卡住 → 重夾–全力張開最多 n_jam 次；仍卡住 → 以正確原因（part_jammed，夾爪本身正常）升級。
    # False＝F003 之前（一律當作 no_open 等待 4 s 後判夾爪故障）
    jam_detect: bool = True
    f_jam: float = 10.0  # [N] 兩指墊皆有接觸力 > f_jam → 物件在指間
    n_jam: int = 2


@dataclass
class GuardCell(TaskCell):
    gcfg: GuardConfig = field(default_factory=GuardConfig)
    inject: tuple = ()  # CellFault（名稱避開 TendCell.faults 紀錄）
    # F005：推移注入落點的靜態體間隙檢查（`CellFaultInjector.static_check`）；False＝T208d～F004 報告的注入器
    inject_static: bool = True
    injector_cls = CellFaultInjector  # 類別屬性（非 dataclass 欄位）：T305b 以時間觸發的子類別取代

    def __post_init__(self):
        super().__post_init__()
        self.alarms: list[dict] = []
        self.operator: list[dict] = []
        self.recoveries: list[dict] = []
        self.blocked = False
        self.gripper_fault: str | None = None
        self._cur_skill: str | None = None
        self._hold_s: float | None = None
        self._grip_ctx: dict | None = None
        self._kmon = 0
        self._recount: list = []  # F001：取料失敗待清點的 (物件, 失敗當下 TCP xy)
        self._retreating = False  # F013：退離動作中（不遞迴處理接觸）
        self._target = None  # F013：目前的取料目標（TaskCell._pick_bench 設定）
        self._missing_ack: dict = {}  # F001：各類別已升級、但無法指認是哪一件的缺件數
        self.inj = self.injector_cls(self, self.inject, self.ccfg.seed)
        self.inj.static_check = bool(self.inject_static)
        if self.gcfg.guard:
            ex = self.ex
            self._ex_grip, self._ex_run_one = ex._grip, ex.run_one
            ex._grip, ex.run_one = self._grip_guard, self._run_one_guard
            g = self.s.g
            self._g_open = g.open
            g.open = self._open_guard
            wc = self.s.wc
            self._pre_inner = wc.pre_step
            wc.pre_step = self._pre_guard

    def close(self):
        self.inj.close()
        super().close()

    # ------------------------------------------------------------ 感測
    def stroke(self) -> float:
        """指位置編碼器：兩指閉合行程平均 [m]（0 = 全開）。"""
        return float(np.mean(self.s.g.finger_pos()))

    def finger_effort(self) -> float:
        """指驅動器出力（馬達電流的等效量）：兩指關節實際施加力的平均絕對值 [N]。"""
        js = pb.getJointStates(self.s.sim.id, self.s.g.fingers, physicsClientId=self.s.cid)
        return float(np.mean([abs(x[3]) for x in js]))

    def finger_effort_signed(self) -> float:
        """有號指驅動器出力 [N]：正＝閉合方向（指關節軸即閉合方向），負＝張開方向。"""
        js = pb.getJointStates(self.s.sim.id, self.s.g.fingers, physicsClientId=self.s.cid)
        return float(np.mean([x[3] for x in js]))

    def pad_forces(self) -> tuple[float, float]:
        """指墊力感測（左/右）：與任何其他物體的法向接觸力總和 [N]（不依賴 `g.obj` 指向哪個物件）。"""
        g = self.s.g
        out = []
        for lk in g.fingers:
            cps = pb.getContactPoints(bodyA=g.id, linkIndexA=lk, physicsClientId=self.s.cid)
            out.append(float(sum(cp[9] for cp in cps if cp[2] != g.id)))
        return out[0], out[1]

    def _alarm(self, kind, **info):
        self.alarms.append({"t": self.t, "kind": kind, "skill": self._cur_skill, **info})

    def _call_operator(self, why, **info):
        self.operator.append({"t": self.t, "why": why, "skill": self._cur_skill, **info})

    def _recov(self, kind, **info):
        self.recoveries.append({"t": self.t, "kind": kind, "skill": self._cur_skill, **info})

    # ------------------------------------------------------------ 監控 hook
    def _open_guard(self, force: float = 50.0):
        self._hold_s = None  # 任何張開指令即解除持握監控
        self._g_open(force)

    def _pre_guard(self):
        self._kmon += 1
        if self._hold_s is not None and self._kmon % self.gcfg.check_every == 0:
            s = self.stroke()
            if abs(s - self._hold_s) > self.gcfg.s_tol:
                hold = self._hold_s
                self._hold_s = None
                self._alarm("lost", stroke_mm=s * 1e3, hold_mm=hold * 1e3)
                raise PartLost()
        self._pre_inner()

    def _grip_guard(self, i, c):
        gc = self.gcfg
        t0 = self.t
        for a in range(gc.n_close):
            try:
                res = self._ex_grip(i, c)
            except CommandError:
                s = self.stroke()
                if s >= gc.s_stuck:  # 指有閉合 → 落空，交給技能層（重新觀測/重抓）
                    raise
                eff = self.finger_effort()
                if eff > gc.eff_block * c["force"]:
                    # 指沒動但馬達在出力（電流飽和）→ 機構被擋（例如物件被推到指墊下方），不是驅動器故障：
                    # 交給技能層（張爪上升、重拍、重抓）
                    self._alarm("blocked", attempt=a + 1, stroke_mm=s * 1e3, effort_N=eff)
                    raise
                self._alarm("no_close", attempt=a + 1, stroke_mm=s * 1e3, effort_N=eff)
                self.s.g.open()
                self.s.wait(gc.t_reopen)
                continue
            self._hold_s = self.stroke()
            tcp = self.tcp()
            self._grip_ctx = {"xy": (float(tcp[0]), float(tcp[1])), "z": float(tcp[2]), "body": self.s.g.obj,
                              "t": self.t}
            if a > 0:
                self._recov("reclose", attempts=a, t_lost=self.t - t0)
            return res
        self.gripper_fault = "no_close"
        self._call_operator("gripper_fault", mode="no_close", attempts=gc.n_close)
        raise CommandError(i, "grip", "GRIP_EMPTY", "夾爪閉合無動作（已升級）")

    def _run_one_guard(self, i, c):
        if c["cmd"] != "release":
            return self._ex_run_one(i, c)
        self._hold_s = None
        res = self._ex_run_one(i, c)
        s = self.stroke()
        if s <= self.gcfg.s_open:
            return res
        gc = self.gcfg
        if gc.jam_detect:
            eff = self.finger_effort_signed()
            fl, fr = self.pad_forces()
            if eff < -gc.eff_block * OPEN_FORCE and min(fl, fr) > gc.f_jam:
                return self._unjam(res, s, eff, fl, fr)
        self._alarm("no_open", stroke_mm=s * 1e3)
        t0 = self.t
        while self.t - t0 < gc.t_wait_open - 1e-9:
            self.s.g.open()
            self.s.wait(gc.t_poll)
            if self.stroke() <= gc.s_open:
                break
        self.ex.t = self.t
        if self.stroke() > gc.s_open:
            self.gripper_fault = "no_open"
            self._call_operator("gripper_fault", mode="no_open", waited=self.t - t0)
            raise Escalated("no_open")
        self._recov("wait_open", waited=self.t - t0)
        return res

    def _unjam(self, res, s, eff, fl, fr):
        """F003：張開受阻且物件在指間（驅動器朝張開方向飽和、兩指墊仍受力）→ 重夾–全力張開；
        仍卡住即以 part_jammed 升級（夾爪正常、需人員取出卡件）。"""
        gc = self.gcfg
        g = self.s.g
        G = type(g)  # 直接呼叫夾爪驅動（不經故障注入器的計數 hook，避免改變其後事件的序號）
        self._alarm("jammed", stroke_mm=s * 1e3, effort_N=eff, fL_N=fl, fR_N=fr)
        t0 = self.t
        for k in range(gc.n_jam):
            G.close(g, self.ccfg.force)
            self.s.wait(gc.t_reopen)
            G.open(g, F_MAX)
            self.s.wait(gc.t_poll)
            if self.stroke() <= gc.s_open:
                G.open(g)
                self.ex.t = self.t
                self._recov("unjam", attempts=k + 1, waited=self.t - t0)
                return res
        G.open(g)
        self.ex.t = self.t
        self.gripper_fault = "jammed"
        self._call_operator("part_jammed", mode="jammed", attempts=gc.n_jam, waited=self.t - t0,
                            stroke_mm=self.stroke() * 1e3)
        raise Escalated("jammed")

    # ------------------------------------------------------------ 技能包裝
    def _wrap(self, name, fn, *a):
        self._cur_skill = name
        t0 = self.t
        try:
            r = fn(*a)
            # 技能中升級（夾爪故障）→ 回傳 RUNNING，讓下一次 tick 由根部 gripper_ok 立即停止整棵樹
            # （回傳 FAILURE 會讓 Fallback 在同一次 tick 繼續嘗試其他技能）
            return bt.Status.RUNNING if self.gripper_fault is not None else r
        except PartLost:
            ok = self._recover_lost(name, t0)
            self._record(name, t0, False, lost=True)
            return bt.Status.RUNNING if ok else False
        except ContactStop as e:
            ok = self._after_contact(name, t0, e)
            self._record(name, t0, False, contact=e.tag)
            return bt.Status.RUNNING if ok else False
        except Escalated:
            q = self.s.sim.get_state()[0]
            self.s._hold(q)
            self.ex.t = self.t
            self._record(name, t0, False, escalated=True)
            return bt.Status.RUNNING
        finally:
            self._cur_skill = None

    def sk_sort(self, bb, det):
        return self._wrap("sort", super().sk_sort, bb, det)

    def sk_refill(self, bb, det):
        return self._wrap("refill", super().sk_refill, bb, det)

    def sk_load(self, bb):
        return self._wrap("load", super().sk_load, bb)

    def sk_unload(self, bb):
        return self._wrap("unload", super().sk_unload, bb)

    def _fail(self, it):
        if self.gcfg.guard:
            self._alarm("pick_fail", cls=it.cls, fails=it.fails + 1)
            if self.gcfg.recount:
                self._recount.append((it, tuple(float(v) for v in self.tcp()[:2])))
        super()._fail(it)

    def _abort(self, it):
        """F002 預觸中止：記警報（偵測紀錄）；物件未被碰到，不清點、不計失敗
        （超過上限才由 TaskCell 轉為 `_fail`）。"""
        if self.gcfg.guard:
            self._alarm("pretouch", cls=it.cls, aborts=it.aborts + 1)
        super()._abort(it)

    def _n_expect(self, cls: str) -> int:
        """相機視野內應看到的該類別未完成物件數（手臂側簿記）。T305 輸送帶來料時只計已進入視野者。"""
        return sum(1 for x in self.items if x.cls == cls and not x.done
                   and x.fails < self.ccfg.max_fail and not getattr(x, "lost", False))

    def _check_recount(self) -> bool:
        """F001：取料失敗後（`_fail` 已標記重拍，本次觀測的偵測是新的）清點失敗物件的類別。只用相機與運動學：
        * 缺件數 = 該類別未完成物件數 n_exp − 一致偵測（類別高度/形狀相符）數 n_det − 已升級的缺件數；
        * 缺件數 > 0 → 有物件離開取料區視野或倒下，行為樹無法處理 → 呼叫人員 `part_lost`；
        * 失敗當下 TCP 正下方（抓取點，`RECOUNT_R` 內）沒有該類別的一致偵測 → 判定就是失敗的這一件，標記遺失
          （同 `_recover_lost` 的取料區判據）；否則失敗物件已放回原處、缺的是同類別的其他物件（例如被推倒），
          只升級不標記，失敗物件留給行為樹重抓。
        回傳是否改變物件狀態（需重算黑板）。"""
        changed = False
        if self.ccfg.contact_fix and self._cam_blocked:  # F013：手臂擋住相機 → 延到看得見時再清點
            self._dirty = True
            return False
        for it, xy in self._recount:
            if it.done:
                continue
            cls = it.cls
            dets = [d for d in self.dets if d.consistent and d.cls == cls]
            n_exp = self._n_expect(cls)
            ack = self._missing_ack.get(cls, 0)
            short = n_exp - len(dets) - ack
            if short <= 0:
                continue
            here = any(np.hypot(d.xy[0] - xy[0], d.xy[1] - xy[1]) <= RECOUNT_R for d in dets)
            if not here:
                it.done, it.lost = True, True
                changed = True
            self._missing_ack[cls] = ack + short - (0 if here else 1)
            n_inc = sum(1 for d in self.dets if not d.consistent and d.cls == cls)
            self._call_operator("part_lost", src="bench", after="pick_fail", cls=cls, n_det=len(dets),
                                n_exp=n_exp, n_inconsistent=n_inc, which="failed" if not here else "other")
        self._recount = []
        return changed

    # ------------------------------------------------------------ F013 接觸中止
    def _on_contact(self, tag: str):
        """運動因接觸靜態體中止：警報 → 退離 → 技能中以 `ContactStop` 結束該技能（不在技能中則只退離）。
        放置後的上升（`PLACED_UP`）退離後回傳 True，技能繼續。"""
        if not (self.gcfg.guard and self.ccfg.contact_fix) or self._retreating:
            return None
        holding = self._hold_s is not None or self.ex.holding
        self._alarm("contact", tag=tag, bodies=self.s.wc.arm_collisions(), tcp=self.tcp().tolist(),
                    holding=holding)
        self._contact_retreat(holding)
        if tag in PLACED_UP and not holding:
            self._recov("contact_retreat", tag=tag)
            return True
        if self._cur_skill is not None:
            raise ContactStop(tag, holding)
        return None

    def _unblock_start(self, q0) -> bool:
        """規劃起點在障礙餘裕內（手臂停在低處）→ 退離後再規劃；一般回合的起點都有餘裕，不會觸發。"""
        if not (self.gcfg.guard and self.ccfg.contact_fix) or self._retreating:
            return False
        tcp = self.tcp()
        if tcp[1] < -0.37 or tcp[2] > Z_CLEAR - 0.02 or self.cc.clearance(q0) > 0.0:
            return False
        holding = self._hold_s is not None or self.ex.holding
        self._alarm("start_blocked", tcp=tcp.tolist(), holding=holding)
        self._contact_retreat(holding)
        if holding and self._cur_skill is not None:  # 物件已放開：結束本技能，由恢復流程確認物件位置
            raise ContactStop("start_blocked", True)
        return True

    def _contact_retreat(self, holding: bool):
        """停住（零速度）→ 夾著物件時沿原線降回抓取高度附近再張爪 → 鉛直上升到搬運高度
        （機台內到門洞高度）。第一段上升容許既有接觸；之後仍在接觸或再碰到 → 升級 `contact_stuck`。"""
        s, ex = self.s, self.ex
        self._retreating = True
        chk = ex.collision_check
        try:
            self._hold_s = None
            s._hold(s.sim.get_state()[0])
            s.wait(0.1)
            ex.t = self.t
            tcp = self.tcp()
            if holding:
                dz = float(tcp[2]) - (self._grip_ctx or {}).get("z", -1.0)
                if dz > CONTACT_LOW:
                    self._contact_stuck("holding_high", dz_mm=dz * 1e3)
                ex.collision_check = False  # 沿剛才走過、當時無接觸的鉛直線往回
                if dz > CONTACT_GAP + 1e-4:
                    self._slow_z(float(tcp[2]) - dz + CONTACT_GAP, "contact_down")
            ex.collision_check = False
            ex.run([{"cmd": "release", "id": "contact_release"}])
            ex.holding = False
            self.held = None
            self.cc.detach()
            z0 = float(self.tcp()[2])
            z1 = max(z0, Z_ENTRY if tcp[1] < -0.37 else Z_CLEAR)
            self._slow_z(min(z0 + CONTACT_FREE, z1), "contact_free")
            hit = s.wc.arm_collisions()
            ex.collision_check = chk
            if hit or not self.lin((*map(float, self.tcp()[:2]), z1), "contact_up"):
                self._contact_stuck("still_touching", bodies=hit)
            self._dirty = True
        except Escalated:
            if self._cur_skill is not None:  # 不在技能中（等待/人員處置後退離）：已呼叫人員，不拋出
                raise
        finally:
            ex.collision_check = chk
            self._retreating = False

    def _slow_z(self, z: float, tag: str):
        x, y, z0 = (float(v) for v in self.tcp())
        self.ex.run([{"cmd": "move_l", "tcp": [x, y, float(z)], "id": tag,
                      "T": max(1.875 * abs(z - z0) / CONTACT_V, 0.3)}])

    def _contact_stuck(self, why: str, **info):
        self.gripper_fault = "contact"
        self._call_operator("contact_stuck", mode=why, **info)
        raise Escalated("contact_stuck")

    def _after_contact(self, skill: str, t0: float, e: ContactStop) -> bool:
        """退離後的恢復：夾著物件 → 同失手（`_recover_lost`：依來源重拍/存在感測/虎鉗確認物件位置）；
        物件仍在原處另計一次取料失敗（同一件反覆接觸 → max_fail 後升級，不會無限重試）。
        沒夾物件 → 目標計一次失敗、重拍。"""
        it = self._target
        if not e.holding:
            if skill in ("sort", "refill", "load") and it is not None and not it.done:
                self._fail(it)
            self._recov("contact_retreat", tag=e.tag)
            return True
        ctx = self._grip_ctx or {}
        it, _ = self._owners(ctx.get("body"))
        ok = self._recover_lost(skill, t0)
        if ok:
            self._recov("contact_retreat", tag=e.tag)
            if it is not None and not it.done and self._src(ctx["xy"]) == "bench":
                it.fails += 1
        return ok

    # ------------------------------------------------------------ 失手恢復
    def _src(self, xy) -> str:
        x, y = xy
        h = S.TRAY_PITCH / 2 + S.POCKET / 2 + 0.01
        if abs(x - S.TRAY_C[0]) < h and abs(y - S.TRAY_C[1]) < h:
            return "tray"
        if y < -0.37:
            return "machine"
        return "bench"

    def _owners(self, body):
        """持握物件的 (BenchItem, Part)：清單中第一個 body 相符者（T208d/T304 單回合不移除物件，id 不重複）。
        T305b 長班次會移除物件、PyBullet 重用 body id → 子類別改用存活物件登錄表。"""
        it = next((x for x in self.items if x.body == body), None)
        part = next((p for p in self.parts if p.body == body), None)
        return it, part

    def _recover_lost(self, skill, t0) -> bool:
        s = self.s
        t_det = self.t
        q = s.sim.get_state()[0]
        s._hold(q)  # 停止：設定點＝目前姿態（零速度）
        s.wait(0.2)
        s.g.open()
        s.wait(0.3)
        self.ex.holding = False
        self.held = None
        self.cc.detach()
        self.cc.set_movable([])
        self.ex.t = self.t
        ctx = self._grip_ctx or {"xy": tuple(self.tcp()[:2]), "body": s.g.obj}
        src = self._src(ctx["xy"])
        tcp = self.tcp()
        if src == "machine" or tcp[1] < -0.37:
            self.lin((float(tcp[0]), float(tcp[1]), Z_ENTRY), "lost_up")
            self.lin(P_OUT, "lost_exit")
        else:
            self.lin((float(tcp[0]), float(tcp[1]), max(float(tcp[2]), Z_CLEAR)), "lost_up")
        body = ctx["body"]
        it, part = self._owners(body)
        info = {"src": src, "t_detect": t_det, "skill": skill}
        ok = False
        if src == "bench" and it is not None:
            self._dirty = True
            self._camera()
            n_det = sum(1 for d in self.dets if d.consistent and d.cls == it.cls)
            n_exp = self._n_expect(it.cls)
            info.update(n_det=n_det, n_exp=n_exp, cls=it.cls)
            ok = n_det >= n_exp
            if not ok:
                it.done, it.lost = True, True
        elif src == "tray" and part is not None:
            cs = S.pocket_centers()
            k = int(np.argmin([np.hypot(ctx["xy"][0] - x, ctx["xy"][1] - y) for x, y in cs]))
            ok = bool(self.tray_presence()[k])
            info.update(pocket=k)
            if ok:
                part.pocket = k
            else:
                part.pocket = -2
        elif src == "machine" and part is not None:
            # 下料抬升中掉回虎鉗：再夾緊，以 T112 鉗口位置窗＋座面檢知確認零件仍在虎鉗
            # （夾緊同時把零件推回基準），
            # 成立則恢復為「加工完成待下料」，由行為樹重新下料；否則鬆鉗、封鎖機台並升級
            m = self.m
            m.clamp(part.body)
            self.wait_until(lambda: m.sig("clamped"), 5.0, "reclamp")
            chk = m.check()
            info.update(check=chk)
            ok = bool(chk["ok"])
            if ok:
                self.vise_part = part
                m.done = True
                m.set_sig("cycle_done", True)
            else:
                m.unclamp()
                self.wait_until(m.unclamped, 5.0, "reclamp_open")
                m.part = None
                self.blocked = True
                part.pocket = -2
                info.update(blocked=True)
        else:
            self.blocked = self.blocked or src == "machine"
        self._dirty = True
        info["t_recovered"] = self.t
        if ok:
            self._recov("relocate", **info)
        else:
            self._call_operator("part_lost", **info)
        return ok

    # ------------------------------------------------------------ 任務層覆寫
    def machine_state(self):
        if getattr(self, "blocked", False):
            return "BLOCKED", 0.0
        return super().machine_state()

    def observe(self, bb):
        super().observe(bb)
        if not self.gcfg.guard:
            return
        if self._recount and self._check_recount():
            TaskCell.observe(self, bb)  # 依更新後的物件狀態重算黑板（不重拍）
        for it in self.items:
            if not it.done and it.fails >= self.ccfg.max_fail and not getattr(it, "escalated", False):
                it.escalated = True
                self._call_operator("pick_failed", cls=it.cls, fails=it.fails)
        if self.ccfg.ban_fix:
            self._check_banned(bb)

    def _check_banned(self, bb):
        """F004：物件只因預觸排除而無抓取候選（指墊會落上的表面在新影像中仍在）持續 BAN_ESC
        → 升級 pretouch_blocked（每個排除期間一次；附中止位置與命中點，供人員找出相機未分辨的障礙）。
        排除失效後重新計時。"""
        seen = set()
        for d in list(bb.get("sortable", [])) + list(bb.get("bench_red", [])):
            it = self._item(bb, d)
            if it is None or id(it) in seen:
                continue
            seen.add(id(it))
            if not self._all_banned(d):
                it.ban_since, it.ban_escalated = None, False
                continue
            if it.ban_since is None:
                it.ban_since = self.t
            elif self.t - it.ban_since > BAN_ESC and not getattr(it, "ban_escalated", False):
                it.ban_escalated = True
                b = it.bad_psi[-1]
                self.ban_log.append({"t": self.t, "ev": "escalate", "cls": it.cls, "body": it.body})
                self._call_operator("pretouch_blocked", cls=it.cls, body=it.body, xy=[float(v) for v in d.xy],
                                    psi=[float(x.psi) for x in it.bad_psi], pts=[list(p) for p in b.pts],
                                    since=it.ban_since)

    def all_done(self, bb) -> bool:
        if getattr(self, "blocked", False):
            done = not bb["holding"] and not any(self._grasp_psi(d) is not None for d in bb["sortable"])
        else:
            done = super().all_done(bb)
        if done and self.gcfg.guard:
            self._verify_end()
        return done

    def _verify_end(self):
        """完工前盤點（只讀相機）：T208a 的「完成」只看一致偵測（類別高度/形狀相符）。
        物件被推倒或卡在鄰物上時偵測不一致或無抓取候選，樹會誤判完成（T208d 掃描中 move 情境的靜默失敗）。
        取料區仍有任何偵測 → 升級。"""
        if getattr(self, "_end_checked", False):
            return
        self._end_checked = True
        if self.dets:
            self._call_operator("unverified_remaining", n=len(self.dets),
                                objs=[(d.cls, bool(d.consistent), round(d.height * 1e3, 1))
                                      for d in self.dets])

    def _no_action(self, bb) -> bool:
        """安全網：T208a 樹在無可行動作時回傳 FAILURE（停住、無診斷）→ 呼叫人員並列出剩餘工作。"""
        self._call_operator("no_feasible_action", machine=bb["machine"], tray=int(sum(bb["tray"])),
                            bench_red=len(bb["bench_red"]), sortable=len(bb["sortable"]),
                            n_dets=len(self.dets))
        return False

    def run(self) -> dict:
        if not self.gcfg.guard:
            m = super().run()
            m["tree_status"] = "SUCCESS" if m["tree_ok"] else ("TIMEOUT" if self.t - self.t_start
                                                              > self.ccfg.t_limit else "FAILURE")
            return self._guard_metrics(m)
        bb: dict = {}
        inner = build_tree(self, fit_check=self.ccfg.policy != "greedy")
        root = bt.Sequence("guarded_root", [
            bt.Condition("gripper_ok", lambda b: self.gripper_fault is None),
            bt.Fallback("work_or_escalate", [inner, bt.Action("do_escalate", self._no_action)])])
        st, tr = bt.run_tree(root, bb, lambda: self.t, max_ticks=5000, before_tick=self.observe,
                             t_limit=self.ccfg.t_limit)
        if st is bt.Status.RUNNING:
            self._call_operator("timeout", t_limit=self.ccfg.t_limit)
        self.trace = tr
        self.t_done = self.t
        m = self.cell_metrics(st is bt.Status.SUCCESS)
        m["tree_status"] = st.value if st is not bt.Status.RUNNING else "TIMEOUT"
        return self._guard_metrics(m)

    def _guard_metrics(self, m: dict) -> dict:
        all_ok = m["n_correct"] == m["n_items"]
        esc = bool(self.operator)
        if all_ok and not esc and m["tree_ok"]:
            outcome = "success"
        elif esc:
            outcome = "escalated"
        elif m["tree_ok"]:
            outcome = "silent"
        else:
            outcome = "halted"
        m.update(guard=self.gcfg.guard, outcome=outcome, alarms=self.alarms, operator=self.operator,
                 recoveries=self.recoveries, faults=self.inj.stats(), counts=dict(self.inj.n),
                 blocked=self.blocked, gripper_fault=self.gripper_fault)
        return m


# ---------------------------------------------------------------------- 情境與執行
# 標稱回合事件數（3 上料＋3 下料＋1 補料＋4 分類；取料區 5 件）
N_EVENTS = {"no_close": 11, "no_open": 11, "drop": 11, "move": 5}


def scenarios(seed: int | None = None) -> dict[str, list[CellFault]]:
    """T208d 評估情境（每回合一個故障）。seed 給定時觸發序號分層：nth = (seed − 1) mod N + 1
    （seed 1–11 → 每個夾爪閉合/張開/抬升事件、seed 1–5 → 每個取料區下降各被打到一次）；
    持續時間/延遲/位移量由 [seed, 301, i] 抽樣。seed=None 時 nth 亦隨機（DEFAULT_NTH）。"""
    def nth(kind):
        return None if seed is None else (seed - 1) % N_EVENTS[kind] + 1

    return {
        "nominal": [],
        "no_close_tr": [CellFault("no_close", nth=nth("no_close"))],
        "no_close_perm": [CellFault("no_close", nth=nth("no_close"), perm=True)],
        "drop": [CellFault("drop", nth=nth("drop"))],
        "no_open_tr": [CellFault("no_open", nth=nth("no_open"))],
        "move": [CellFault("move", nth=nth("move"))],
    }


def run_guard_cell(seed: int, scenario: str = "nominal", guard: bool = True, T_m: float = 15.0,
                   t_limit: float = 300.0, f001: bool = True, f002: bool = True, f003: bool = True,
                   release_fix: bool | None = None, f004: bool = True, f005: bool = True, f006: bool = True,
                   f013: bool = True, **kw) -> dict:
    """f001：F001 修正（`CellConfig.low_release` 置中失敗放回＋`GuardConfig.recount` 取料失敗後清點）；
    False＝T208d 報告當時的行為。f002：F002 預觸防護下降（`CellConfig.pretouch`）；False＝F001 時的行為。
    f003：F003 鬆爪接觸修正（`CellConfig.release_fix`）＋未張開原因判別（`GuardConfig.jam_detect`）；
    False＝F002 時的行為。release_fix 給定時單獨覆寫接觸修正（例如舊接觸模型＋新判別）。
    f004：F004 預觸排除以命中表面為證據失效＋選件一致＋中止後結束 tick（`CellConfig.ban_fix`）；
    False＝F003 時的行為。f005：推移注入器落點的靜態體間隙檢查（`GuardCell.inject_static`，屬測試平台而非
    機器人行為）；False＝T208d～F004 報告的注入器（無重疊落點的回合兩者逐位元相同）。
    f006：俯視相機感知分層（`CellConfig.seg_fix`）；False＝F005 以前的偵測（無合併影像的回合逐位元相同）。
    f013：閉合掃掠檢查與接觸中止後的退離（`CellConfig.contact_fix`）；False＝F012 以前的行為。"""
    faults = tuple(scenarios(seed)[scenario])
    rf = f003 if release_fix is None else release_fix
    c = GuardCell(ccfg=CellConfig(policy="bt", seed=seed, T_m=T_m, t_limit=t_limit, low_release=f001,
                                  pretouch=f002, release_fix=rf, ban_fix=f004, seg_fix=f006,
                                  contact_fix=f013),
                  gcfg=GuardConfig(guard=guard, recount=f001, jam_detect=f003),
                  inject=faults, inject_static=f005, **kw)
    try:
        m = c.run()
    finally:
        c.close()
    m["scenario"] = scenario
    return m


__all__ = ["CELL_KINDS", "CellFault", "CellFaultInjector", "ContactStop", "Escalated", "GuardCell",
           "GuardConfig", "N_EVENTS", "PartLost", "T301_EQUIV", "open_wait", "reclose_needed",
           "run_guard_cell", "scenarios"]
