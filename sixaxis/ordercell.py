"""T304 執行層：高階指令 → 主動判斷層（逐階段行為樹）→ T208a/T208d 技能。

`OrderCell(GuardCell)`＝T208d 工作站（T208a 行為樹工作站＋技能內感測監控＋恢復＋升級）加上「指令目標」：

1. 觀測庫存（`inventory`）：只讀感測器——俯視相機一致偵測的各類別數、料盤存在感測器、
   料箱已用格數（手臂側記憶）。
2. 解析＋規劃（`orders.normalize` → `orders.plan_program`）＋幾何可取性檢查（`check_blocking`）：
   不可行（INSUFFICIENT/CAPACITY/CONFLICT/BLOCKED）或語言錯誤
   → 在手臂移動前拒絕並回報原因（outcome = rejected）。
3. 逐階段執行：每階段由規劃結果建立**配額**（各 (類別, 料箱) 搬運數、補料數、上料/下料數、
   可直接由取料區上料的紅色方塊數 `from_bench`），並以 T208a 的優先序建立該階段的反應式行為樹：
   階段完成？→ 加工完成就下料 → 機台空且有上料配額與胚料就上料 →
   側工作（補料、搬運；機台加工中只做「放得進剩餘時間」者，T208a 機台中心派工判據＋前瞻 W > K）→ 等待。
   觀測黑板只列出「本階段配額內」的物件：未被指令提到的物件不會被移動；後續階段要用的紅色方塊不會被提前上料。
   技能成功才扣配額（以技能紀錄與料箱計數判定）；外層與 T208d 相同：夾爪故障 → 停止，無可行動作 → 升級。
4. 驗證：全部階段完成後重拍相機盤點取料區（應剩的各類別數），不符 → 升級（`inventory_mismatch`）。
5. 量測（`order_metrics`）：outcome（success/rejected/escalated/silent/halted，定義同 T208d）、
   終態（模擬真值 (種類, 位置) 計數）vs 規劃預期終態、各階段實際成功技能數 vs 規劃（拆解正確性）、
   階段順序（階段 k 的技能全部早於階段 k+1）、未被指令提到的物件位移、完工時間、各階段時間。

`run_order(text, seed, …)`：建立工作站、執行、關閉。
"""

from __future__ import annotations

import time
from collections import Counter
from dataclasses import dataclass

import numpy as np
import pybullet as pb

from . import bt
from .guard import GuardCell, GuardConfig
from .orders import BINS, Inventory, OrderError, expected_final, normalize, plan_program
from .sorting import grasp_candidates
from .taskcell import DEST, CellConfig, where

SKILLS = ("sort", "refill", "load", "unload")
DISTURB_TOL = 0.005  # 未被指令提到的物件水平位移容許 [m]


@dataclass
class OrderCell(GuardCell):
    program: object = None  # DSL 文字／JSON／正規形

    def __post_init__(self):
        super().__post_init__()
        self.sp = None  # 目前階段 StagePlan
        self.stage_idx = -1
        self.q_move: dict = {}
        self.q_refill = self.q_load = self.q_unload = self.q_bench_load = 0
        self.wait_T, self.t_stage0 = 0.0, 0.0
        self.stage_log: list = []
        self.traces: list = []
        self.prog = None
        self.plan = None
        self.rejected: OrderError | None = None
        self.parse_ms = self.plan_ms = 0.0

    # ------------------------------------------------------------ 觀測
    def inventory(self, bb) -> Inventory:
        c = Counter(d.cls for d in bb["dets"])
        return Inventory(
            bench={k: int(c.get(k, 0)) for k in ("red", "blue", "green")},
            tray=int(sum(bb["tray"])),
            bins=dict(self.bin_used),
            belt=len(self.out_parts),
        )

    def observe(self, bb):
        super().observe(bb)
        if self.sp is None:
            return
        live = {id(it) for it in self.items if not it.done and it.fails < self.ccfg.max_fail}
        dets, assoc = bb["dets"], bb["assoc"]
        bin_cls = {c for (c, _), n in self.q_move.items() if n > 0}
        bb["sortable"] = [d for d in dets if d.cls in bin_cls and assoc.get(id(d)) in live]
        reds = [d for d in dets if d.cls == "red" and assoc.get(id(d)) in live]
        bb["refill_red"] = reds if self.q_refill > 0 else []
        bb["bench_red"] = reds if self.q_bench_load > 0 else []

    def dest_of(self, cls: str) -> str:
        """本階段該類別仍有配額的第一個料箱（規劃順序，確定性）；不在階段中時同 T208a。"""
        for (c, d), n in self.q_move.items():
            if c == cls and n > 0:
                return d
        return DEST[cls] if DEST.get(cls) in BINS else "binA"

    def _record(self, action, t0, ok, **kw):
        return super()._record(action, t0, ok, stage=self.stage_idx, **kw)

    # ------------------------------------------------------------ 技能（成功才扣配額）
    def _ok_since(self, n0: int, action: str) -> dict | None:
        return next((r for r in self.skill_log[n0:] if r["action"] == action and r["ok"]), None)

    def sk_sort(self, bb, det):
        dest = self.dest_of(det.cls)
        n0 = self.bin_used[dest]
        it = self._item(bb, det)
        r = super().sk_sort(bb, det)
        if self.bin_used[dest] > n0:
            self.q_move[(det.cls, dest)] -= 1
            if it is not None and it.part is not None:
                # 紅色方塊放進料箱：不再是待加工胚料（解除持握記錄、不再列入料盤/上料來源）
                if self.held is it.part:
                    self.held = None
                it.part.pocket = -3
        return r

    def sk_refill(self, bb, det):
        n0 = len(self.skill_log)
        r = super().sk_refill(bb, det)
        if self._ok_since(n0, "refill"):
            self.q_refill -= 1
        return r

    def sk_load(self, bb):
        n0 = len(self.skill_log)
        r = super().sk_load(bb)
        rec = self._ok_since(n0, "load")
        if rec:
            self.q_load -= 1
            if rec.get("src") == "bench":
                self.q_bench_load -= 1
        return r

    def sk_unload(self, bb):
        n0 = len(self.skill_log)
        r = super().sk_unload(bb)
        if self._ok_since(n0, "unload"):
            self.q_unload -= 1
        return r

    # ------------------------------------------------------------ 階段
    def wait_pending(self) -> bool:
        return self.t - self.t_stage0 < self.wait_T - 1e-9

    def stage_done(self, bb) -> bool:
        return (
            all(n <= 0 for n in self.q_move.values())
            and self.q_refill <= 0
            and self.q_load <= 0
            and self.q_unload <= 0
            and not bb["holding"]
            and bb["machine"] == "EMPTY"
            and not self.wait_pending()
        )

    def side_capacity(self, bb) -> tuple[float, float]:
        """(W, K)：W＝本階段剩餘配額內側工作估計時間總和；
        K＝t_rem＋（剩餘上料數）·T_m（T208a 同義，限本階段）。"""
        W = 0.0
        for (c, _), n in self.q_move.items():
            W += sum(
                self.est_side("sort", d)[0] for d in [d for d in bb["sortable"] if d.cls == c][: max(n, 0)]
            )
        n_free = sum(1 for v in bb["tray"] if not v)
        W += sum(
            self.est_side("refill", d)[0] for d in bb["refill_red"][: min(n_free, max(self.q_refill, 0))]
        )
        return float(W), float(bb["t_rem"] + max(self.q_load, 0) * self.cfg.T_m)

    def _begin_stage(self, k: int, sp):
        self.sp, self.stage_idx = sp, k
        self.q_move = {}
        for c, to, n in sp.moves:
            if to in BINS:
                self.q_move[(c, to)] = self.q_move.get((c, to), 0) + n
        self.q_refill, self.q_load, self.q_unload = sp.refill, sp.tend, sp.tend
        self.q_bench_load = sp.from_bench
        self.wait_T, self.t_stage0 = sp.wait_T, self.t
        self._dirty = True

    def _quota(self) -> dict:
        return {
            "move": {f"{c}->{d}": n for (c, d), n in self.q_move.items()},
            "refill": self.q_refill,
            "load": self.q_load,
            "unload": self.q_unload,
            "bench_load": self.q_bench_load,
        }

    # ------------------------------------------------------------ 執行
    def run(self) -> dict:
        bb: dict = {}
        self.observe(bb)
        self.inv0 = self.inventory(bb)
        try:
            w = time.perf_counter()
            self.prog = normalize(self.program)
            self.parse_ms = (time.perf_counter() - w) * 1e3
            w = time.perf_counter()
            self.plan = plan_program(self.prog, self.inv0)
            self.blocking = self.check_blocking(self.plan)
            self.plan_ms = (time.perf_counter() - w) * 1e3
        except OrderError as e:
            self.rejected = e
            self.t_done = self.t
            return self.order_metrics()
        ok_all = True
        for k, sp in enumerate(self.plan.stages):
            self._begin_stage(k, sp)
            t0 = self.t
            root = bt.Sequence(
                "guarded_stage",
                [
                    bt.Condition("gripper_ok", lambda b: self.gripper_fault is None),
                    bt.Fallback(
                        "work_or_escalate",
                        [build_stage_tree(self), bt.Action("do_escalate", self._no_action)],
                    ),
                ],
            )
            t_left = self.ccfg.t_limit - (self.t - self.t_start)
            st, tr = bt.run_tree(
                root, bb, lambda: self.t, max_ticks=5000, before_tick=self.observe, t_limit=t_left
            )
            if st is bt.Status.RUNNING:
                self._call_operator("timeout", t_limit=self.ccfg.t_limit, stage=k)
            self.traces.append(tr)
            self.stage_log.append(
                {
                    "stage": k,
                    "t0": t0,
                    "t1": self.t,
                    "status": st.value if st is not bt.Status.RUNNING else "TIMEOUT",
                    "quota_left": self._quota(),
                    "n_ticks": len(tr.ticks),
                    "decisions": bt.leaf_actions(tr),
                }
            )
            if st is not bt.Status.SUCCESS:
                ok_all = False
                break
        self.sp = None
        if ok_all:
            self._verify_inventory()
        self.t_done = self.t
        return self.order_metrics()

    # ------------------------------------------------------------ 幾何可取性（規劃層 BLOCKED）
    @staticmethod
    def _graspable(det, remaining, sweep: bool = False) -> bool:
        return bool(grasp_candidates(det, [(o.poly, o.top) for o in remaining if o is not det], sweep=sweep))

    def check_blocking(self, plan) -> dict:
        """逐階段：本階段要從取料區取走的物件（各類別 n 件＝搬運＋取料區直接上料）能否以某種順序全部夾取。

        依據：T111 夾爪 2.5D 干涉檢查（`grasp_candidates`：指墊/掌體俯視矩形 vs 鄰物頂面高度）。
        單調性：移走物件只會減少障礙，不會讓其他物件變得更難夾，所以「每次取走任一可夾的目標物件」的貪婪閉包
        能取到的件數就是所有順序中的最大值（與執行時行為樹的選擇順序無關）。
        某類別取不到所需件數 → BLOCKED（列出擋住它的物件類別），否則回傳各階段的取物順序。"""
        rem = list(self.dets)
        order = []
        for k, sp in enumerate(plan.stages):
            need = Counter()
            for c, to, n in sp.moves:
                need[c] += n
            need["red"] += sp.from_bench
            got, seq = Counter(), []
            while any(got[c] < need[c] for c in need):
                # F006：未知障礙（未解釋區域）只當障礙，不當取物目標
                d = next((d for d in rem if got[d.cls] < need[d.cls] and d.source != "unknown"
                          and self._graspable(d, rem, self.ccfg.contact_fix)), None)
                if d is None:
                    break
                # 以 identity 移除：Detection 是含 numpy 陣列的 dataclass，list.remove 的 ==
                # 遇到同類別物件會比較陣列而拋 ValueError（QA 2026-12-07：種子 18/21/32/34 崩潰，
                # 種子 1–12 剛好沒有同類別排在前面的情況）
                rem = [x for x in rem if x is not d]
                got[d.cls] += 1
                seq.append(d.cls)
            short = {c: need[c] - got[c] for c in need if got[c] < need[c]}
            if short:
                stuck = [d for d in rem if d.cls in short]
                blk = sorted(
                    {
                        o.cls
                        for d in stuck
                        for o in rem
                        if o is not d and self._graspable(d, [x for x in rem if x is not o],
                                                               self.ccfg.contact_fix)
                    }
                )
                ext = [b for b in blk if b not in short] or blk  # 優先列出非目標的阻擋物
                c = next(iter(short))
                raise OrderError(
                    "BLOCKED",
                    f"{c} 物件有 {short[c]} 件被 {'/'.join(ext) or '鄰物'} 物件擋住（夾爪放不下），"
                    "指令未要求移開它們",
                    stage=k,
                )
            order.append(seq)
        return {"order": order}

    def _verify_inventory(self):
        """完工盤點（只讀相機）：取料區應剩的各類別數（規劃終態）與實際偵測（含不一致偵測）比對。"""
        self._dirty = True
        self._camera()
        exp = {c: n for c, n in self.plan.stages[-1].inv_after.bench.items() if n}
        seen = dict(Counter(d.cls for d in self.dets if d.consistent))
        bad = sum(1 for d in self.dets if not d.consistent)
        self.inv_check = {"expected": exp, "seen": seen, "inconsistent": bad}
        if seen != exp or bad:
            self._call_operator("inventory_mismatch", **self.inv_check)

    # ------------------------------------------------------------ 量測
    def final_counts(self) -> Counter:
        """模擬真值終態：(kind, where)；kind ∈ red_raw/red_fin/blue/green。"""
        out = Counter()
        cid = self.s.cid
        for it in self.items:
            if it.part is not None:
                continue
            out[(it.cls, where(pb.getBasePositionAndOrientation(it.body, physicsClientId=cid)[0]))] += 1
        for p in self.parts:
            out[("red_fin" if p.finished else "red_raw", where(self.part_pos(p)))] += 1
        return out

    def disturbed(self) -> list[dict]:
        """終態仍在取料區的物件中，水平位移 > 5 mm 者（指令未要求移動卻被碰動）。"""
        out = []
        cid = self.s.cid
        for it in self.items:
            body = it.part.body if it.part is not None else it.body
            pos = pb.getBasePositionAndOrientation(body, physicsClientId=cid)[0]
            if where(pos) != "bench":
                continue
            d = float(np.hypot(pos[0] - it.xy0[0], pos[1] - it.xy0[1]))
            if d > DISTURB_TOL:
                out.append({"cls": it.cls, "d_mm": d * 1e3})
        return out

    def order_metrics(self) -> dict:
        T = self.t_done - self.t_start
        base = {
            "seed": self.ccfg.seed,
            "T_m": self.cfg.T_m,
            "n_tray": self.ccfg.n_tray,
            "program": self.program if isinstance(self.program, str) else None,
            "inv0": self.inv0.as_dict(),
            "parse_ms": self.parse_ms,
            "plan_ms": self.plan_ms,
        }
        if self.rejected is not None:
            arm = [r for r in self.skill_log if r["action"] != "wait"]
            return {
                **base,
                "outcome": "rejected",
                "error": self.rejected.as_dict(),
                "makespan": T,
                "n_skills": len(arm),
                "success": False,
            }
        fin = self.final_counts()
        exp = expected_final(self.plan)
        n_st = len(self.plan.stages)
        done = [Counter() for _ in range(n_st)]
        att = [Counter() for _ in range(n_st)]
        span = [[np.inf, -np.inf] for _ in range(n_st)]
        for r in self.skill_log:
            k = r.get("stage", -1)
            if not 0 <= k < n_st or r["action"] == "wait":
                continue
            att[k][r["action"]] += 1
            if r["ok"]:
                done[k][r["action"]] += 1
            span[k] = [min(span[k][0], r["t0"]), max(span[k][1], r["t1"])]
        decomp = [dict(done[k]) == dict(self.plan.stages[k].skills) for k in range(n_st)]
        order_ok = all(
            span[k][1] <= span[j][0] + 1e-9
            for k in range(n_st)
            for j in range(k + 1, n_st)
            if np.isfinite(span[k][1]) and np.isfinite(span[j][0])
        )
        stages_ok = len(self.stage_log) == n_st and all(s["status"] == "SUCCESS" for s in self.stage_log)
        goal_ok = fin == exp
        esc = bool(self.operator)
        if goal_ok and stages_ok and not esc:
            outcome = "success"
        elif esc:
            outcome = "escalated"
        elif stages_ok:
            outcome = "silent"
        else:
            outcome = "halted"
        ev = self.m.events
        dones = [e["t"] for e in ev if e["event"] == "CYCLE_DONE"]
        return {
            **base,
            "outcome": outcome,
            "success": outcome == "success",
            "goal_ok": goal_ok,
            "stages_ok": stages_ok,
            "decomp_ok": all(decomp) and len(decomp) == n_st,
            "decomp": decomp,
            "order_ok": order_ok,
            "prog": self.prog,
            "plan": self.plan.as_dict(),
            "final": {f"{k}@{w}": n for (k, w), n in sorted(fin.items())},
            "expected": {f"{k}@{w}": n for (k, w), n in sorted(exp.items())},
            "skills_done": [dict(c) for c in done],
            "skills_tried": [dict(c) for c in att],
            "makespan": T,
            "stage_log": self.stage_log,
            "stage_time": [s["t1"] - s["t0"] for s in self.stage_log],
            "n_cycles": len(dones),
            "machine_busy": len(dones) * self.cfg.T_m,
            "disturbed": self.disturbed(),
            "inv_check": getattr(self, "inv_check", None),
            "skills": self.skill_log,
            "alarms": self.alarms,
            "operator": self.operator,
            "recoveries": self.recoveries,
            "faults": self.inj.stats(),
            "pick_release": self.pick_release,
            "pretouch": self.pretouch_log,
            "bans": self.ban_log,
            "gripper_fault": self.gripper_fault,
            "blocked": self.blocked,
            "errors": [m.get("error") for m in self.motion_log if m.get("error")],
            "n_ticks": sum(s["n_ticks"] for s in self.stage_log),
            "tick_ms": [
                tk["dt_ms"]
                for tr in self.traces
                for tk in tr.ticks
                if tk["path"] and not any(n.startswith("do_") for n, _ in tk["path"])
            ],
        }


# ---------------------------------------------------------------------- 階段行為樹
def build_stage_tree(cell: OrderCell) -> bt.Node:
    """T208a `build_tree` 的優先序，條件改為本階段配額。"""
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

    return Fb(
        "stage",
        [
            C("stage_done", cell.stage_done),
            Seq(
                "tend_unload",
                [C("machine_done", lambda bb: bb["machine"] == "DONE"), A("do_unload", cell.sk_unload)],
            ),
            Seq(
                "tend_load",
                [
                    C("machine_empty", lambda bb: bb["machine"] == "EMPTY"),
                    C("load_quota", lambda bb: cell.q_load > 0),
                    C("raw_available", cell.raw_available),
                    A("do_load", cell.sk_load),
                ],
            ),
            Fb(
                "side_work",
                [
                    Seq(
                        "refill",
                        [
                            C("refill_quota", lambda bb: cell.q_refill > 0),
                            C("tray_has_free", lambda bb: not all(bb["tray"])),
                            C("refill_fits", first_fit("refill", "refill_red")),
                            A("do_refill", lambda bb: cell.sk_refill(bb, bb["pick_refill"])),
                        ],
                    ),
                    Seq(
                        "move",
                        [
                            C("move_fits", first_fit("sort", "sortable")),
                            A("do_sort", lambda bb: cell.sk_sort(bb, bb["pick_sort"])),
                        ],
                    ),
                ],
            ),
            Seq(
                "idle",
                [
                    C("need_wait", lambda bb: bb["machine"] in ("BUSY", "STARTING") or cell.wait_pending()),
                    A("do_wait", cell.sk_wait),
                ],
            ),
        ],
    )


def run_order(
    program,
    seed: int,
    n_tray: int = 3,
    T_m: float = 15.0,
    faults=(),
    guard: bool = True,
    t_limit: float = 600.0,
    mix=None,
    f001: bool = True,
    f002: bool = True,
    f003: bool = True,
    f004: bool = True,
    f005: bool = True,
    f006: bool = True,
    f013: bool = True,
    **kw,
) -> dict:
    """f001：F001 修正（置中失敗放回＋取料失敗後清點）；False＝T304 報告當時的行為。
    f002：F002 預觸防護下降；False＝F001 時的行為。
    f003：F003 鬆爪接觸修正＋未張開原因判別；False＝F002 時的行為。
    f004：F004 預觸排除失效條件與選件一致（`CellConfig.ban_fix`）；False＝F003 時的行為。
    f005：推移注入器落點的靜態體間隙檢查（`GuardCell.inject_static`）；False＝T304～F004 報告的注入器。
    f006：俯視相機感知分層（`CellConfig.seg_fix`）；False＝F005 以前的偵測。
    f013：閉合掃掠檢查與接觸中止後的退離（`CellConfig.contact_fix`）；False＝F012 以前的行為。"""
    cfg = CellConfig(policy="bt", seed=seed, T_m=T_m, n_tray=n_tray, t_limit=t_limit, low_release=f001,
                     pretouch=f002, release_fix=f003, ban_fix=f004, seg_fix=f006,
                     contact_fix=f013)
    if mix is not None:
        cfg.mix = mix
    w = time.perf_counter()
    gcfg = GuardConfig(guard=guard, recount=f001, jam_detect=f003)
    c = OrderCell(ccfg=cfg, gcfg=gcfg, inject=tuple(faults), program=program, inject_static=f005, **kw)
    try:
        m = c.run()
    finally:
        c.close()
    m["wall_s"] = time.perf_counter() - w
    return m


__all__ = ["OrderCell", "build_stage_tree", "run_order"]
