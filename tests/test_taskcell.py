"""T208a 任務層：行為樹語意、決策表（替身工作站，不跑物理）、時間模型、整合工作站實跑。"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from sixaxis import bt
from sixaxis.taskcell import (
    BINS,
    CellConfig,
    DurationModel,
    TaskCell,
    bin_boxes,
    bin_slot,
    build_tree,
    run_cell,
    where,
)

S, F, R = bt.Status.SUCCESS, bt.Status.FAILURE, bt.Status.RUNNING


# ---------------------------------------------------------------------- 行為樹語意
def _leaf(name, st, log):
    def fn(bb):
        log.append(name)
        return st
    return bt.Action(name, fn)


def test_sequence_fallback_semantics():
    log = []
    seq = bt.Sequence("s", [_leaf("a", S, log), _leaf("b", F, log), _leaf("c", S, log)])
    assert seq.tick({}) is F and log == ["a", "b"]  # 遇 FAILURE 即停
    log.clear()
    fb = bt.Fallback("f", [_leaf("a", F, log), _leaf("b", R, log), _leaf("c", S, log)])
    assert fb.tick({}) is R and log == ["a", "b"]  # 遇非 FAILURE 即停
    log.clear()
    assert bt.Fallback("f", [_leaf("a", F, log), _leaf("b", F, log)]).tick({}) is F
    assert bt.Sequence("s", [_leaf("a", S, log)]).tick({}) is S
    assert bt.Inverter("i", _leaf("a", S, log)).tick({}) is F
    assert bt.Inverter("i", _leaf("a", R, log)).tick({}) is R
    # progress：技能成功 → RUNNING（任務未完成）；失敗照舊
    assert bt.Action("p", lambda bb: True, progress=True).tick({}) is R
    assert bt.Action("p", lambda bb: False, progress=True).tick({}) is F


def test_reactive_preemption_and_tracer():
    """無記憶：每次 tick 從最高優先度重新評估 → 條件一成立就搶先（低優先度的等待被中斷）。"""
    bb = {"k": 0, "urgent": False}

    def tick_update(b):
        b["k"] += 1
        b["urgent"] = b["k"] == 3
        b["done"] = b["k"] >= 5

    root = bt.Fallback("root", [
        bt.Condition("done", lambda b: b["done"]),
        bt.Sequence("hi", [bt.Condition("urgent", lambda b: b["urgent"]), bt.Action("do_hi", lambda b: R)]),
        bt.Action("do_wait", lambda b: R),
    ])
    st, tr = bt.run_tree(root, bb, clock=lambda: float(bb["k"]), before_tick=tick_update)
    assert st is S and len(tr.ticks) == 5
    acts = [a for _, a, _ in bt.leaf_actions(tr)]
    assert acts == ["do_wait", "do_wait", "do_hi", "do_wait"]
    assert all(tk["dt_ms"] >= 0 for tk in tr.ticks)


# ---------------------------------------------------------------------- 決策表（替身工作站）
class StubCell:
    """只提供行為樹與判據需要的介面；技能記錄被呼叫的名稱。est_side 回傳固定時間。"""

    def __init__(self, policy="bt", est=8.0, T_m=15.0):
        self.ccfg = CellConfig(policy=policy)
        self.cfg = SimpleNamespace(T_m=T_m)
        self.est = est
        self.calls = []

    def est_side(self, kind, det, q_from=None):
        return self.est, self.est - 3.0

    def _grasp_psi(self, det):
        return 0.0

    all_done = TaskCell.all_done
    fits = TaskCell.fits
    side_capacity = TaskCell.side_capacity
    loadable = TaskCell.loadable
    raw_available = TaskCell.raw_available

    def _all_banned(self, det):  # F004：替身沒有排除記憶
        return False

    def sk_unload(self, bb):
        self.calls.append("unload")
        return True

    def sk_load(self, bb):
        self.calls.append("load")
        return True

    def sk_sort(self, bb, det):
        self.calls.append("sort")
        return True

    def sk_refill(self, bb, det):
        self.calls.append("refill")
        return True

    def sk_wait(self, bb):
        self.calls.append("wait")
        return R


def _bb(machine="BUSY", t_rem=10.0, tray=(False,) * 4, red=0, sortable=1, raws_left=1, holding=False):
    d = SimpleNamespace(cls="blue")
    return {"machine": machine, "t_rem": t_rem, "tray": list(tray),
            "bench_red": [SimpleNamespace(cls="red")] * red, "sortable": [d] * sortable,
            "raws_left": raws_left, "holding": holding}


@pytest.mark.parametrize("bbkw, policy, est, expect", [
    (dict(machine="DONE", sortable=3), "bt", 1.0, "unload"),  # 加工完成優先於側工作
    (dict(machine="EMPTY", tray=(True, False, False, False)), "bt", 1.0, "load"),
    (dict(machine="EMPTY", red=1, tray=(False,) * 4), "bt", 1.0, "load"),  # 料盤空 → 取料區胚料
    (dict(machine="BUSY", t_rem=10.0), "bt", 8.0, "sort"),  # 放得進
    (dict(machine="BUSY", t_rem=5.0), "bt_strict", 8.0, "wait"),  # 放不進 → 等
    (dict(machine="BUSY", t_rem=5.0), "greedy", 8.0, "sort"),  # 消融：不檢查
    # W = 8 ≤ K = 5 + 15 → 等
    (dict(machine="BUSY", t_rem=5.0, tray=(True, False, False, False)), "bt", 8.0, "wait"),
    (dict(machine="BUSY", t_rem=5.0), "bt", 8.0, "sort"),  # 無後續胚料：W = 8 > K = 5 → 照做
    (dict(machine="BUSY", t_rem=5.0, sortable=3), "bt", 8.0, "sort"),  # W = 24 > K = 5 → 照做
    # W = 24 ≤ K = 5 + 2·15 → 等
    (dict(machine="BUSY", t_rem=5.0, sortable=3, tray=(True, True, False, False)), "bt", 8.0, "wait"),
    # 補料優先於分類
    (dict(machine="BUSY", t_rem=10.0, red=1, tray=(True, False, False, False)), "bt", 8.0, "refill"),
    (dict(machine="EMPTY", sortable=2, raws_left=0), "bt", 50.0, "sort"),  # 機台已無工作 → 不限時
])
def test_decision_table(bbkw, policy, est, expect):
    cell = StubCell(policy, est)
    root = build_tree(cell, fit_check=policy != "greedy")
    bb = _bb(**bbkw)
    st = root.tick(bb)
    assert cell.calls == [expect] and st is R


def test_tree_success_only_when_done():
    cell = StubCell()
    root = build_tree(cell)
    assert root.tick(_bb(machine="EMPTY", sortable=0, raws_left=0)) is S and cell.calls == []
    # 機台空、沒有胚料、沒有可分類物件，但胚料尚未全部完成（例如抓取失敗被放棄）→ 也結束（無可做之事）
    assert root.tick(_bb(machine="EMPTY", sortable=0, raws_left=1, red=0)) is S


def test_duration_model_ema():
    dm = DurationModel(alpha=0.5, C={"sort": 6.0, "refill": 4.0})
    assert dm.estimate("sort", 5.0) == pytest.approx(11.0)
    for _ in range(12):
        dm.update("sort", 5.0, 8.0)  # 真值 C = 3
    assert dm.C["sort"] == pytest.approx(3.0, abs=1e-3)
    assert dm.log[0]["est"] == pytest.approx(11.0) and dm.log[-1]["est"] == pytest.approx(8.0, abs=1e-2)


def test_bins_geometry():
    for nm in BINS:
        for k in range(2):
            x, y = bin_slot(nm, k)
            assert where((x, y, 0.14)) == nm
    assert where((0.495, 0.45, 0.125)) == "belt"
    assert where((0.45, 0.0, 0.125)) == "bench"
    # 料箱不得與加工機（y < −0.37）或輸送帶（x ≥ 0.15, y ≥ 0.345）重疊
    for b in bin_boxes():
        lo = np.array(b.center) - np.array(b.half)
        hi = np.array(b.center) + np.array(b.half)
        assert lo[1] > -0.37
        assert hi[0] < 0.15 or hi[1] < 0.345


# ---------------------------------------------------------------------- 物理整合
@pytest.mark.slow
def test_cell_bt_overlaps_side_work_with_machining():
    """小情境實跑：1 胚料（料盤）＋取料區 1 藍 1 綠；行為樹在加工期間做分類，全部正確且機台幾乎不等手臂。"""
    m = run_cell(CellConfig(policy="bt", seed=3, T_m=20.0, n_tray=1, mix=(("blue", 1), ("green", 1))))
    assert m["success"] and m["n_correct"] == 3 and m["n_cycles"] == 1
    during = [r for r in m["skills"] if r["action"] == "sort" and r["machine0"] in ("BUSY", "STARTING")]
    assert len(during) >= 1  # 至少一件分類與加工重疊
    assert m["starve_total"] < 1.0
    # 決策軌跡：第一個決策是上料（機台空且料盤有料），之後才分類
    acts = [a for _, a, _ in m["decisions"]]
    assert acts[0] == "do_load" and "do_sort" in acts
    assert m["errors"] == []
