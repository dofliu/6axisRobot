"""T304 執行層：高階指令在 T208d 工作站上的拆解與執行（物理模擬）。"""

from __future__ import annotations

import numpy as np
import pytest

from sixaxis.guard import GuardConfig
from sixaxis.ordercell import OrderCell, run_order
from sixaxis.orders import OrderError, normalize, plan_program
from sixaxis.taskcell import CellConfig


def _cell(program, seed=1, n_tray=3):
    return OrderCell(
        ccfg=CellConfig(policy="bt", seed=seed, T_m=15.0, n_tray=n_tray, t_limit=600.0),
        gcfg=GuardConfig(),
        program=program,
    )


@pytest.mark.slow
def test_roadmap_example_executes():
    m = run_order("把紅色物件放到料箱 A，然後幫 CNC 上料 3 件", seed=1)
    assert m["outcome"] == "success" and m["goal_ok"] and m["order_ok"] and m["decomp_ok"]
    assert m["skills_done"] == [{"sort": 1}, {"load": 3, "unload": 3}]
    assert m["final"] == {"blue@bench": 2, "green@bench": 2, "red_fin@belt": 3, "red_raw@binA": 1}
    # 未被指令提到的藍/綠物件沒有被碰動；完工盤點與規劃一致
    assert m["disturbed"] == [] and m["inv_check"]["seen"] == {"blue": 2, "green": 2}
    # 加工機確實跑了 3 個循環；第二階段在第一階段完成後才開始
    assert m["n_cycles"] == 3
    s0 = [r for r in m["skills"] if r.get("stage") == 0 and r["action"] != "wait"]
    s1 = [r for r in m["skills"] if r.get("stage") == 1 and r["action"] != "wait"]
    assert max(r["t1"] for r in s0) <= min(r["t0"] for r in s1)


@pytest.mark.slow
def test_partial_counts_leave_other_objects():
    m = run_order("把 1 個綠色圓柱放到料箱 B，然後把一個藍色長方柱放到 A 箱", seed=2)
    assert m["outcome"] == "success"
    assert m["final"] == {
        "blue@bench": 1,
        "blue@binA": 1,
        "green@bench": 1,
        "green@binB": 1,
        "red_raw@bench": 1,
        "red_raw@tray": 3,
    }
    assert m["disturbed"] == [] and m["n_cycles"] == 0


@pytest.mark.slow
def test_parallel_stage_interleaves_side_work():
    """「同時」：同一階段由行為樹交錯——加工期間做分類（T208a 機台中心派工）。"""
    m = run_order("幫 CNC 加工 2 件，同時分類藍色物件", seed=1)
    assert m["outcome"] == "success" and m["skills_done"] == [{"load": 2, "unload": 2, "sort": 2}]
    busy_sorts = [
        r for r in m["skills"] if r["action"] == "sort" and r.get("machine0") in ("BUSY", "STARTING")
    ]
    assert busy_sorts, "並行階段應在機台加工中做側工作"


def test_infeasible_rejected_before_motion():
    c = _cell("把紅色物件放到料箱 A，同時幫 CNC 上料 4 件")
    try:
        q0 = np.array(c.s.sim.get_state()[0])
        m = c.run()
        q1 = np.array(c.s.sim.get_state()[0])
    finally:
        c.close()
    assert m["outcome"] == "rejected" and m["error"]["code"] == "CONFLICT" and m["n_skills"] == 0
    assert np.max(np.abs(q1 - q0)) < 1e-3
    c = _cell("把黃色方塊放到料箱A")
    try:
        m = c.run()
    finally:
        c.close()
    assert m["outcome"] == "rejected" and m["error"]["code"] == "UNKNOWN_OBJECT"


def test_stage_quota_filters_blackboard():
    """階段配額決定行為樹看得到的物件：未被指令提到的類別不列入；後續階段保留的紅色方塊不可直接上料。"""
    c = _cell("幫 CNC 上料 3 件，然後把紅色方塊放到料箱 B")
    try:
        bb = {}
        c.observe(bb)
        inv = c.inventory(bb)
        assert inv.bench == {"red": 1, "blue": 2, "green": 2} and inv.tray == 3
        pl = plan_program(normalize(c.program), inv)
        c._begin_stage(0, pl.stages[0])
        c.observe(bb)
        assert bb["sortable"] == [] and bb["bench_red"] == [] and bb["refill_red"] == []
        c._begin_stage(1, pl.stages[1])
        c.observe(bb)
        assert [d.cls for d in bb["sortable"]] == ["red"] and c.dest_of("red") == "binB"
        assert c.stage_done(bb) is False
    finally:
        c.close()


def test_blocked_target_rejected_before_motion():
    """seed 9：兩個藍色物件被綠色物件擋住（夾爪 2.5D 干涉）。只分類藍色 → BLOCKED（手臂不動）；
    分類全部 → 先取綠色即可，通過。"""
    c = _cell("分類藍色物件", seed=9)
    try:
        bb = {}
        c.observe(bb)
        inv = c.inventory(bb)
        with pytest.raises(OrderError) as e:
            c.check_blocking(plan_program(normalize("分類藍色物件"), inv))
        assert e.value.code == "BLOCKED" and "green" in e.value.message
        order = c.check_blocking(plan_program(normalize("分類全部物件"), inv))["order"]
        assert order[0][0] == "green" and sorted(order[0]) == ["blue", "blue", "green", "green"]
        q0 = np.array(c.s.sim.get_state()[0])
        m = c.run()
        assert m["outcome"] == "rejected" and m["error"]["code"] == "BLOCKED" and m["n_skills"] == 0
        assert np.max(np.abs(np.array(c.s.sim.get_state()[0]) - q0)) < 1e-3
    finally:
        c.close()


@pytest.mark.slow
def test_grasp_check_is_monotone():
    """貪婪閉包正確性的前提：移走任一鄰物不會讓可夾的物件變成不可夾。"""
    for seed in (1, 5, 9):
        c = _cell("等待1秒", seed=seed)
        try:
            bb = {}
            c.observe(bb)
            dets = list(c.dets)
            for d in dets:
                if not OrderCell._graspable(d, dets):
                    continue
                for o in dets:
                    if o is not d:
                        assert OrderCell._graspable(d, [x for x in dets if x is not o])
        finally:
            c.close()


def test_blocking_check_same_class_does_not_crash():
    """QA 2026-12-07 迴歸：seed 32 取料區的同類別物件排在要取的物件前面時，
    舊版 `rem.remove(d)` 以 == 比較含 numpy 陣列的 Detection 而拋 ValueError
    （P2/P3/P4/P5/P7/P8/P9 全部崩潰）。修正後應正常回傳取物順序；seed 18 應為 BLOCKED。"""
    c = _cell("分類全部物件", seed=32)
    try:
        bb = {}
        c.observe(bb)
        inv = c.inventory(bb)
        for text in ("分類全部物件", "把藍色物件放到料箱 B，同時把綠色圓柱放到料箱 A", "分類藍色物件"):
            order = c.check_blocking(plan_program(normalize(text), inv))["order"]
            assert len(order[0]) == sum(n for _, _, n in plan_program(normalize(text), inv).stages[0].moves)
    finally:
        c.close()
    c = _cell("分類藍色物件", seed=18)
    try:
        bb = {}
        c.observe(bb)
        with pytest.raises(OrderError) as e:
            c.check_blocking(plan_program(normalize("分類藍色物件"), c.inventory(bb)))
        assert e.value.code == "BLOCKED"
    finally:
        c.close()
