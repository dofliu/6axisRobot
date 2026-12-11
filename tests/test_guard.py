"""T208d 主動判斷整合：工作站故障注入、感測器監控、恢復與升級、理論模型、T112 開門信號回歸。"""

from __future__ import annotations

import numpy as np
import pytest

from sixaxis import bt
from sixaxis.guard import (
    N_EVENTS,
    CellFault,
    GuardCell,
    GuardConfig,
    open_wait,
    reclose_needed,
    scenarios,
)
from sixaxis.taskcell import CellConfig
from sixaxis.tending import TendCell, TendConfig, door_time


def _cell(guard=True, faults=(), seed=1):
    return GuardCell(ccfg=CellConfig(policy="bt", seed=seed, T_m=15.0, t_limit=300.0),
                     gcfg=GuardConfig(guard=guard), inject=tuple(faults))


def _bb(c):
    bb = {}
    c.observe(bb)
    return bb


# ---------------------------------------------------------------------- 規格、情境、理論
def test_spec_defaults_and_validation():
    with pytest.raises(ValueError):
        CellFault("explode")
    f = CellFault("no_close", perm=True)
    assert f.duration is None and f.nth == (1, 11)
    assert CellFault("no_open").duration == (0.5, 3.0)
    assert CellFault("drop").duration == 1.0 and CellFault("drop").level == (0.0, 0.2)
    assert CellFault("move").level == (0.02, 0.06)


def test_scenarios_stratified_nth():
    """seed 1–11 對 no_close/no_open/drop 打到第 1–11 個事件各一次；move 以 5 為週期。"""
    pairs = (("no_close", "no_close_tr"), ("no_open", "no_open_tr"), ("drop", "drop"), ("move", "move"))
    for kind, key in pairs:
        n = N_EVENTS[kind]
        got = sorted(scenarios(s)[key][0].nth for s in range(1, n + 1))
        assert got == list(range(1, n + 1))
    assert scenarios(3)["no_close_perm"][0].perm and scenarios(3)["nominal"] == []
    assert isinstance(scenarios()["drop"][0].nth, tuple)  # 無 seed → 隨機序號


def test_theory_models():
    # 閉合重試：a* = ⌈(D − 0.5 + t_cl)/0.7⌉
    assert reclose_needed(0.3) == 0  # 故障在第一次檢查前結束
    assert reclose_needed(0.5277) == 1
    assert reclose_needed(1.2) == 2
    assert reclose_needed(3.0) == 4
    assert reclose_needed(3.0) < GuardConfig().n_close  # 暫態上限 3 s 必可恢復
    # 張開等待：⌈(D − 0.4 + t_op)/0.5⌉·0.5
    assert open_wait(0.3) == 0.0
    assert open_wait(0.5277) == pytest.approx(0.5)
    assert open_wait(1.5) == pytest.approx(1.5)
    assert open_wait(3.0) == pytest.approx(3.0) and open_wait(3.0) < GuardConfig().t_wait_open


# ---------------------------------------------------------------------- T112 回歸
def test_open_door_when_open_keeps_signal():
    """T208d 發現：門已全開再下開門命令會清掉 door_open 且不再設回（進門互鎖等待逾時）。"""
    c = TendCell(cfg=TendConfig(n_parts=1))
    try:
        m = c.m
        m.open_door()
        c.s.wait(door_time() + 0.05)
        assert m.sig("door_open") and not m.door_moving
        m.open_door()
        c.s.wait(0.05)
        assert m.sig("door_open") and not m.sig("door_closed") and not m.door_moving
    finally:
        c.close()


# ---------------------------------------------------------------------- 物理整合
@pytest.mark.slow
def test_nominal_guard_identical_to_t208a():
    """無故障時守護層只讀感測器：兩個技能後關節狀態與時間逐位元相同，且無任何警報。"""
    out = []
    for g in (False, True):
        c = _cell(guard=g)
        try:
            assert not c.inj.installed
            assert c.sk_load(_bb(c))
            bb = _bb(c)
            assert c.sk_refill(bb, bb["bench_red"][0])
            q, qd = c.s.sim.get_state()
            out.append((c.t, q.copy(), qd.copy(), list(c.alarms)))
        finally:
            c.close()
    assert out[0][0] == out[1][0]
    assert np.array_equal(out[0][1], out[1][1]) and np.array_equal(out[0][2], out[1][2])
    assert out[1][3] == []


def test_no_close_transient_reclose_count():
    D = 1.2
    c = _cell(faults=[CellFault("no_close", nth=1, duration=D)])
    try:
        r = c.sk_load(_bb(c))
        assert r is True
        st = c.inj.stats()[0]
        assert st["fired"] and st["duration"] == pytest.approx(D) and st["skill"] == "load"
        na = len([a for a in c.alarms if a["kind"] == "no_close"])
        assert na == reclose_needed(D) == 2
        assert c.recoveries[0]["kind"] == "reclose" and c.recoveries[0]["attempts"] == na
        assert c.gripper_fault is None and not c.operator
    finally:
        c.close()


def test_no_close_permanent_escalates_and_stops_tree():
    c = _cell(faults=[CellFault("no_close", nth=1, perm=True)])
    try:
        m = c.run()
        assert m["outcome"] == "escalated" and m["tree_status"] == "FAILURE"
        assert c.gripper_fault == "no_close" and len(c.operator) == 1  # 第一次升級後不再嘗試其他技能
        assert len([a for a in c.alarms if a["kind"] == "no_close"]) == GuardConfig().n_close
        assert [r["action"] for r in m["skills"] if r["action"] != "wait"] == ["load"]
    finally:
        c.close()


@pytest.mark.slow
def test_drop_at_tray_lift_detected_and_relocated():
    """料盤抬升中失電掉落：指行程 5 ms 監控 → 停止、上升 → 料盤存在感測器確認 → 重抓成功。"""
    c = _cell(faults=[CellFault("drop", nth=1, level=0.05)])
    try:
        r = c.sk_load(_bb(c))
        assert r is bt.Status.RUNNING  # 已恢復，任務繼續
        st = c.inj.stats()[0]
        lost = [a for a in c.alarms if a["kind"] == "lost"]
        assert st["fired"] and len(lost) == 1
        assert 0.0 <= lost[0]["t"] - st["t_fire"] <= 0.015  # 偵測延遲 ≤ 15 ms
        rec = c.recoveries[-1]
        assert rec["kind"] == "relocate" and rec["src"] == "tray" and rec["pocket"] == 0
        assert c.sk_load(_bb(c)) is True and c.vise_part is not None
    finally:
        c.close()


@pytest.mark.slow
def test_drop_in_machine_reclamp_and_reunload():
    """下料抬升中掉回虎鉗：再夾緊 → 鉗口位置窗＋座面檢知 → 恢復「待下料」→ 重新下料到輸送帶；
    第二次下料時門已全開（T112 開門信號修正，否則進門等待 30 s）。"""
    c = _cell(faults=[CellFault("drop", nth=2, level=0.0)])
    try:
        assert c.sk_load(_bb(c)) is True
        c.wait_until(lambda: c.m.done, 30.0)
        assert c.sk_unload(_bb(c)) is bt.Status.RUNNING
        rec = c.recoveries[-1]
        assert rec["src"] == "machine" and rec["check"]["ok"] and not c.blocked
        bb = _bb(c)
        assert bb["machine"] == "DONE"
        t0 = c.t
        assert c.sk_unload(bb) is True
        assert c.t - t0 < 15.0
        assert len(c.out_parts) == 1 and c.out_parts[0].finished
    finally:
        c.close()


@pytest.mark.slow
def test_no_open_transient_waits_in_place():
    D = 1.5
    c = _cell(faults=[CellFault("no_open", nth=1, duration=D)])
    try:
        assert c.sk_load(_bb(c)) is True  # 第一次張開＝虎鉗上料放開
        st = c.inj.stats()[0]
        assert st["fired"] and st["skill"] == "load"
        rec = [r for r in c.recoveries if r["kind"] == "wait_open"]
        assert len(rec) == 1 and rec[0]["waited"] == pytest.approx(open_wait(D), abs=1e-6)
        assert c.loads[-1]["ok"]  # 等張開後才退離 → 虎鉗檢知通過
    finally:
        c.close()


@pytest.mark.slow
def test_move_fault_displacement_reproducible():
    """最後下降段推移：位移量＝抽樣 d、留在取料區；同 seed 兩次抽樣相同；情境與無故障時相同。"""
    res = []
    for _ in range(2):
        c = _cell(guard=False, faults=[CellFault("move", nth=1)])
        try:
            xy0 = [it.xy0 for it in c.items]
            c.sk_load(_bb(c))
            bb = _bb(c)
            c.sk_refill(bb, bb["bench_red"][0])
            st = c.inj.stats()[0]
            res.append((st, xy0))
        finally:
            c.close()
    st = res[0][0]
    assert st["fired"] and st["cls"] == "red"
    assert np.hypot(*(np.subtract(st["to"], st["from"]))) == pytest.approx(st["d"], abs=1e-9)
    assert 0.02 <= st["d"] <= 0.06
    assert res[0][0]["d"] == res[1][0]["d"] and res[0][1] == res[1][1]
    c0 = _cell(guard=False)
    try:
        assert [it.xy0 for it in c0.items] == res[0][1]
    finally:
        c0.close()


def test_end_inventory_flags_toppled_object_and_no_action_net():
    """完工前盤點：被推倒的長方柱（高度不一致）不在 sortable 內（T208a 會當作已完成），但相機仍偵測到 → 升級；
    無可行動作安全網會呼叫人員並列出剩餘工作。"""
    import pybullet as pb

    c = _cell()
    try:
        it = next(x for x in c.items if x.cls == "blue")
        pos, _ = pb.getBasePositionAndOrientation(it.body, physicsClientId=c.s.cid)
        q = pb.getQuaternionFromEuler([np.pi / 2, 0, 0])
        cid = c.s.cid
        pb.resetBasePositionAndOrientation(it.body, [pos[0], pos[1], 0.10 + 0.031], q, physicsClientId=cid)
        c.s.wait(0.5)
        c._dirty = True
        bb = _bb(c)
        assert all(c._item(bb, d) is not it for d in bb["sortable"])  # T208a 看不到它是可分類物件
        bad = [d for d in c.dets if not d.consistent]
        assert len(bad) == 1
        c._verify_end()
        op = c.operator[-1]
        assert op["why"] == "unverified_remaining" and op["n"] == len(c.dets)
        assert any(not cons for _, cons, _ in op["objs"])
        c._verify_end()  # 只升級一次
        assert len(c.operator) == 1
        assert c._no_action(bb) is False and c.operator[-1]["why"] == "no_feasible_action"
    finally:
        c.close()


def test_grip_classifier_blocked_vs_actuator_vs_miss():
    """閉合失敗的分類（純邏輯，替身感測器）：指沒動＋馬達出力飽和＝機構被擋（交技能層重抓，不升級）；
    指沒動＋出力 ≈ 0＝驅動器無回應（重試 n_close 次後升級）；閉合到底＝落空（交技能層）。"""
    from types import SimpleNamespace

    from sixaxis.commands import CommandError

    def fake(stroke, eff):
        f = SimpleNamespace(gcfg=GuardConfig(), t=0.0, alarms=[], operator=[], gripper_fault=None)
        f.stroke = lambda: stroke
        f.finger_effort = lambda: eff
        f._alarm = lambda kind, **kw: f.alarms.append(kind)
        f._call_operator = lambda why, **kw: f.operator.append(why)
        f.s = SimpleNamespace(g=SimpleNamespace(open=lambda: None), wait=lambda T: None)

        def bad(i, c):
            raise CommandError(i, "grip", "GRIP_EMPTY", "test")

        f._ex_grip = bad
        return f

    for stroke, eff, alarms, fault in ((0.0008, 40.0, ["blocked"], None),
                                       (0.0, 1e-6, ["no_close"] * GuardConfig().n_close, "no_close"),
                                       (0.040, 40.0, [], None)):
        f = fake(stroke, eff)
        with pytest.raises(CommandError):
            GuardCell._grip_guard(f, 0, {"force": 40.0})
        assert f.alarms == alarms and f.gripper_fault == fault
        assert f.operator == (["gripper_fault"] if fault else [])


@pytest.mark.slow
def test_drop_in_machine_reclamp_fails_blocks_machine():
    """掉落延遲 δ = 50 ms 時零件彈離虎鉗：再夾緊後鉗口窗/座面檢知不成立 → 鬆鉗、機台 BLOCKED、呼叫人員；
    技能回傳 False（未恢復），上下料分支不再成立。"""
    c = _cell(faults=[CellFault("drop", nth=2, level=0.05)])
    try:
        assert c.sk_load(_bb(c)) is True
        c.wait_until(lambda: c.m.done, 30.0)
        assert c.sk_unload(_bb(c)) is False
        assert c.blocked and c.operator[-1]["why"] == "part_lost" and c.operator[-1]["src"] == "machine"
        assert not c.operator[-1]["check"]["ok"]
        assert _bb(c)["machine"] == "BLOCKED" and c.m.unclamped()
    finally:
        c.close()
