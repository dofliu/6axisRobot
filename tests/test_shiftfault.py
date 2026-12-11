"""T305b 隨機故障班次：Poisson 故障排程（共同亂數）、輸送帶推移落點、人員介入（MTTR）、存活物件登錄、
無故障時與 T305a 班次逐位元相同、損失模型。"""

from types import SimpleNamespace

import numpy as np
import pybullet as pb
import pytest

from sixaxis import scene as S
from sixaxis.guard import GuardCell
from sixaxis.shift import ShiftCell, ShiftConfig
from sixaxis.shiftfault import (
    FAULT_MIX,
    MOVE_GAP,
    FaultConfig,
    OperatorModel,
    ShiftFaultCell,
    fault_schedule,
    loss_model,
    schedule_faults,
    window_downtime,
)


def test_fault_schedule_poisson_and_common_numbers():
    a = fault_schedule(4, 1800, 10.0)
    assert a == fault_schedule(4, 1800, 10.0)
    b = fault_schedule(4, 1800, 20.0)
    # 共同亂數：r20 的前 n 個與 r10 種類相同、時刻剛好減半
    n = len(a)
    assert len(b) >= n
    assert [x["kind"] for x in a] == [x["kind"] for x in b[:n]]
    assert np.allclose([x["t"] for x in a], [2 * x["t"] for x in b[:n]])
    assert fault_schedule(4, 1800, 0.0) == []
    # Poisson：班次故障數的平均與變異數 ≈ λT；種類頻率 ≈ FAULT_MIX
    cnt = [len(fault_schedule(s, 1800, 20.0)) for s in range(400)]
    lamT = 20.0 * 0.5
    assert abs(np.mean(cnt) - lamT) < 4 * np.sqrt(lamT / 400)
    assert abs(np.var(cnt) / lamT - 1.0) < 0.3
    kinds = [x["kind"] for s in range(400) for x in fault_schedule(s, 1800, 20.0)]
    for k, p in FAULT_MIX:
        assert abs(np.mean([x == k for x in kinds]) - p) < 0.03
    f = schedule_faults(b)
    assert [x.label for x in f] == [x["kind"] for x in b]
    assert all((x.kind, x.perm) == {"no_close_tr": ("no_close", False), "no_close_perm": ("no_close", True),
                                     "no_open_tr": ("no_open", False), "drop": ("drop", False),
                                     "move": ("move", False)}[x.label] for x in f)


def test_operator_model_and_loss_model():
    op = OperatorModel()
    assert op.duration([]) == 60.0
    assert op.duration(["gripper_fault"]) == 180.0
    assert op.duration(["part_lost", "pick_failed", "unknown"]) == 60.0 + 30 + 30 + 30
    ints = [{"t0": 100.0, "t1": 280.0, "machine": "BUSY", "t_rem": 20.0},  # 損失 160
            {"t0": 500.0, "t1": 590.0, "machine": "DONE", "t_rem": 0.0},  # 損失 90
            {"t0": 700.0, "t1": 710.0, "machine": "BUSY", "t_rem": 25.0},  # 加工吸收：0
            {"t0": 1750.0, "t1": 1900.0, "machine": "EMPTY", "t_rem": 0.0}]  # 截到班末：50
    lm = loss_model(ints, T_c=50.0, T=1800.0)
    assert np.allclose(lm["per"], [160.0, 90.0, 0.0, 50.0])
    assert np.isclose(lm["t_lost"], 300.0) and np.isclose(lm["dN_pred"], 6.0)


def test_downtime_window_is_shift_window():
    """QA 2026-12-09：介入紀錄是模擬絕對時間，班次窗為 [t0, t0 + T]（t0 = 0.6 s，與 shift_metrics 相同）；
    修正前停機與損失模型截在絕對時間 T，跨過班末的介入少算 t0。"""
    t0, T = 0.6, 1800.0
    ints = [{"t0": 250.0, "t1": 432.0, "D": 180.0, "machine": "DONE", "t_rem": 0.0},
            {"t0": 1686.0, "t1": 1836.0, "D": 150.0, "machine": "BLOCKED", "t_rem": 0.0},  # 跨過班末
            {"t0": 1800.3, "t1": 1900.0, "D": 90.0, "machine": "DONE", "t_rem": 0.0},  # 班末前 0.3 s 開始
            {"t0": 1801.0, "t1": 1900.0, "D": 90.0, "machine": "DONE", "t_rem": 0.0}]  # 班次窗外
    down, down_op, n = window_downtime(ints, t0, T)
    assert n == 3
    assert np.isclose(down, 182.0 + (t0 + T - 1686.0) + (t0 + T - 1800.3))
    assert np.isclose(down_op, 180.0 + (t0 + T - 1686.0) + (t0 + T - 1800.3))
    lm = loss_model(ints, T_c=50.0, T=T, t0=t0)
    assert np.isclose(lm["t_lost"], down) and len(lm["per"]) == 3
    assert np.isclose(loss_model(ints, 50.0, T)["t_lost"], window_downtime(ints, 0.0, T)[0])  # t0 = 0：舊行為
    # T305b 報告 λ_f = 10/h seed 2：最後一次介入跨過班末，舊截斷少 0.6 s（477.88 → 478.48 s）
    import json
    from pathlib import Path

    D = json.loads((Path(__file__).resolve().parents[1] / "data" / "2026-12-09_T305b.json").read_text())
    r = next(x for x in D["runs"] if x["cond"] == "r10" and x["seed"] == 2)
    new = window_downtime(r["interventions"], r["t0"], T)[0]
    assert np.isclose(new - r["downtime"], r["t0"]) and np.isclose(new, 478.48, atol=0.01)


def _short(cls, T, **kw):
    c = cls(scfg=ShiftConfig(seed=1, T_a=15.0, T_shift=T), **kw)
    try:
        m = c.run()
        q = c.s.sim.get_state()[0].copy()
    finally:
        c.close()
    return m, q


@pytest.mark.slow
def test_no_faults_bit_identical_to_t305a_cell():
    m0, q0 = _short(ShiftCell, 70.0)
    m1, q1 = _short(ShiftFaultCell, 70.0, fcfg=FaultConfig(rate_h=0.0))
    assert m1["fault_sched"] == [] and m1["n_interventions"] == 0 and m1["availability"] == 1.0
    assert m0["fin_times"] == m1["fin_times"] and m0["n_arrived"] == m1["n_arrived"]
    assert m0["skill_time"] == m1["skill_time"] and m0["t_end"] == m1["t_end"]
    assert np.array_equal(q0, q1)
    assert m1["audit_bad"] == [] and m1["final_audit"]["abnormal"] == []


def _cell_with_belt_parts(t_run=45.0):
    c = ShiftFaultCell(scfg=ShiftConfig(seed=1, T_a=8.0, T_shift=600.0), fcfg=FaultConfig(rate_h=0.0))
    c.s.step(int(t_run / c.s.dt))  # 手臂不動：零件到達、在擋料板前累積
    return c


def _aabb_gap(c, a, others):
    lo, hi = pb.getAABB(a, physicsClientId=c.s.cid)
    g = np.inf
    for b in others:
        lo2, hi2 = pb.getAABB(b, physicsClientId=c.s.cid)
        dx = max(lo2[0] - hi[0], lo[0] - hi2[0], 0.0)
        dy = max(lo2[1] - hi[1], lo[1] - hi2[1], 0.0)
        g = min(g, float(np.hypot(dx, dy)))
    return g, lo, hi


@pytest.mark.slow
def test_belt_push_target_inside_belt_and_camera_resolvable():
    c = _cell_with_belt_parts()
    try:
        belt = list(c._belt_boxes())
        assert len(belt) >= 4
        items = [it for it in c.items if it.body in belt]
        n_ok = n_none = 0
        for k, it in enumerate(items):
            for lvl in (0.02, 0.04, 0.06):
                pos0, q0 = pb.getBasePositionAndOrientation(it.body, physicsClientId=c.s.cid)
                st = SimpleNamespace(level=lvl, phi=0.7 * k + 3 * lvl)
                info = c.inj._displace(it, st)
                if info is None:
                    n_none += 1
                    continue
                n_ok += 1
                assert np.isclose(np.hypot(*(np.array(info["to"]) - np.array(info["from"]))), lvl)
                others = [b for b in c.s.wc.parts if b != it.body]
                g, lo, hi = _aabb_gap(c, it.body, others)
                assert g >= MOVE_GAP - 1e-9
                assert S.BELT_Y0 < lo[1] and hi[1] < S.BELT_Y1 and hi[0] < S.STOP_X and lo[0] > S.BELT_X0
                pb.resetBasePositionAndOrientation(it.body, pos0, q0, physicsClientId=c.s.cid)  # 還原
        assert n_ok >= 3
        # 推移量遠大於帶寬：沒有合格落點 → 不移動
        it = items[0]
        p0 = pb.getBasePositionAndOrientation(it.body, physicsClientId=c.s.cid)[0]
        assert c.inj._displace(it, SimpleNamespace(level=0.5, phi=0.0)) is None
        assert pb.getBasePositionAndOrientation(it.body, physicsClientId=c.s.cid)[0] == p0
    finally:
        c.close()


@pytest.mark.slow
def test_live_registry_handles_body_id_reuse():
    c = _cell_with_belt_parts(30.0)
    try:
        it = next(x for x in c.items if x.cls != "red")
        b = it.body
        it.done = True
        c._despawn(b)  # 例如換箱移除
        cls_new = "red" if it.cls != "red" else "blue"
        c._spawn({"t": 0.0, "cls": cls_new, "dy": 0.0, "yaw": 0.0})
        new = c.items[-1]
        assert new.body == b  # PyBullet 重用剛釋放的 id
        assert GuardCell._owners(c, b)[0] is it  # 預設查找（清單第一個相符者）找到已移除的舊物件
        assert c._owners(new.body)[0] is new
        assert c._cls_of(new.body) == cls_new
        assert c._owners(-12345) == (None, None)
    finally:
        c.close()


@pytest.mark.slow
def test_permanent_no_close_operator_intervention_and_resume():
    """seed 2、λ = 60 次/小時：第一個故障是永久 no_close（≈ 41 s）→ 6 次閉合失敗 → 夾爪故障升級 → 人員介入
    （縮短的 MTTR）→ 重置後班次繼續、之後有成功技能；no_open 只在指實際閉合時發作。"""
    op = OperatorModel(t_response=4.0, t_fix={"gripper_fault": 6.0})
    c = ShiftFaultCell(scfg=ShiftConfig(seed=2, T_a=15.0, T_shift=100.0),
                       fcfg=FaultConfig(rate_h=60.0, operator=op))
    try:
        m = c.run()
    finally:
        c.close()
    assert m["fault_sched"][0]["kind"] == "no_close_perm"
    f0 = m["faults"][0]
    assert f0["fired"] and f0["cleared_by"] == "operator"
    assert sum(1 for a in m["alarms"] if a["kind"] == "no_close" and a["t"] < f0["t_end"]) >= 6
    it = m["interventions"][0]
    assert it["causes"] == ["gripper_fault"] and np.isclose(it["D"], 10.0)
    assert it["t1"] - it["t0"] >= 10.0
    assert m["n_interventions"] >= 1 and m["downtime"] >= 10.0
    assert np.isclose(m["availability"], 1 - m["downtime"] / 100.0)
    assert m["gripper_fault_end"] is None or m["interventions"][-1]["t0"] > 90
    later = [r for r in m["skill_log"] if r["t0"] - m["t0"] > it["t1"] and r["ok"] and r["action"] != "wait"]
    assert later, "介入後應有成功技能"
    for f in m["faults"]:
        if f["label"] == "no_open_tr" and f["fired"]:
            assert f["skill"] is not None
    assert m["audit_bad"] == [] and m["final_audit"]["abnormal"] == []
