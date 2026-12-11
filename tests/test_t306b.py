"""T306b：班次整合——人員實際走入工作站＋SSM 安全層（`sixaxis/ssmshift.py`）。"""

from __future__ import annotations

import numpy as np
import pybullet as pb
import pytest

from sixaxis import ssmshift as SS
from sixaxis.shift import ShiftConfig
from sixaxis.ssm import SSMConfig


def _static():
    from sixaxis.scenarios import workcell_boxes
    from sixaxis.shift import pallet_box
    from sixaxis.taskcell import bin_boxes
    from sixaxis.tending import machine_boxes

    return ([b for b in workcell_boxes() if b.name != "cube"] + machine_boxes("both") + bin_boxes()
            + [pallet_box()])


# ---------------------------------------------------------------------- 站位與路線
def test_access_points_and_routes_clear():
    """站位：人員膠囊俯視圓離所有家具 ≥ 50 mm；待命點 → 站位直線全程同樣淨空；
    走入時間短於更換時間；待命點在固定保護區外（距手臂 ≥ R_stop）。"""
    boxes = _static()
    sc = ShiftConfig()
    for nm, a in SS.ACCESS.items():
        c, who = SS.footprint_clearance(a.stand, boxes)
        assert c >= 0.05 - 1e-9, (nm, c, who)
        assert SS.route_clearance(a, boxes) >= 0.05 - 1e-9, nm
    assert SS.walk_time(SS.ACCESS["binA"]) < sc.T_bin_swap
    assert SS.walk_time(SS.ACCESS["binB"]) < sc.T_bin_swap
    assert SS.walk_time(SS.ACCESS["pallet"]) < sc.T_pallet_swap
    from sixaxis.ssm import protective_distance

    R_stop = protective_distance(1.6, SSMConfig())
    for a in SS.ACCESS.values():
        assert np.hypot(*a.home) - 0.25 - 0.95 > R_stop


def test_footprint_clearance_geometry():
    from sixaxis.planning import Box

    b = [Box((0.0, 0.0, 0.5), (0.1, 0.2, 0.5), "b")]
    assert SS.footprint_clearance((0.5, 0.0), b, 0.25)[0] == pytest.approx(0.15)
    assert SS.footprint_clearance((0.4, 0.5), b, 0.25)[0] == pytest.approx(np.hypot(0.3, 0.3) - 0.25)
    assert SS.footprint_clearance((0.0, 0.0), b, 0.25)[0] < 0


def test_job_path_timing():
    """換箱作業：t_appear 在待命點、t_arrive 到站位、t_done（= 出現 + T_swap）仍在站位、t_gone 回到待命點。"""
    a = SS.ACCESS["binA"]
    Tw = SS.walk_time(a)
    j = SS.HumanJob("binA", "binA", 100.0, 100.0 + Tw, 110.0)
    p = j.path()
    np.testing.assert_allclose(p.pos(100.0), a.home)
    np.testing.assert_allclose(p.pos(100.0 + Tw), a.stand, atol=1e-9)
    np.testing.assert_allclose(p.pos(109.99), a.stand, atol=1e-9)
    assert j.t_gone == pytest.approx(110.0 + Tw)
    np.testing.assert_allclose(p.pos(j.t_gone + 1e-6), a.home, atol=1e-9)
    assert np.linalg.norm(p.vel(100.0 + Tw / 2)) == pytest.approx(SS.V_WALK)


# ---------------------------------------------------------------------- 相機
@pytest.mark.slow
def test_humans_never_in_belt_camera(tmp_path):
    """人員在任一站位或路線上（每 0.25 m 取樣）都不出現在輸送帶末端相機影像中（分割遮罩無人員/頭部像素）。"""
    from sixaxis.shiftfault import FaultConfig

    c = SS.CobotShiftCell(scfg=ShiftConfig(seed=0, T_shift=10.0), fcfg=FaultConfig(),
                          crew=SS.CrewConfig(policy="ssm", visible=True))
    try:
        ids = list(c.layer.vis[0])
        n = 0
        for a in SS.ACCESS.values():
            d = np.hypot(a.home[0] - a.stand[0], a.home[1] - a.stand[1])
            for u in np.linspace(0.0, 1.0, int(d / 0.25) + 1):
                xy = np.asarray(a.stand) + u * (np.asarray(a.home) - np.asarray(a.stand))
                c.layer.place(0, xy)
                seg = c.cam.capture(c.s.cid)[2]
                assert not np.isin(seg, ids).any(), xy
                n += 1
        assert n > 40
        # 對照：人員站在輸送帶末端旁 0.3 m（視錐內）時相機看得到（測試本身有效）
        c.layer.place(0, (0.41, 0.45 + 0.30))
        assert np.isin(c.cam.capture(c.s.cid)[2], ids).any()
    finally:
        c.close()


# ---------------------------------------------------------------------- 安全層（動態人員）
def test_crew_layer_dispatch_grow_and_park(tmp_path):
    """同時 5 件作業（池 4 人）→ 動態增加 1 人；作業結束後全部停放（地面下、遠處），
    感測/控制只用 4.5 m 內的人員；人員站在料箱 A 時手臂靜止也不得啟動（S_est < S₀）。"""
    from sixaxis.commands import Executor
    from sixaxis.graspsim import GraspScene

    s = GraspScene(workcell=True, urdf_path=tmp_path / "a.urdf")
    try:
        ex = Executor(s)
        L = SS.CrewLayer(s, ex, "ssm", SSMConfig(), 0, lambda: None, lambda b: None, n_pool=4)
        jobs = []
        for k, nm in enumerate(("binA", "binB", "pallet", "belt", "machine")):
            a = SS.ACCESS[nm]
            t0 = s.t + 0.01 * k
            jobs.append(SS.HumanJob(nm, nm, t0, t0 + SS.walk_time(a), t0 + SS.walk_time(a) + 1.0))
            L.dispatch(jobs[-1])
        s.wait(0.2)
        assert len(L.humans) == 5 and L.n_grow == 1 and len(L.active()) == 5
        while any(not j.gone for j in jobs):
            s.wait(0.5)
            if all(j.t_arrive < s.t < j.t_done for j in jobs[:1]):
                assert L.S_est < L.cfg.S0 and L.target == 0.0
        assert L.active() == [] and len(L.done_jobs) == 5
        for h in L.humans:
            z = pb.getBasePositionAndOrientation(h.body, physicsClientId=L.wcid)[0][2]
            assert z == pytest.approx(-10.0)
        s.wait(0.2)
        assert L.S_est == 4.0 and L.target == 1.0
        for j in jobs:
            assert j.min_S < 4.0
        L.detach()
        L.close()
    finally:
        s.close()


# ---------------------------------------------------------------------- 班次整合
def _cell(placements, T, policy="ssm", **kw):
    from sixaxis.shiftfault import belt_cell

    return belt_cell(placements, T_shift=T, deadlock_fix=True, cell_cls=SS.CobotShiftCell,
                     cell_kw={"crew": SS.CrewConfig(policy=policy, ssm=SSMConfig(v_max=1.6))}, **kw)


SEED1 = [("blue", (0.4775, 0.44749), 2 * np.arctan2(-0.06867, 0.99764)),
         ("red", (0.47516, 0.5069), 2 * np.arctan2(-0.01877, 0.99982))]


@pytest.mark.slow
def test_deadlock_intervention_walk_in(monkeypatch):
    """F007 死結試驗台（seed 1 位姿）：升級後不做全線保護停止——人員於 t_call + t_response 走到輸送帶末端站位、
    停留 t_fix、於 t_call + D 移走建議的紅件後走出；手臂未等待（t_await = 0）、運動中最小分離距離 ≥ C；
    藍件於處置後被分類（人員仍在走出時手臂已減速運動）。縮短 DL_ESC 與人員時間以加速。"""
    import sixaxis.shift as SH
    import sixaxis.shiftfault as SF
    from sixaxis.shiftfault import OperatorModel

    monkeypatch.setattr(SH, "DL_ESC", 8.0)
    monkeypatch.setattr(SF, "DL_ESC", 8.0)
    c = _cell(SEED1, 45.0)
    c.fcfg.operator = OperatorModel(t_response=6.0, t_fix_default=4.0)
    try:
        m = c.run()
    finally:
        c.close()
    calls = [o for o in m["operator"] if o["why"] == "grasp_deadlock"]
    assert len(calls) == 1
    iv = [j for j in m["jobs"] if j["kind"] == "intervene"]
    assert len(iv) == 1 and iv[0]["access"] == "belt" and iv[0]["fixed"]
    j = iv[0]
    assert j["t_done"] - j["t_arrive"] == pytest.approx(4.0)
    assert m["interventions"] == [] and m["t_await"] == 0.0
    assert [(r["cls"], r["why"]) for r in m["removed"]] == [("red", "grasp_deadlock")]
    assert m["iv_log"][0]["t_fix"] >= j["t_done"] - 1e-6
    assert m["sorted"] == 1
    assert m["ssm"]["min_S_moving"] >= SSMConfig().C
    assert m["ssm"]["n_contact_moving"] == 0


@pytest.mark.slow
def test_gripper_fault_await_and_reset(monkeypatch):
    """永久 no_close：夾爪故障升級 → 手臂原地等待（do_await），人員走到離 TCP 最近的站位、
    於 t_call + D 重置夾爪 → 手臂退離後恢復工作（之後有成功的技能）；介入期間沒有全線保護停止紀錄。"""
    import sixaxis.shiftfault as SF
    from sixaxis.shiftfault import FaultConfig, OperatorModel

    monkeypatch.setattr(SF, "fault_schedule", lambda *a, **k: [{"t": 0.5, "kind": "no_close_perm"}])
    op = OperatorModel(t_response=6.0, t_fix={"gripper_fault": 4.0})
    c = SS.CobotShiftCell(scfg=ShiftConfig(seed=1, T_a=15.0, T_shift=60.0),
                          fcfg=FaultConfig(rate_h=20.0, operator=op),
                          crew=SS.CrewConfig(policy="ssm", ssm=SSMConfig(v_max=1.6), visible=False))
    try:
        m = c.run()
    finally:
        c.close()
    assert [o["why"] for o in m["operator"]][:1] == ["gripper_fault"]
    assert m["iv_log"] and m["iv_log"][0]["gripper_reset"]
    j = next(j for j in m["jobs"] if j["kind"] == "intervene")
    assert j["t_done"] - (j["t_arrive"] - 6.0) == pytest.approx(10.0)
    assert 5.0 < m["t_await"] <= 10.0 + 1.0
    t_fix = m["iv_log"][0]["t_fix"] + m["t0"]
    assert any(r["ok"] and r["t0"] > t_fix and r["action"] in ("load", "refill", "sort")
               for r in m["skill_log"])
    assert m["interventions"] == []
    assert m["ssm"]["n_contact_moving"] == 0


@pytest.mark.slow
def test_observer_none_bitwise_identical_to_t305b():
    """policy = 'none'（只觀測、安全世界與物理模擬分開）：手臂運動與 T305b 逐位元相同，
    含一次人員走入換箱（seed 1 前 80 s：料箱 B 於 ≈ 73 s 滿箱 → 人員走入）。"""
    from sixaxis.shiftfault import FaultConfig, run_fault_shift

    sc = ShiftConfig(seed=1, T_a=15.0, T_shift=80.0)
    a = run_fault_shift(sc, FaultConfig())
    b = SS.run_cobot_shift(sc, FaultConfig(), SS.CrewConfig(policy="none"))
    for k in ("skill_log", "alarms", "fin_times", "pallet", "t_end", "exchanges"):
        assert a[k] == b[k], k
    assert b["n_entries"]["binB"] == 1 and b["jobs"][0]["min_S"] < 1.0
    assert b["ssm"]["t_lost"] == 0.0


def test_overlapping_interventions_do_not_duplicate_state_causes():
    """機台封鎖（狀態）已由尚未處置的介入涵蓋時，人員出發後的新呼叫另派一人但不重複計入 machine_blocked
    （不加 t_fix、站位依新呼叫＝輸送帶末端）；人員出發前的新呼叫併入同一次介入（停留延長）。"""
    from sixaxis.shiftfault import FaultConfig

    c = SS.CobotShiftCell(scfg=ShiftConfig(seed=0, T_shift=10.0), fcfg=FaultConfig(),
                          crew=SS.CrewConfig(policy="ssm"))
    try:
        op = c.fcfg.operator
        c.blocked = True
        c.operator.append({"t": c.t, "why": "part_lost", "src": "machine"})
        c._dispatch_calls()
        j1 = c.hjobs[-1]
        assert j1.causes == ["part_lost", "machine_blocked"] and j1.access == "machine"
        assert j1.t_done - j1.t_call == pytest.approx(op.duration(["part_lost", "machine_blocked"]))
        c.operator.append({"t": c.t, "why": "pick_failed"})  # 出發前：併入
        c._dispatch_calls()
        assert len(c.hjobs) == 1 and j1.causes == ["part_lost", "pick_failed", "machine_blocked"]
        j1.t_appear = c.t - 1.0  # 視為已出發
        c.layer.pending.clear()
        c.operator.append({"t": c.t, "why": "grasp_deadlock"})
        c._dispatch_calls()
        j2 = c.hjobs[-1]
        assert j2 is not j1 and j2.causes == ["grasp_deadlock"] and j2.access == "belt"
        assert j2.t_done - j2.t_call == pytest.approx(op.duration(["grasp_deadlock"]))
    finally:
        c.close()
