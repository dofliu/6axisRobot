"""T606：SSM 方向性位移（`sixaxis/ssmdir.py`）與避開人員站位的等待姿態（`sixaxis/ssmshift.py`）。"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pybullet as pb
import pytest

from sixaxis import ssm, ssmdir
from sixaxis import ssmshift as SS
from sixaxis.robot import SixAxisRobot
from sixaxis.ssm import SSMConfig, protective_distance, v_limit

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
CFG = SSMConfig(v_max=1.6)


@pytest.fixture(scope="module")
def arm(tmp_path_factory):
    from sixaxis.gripper import write_arm_with_gripper

    cid = pb.connect(pb.DIRECT)
    p = write_arm_with_gripper(SixAxisRobot(), tmp_path_factory.mktemp("u") / "a.urdf")
    body = pb.loadURDF(str(p), useFixedBase=True, physicsClientId=cid)
    yield cid, body
    pb.disconnect(cid)


def _set(cid, body, q, finger=0.0):
    for j in range(6):
        pb.resetJointState(body, j, float(q[j]), physicsClientId=cid)
    for j in (8, 9):
        pb.resetJointState(body, j, finger, physicsClientId=cid)


# ---------------------------------------------------------------------- 外形與距離下界
def test_frames_batch_matches_link_frames():
    r = SixAxisRobot()
    q = np.random.default_rng(0).uniform(-np.pi, np.pi, (20, 6))
    F = ssmdir.frames_batch(r, q)
    for k in range(20):
        np.testing.assert_allclose(F[k], np.array(r.link_frames(q[k])), atol=1e-12)


def test_outline_is_tight_lower_bound(arm):
    """`Outline.distance` ≤ PyBullet 最近距離（容許 1 mm：碰撞邊界圓角），且不致過度保守：
    最近點在膠囊直筒段高度內時，差距中位數 < 15 mm。兩種指位置（張開／閉合）都成立。"""
    cid, body = arm
    rng = np.random.default_rng(1)
    r = SixAxisRobot()
    cap = ssm._capsule(cid, (0, 0), False)
    gap = []
    for _ in range(400):
        q = rng.uniform([-3, -2.6, -2.6, -3, -3, -3], [3, -0.5, 2.6, 3, 3, 3])
        th, rad = rng.uniform(-np.pi, np.pi), rng.uniform(0.5, 1.8)
        h = rad * np.array([np.cos(th), np.sin(th)])
        _set(cid, body, q, rng.choice([0.0, 0.03]))
        pb.resetBasePositionAndOrientation(cap, [*h, ssm.H_H / 2], [0, 0, 0, 1], physicsClientId=cid)
        S = ssm.separation(cid, body, cap)
        D = float(ssmdir.Outline(r, [q]).distance(h)[0])
        assert D <= max(S, 0.0) + 1e-3, (q, h, D, S)  # S < 0（已穿透）時只要求 D ≤ 0
        z = ssmdir.closest(cid, body, cap)[1][1][2]
        if S > 0 and ssm.R_H < z < ssm.H_H - ssm.R_H:
            gap.append(S - D)
    assert len(gap) > 100 and np.median(gap) < 0.015, (len(gap), np.median(gap))
    pb.removeBody(cap, physicsClientId=cid)


def test_closest_equals_separation(arm):
    cid, body = arm
    cap = ssm._capsule(cid, (0.9, 0.2), False)
    _set(cid, body, [0.2, -1.4, -1.6, -1.5, 1.5, 0.0])
    d, (link, pr, ph) = ssmdir.closest(cid, body, cap)
    assert d == ssm.separation(cid, body, cap)
    assert link >= 0 and np.linalg.norm(np.array(pr) - np.array(ph)) == pytest.approx(d, abs=1e-6)
    pb.removeBody(cap, physicsClientId=cid)


# ---------------------------------------------------------------------- 條件（性質 2、3 與界限）
def test_plan_grid_never_slower_than_isotropic():
    """性質 2：只用不分方向的界時，α* ≥ T306a 的 min(1, v_lim(S)/v̄)（格點間距 0.025 以內）；
    S < S₀ 時恆為 0。"""
    g = ssmdir.PlanGrid(CFG)
    for S in np.linspace(0.3, 3.0, 40):
        for vb in (0.05, 0.3, 0.8, 1.6):
            a, iso = g.alpha(S, vb), min(1.0, v_limit(S, CFG) / vb)
            assert a >= iso - 0.025 - 1e-9
            if S < CFG.S0:
                assert a == 0.0


def test_directed_limit_cases():
    """正對：與保護距離公式（機器人反應位移只計 T_cyc）一致；切向：v ≤ (S − S₀) a_s/v_h；
    遠離者最大；S < S₀ 皆為 0。"""
    for S in (0.5, 0.8, 1.2):
        v1, v0, vm = (ssmdir.directed_limit(S, CFG, s) for s in (1.0, 0.0, -1.0))
        need = CFG.S0 + CFG.v_h * v1 / CFG.a_s + v1 * CFG.T_cyc + v1**2 / (2 * CFG.a_s)
        assert need <= S + 1e-9 and S - need < 3e-3
        assert v0 == pytest.approx((S - CFG.S0) * CFG.a_s / CFG.v_h, abs=2e-3)
        assert v_limit(S, CFG) <= v1 <= v0 <= vm
        assert protective_distance(v_limit(S, CFG), CFG) == pytest.approx(S)
    assert all(ssmdir.directed_limit(CFG.S0 - 1e-3, CFG, s) == 0.0 for s in (1.0, 0.0, -1.0))


def test_plan_alpha_satisfies_condition_brute_force():
    """`PlanGrid.alpha` 的結果以獨立的逐毫秒前推驗證：
    由 α* 走一個週期再全力減速，全程 D(x) − v_h t ≥ C + Z_d + Z_r；
    提高 0.1 則（未達 1 時）至少有一個較小的 α 違反。"""
    g = ssmdir.PlanGrid(CFG)
    rng = np.random.default_rng(3)
    lim = CFG.C + CFG.Z_d + CFG.Z_r

    def margin(a, vb, x, D):
        t, s, b, m = CFG.T_r - CFG.T_cyc, 0.0, a, np.inf
        n = 0
        while b > 0:
            s += b * 1e-3
            t += 1e-3
            n += 1
            if n > 10:
                b -= CFG.a_s / vb * 1e-3
            m = min(m, np.interp(s, x, D) - CFG.v_h * t)
        return m - lim

    n_cut = 0
    for _ in range(60):
        vb, S = rng.uniform(0.3, 1.6), rng.uniform(0.45, 1.6)
        x = np.arange(0, 0.6, 0.01)
        w = rng.uniform(-1, 1, 3)
        rate = np.clip(vb * (w[0] + w[1] * np.sin(8 * x + 6 * w[2])), -vb, vb)
        D = S - np.concatenate([[0.0], np.cumsum(rate[:-1] * 0.01)])
        a = g.alpha(S, vb, x, D)
        for b in np.linspace(0.02, 1.0, 20) * a:
            assert margin(b, vb, x, D) >= -3e-3
        if a < 0.9:
            n_cut += 1
            assert min(margin(b, vb, x, D) for b in np.linspace(a, a + 0.1, 11)[1:]) < 1e-3
    assert n_cut > 20


# ---------------------------------------------------------------------- 性質 1（證偽試驗）與反例
@pytest.mark.slow
def test_kinematic_falsification_and_counterexample():
    """最壞人員（追趕／直衝、v_h = 1.6 m/s、量測恆高估 Z_d）：ssm、dir 運動中最小分離距離 ≥ C；
    字面做法 dirn 在同樣的例子中會碰到人員（反例）。靜止人員：dir 完成時間不長於 ssm。"""
    import t606_report as R

    C = CFG.C
    rows = [R.kin_case(s) for s in range(12)]
    for p in ("ssm", "tight", "dir"):
        for h in R.HUMANS:
            assert min(r[f"{p}_{h}"][0] for r in rows) >= C
    assert min(r["dirn_chase"][0] for r in rows) < 0.0
    t = [(r["dir_still"][1], r["ssm_still"][1]) for r in rows if r["ssm_still"][2]]
    assert all(a <= b + 1e-6 for a, b in t) and sum(b - a for a, b in t) > 0.5


@pytest.mark.slow
def test_bench_near_faster_and_safe():
    """T306a 試驗台（含物理、感測延遲與雜訊）：相鄰工位作業，dir 比 ssm 快且運動中最小分離距離 ≥ C；
    dirn 被接受為策略但只供反例；未知策略拒絕。"""
    from dataclasses import replace

    cfg = replace(SSMConfig(), v_max=0.95)
    m = {p: ssm.run_bench(p, "near", 1.2, 0.0, n=3, cfg=cfg) for p in ("ssm", "dir")}
    assert all(x["ok"] and x["min_S_moving"] >= cfg.C and x["n_contact_moving"] == 0 for x in m.values())
    assert m["dir"]["t_done"][-1] < m["ssm"]["t_done"][-1] - 0.3
    with pytest.raises(ValueError):
        ssm.SSMBench("dirx", ())


# ---------------------------------------------------------------------- 等待姿態
def test_clear_pose_geometry(arm):
    """`WAIT_S` 與門外點姿態的實際距離相符；`Q_CLEAR` 讓 L2 以後的連桿離每個站位 ≥ S₀，但料箱 B 站位的人員離
    肩部外殼（與姿態無關）仍 < S₀——所以等待姿態不能讓手臂在料箱 B 換箱時啟動。"""
    from sixaxis.sorting import ik_near
    from sixaxis.tending import P_OUT, Q_REF

    cid, body = arm
    q0 = ik_near(P_OUT, 0.0, Q_REF)

    def seps(q, stand):
        _set(cid, body, q)
        cap = ssm._capsule(cid, stand, False)
        d = {}
        for c in pb.getClosestPoints(body, cap, 4.0, physicsClientId=cid):
            if c[3] >= 0:
                d[c[3] > 0] = min(d.get(c[3] > 0, 9.0), c[8])
        pb.removeBody(cap, physicsClientId=cid)
        return d[False], d[True]  # L1、L2+

    for nm, a in SS.ACCESS.items():
        assert min(seps(q0, a.stand)) == pytest.approx(SS.WAIT_S[nm], abs=2e-3)
        assert seps(SS.Q_CLEAR, a.stand)[1] >= CFG.S0
    l1 = [seps(q, SS.ACCESS["binB"].stand)[0] for q in (q0, SS.Q_CLEAR, np.zeros(6))]
    assert max(l1) - min(l1) < 1e-3 and max(l1) < CFG.S0


@pytest.mark.slow
def test_clear_pose_skill():
    """無事可做且人員正走向料箱 B：退到等待姿態（直線關節路徑，不需規劃），
    人員在站位時靜止手臂的分離距離由 0.24 m 增為 > 0.40 m；
    之後下料先回門外點（由門外點直線進機台是下料技能的前提）。沒有人員時不移動。"""
    from sixaxis.shift import ShiftConfig
    from sixaxis.shiftfault import FaultConfig
    from sixaxis.tending import P_OUT

    c = SS.CobotShiftCell(scfg=ShiftConfig(seed=0, T_shift=60.0), fcfg=FaultConfig(rate_h=0.0),
                          crew=SS.CrewConfig(policy="dir", ssm=CFG, wait_pose="clear"))
    bb = {"machine": "BUSY", "t_rem": 20.0}
    try:
        c.sk_wait(bb)
        assert c.n_clear == 0 and np.linalg.norm(c.tcp() - np.array(P_OUT)) < 0.01
        a = SS.ACCESS["binB"]
        j = SS.HumanJob("binB", "binB", c.t, c.t + SS.walk_time(a), c.t + 10.0)
        c.hjobs.append(j)
        c.layer.dispatch(j)
        c.sk_wait(bb)
        assert c.n_clear == 1 and c._at_clear() and not c.motion_log[-1]["planned"] and c.motion_log[-1]["ok"]
        while c.t < j.t_done:
            c.sk_wait(bb)
        assert c.n_clear == 1 and c._at_clear()
        assert 0.40 < j.min_S < CFG.S0 and j.min_S_moving >= CFG.C
        while not j.gone:
            c.sk_wait(bb)
        seen = []
        c.unload = lambda: seen.append(c.tcp())  # 不實際下料：只檢查起點
        c.sk_unload(bb)
        assert np.linalg.norm(seen[0] - np.array(P_OUT)) < 0.01
    finally:
        c.close()
    with pytest.raises(ValueError):
        SS.CobotShiftCell(scfg=ShiftConfig(seed=0, T_shift=10.0), fcfg=FaultConfig(),
                          crew=SS.CrewConfig(wait_pose="x"))
    with pytest.raises(ValueError):
        SS.CobotShiftCell(scfg=ShiftConfig(seed=0, T_shift=10.0), fcfg=FaultConfig(),
                          crew=SS.CrewConfig(policy="dirn"))


def test_report_json_supports_the_conclusions():
    """報告資料：ssm／dir 在證偽試驗、試驗台、班次都 ≥ C 且無接觸，dirn 有低於 C 的反例；
    方向性的損失時間區間含 0、等待姿態的區間在 0 以上；ssm 種子 1–3 逐位元重現 T306b。"""
    import json

    d = json.loads((Path(__file__).resolve().parents[1]
                    / "docs/test-reports/data/2026-12-30_T606.json").read_text(encoding="utf-8"))
    C, k, b = d["C"], d["kin"]["summary"], d["bench"]
    assert C == CFG.C
    for p in ("ssm", "dir"):
        assert all(k[f"{p}_{h}"]["min"] >= C for h in ("chase", "line", "still"))
        assert all(b["visits"][f"{s}_{p}"]["min_S_moving"] >= C
                   for s in ("A_visit", "B_visit", "near", "pass"))
        assert all(b["intrude"][f"{p}_{v}"]["min"] >= C for v in (0.8, 1.2, 1.6))
    assert k["dirn_chase"]["n_below_C"] > 1000
    assert sum(b["intrude"][f"dirn_{v}"]["n_contact"] for v in (0.8, 1.2, 1.6)) > 0
    runs = [r for r in d["cells"]["runs"] if r["cond"] != "none"]
    assert len(runs) == 18 and all(r["min_S_moving"] >= C and r["n_contact_moving"] == 0 for r in runs)
    P = d["cells"]["pairs"]
    assert P["dir-ssm"]["t_lost"]["lo"] < 0 < P["dir-ssm"]["t_lost"]["hi"]
    assert P["dirc-dir"]["t_lost"]["lo"] > 0
    assert len(d["cells"]["repro"]) == 3
    assert all(r["same_fin_times"] and r["d_t_lost"] == 0 == r["d_min_S"]
               for r in d["cells"]["repro"].values())
    assert sum(r["t_lost_S0"] for r in runs) > 0.7 * sum(r["t_lost"] for r in runs)
