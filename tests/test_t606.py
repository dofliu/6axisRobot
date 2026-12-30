"""T606：SSM 方向性位移（`sixaxis/ssmdir.py`）與避開人員站位的等待姿態（`sixaxis/ssmshift.py`）。"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pybullet as pb
import pytest

from sixaxis import ssm, ssmdir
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
