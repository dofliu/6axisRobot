"""T601a：MuJoCo 模型與 robot.py／PyBullet 的一致性（跨引擎驗證）。

檢驗的性質（報告 docs/test-reports/2026-12-20_T601a.md 的主張）：
* MJCF 由 DH 直接產生，與 robot.py 在參數、FK、Jacobian、質量矩陣、逆/正動力學、能量上一致到捨入誤差；
* MuJoCo 的 URDF 匯入器與 PyBullet 載入同一個 URDF 時逆動力學一致到捨入誤差；
* PyBullet 與 RNE 的 1e-5 N·m 差異完全來自 URDF 法蘭的 1e-6 kg 佔位質量；
* PyBullet 的步進＝半隱式歐拉：與 MuJoCo Euler 同步長時軌跡一致；歐拉為一階、RK4 為四階；
* 自由擺動對初始條件敏感（線性區放大倍率與 δ0 無關、2 s 時 > 1e3），故長時間軌跡比對只能用短時窗。
"""

from __future__ import annotations

import mujoco
import numpy as np
import pybullet as pb
import pytest

from sixaxis.mjsim import MJCF_PATH, MJRobot, build_mjcf
from sixaxis.pbsim import PBRobot

Q0 = np.array([0.3, -0.4, 0.8, -0.5, 0.6, 0.2])
QD0 = np.array([0.5, -0.3, 0.4, 1.0, -0.8, 0.6])


@pytest.fixture(scope="module")
def mj(robot):
    return MJRobot(robot)


@pytest.fixture(scope="module")
def mju(robot):
    return MJRobot(robot, source="urdf")


def _pb_massless(robot):
    p = PBRobot(robot)
    pb.changeDynamics(p.id, 6, mass=0.0, localInertiaDiagonal=[0.0, 0.0, 0.0], physicsClientId=p.cid)
    return p


def test_committed_mjcf_up_to_date_and_loads(robot):
    assert MJCF_PATH.read_text(encoding="utf-8") == build_mjcf(robot, meshdir="meshes")
    m = mujoco.MjModel.from_xml_path(str(MJCF_PATH))
    assert m.nmesh > 10 and m.njnt == 6 and m.nu == 0
    assert m.opt.disableflags & int(mujoco.mjtDisableBit.mjDSBL_CONTACT)
    assert np.allclose(m.opt.gravity, [0, 0, -9.81], atol=0, rtol=0)
    assert not m.jnt_limited.any() and not m.dof_damping.any() and not m.dof_armature.any()


def test_compiled_params_match_robot(robot, mj):
    for i, b in enumerate(mj.body):
        m = mj.m
        assert m.body_mass[b] == robot.m[i]
        assert np.abs(m.body_ipos[b] - robot.com[i]).max() < 1e-15
        R = np.zeros(9)
        mujoco.mju_quat2Mat(R, m.body_iquat[b])
        R = R.reshape(3, 3)
        assert np.abs(R @ np.diag(m.body_inertia[b]) @ R.T - robot.I_link[i]).max() < 1e-15
        assert np.abs(m.body_pos[b] - robot.pF[i]).max() < 1e-15


def test_fk_jacobian_match_robot(robot, mj, mju):
    rng = np.random.default_rng(601)
    for q in rng.uniform(-np.pi, np.pi, (60, 6)):
        Ls = robot.link_frames(q)
        assert np.abs(mj.fk(q) - Ls[6]).max() < 1e-14
        assert max(np.abs(mj.link_pose(k) - Ls[k]).max() for k in range(6)) < 1e-14
        assert np.abs(mju.fk(q) - Ls[6]).max() < 1e-14
        assert max(np.abs(a - b).max() for a, b in zip(mj.com_positions(q), robot.com_positions(q))) < 1e-14
        assert np.abs(mj.jacobian(q) - robot.jacobian(q)).max() < 1e-13


def test_dynamics_match_rne(robot, mj):
    rng = np.random.default_rng(602)
    for _ in range(60):
        q, qd, qdd = rng.uniform(-np.pi, np.pi, 6), rng.uniform(-2, 2, 6), rng.uniform(-5, 5, 6)
        assert np.abs(mj.inverse_dynamics(q, qd, qdd) - robot.rne(q, qd, qdd)).max() < 1e-11
        assert np.abs(mj.mass_matrix(q) - robot.mass_matrix(q)).max() < 1e-13
        assert np.abs(mj.gravity_torque(q) - robot.gravity_torque(q)).max() < 1e-11
        assert np.abs(np.array(mj.energy(q, qd)) - np.array(robot.energy(q, qd))).max() < 1e-11
        tau = rng.uniform(-0.5, 0.5, 6) * robot.tau_max
        a = robot.forward_dynamics(q, qd, tau)
        assert np.linalg.norm(mj.forward_dynamics(q, qd, tau) - a) / np.linalg.norm(a) < 1e-11


def test_flange_placeholder_mass_explains_pybullet_gap(robot, mj, mju):
    """PB − RNE（~1e-5 N·m）＝MJf − MJ（法蘭 1e-6 kg 效應）；去掉佔位質量後 PB ≡ RNE。"""
    mjf = MJRobot(robot, flange_mass=robot.p.flange_mass)
    pbr, pb0 = PBRobot(robot), _pb_massless(robot)
    rng = np.random.default_rng(603)
    gap = 0.0
    for _ in range(60):
        q, qd, qdd = rng.uniform(-np.pi, np.pi, 6), rng.uniform(-2, 2, 6), rng.uniform(-5, 5, 6)
        tr, tp = robot.rne(q, qd, qdd), pbr.inverse_dynamics(q, qd, qdd)
        tm, tf = mj.inverse_dynamics(q, qd, qdd), mjf.inverse_dynamics(q, qd, qdd)
        gap = max(gap, np.abs(tp - tr).max())
        assert np.abs((tp - tr) - (tf - tm)).max() < 1e-11
        assert np.abs(mju.inverse_dynamics(q, qd, qdd) - tp).max() < 1e-11  # 同一 URDF、兩引擎
        assert np.abs(pb0.inverse_dynamics(q, qd, qdd) - tr).max() < 1e-11
    assert gap > 1e-6  # 差異確實存在（T002：1.3e-5 N·m）
    pbr.close()
    pb0.close()


def test_pybullet_link_frame_single_precision_report(robot):
    """PyBullet 質心位置是倍精度，但 getLinkState 的連桿座標系有單精度捨入：
    q = 0 時 link2 原點誤差＝float32 捨入。"""
    p = PBRobot(robot)
    p.set_state(np.zeros(6))
    s = pb.getLinkState(p.id, 0, computeForwardKinematics=1, physicsClientId=p.cid)
    assert np.abs(np.array(s[0]) - robot.com_positions(np.zeros(6))[0]).max() < 1e-15
    err = abs(p.link_pose(1)[2, 3] - robot.pF[1][2])
    assert err == pytest.approx(abs(2 * float(np.float32(robot.com[0][2])) - robot.pF[1][2]), rel=1e-6)
    assert 1e-10 < err < 1e-7
    p.close()


def test_same_integrator_same_trajectory(robot, mj, mju):
    """同模型同積分器：MuJoCo RK4 ≡ robot.py RK4；PyBullet ≡ MuJoCo Euler（同一 URDF／法蘭無質量兩種）。"""
    _, qr, _ = robot.simulate(Q0, QD0, 1e-3, 150)
    _, qm, _ = mj.free_swing(Q0, QD0, 1e-3, 150, integrator="rk4")
    assert np.abs(qm - qr).max() < 1e-12
    pbr, pb0 = PBRobot(robot), _pb_massless(robot)
    _, qp, _ = pbr.free_swing(Q0, QD0, 1e-3, 500)
    _, qu, _ = mju.free_swing(Q0, QD0, 1e-3, 500, integrator="euler")
    assert np.abs(qp - qu).max() < 1e-10
    _, qp0, _ = pb0.free_swing(Q0, QD0, 1e-3, 500)
    _, qe, _ = mj.free_swing(Q0, QD0, 1e-3, 500, integrator="euler")
    assert np.abs(qp0 - qe).max() < 1e-10
    assert np.abs(qp - qe).max() > 1e-7  # 法蘭佔位質量本身造成的分離（0.5 s 時約 1.6e-5 rad）
    pbr.close()
    pb0.close()


def test_integrator_orders_and_energy(mj):
    """歐拉一階、RK4 四階（t = 0.2 s，對 RK4 1e-5 s 參考解）；RK4 1 ms 能量漂移 < 1e-6（T002 判準 1e-5）。"""
    T = 0.2
    _, qref, _ = mj.free_swing(Q0, QD0, 1e-5, int(T / 1e-5), integrator="rk4")
    err = {}
    for integ in ("euler", "rk4"):
        for dt in (1e-3, 5e-4):
            _, q, _ = mj.free_swing(Q0, QD0, dt, int(round(T / dt)), integrator=integ)
            err[integ, dt] = np.abs(q[-1] - qref[-1]).max()
    assert 1.8 < err["euler", 1e-3] / err["euler", 5e-4] < 2.2
    assert 13 < err["rk4", 1e-3] / err["rk4", 5e-4] < 19
    _, q, qd = mj.free_swing(Q0, QD0, 1e-3, 2000, integrator="rk4")
    E = np.array([sum(mj.energy(a, b)) for a, b in zip(q[::20], qd[::20])])
    assert (E.max() - E.min()) / E[0] < 1e-6


def test_free_swing_is_sensitive_to_initial_conditions(mj):
    """線性化區的放大倍率與 δ0 無關，且 2 s 內放大 > 1e3（T002 的 2 s 發散不是模型差異）。"""
    _, qa, _ = mj.free_swing(Q0, QD0, 2e-4, 10000, integrator="rk4", sample_every=50)
    gains = []
    for d0 in (1e-11, 1e-8):
        _, qb, _ = mj.free_swing(Q0 + d0, QD0, 2e-4, 10000, integrator="rk4", sample_every=50)
        gains.append(np.abs(qb[-1] - qa[-1]).max() / d0)
    assert gains[0] == pytest.approx(gains[1], rel=0.02)
    assert gains[0] > 1e3


def test_render_scene_compiles_with_meshes(robot):
    m = MJRobot(robot, visual=True, floor=True).m
    assert m.nmesh > 10 and m.ngeom > 40 and m.ntex >= 2
