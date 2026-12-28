"""F011a 驅動系統選項：來源換算、軸向張量動力學、自由運動與精確模型一致、預設關閉不變、設定傳到底層。"""

import tempfile
from pathlib import Path

import numpy as np
import pybullet as pb
import pytest

from sixaxis import drivetrain as DT
from sixaxis import speedaudit as A
from sixaxis.compare import run_compare_episode
from sixaxis.graspsim import GraspScene
from sixaxis.pbsim import PBRobot
from sixaxis.rlenv import ReachEnv
from sixaxis.rlpick import PickEnv, ScriptedPickPolicy
from sixaxis.robot import SixAxisRobot

DT_SIM = 1e-3


def test_reference_values_and_options():
    """N²(J_M + J_WG) 的手算值；兩個獨立來源腕部相差 < 12 %、基座三軸 < 30 %；選項解析。"""
    assert DT.ROTOR_UR5[0] == pytest.approx(10201 * 2.137e-4, rel=1e-12)
    assert DT.ROTOR_UR5[5] == pytest.approx(10201 * 2.297e-5, rel=1e-12)
    rel = np.abs(DT.ROTOR_UR5E / DT.ROTOR_UR5 - 1.0)
    assert rel[3:].max() < 0.12 and rel[:3].max() < 0.30
    assert DT.rotor_inertia(None) is None
    assert np.array_equal(DT.rotor_inertia(0.5), 0.5 * DT.ROTOR_UR5)
    assert np.array_equal(DT.rotor_inertia([0.1] * 6), np.full(6, 0.1))
    for bad in (0.0, -1.0, [0.1] * 5, [0.1, 0.1, 0.1, 0.1, 0.1, 0.0]):
        with pytest.raises(ValueError):
            DT.rotor_inertia(bad)


def test_axial_dynamics_match_rne():
    """封閉式 axial_id／axial_mass ＝ 在自寫 RNE 的連桿慣性張量加 D z zᵀ 後的差。"""
    r0, r1 = SixAxisRobot(), SixAxisRobot()
    D = np.array([2.0, 1.5, 1.8, 0.3, 0.2, 0.1])
    for i in range(6):
        r1.I_link[i] = r1.I_link[i] + D[i] * np.diag([0.0, 0.0, 1.0])
    rng = np.random.default_rng(0)
    for _ in range(20):
        q, qd, qdd = rng.uniform(-3, 3, 6), rng.uniform(-3, 3, 6), rng.uniform(-9, 9, 6)
        assert np.abs(r1.rne(q, qd, qdd) - r0.rne(q, qd, qdd) - DT.axial_id(D, q, qd, qdd)).max() < 1e-11
        assert np.abs(r1.mass_matrix(q) - r0.mass_matrix(q) - DT.axial_mass(D, q)).max() < 1e-11


def _pbr(tmp_path) -> PBRobot:
    p = PBRobot(urdf=tmp_path / "arm.urdf")
    p.make_frictionless()
    pb.setTimeStep(DT_SIM, physicsClientId=p.cid)
    return p


def test_free_motion_equals_exact_armature(tmp_path):
    """無接觸時 PyBullet 受控體一步的加速度 ＝ (M + diag D)⁻¹(τ − h)（獨立的 robot.py 計算）。

    若不做 plant_torque 換算，軸向張量的耦合會造成明顯差異（負對照）。"""
    p, r, rng = _pbr(tmp_path), SixAxisRobot(), np.random.default_rng(1)
    D = DT.ROTOR_UR5
    DT.install(p, 1.0)
    worst = raw = 0.0
    for _ in range(15):
        q, qd, tau = rng.uniform(-3, 3, 6), rng.uniform(-2, 2, 6), rng.uniform(-20, 20, 6)
        a = np.linalg.solve(r.mass_matrix(q) + np.diag(D), tau - r.bias_torque(q, qd))
        for motor in (True, False):
            p.set_state(q, qd)
            if motor:
                p.apply_torques(tau)
            else:
                pb.setJointMotorControlArray(p.id, p.joints, pb.TORQUE_CONTROL, forces=tau.tolist(),
                                             physicsClientId=p.cid)
            p.step()
            e = float(np.abs((p.get_state()[1] - qd) / DT_SIM - a).max())
            worst, raw = (max(worst, e), raw) if motor else (worst, max(raw, e))
    p.close()
    assert worst < 1e-3  # URDF 法蘭 1e-6 kg 佔位質量造成 1e-5 量級
    assert raw > 1.0


def test_free_trajectory_matches_mujoco_armature(tmp_path):
    """同一力矩時間序列：PyBullet（近似＋換算）與 MuJoCo（原生 armature）0.5 s 軌跡一致。"""
    mujoco = pytest.importorskip("mujoco")
    from sixaxis.mjsim import MJRobot

    p, m = _pbr(tmp_path), MJRobot()
    DT.install(p, 1.0)
    m.m.dof_armature[m.dof] = DT.ROTOR_UR5
    m.m.opt.integrator = mujoco.mjtIntegrator.mjINT_EULER
    m.m.opt.timestep = DT_SIM
    q0 = np.array([0.3, -1.2, 1.4, -1.0, 1.1, 0.2])
    p.set_state(q0)
    m.d.qpos[m.qadr], m.d.qvel[m.dof] = q0, 0.0
    for k in range(500):
        tau = np.array([40.0, -60.0, -25.0, 5.0, -3.0, 2.0]) * np.sin(6.0 * k * DT_SIM + np.arange(6))
        p.apply_torques(tau)
        p.step()
        m.d.qfrc_applied[m.dof] = tau
        mujoco.mj_step(m.m, m.d)
    q = p.get_state()[0]
    p.close()
    assert np.abs(q - q0).max() > 0.2  # 確實有運動
    assert np.abs(q - m.d.qpos[m.qadr]).max() < 1e-6


def test_cached_id_stays_nominal():
    """安裝與物件重建之後，PyBullet 的逆動力學與質量矩陣仍是不含轉子的標稱模型。"""
    q8, v8, a8 = [0.2, -1.0, 1.2, -0.7, 0.9, 0.1, 0.0, 0.0], [0.3] * 6 + [0.0] * 2, [1.0] * 6 + [0.0] * 2
    out = []
    for rotor in (None, 1.0):
        env = PickEnv(rotor=rotor)
        for s in (0, 1):
            env.reset(seed=s)  # 每次 reset 移除並重建物件
        out.append((pb.calculateInverseDynamics(env.body, q8, v8, a8, physicsClientId=env.cid),
                    pb.calculateMassMatrix(env.body, q8, physicsClientId=env.cid)))
        env.close()
    assert out[0] == out[1]


def test_double_install_and_guards(tmp_path):
    p = _pbr(tmp_path)
    DT.install(p)
    assert p.rotor is None
    with pytest.raises(ValueError):
        DT.install(p, finger_vmax=0.15)  # 沒有夾爪
    DT.install(p, 1.0)
    with pytest.raises(RuntimeError):
        DT.install(p, 1.0)
    p.close()


def test_finger_speed_option_equals_f010_counterfactual():
    """finger_vmax 與 F010 的反事實 `limit_finger_speed` 逐位元相同，且實際指速不超過上限。"""
    rows = []
    for opt in (True, False):
        env = PickEnv(finger_vmax=0.15 if opt else None)
        if not opt:
            A.limit_finger_speed(env, 0.15)
        rows.append(A.run_audit_episode("pick", env, ScriptedPickPolicy(env), 7000))
        env.close()
    a, b = rows
    for k in ("success", "t_cycle", "tau_max", "E_ep", "speed"):
        assert a[k] == b[k], k
    assert 0.14 < a["speed"]["closes"][0]["v"] < 0.153


def test_off_center_close_is_tamed_by_rotor():
    """偏心 8 mm 閉合：原模型腕部超過 180 deg/s，加上文獻值的轉子慣量後遠低於上限，夾持力仍為設定值。"""
    s0, fc0 = A.close_bench(8.0)
    s1, fc1 = A.close_bench(8.0, rotor=1.0)
    assert s0["peak"] > 180.0 and s1["peak"] < 60.0
    assert np.allclose(fc0, 40.0, atol=2.0) and np.allclose(fc1, 40.0, atol=2.0)


@pytest.mark.parametrize("mode", ["joint", "ee"])
def test_reach_tracking_with_rotor(mode):
    """計算力矩控制器知道 D → 未飽和時追蹤與原模型相同（同一動作序列的關節軌跡差 < 1e-6 rad），力矩較大。"""
    q, tr = [], []
    for rotor in (None, 1.0):
        env = ReachEnv(action_mode=mode, rotor=rotor, terminate_on_success=False)
        env.reset(seed=3)
        ratio = 0.0
        for k in range(20):
            a = 0.15 * np.sin(0.2 * k + np.arange(env.action_space.shape[0]))
            ratio = max(ratio, env.step(a)[4]["tau_ratio"])
        q.append(env.pbr.get_state()[0])
        tr.append(ratio)
        env.close()
    assert tr[1] < 1.0
    assert np.abs(q[0] - q[1]).max() < 1e-6
    assert tr[1] > tr[0]


def test_energy_meter_sees_motor_torque():
    """有號功（馬達力矩 × 關節速度）＝ 連桿動能＋重力位能＋轉子動能 ½Σ D q̇² 的變化。

    EnergyMeter 是矩形積分（步首的 q̇），誤差為步長的一階 → 步長縮小 8 倍時誤差應縮小約 8 倍。"""
    from sixaxis.compare import EnergyMeter

    Dm, err = np.diag(DT.ROTOR_UR5), []
    for hz in (500.0, 4000.0):
        env = PickEnv(rotor=1.0, sim_hz=hz)
        env.reset(seed=0)

        def energy(env=env):
            q, qd = env.pbr.get_state()
            c = {"physicsClientId": env.cid}
            M = np.array(pb.calculateMassMatrix(env.body, [*q, 0, 0], **c))[:6, :6]
            U = sum(9.81 * pb.getDynamicsInfo(env.body, j, **c)[0]
                    * pb.getLinkState(env.body, j, computeForwardKinematics=1, **c)[0][2] for j in range(10))
            return 0.5 * qd @ (M + Dm) @ qd + U, 0.5 * qd @ Dm @ qd

        m, (e0, _) = EnergyMeter(env), energy()
        for _ in range(6):  # 停在加速段（動能不為零）
            env.step(np.array([0.5, 0.6, 0.3, -1.0]))
        e1, kr = energy()
        m.detach()
        env.close()
        assert kr > 0.5 * 0.05
        err.append(abs(m.W - (e1 - e0)))
    assert err[1] < 0.2 * err[0] and err[1] < 0.012 and err[1] < 0.2 * kr


def test_default_env_has_no_options():
    env = PickEnv()
    assert env.pbr.rotor is None and env.g.v_max is None
    a = run_compare_episode("pick", env, ScriptedPickPolicy(env), 7001)
    env.close()
    env = PickEnv(rotor=None, finger_vmax=None)
    b = run_compare_episode("pick", env, ScriptedPickPolicy(env), 7001)
    env.close()
    for k in ("success", "t_cycle", "tau_max", "E_ep", "E_cycle"):
        assert a[k] == b[k]


def test_grasp_scene_options():
    """工作站共用場景：能夾起並抬升方塊；控制器不知道 0.2 kg 負載，靜態下垂 e ≈ M⁻¹τ/ω_n²
    → 腕部慣量變大後下垂至少減為 1/5。"""
    sag = []
    for kw in ({}, {"rotor": 1.0, "finger_vmax": 0.15}):
        with tempfile.TemporaryDirectory() as td:
            s = GraspScene(urdf_path=Path(td) / "a.urdf", **kw)
            assert (s.sim.rotor is not None, s.g.v_max) == (bool(kw), kw.get("finger_vmax"))
            s.g.close(40.0)
            s.wait(0.5)
            q1 = s.lift_pose(0.12)
            s.move_to(q1, 0.8)
            s.wait(0.2)
            sag.append(np.abs(s.sim.get_state()[0] - q1).max())
            assert s.g.obj_pose()[0][2] > 0.1 + s.spec.height / 2 + 0.11  # 物件有被抬起
            s.close()
    assert 0.0 < sag[1] < 0.2 * sag[0] < 1e-3


def test_options_reach_workstation_configs():
    """SortConfig／CellConfig／ShiftConfig 的選項傳到場景；預設皆為 None。"""
    from sixaxis.shift import ShiftCell, ShiftConfig
    from sixaxis.sorting import SortCell, SortConfig
    from sixaxis.taskcell import CellConfig, TaskCell

    for cfg in (SortConfig(), CellConfig(), ShiftConfig()):
        assert cfg.rotor is None and cfg.finger_vmax is None
    kw = {"rotor": 0.5, "finger_vmax": 0.1}
    for make in (lambda: SortCell([], SortConfig(**kw)), lambda: TaskCell(ccfg=CellConfig(**kw)),
                 lambda: ShiftCell(scfg=ShiftConfig(T_shift=60.0, **kw))):
        c = make()
        try:
            assert np.array_equal(c.s.sim.rotor.D, 0.5 * DT.ROTOR_UR5) and c.s.g.v_max == 0.1
        finally:
            c.close()


def test_momentum_observer_with_rotor():
    """T208b 動量觀測器：開啟轉子後，自由運動的殘差仍接近 0（動量含 D q̇）。"""
    from sixaxis.detect import MomentumObserver

    env = PickEnv(rotor=1.0)
    env.reset(seed=0)
    ob, peak, orig = MomentumObserver(env, 30.0), [], env.pbr.apply_torques

    def apply(tau):
        st = pb.getJointStates(env.body, [*range(6), *env.g.fingers], physicsClientId=env.cid)
        r = ob.update([s[0] for s in st], np.array([s[1] for s in st]), np.asarray(tau))
        peak.append(np.abs(r).max())
        orig(tau)

    env.pbr.apply_torques = apply
    for _ in range(10):
        env.step(np.array([0.5, 0.5, 0.3, -1.0]))
    env.close()
    assert max(peak) < 1.0


def test_cell_speed_meter_is_read_only():
    """工作站量測器不改變模擬；偏心閉合時原模型有超限事件、開啟選項後沒有。"""
    out = {}
    for kw in ({}, {"rotor": 1.0, "finger_vmax": 0.15}):
        for meter in (False, True):
            with tempfile.TemporaryDirectory() as td:
                s = GraspScene(urdf_path=Path(td) / "a.urdf", **kw)
                m = A.CellSpeedMeter(s) if meter else None
                p, o = pb.getBasePositionAndOrientation(s.g.obj, physicsClientId=s.cid)
                pb.resetBasePositionAndOrientation(s.g.obj, [p[0], p[1] + 0.008, p[2]], o,
                                                   physicsClientId=s.cid)
                s.g.close(40.0)
                s.wait(0.3)
                out[bool(kw), meter] = (np.array(s.rec["q"]), m.detach() if meter else None)
                s.close()
    for k in (False, True):
        assert np.array_equal(out[k, False][0], out[k, True][0])
    base, full = out[False, True][1], out[True, True][1]
    assert base["n_events"] >= 1 and base["events"][0]["contact"] == "tool" and base["peak"] > 180.0
    assert full["n_events"] == 0 and full["peak"] < 60.0 and full["v_finger"] < 0.16
    assert base["n_close"] == 1 and base["sim_s"] == 0.3
    assert full["tau_events"] == [] and full["tau_max"] < 1.0


def test_cell_speed_meter_logs_torque_demand():
    """工作站控制器沒有力矩夾限：設定點突然後退時，需求超過額定的區間要被記錄，總長與 tau_over_ms 一致。"""
    with tempfile.TemporaryDirectory() as td:
        s = GraspScene(urdf_path=Path(td) / "a.urdf", rotor=1.0)
        m = A.CellSpeedMeter(s)
        s.wait(0.05)
        t0 = s.t
        s._hold(s.q_grasp + np.array([0.0, 0.05, 0.0, 0.0, 0.0, 0.0]))
        s.wait(0.2)
        r = m.detach()
        s.close()
    assert r["tau_max"] > 1.0 and r["tau_events"][0]["joint"] == 2
    assert r["tau_events"][0]["t"] == pytest.approx(t0, abs=2e-3)
    assert sum(e["ms"] for e in r["tau_events"]) == pytest.approx(r["tau_over_ms"])
