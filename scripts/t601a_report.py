"""T601a：跨引擎模型一致性（robot.py RNE／PyBullet／MuJoCo）——量測 → JSON＋圖（報告 md 由 t601a_write_md.py 產生）。

實作（皆為同一組 DH／慣性參數）：
  robot   `SixAxisRobot`（自寫 FK／RNE，T001）
  MJ      MuJoCo，MJCF 由 `mjsim.build_mjcf` 直接產生（法蘭無質量＝robot.py）
  MJf     同上但法蘭帶 URDF 的 1e-6 kg 佔位質量（＝PyBullet 載入的模型）
  MJu     MuJoCo URDF 匯入器載入 robots/ur5_like.urdf（與 PyBullet 同一檔案）
  PB      PyBullet 載入 robots/ur5_like.urdf（專案其餘部分使用的物理引擎）
  PB0     同上，但第一次查詢前把法蘭佔位質量設為 0

用法：PYTHONPATH=. python3 scripts/t601a_report.py [YYYY-MM-DD]   （約 2 分鐘）
"""

from __future__ import annotations

import json
import platform
import sys
import time
from importlib.metadata import version
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402
import pybullet as pb  # noqa: E402
from scipy.interpolate import CubicSpline  # noqa: E402

from sixaxis import SixAxisRobot  # noqa: E402
from sixaxis.control import ComputedTorque, critical_gains  # noqa: E402
from sixaxis.mjsim import MJRobot, timeit  # noqa: E402
from sixaxis.pbsim import PBRobot  # noqa: E402
from sixaxis.robot import rot_log  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATE = sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].startswith("-") else time.strftime("%Y-%m-%d")
TASK = "T601a"
MEDIA = ROOT / "docs" / "media"
DATA = ROOT / "docs" / "test-reports" / "data"
TAG = f"{DATE}_{TASK}"

Q0 = np.array([0.3, -0.4, 0.8, -0.5, 0.6, 0.2])  # T002 自由擺動初始條件
QD0 = np.array([0.5, -0.3, 0.4, 1.0, -0.8, 0.6])
FLANGE_MASS = SixAxisRobot().p.flange_mass


def stats(x) -> dict:
    x = np.asarray(x, float)
    return {"max": float(x.max()), "mean": float(x.mean()), "rms": float(np.sqrt((x**2).mean()))}


def pb_massless_flange(robot: SixAxisRobot) -> PBRobot:
    """PyBullet 實例，法蘭佔位質量在第一次逆動力學查詢「之前」設為 0（逆動力學樹於第一次查詢時建立並快取）。"""
    p = PBRobot(robot)
    pb.changeDynamics(p.id, 6, mass=0.0, localInertiaDiagonal=[0.0, 0.0, 0.0], physicsClientId=p.cid)
    return p


def pb_mass_matrix(p: PBRobot, q) -> np.ndarray:
    return np.array(pb.calculateMassMatrix(p.id, list(map(float, q)), physicsClientId=p.cid))


def pb_jacobian(p: PBRobot, q) -> np.ndarray:
    z = [0.0] * 6
    jl, ja = pb.calculateJacobian(p.id, 6, [0.0, 0.0, 0.0], list(map(float, q)), z, z, physicsClientId=p.cid)
    return np.vstack([np.array(jl), np.array(ja)])


def pb_forward_dynamics(p: PBRobot, q, qd, tau, dt: float = 1e-3) -> np.ndarray:
    """PyBullet 一步半隱式歐拉：q̈ ≈ (q̇₁ − q̇₀)/dt（q̇₁ = q̇₀ + dt·q̈(q₀, q̇₀)）。"""
    pb.setTimeStep(dt, physicsClientId=p.cid)
    p.set_state(q, qd)
    p.apply_torques(tau)
    p.step()
    return (p.get_state()[1] - np.asarray(qd)) / dt


# ---------------------------------------------------------------------------------------------- 1 參數
def model_params(r: SixAxisRobot, mj: MJRobot, mju: MJRobot, pbr: PBRobot) -> dict:
    """編譯後模型參數 vs robot.py：質量、質心、慣性張量（連桿座標）、關節座標系。"""

    def mj_tensor(m, b):
        R = np.zeros(9)
        mujoco.mju_quat2Mat(R, m.body_iquat[b])
        R = R.reshape(3, 3)
        return R @ np.diag(m.body_inertia[b]) @ R.T

    out = {}
    for name, M in (("MJ", mj), ("MJu", mju)):
        dm, dc, dI, dpos, drot = [], [], [], [], []
        for i, b in enumerate(M.body):
            m = M.m
            dm.append(abs(m.body_mass[b] - r.m[i]))
            dc.append(np.abs(m.body_ipos[b] - r.com[i]).max())
            dI.append(np.abs(mj_tensor(m, b) - r.I_link[i]).max())
            dpos.append(np.abs(m.body_pos[b] - r.pF[i]).max())
            R = np.zeros(9)
            mujoco.mju_quat2Mat(R, m.body_quat[b])
            drot.append(np.abs(R.reshape(3, 3) - r.RF[i]).max())
        out[name] = {"mass_kg": max(dm), "com_m": max(dc), "inertia_kgm2": max(dI),
                     "joint_pos_m": max(dpos), "joint_rot": max(drot)}
    # MJu 的 link6 含 1e-6 kg 法蘭（fusestatic=false 時為獨立 body）
    out["MJu"]["flange_body_mass_kg"] = float(mju.m.body_mass[mju.flange_body])
    dm, dc, dI = [], [], []
    for i in range(6):
        di = pb.getDynamicsInfo(pbr.id, i, physicsClientId=pbr.cid)
        R = np.array(pb.getMatrixFromQuaternion(di[4])).reshape(3, 3)
        dm.append(abs(di[0] - r.m[i]))
        dc.append(np.abs(np.array(di[3]) - r.com[i]).max())
        dI.append(np.abs(R @ np.diag(di[2]) @ R.T - r.I_link[i]).max())
    out["PB"] = {"mass_kg": max(dm), "com_m": max(dc), "inertia_kgm2": max(dI),
                 "flange_link_mass_kg": float(pb.getDynamicsInfo(pbr.id, 6, physicsClientId=pbr.cid)[0])}
    return out


# ---------------------------------------------------------------------------------------------- 2 FK
def fk_compare(r, mj, mju, pbr, rng, n=1000) -> dict:
    keys = ("MJ_flange_pos", "MJ_flange_rot", "MJ_links_pos", "MJ_com", "MJu_flange_pos", "MJu_links_pos",
            "PB_flange_pos", "PB_flange_rot", "PB_links_pos", "PB_com")
    e = {k: [] for k in keys}
    for q in rng.uniform(-np.pi, np.pi, (n, 6)):
        Ls = r.link_frames(q)
        coms = r.com_positions(q)
        Tm = mj.fk(q)
        e["MJ_flange_pos"].append(np.linalg.norm(Tm[:3, 3] - Ls[6][:3, 3]))
        e["MJ_flange_rot"].append(np.linalg.norm(rot_log(Tm[:3, :3] @ Ls[6][:3, :3].T)))
        e["MJ_links_pos"].append(max(np.linalg.norm(mj.link_pose(k)[:3, 3] - Ls[k][:3, 3]) for k in range(6)))
        e["MJ_com"].append(max(np.linalg.norm(a - b) for a, b in zip(mj.com_positions(q), coms)))
        Tu = mju.fk(q)
        e["MJu_flange_pos"].append(np.linalg.norm(Tu[:3, 3] - Ls[6][:3, 3]))
        e["MJu_links_pos"].append(max(np.linalg.norm(mju.link_pose(k)[:3, 3] - Ls[k][:3, 3]) for k in range(6)))
        pbr.set_state(q)
        Tp = pbr.link_pose(6)
        e["PB_flange_pos"].append(np.linalg.norm(Tp[:3, 3] - Ls[6][:3, 3]))
        e["PB_flange_rot"].append(np.linalg.norm(rot_log(Tp[:3, :3] @ Ls[6][:3, :3].T)))
        e["PB_links_pos"].append(max(np.linalg.norm(pbr.link_pose(k)[:3, 3] - Ls[k][:3, 3]) for k in range(6)))
        e["PB_com"].append(max(
            np.linalg.norm(np.array(pb.getLinkState(pbr.id, k, computeForwardKinematics=1,
                                                    physicsClientId=pbr.cid)[0]) - coms[k])
            for k in range(6)))
    out = {k: stats(v) for k, v in e.items()}
    # PyBullet 連桿座標系誤差的來源：getLinkState 由質心座標系換回連桿座標系的換算以單精度進行（見報告第 7 節）；
    # q = 0 時 link2 原點誤差＝float32(d1/2)·2 − d1
    pbr.set_state(np.zeros(6))
    half = r.com[0][2]
    out["PB_q0_link2_err_m"] = float(abs(pbr.link_pose(1)[2, 3] - r.pF[1][2]))
    out["f32_roundoff_2x_com1_m"] = float(abs(2 * float(np.float32(half)) - r.pF[1][2]))
    out["n"] = n
    return out


# ---------------------------------------------------------------------------------------------- 3 Jacobian
def jac_compare(r, mj, pbr, rng, n=200) -> dict:
    h, e_mr, e_num, e_pb = 1e-6, [], [], []
    for q in rng.uniform(-np.pi, np.pi, (n, 6)):
        Jm, Jr = mj.jacobian(q), r.jacobian(q)
        Jn = np.zeros((6, 6))
        for i in range(6):
            dq = np.zeros(6)
            dq[i] = h
            Tp, Tm = mj.fk(q + dq), mj.fk(q - dq)
            Jn[:3, i] = (Tp[:3, 3] - Tm[:3, 3]) / (2 * h)
            Jn[3:, i] = rot_log(Tp[:3, :3] @ Tm[:3, :3].T) / (2 * h)
        e_mr.append(np.abs(Jm - Jr).max())
        e_num.append(np.abs(Jm - Jn).max())
        e_pb.append(np.abs(pb_jacobian(pbr, q) - Jr).max())
    gen = np.array([0.3, -1.1, 1.4, -0.6, 1.0, 0.2])  # T002 奇異點姿態
    w, el = gen.copy(), gen.copy()
    w[4], el[2] = 0.0, 0.0
    sig = {k: {"robot": float(r.sigma_min(q)), "MJ": float(np.linalg.svd(mj.jacobian(q), compute_uv=False)[-1])}
           for k, q in (("generic", gen), ("wrist(q5=0)", w), ("elbow(q3=0)", el))}
    return {"MJ_vs_robot": stats(e_mr), "MJ_vs_numeric": stats(e_num), "PB_vs_robot": stats(e_pb), "n": n,
            "sigma_min": sig}


def ik_compare(r, mj, rng, n=1000) -> dict:
    """robot.py 封閉解 IK 的每一組解，以 MuJoCo FK 驗證殘差（T002 的 IK 往返改由另一個引擎檢查）。"""
    res, nsol = [], []
    for q in rng.uniform(-np.pi, np.pi, (n, 6)):
        T = r.fk(q)
        sols = r.ik_all(T, q)
        nsol.append(len(sols))
        for s_ in sols:
            Te = mj.fk(s_)
            res.append(np.linalg.norm(Te[:3, 3] - T[:3, 3]) + np.linalg.norm(Te[:3, :3] - T[:3, :3]))
    return {"residual_MJ_fk": stats(res), "n_targets": n, "n_solutions": int(sum(nsol))}


# ---------------------------------------------------------------------------------------------- 4 質量矩陣
def mass_compare(r, mj, mju, pbr, pb0, rng, n=500) -> dict:
    e = {k: [] for k in ("MJ_vs_robot", "MJu_vs_PB", "PB_vs_robot", "PB0_vs_robot")}
    rel = {k: [] for k in e}
    for q in rng.uniform(-np.pi, np.pi, (n, 6)):
        Mr = r.mass_matrix(q)
        Mm, Mu, Mp, Mp0 = mj.mass_matrix(q), mju.mass_matrix(q), pb_mass_matrix(pbr, q), pb_mass_matrix(pb0, q)
        for k, (a, b) in (("MJ_vs_robot", (Mm, Mr)), ("MJu_vs_PB", (Mu, Mp)), ("PB_vs_robot", (Mp, Mr)),
                          ("PB0_vs_robot", (Mp0, Mr))):
            e[k].append(np.abs(a - b).max())
            rel[k].append(np.linalg.norm(a - b, 2) / np.linalg.norm(b, 2))
    out = {k: stats(v) for k, v in e.items()}
    for k in rel:
        out[k]["rel_max"] = float(max(rel[k]))
    out["n"] = n
    return out


# ---------------------------------------------------------------------------------------------- 5 逆動力學
def id_compare(r, mj, mjf, mju, pbr, pb0, rng, n=500) -> dict:
    """與 T002 相同分布：q ~ U(±π)、q̇ ~ U(±2)、q̈ ~ U(±5)。"""
    keys = ("MJ_vs_robot", "MJ_gravity_vs_robot", "MJ_bias_vs_robot", "MJf_vs_PB", "MJu_vs_PB", "PB_vs_robot",
            "PB0_vs_robot", "flange_effect_MJf_minus_MJ", "PB_minus_robot_minus_flange_effect")
    e = {k: [] for k in keys}
    pairs = []
    z = np.zeros(6)
    for _ in range(n):
        q, qd, qdd = rng.uniform(-np.pi, np.pi, 6), rng.uniform(-2, 2, 6), rng.uniform(-5, 5, 6)
        tr = r.rne(q, qd, qdd)
        tm, tf, tu = mj.inverse_dynamics(q, qd, qdd), mjf.inverse_dynamics(q, qd, qdd), mju.inverse_dynamics(q, qd, qdd)
        tp, tp0 = pbr.inverse_dynamics(q, qd, qdd), pb0.inverse_dynamics(q, qd, qdd)
        e["MJ_vs_robot"].append(np.abs(tm - tr).max())
        e["MJ_gravity_vs_robot"].append(np.abs(mj.gravity_torque(q) - r.rne(q, z, z)).max())
        e["MJ_bias_vs_robot"].append(np.abs(mj.bias_torque(q, qd) - r.rne(q, qd, z)).max())
        e["MJf_vs_PB"].append(np.abs(tf - tp).max())
        e["MJu_vs_PB"].append(np.abs(tu - tp).max())
        e["PB_vs_robot"].append(np.abs(tp - tr).max())
        e["PB0_vs_robot"].append(np.abs(tp0 - tr).max())
        e["flange_effect_MJf_minus_MJ"].append(np.abs(tf - tm).max())
        e["PB_minus_robot_minus_flange_effect"].append(np.abs((tp - tr) - (tf - tm)).max())
        pairs.append(np.stack([tf - tm, tp - tr]))
    out = {k: stats(v) for k, v in e.items()}
    out["n"] = n
    # 診斷陷阱：PyBullet 的逆動力學樹在第一次查詢時建立並快取——之後才把法蘭質量設 0 不會反映在 calculateInverseDynamics
    p = PBRobot(r)
    rr = np.random.default_rng(7)
    smp = [(rr.uniform(-np.pi, np.pi, 6), rr.uniform(-2, 2, 6), rr.uniform(-5, 5, 6)) for _ in range(100)]
    before = max(np.abs(p.inverse_dynamics(*x) - r.rne(*x)).max() for x in smp)
    pb.changeDynamics(p.id, 6, mass=0.0, localInertiaDiagonal=[0.0, 0.0, 0.0], physicsClientId=p.cid)
    after = max(np.abs(p.inverse_dynamics(*x) - r.rne(*x)).max() for x in smp)
    p.close()
    out["pb_cache_trap"] = {"zero_after_first_query_before_Nm": float(before), "zero_after_first_query_after_Nm": float(after)}
    return out, np.array(pairs)


# ---------------------------------------------------------------------------------------------- 6 正動力學
def fd_compare(r, mj, mjf, pbr, pb0, rng, n=500) -> dict:
    """τ ~ U(±τ_max/2)；相對誤差 ‖Δq̈‖/‖q̈‖。PyBullet 以一步 Δq̇/dt（dt = 1 ms）取得 q̈。"""
    for p in (pbr, pb0):
        p.make_frictionless()
    e = {k: [] for k in ("MJ_vs_robot", "PB0_vs_robot", "PB_vs_MJf")}
    for _ in range(n):
        q, qd = rng.uniform(-np.pi, np.pi, 6), rng.uniform(-2, 2, 6)
        tau = rng.uniform(-0.5, 0.5, 6) * r.tau_max
        ar = r.forward_dynamics(q, qd, tau)
        am, af = mj.forward_dynamics(q, qd, tau), mjf.forward_dynamics(q, qd, tau)
        ap, ap0 = pb_forward_dynamics(pbr, q, qd, tau), pb_forward_dynamics(pb0, q, qd, tau)
        e["MJ_vs_robot"].append(np.linalg.norm(am - ar) / np.linalg.norm(ar))
        e["PB0_vs_robot"].append(np.linalg.norm(ap0 - ar) / np.linalg.norm(ar))
        e["PB_vs_MJf"].append(np.linalg.norm(ap - af) / np.linalg.norm(af))
    out = {k: stats(v) for k, v in e.items()}
    out["n"] = n
    out["tau_range"] = "U(±0.5 τ_max)"
    return out


# ---------------------------------------------------------------------------------------------- 7 自由擺動
CHECK_T = (0.1, 0.2, 0.5, 1.0, 1.5, 2.0)


def _at(t, x, T):
    return float(x[int(np.argmin(np.abs(t - T)))])


def swing_runs(r: SixAxisRobot, T: float = 2.0) -> dict:
    """各實作的自由擺動軌跡（每 1 ms 取樣）。"""
    runs = {}

    def mjrun(key, M, integ, dt):
        n = int(round(T / dt))
        t0 = time.perf_counter()
        t, q, qd = M.free_swing(Q0, QD0, dt, n, integrator=integ, sample_every=max(1, int(round(1e-3 / dt))))
        runs[key] = {"t": t, "q": q, "qd": qd, "wall": time.perf_counter() - t0, "dt": dt}

    def pbrun(key, P, dt):
        n = int(round(T / dt))
        t0 = time.perf_counter()
        t, q, qd = P.free_swing(Q0, QD0, dt, n, sample_every=max(1, int(round(1e-3 / dt))))
        runs[key] = {"t": t, "q": q, "qd": qd, "wall": time.perf_counter() - t0, "dt": dt}
        P.close()

    t0 = time.perf_counter()
    t, q, qd = r.simulate(Q0, QD0, 1e-3, int(round(T / 1e-3)))
    runs["robot_rk4_1ms"] = {"t": t, "q": q, "qd": qd, "wall": time.perf_counter() - t0, "dt": 1e-3}
    mj, mjf, mju = MJRobot(r), MJRobot(r, flange_mass=FLANGE_MASS), MJRobot(r, source="urdf")
    mjrun("MJ_rk4_1ms", mj, "rk4", 1e-3)
    mjrun("MJ_rk4_0.1ms", mj, "rk4", 1e-4)
    mjrun("MJ_euler_1ms", mj, "euler", 1e-3)
    mjrun("MJ_euler_0.1ms", mj, "euler", 1e-4)
    mjrun("MJ_implicitfast_1ms", mj, "implicitfast", 1e-3)
    mjrun("MJf_euler_1ms", mjf, "euler", 1e-3)
    mjrun("MJf_euler_0.1ms", mjf, "euler", 1e-4)
    mjrun("MJu_euler_0.1ms", mju, "euler", 1e-4)
    mjrun("MJ_rk4_ref_0.01ms", mj, "rk4", 1e-5)
    pbrun("PB_1ms", PBRobot(r), 1e-3)
    pbrun("PB_0.1ms", PBRobot(r), 1e-4)
    pbrun("PB0_1ms", pb_massless_flange(r), 1e-3)
    pbrun("PB0_0.1ms", pb_massless_flange(r), 1e-4)
    # 混沌敏感度：MJ RK4 0.1 ms，初始 q 加 δ0
    for d0 in (1e-12, 1e-9, 1e-6):
        dq = np.full(6, d0)
        t, q, qd = mj.free_swing(Q0 + dq, QD0, 1e-4, int(round(T / 1e-4)), integrator="rk4", sample_every=10)
        runs[f"chaos_{d0:g}"] = {"t": t, "q": q, "qd": qd, "wall": 0.0, "dt": 1e-4, "delta0": d0}
    return runs


def separation(a: dict, b: dict) -> tuple[np.ndarray, np.ndarray]:
    n = min(len(a["t"]), len(b["t"]))
    return a["t"][:n], np.abs(a["q"][:n] - b["q"][:n]).max(axis=1)


SWING_PAIRS = {
    # (a, b, 說明)
    "MJ_rk4_vs_robot_rk4_1ms": ("MJ_rk4_1ms", "robot_rk4_1ms", "same model, same RK4 1 ms"),
    "PB_vs_MJu_euler_0.1ms": ("PB_0.1ms", "MJu_euler_0.1ms", "same URDF, same semi-implicit Euler 0.1 ms"),
    "PB_vs_MJf_euler_1ms": ("PB_1ms", "MJf_euler_1ms", "same model (flange 1e-6 kg), Euler 1 ms"),
    "PB0_vs_MJ_euler_1ms": ("PB0_1ms", "MJ_euler_1ms", "massless flange, Euler 1 ms"),
    "PB0_vs_MJ_euler_0.1ms": ("PB0_0.1ms", "MJ_euler_0.1ms", "massless flange, Euler 0.1 ms"),
    "MJf_vs_MJ_euler_1ms": ("MJf_euler_1ms", "MJ_euler_1ms", "flange 1e-6 kg only"),
    "MJ_euler_vs_rk4_1ms": ("MJ_euler_1ms", "MJ_rk4_1ms", "integrator only (1 ms)"),
    "MJ_implicitfast_vs_euler_1ms": ("MJ_implicitfast_1ms", "MJ_euler_1ms", "implicitfast vs Euler (no damping)"),
    "MJ_euler_0.1ms_vs_ref": ("MJ_euler_0.1ms", "MJ_rk4_ref_0.01ms", "Euler 0.1 ms vs reference"),
    "MJ_rk4_1ms_vs_ref": ("MJ_rk4_1ms", "MJ_rk4_ref_0.01ms", "RK4 1 ms vs reference"),
    "PB_0.1ms_vs_robot_rk4_1ms": ("PB_0.1ms", "robot_rk4_1ms", "T002 row (PB 0.1 ms vs robot RK4 1 ms)"),
}


def swing_metrics(r: SixAxisRobot, runs: dict) -> dict:
    mj = MJRobot(r)
    out = {"q0": Q0.tolist(), "qd0": QD0.tolist(), "T_s": 2.0, "energy": {}, "pairs": {}, "chaos": {}}
    for k, v in runs.items():
        if k.startswith("chaos"):
            continue
        E = np.array([sum(mj.energy(a, b)) for a, b in zip(v["q"][::10], v["qd"][::10])])
        out["energy"][k] = {"E0_J": float(E[0]), "drift_J": float(E.max() - E.min()),
                            "rel_drift": float((E.max() - E.min()) / abs(E[0])), "wall_s": v["wall"], "dt_s": v["dt"]}
    for k, (a, b, desc) in SWING_PAIRS.items():
        t, s = separation(runs[a], runs[b])
        out["pairs"][k] = {"desc": desc, **{f"dq_at_{T:g}s": _at(t, s, T) for T in CHECK_T}}
    ref = runs["MJ_rk4_0.1ms"]
    for d0 in (1e-12, 1e-9, 1e-6):
        c = runs[f"chaos_{d0:g}"]
        t, s = separation(c, ref)
        G = s / d0
        out["chaos"][f"{d0:g}"] = {**{f"gain_at_{T:g}s": _at(t, G, T) for T in CHECK_T},
                                   "ftle_2s_per_s": float(np.log(_at(t, G, 2.0)) / 2.0)}
    return out


# ---------------------------------------------------------------------------------------------- 8 精度–速度
def accuracy_speed(r: SixAxisRobot, T: float = 0.5) -> dict:
    """Erez et al. 2015 式量測：t = T 時 max|q − q_ref| 與能量漂移 vs 步長、每模擬秒的牆鐘時間。
    參考解＝MJ RK4 dt = 1e-5 s（以 2e-5 s 自我檢查）；PyBullet 用 PB0（法蘭無質量，與參考解同一模型）。"""
    mj = MJRobot(r)
    nref = int(round(T / 1e-5))
    _, qref, _ = mj.free_swing(Q0, QD0, 1e-5, nref, integrator="rk4")
    _, qref2, _ = mj.free_swing(Q0, QD0, 2e-5, nref // 2, integrator="rk4")
    q_ref = qref[-1]
    out = {"T_s": T, "ref": "MJ RK4 dt=1e-5 s", "ref_selfcheck_vs_2e-5": float(np.abs(qref2[-1] - q_ref).max()),
           "methods": {}}
    dts = (2e-3, 1e-3, 5e-4, 2e-4, 1e-4)

    def energy_drift(q, qd):
        E = np.array([sum(mj.energy(a, b)) for a, b in zip(q, qd)])
        return float(E.max() - E.min())

    for name in ("MJ_euler", "MJ_rk4", "MJ_implicitfast", "PB0", "robot_rk4"):
        rows = []
        for dt in dts:
            n = int(round(T / dt))
            if name == "robot_rk4" and dt < 5e-4:
                continue
            if name.startswith("MJ"):
                integ = name.split("_", 1)[1]
                w = timeit(lambda: mj.free_swing(Q0, QD0, dt, n, integrator=integ), 3)
                _, q, qd = mj.free_swing(Q0, QD0, dt, n, integrator=integ)
            elif name == "PB0":
                P = pb_massless_flange(r)
                t0 = time.perf_counter()
                _, q, qd = P.free_swing(Q0, QD0, dt, n)
                w = time.perf_counter() - t0
                P.close()
            else:
                t0 = time.perf_counter()
                _, q, qd = r.simulate(Q0, QD0, dt, n)
                w = time.perf_counter() - t0
            rows.append({"dt_s": dt, "err_rad": float(np.abs(q[-1] - q_ref).max()), "energy_drift_J": energy_drift(q, qd),
                         "wall_per_sim_s": w / T})
        e = np.array([x["err_rad"] for x in rows])
        d = np.array([x["dt_s"] for x in rows])
        ok = e > 1e-11  # 只用高於捨入誤差的點估計收斂階
        order = float(np.polyfit(np.log(d[ok]), np.log(e[ok]), 1)[0]) if ok.sum() >= 2 else float("nan")
        out["methods"][name] = {"rows": rows, "observed_order": order}
    return out


# ---------------------------------------------------------------------------------------------- 9 計算力矩控制
def circle_reference(r: SixAxisRobot, T_c: float = 5.0, fps: int = 20):
    """T002 示範 A 的水平圓（工具朝下、最小急動度），解析 IK 取樣後以三次樣條得 q_d、q̇_d、q̈_d。"""
    R_down = np.diag([1.0, -1.0, -1.0])
    center, rad = np.array([0.45, 0.0, 0.35]), 0.12
    n = int(T_c * fps)
    s = np.linspace(0, 1, n + 1)
    phi = 2 * np.pi * (10 * s**3 - 15 * s**4 + 6 * s**5)
    path = np.stack([center[0] + rad * np.cos(phi), center[1] + rad * np.sin(phi), np.full_like(phi, center[2])], 1)
    q_prev = np.array([0.0, -1.2, 1.8, -2.1, -1.57, 0.0])
    qs = []
    for p in path:
        Tm = np.eye(4)
        Tm[:3, :3], Tm[:3, 3] = R_down, p
        q_prev = r.ik(Tm, q_prev)[0]
        qs.append(q_prev)
    sp = CubicSpline(np.linspace(0, T_c, n + 1), np.array(qs), bc_type="clamped")
    return sp, path


def ctc_run(r: SixAxisRobot, plant: str, T_c: float = 5.0, dt: float = 1e-3, wn: float = 30.0, record_every: int = 1):
    """同一個計算力矩控制器（robot.py 模型）驅動不同引擎的受控體。plant: PB／MJ_euler／MJ_rk4。"""
    sp, path = circle_reference(r, T_c)
    ctrl = ComputedTorque(r, *critical_gains(wn))
    q0 = sp(0.0)
    if plant == "PB":
        P = PBRobot(r)
        P.make_frictionless()
        pb.setTimeStep(dt, physicsClientId=P.cid)
        P.set_state(q0)
    else:
        P = MJRobot(r, integrator=plant.split("_")[1], timestep=dt)
        P.set_state(q0)
    n = int(round(T_c / dt))
    rec = {k: [] for k in ("t", "q", "qd", "tau", "qref")}
    t0 = time.perf_counter()
    for k in range(n):
        t = k * dt
        q, qd = P.get_state()
        tau = ctrl(q, qd, sp(t), sp(t, 1), sp(t, 2))
        P.apply_torques(tau)
        P.step()
        if k % record_every == 0:
            rec["t"].append(t)
            rec["q"].append(q)
            rec["qd"].append(qd)
            rec["tau"].append(tau)
            rec["qref"].append(sp(t))
    wall = time.perf_counter() - t0
    if plant == "PB":
        P.close()
    out = {k: np.array(v) for k, v in rec.items()}
    out["wall"] = wall
    out["path"] = path
    return out


def ctc_metrics(r: SixAxisRobot, runs: dict) -> dict:
    out = {"wn_rad_s": 30.0, "dt_s": 1e-3, "T_s": 5.0, "plants": {}, "cross": {}}
    for k, v in runs.items():
        e = np.abs(v["q"] - v["qref"]).max(axis=1)
        tcp = np.array([np.linalg.norm(r.fk(a)[:3, 3] - r.fk(b)[:3, 3]) for a, b in zip(v["q"][::10], v["qref"][::10])])
        out["plants"][k] = {"joint_err_max_rad": float(e.max()), "joint_err_rms_rad": float(np.sqrt((e**2).mean())),
                            "tcp_err_max_m": float(tcp.max()), "tcp_err_rms_m": float(np.sqrt((tcp**2).mean())),
                            "tau_peak_Nm": np.abs(v["tau"]).max(axis=0).tolist(), "wall_s": v["wall"]}
    for a, b in (("PB", "MJ_euler"), ("PB", "MJ_rk4"), ("MJ_euler", "MJ_rk4")):
        out["cross"][f"{a}_vs_{b}"] = {
            "dq_max_rad": float(np.abs(runs[a]["q"] - runs[b]["q"]).max()),
            "dtau_max_Nm": float(np.abs(runs[a]["tau"] - runs[b]["tau"]).max()),
        }
    return out


# ---------------------------------------------------------------------------------------------- 10 效能
def perf(r, mj, pbr, rng) -> dict:
    q, qd, qdd = rng.uniform(-1, 1, 6), rng.uniform(-1, 1, 6), rng.uniform(-1, 1, 6)
    tau = rng.uniform(-5, 5, 6)
    mjs = MJRobot(r, integrator="euler")
    mjr = MJRobot(r, integrator="rk4")
    P = PBRobot(r)
    P.make_frictionless()
    out = {
        "robot": {"fk": timeit(lambda: r.fk(q), 2000), "jacobian": timeit(lambda: r.jacobian(q), 1000),
                  "inverse_dynamics": timeit(lambda: r.rne(q, qd, qdd), 500),
                  "mass_matrix": timeit(lambda: r.mass_matrix(q), 200),
                  "forward_dynamics": timeit(lambda: r.forward_dynamics(q, qd, tau), 200)},
        "MuJoCo": {"fk": timeit(lambda: mj.fk(q), 5000), "jacobian": timeit(lambda: mj.jacobian(q), 5000),
                   "inverse_dynamics": timeit(lambda: mj.inverse_dynamics(q, qd, qdd), 5000),
                   "mass_matrix": timeit(lambda: mj.mass_matrix(q), 5000),
                   "forward_dynamics": timeit(lambda: mj.forward_dynamics(q, qd, tau), 5000),
                   "step_euler": timeit(lambda: mujoco.mj_step(mjs.m, mjs.d), 20000),
                   "step_rk4": timeit(lambda: mujoco.mj_step(mjr.m, mjr.d), 20000)},
        "PyBullet": {"fk": timeit(lambda: (P.set_state(q), P.link_pose(6)), 2000),
                     "jacobian": timeit(lambda: pb_jacobian(pbr, q), 2000),
                     "inverse_dynamics": timeit(lambda: pbr.inverse_dynamics(q, qd, qdd), 5000),
                     "mass_matrix": timeit(lambda: pb_mass_matrix(pbr, q), 5000),
                     "step_euler": timeit(P.step, 20000)},
    }
    P.close()
    return {k: {kk: vv * 1e6 for kk, vv in v.items()} for k, v in out.items()}  # µs


# ---------------------------------------------------------------------------------------------- 圖
def plots(M: dict, swing: dict, idpairs: np.ndarray, ctc: dict):
    C = {"MJ": "#2a6fdb", "PB": "#e07b39", "robot": "#3b9c5a", "chaos": "#8a8f98"}
    # 圖 1：一致性總覽（各量的最大誤差，對數）
    groups = [
        ("FK flange [m]", [("MJ–robot", M["fk"]["MJ_flange_pos"]["max"]), ("MJu–robot", M["fk"]["MJu_flange_pos"]["max"]),
                           ("PB–robot", M["fk"]["PB_flange_pos"]["max"]), ("PB COM–robot", M["fk"]["PB_com"]["max"])]),
        ("Jacobian", [("MJ–robot", M["jacobian"]["MJ_vs_robot"]["max"]), ("PB–robot", M["jacobian"]["PB_vs_robot"]["max"])]),
        ("Mass matrix [kg·m²]", [("MJ–robot", M["mass_matrix"]["MJ_vs_robot"]["max"]),
                                 ("MJu–PB", M["mass_matrix"]["MJu_vs_PB"]["max"]),
                                 ("PB–robot", M["mass_matrix"]["PB_vs_robot"]["max"]),
                                 ("PB0–robot", M["mass_matrix"]["PB0_vs_robot"]["max"])]),
        ("Inverse dyn. [N·m]", [("MJ–robot", M["inverse_dynamics"]["MJ_vs_robot"]["max"]),
                                ("MJu–PB", M["inverse_dynamics"]["MJu_vs_PB"]["max"]),
                                ("PB–robot", M["inverse_dynamics"]["PB_vs_robot"]["max"]),
                                ("PB0–robot", M["inverse_dynamics"]["PB0_vs_robot"]["max"])]),
        ("Forward dyn. (rel.)", [("MJ–robot", M["forward_dynamics"]["MJ_vs_robot"]["max"]),
                                 ("PB0–robot", M["forward_dynamics"]["PB0_vs_robot"]["max"]),
                                 ("PB–MJf", M["forward_dynamics"]["PB_vs_MJf"]["max"])]),
    ]
    fig, ax = plt.subplots(figsize=(11, 3.8))
    x, ticks, labels = 0, [], []
    for g, items in groups:
        xs = []
        for lab, v in items:
            col = C["PB"] if lab.startswith("PB") and "0" not in lab.split("–")[0] else (C["MJ"] if lab.startswith("MJ") else C["robot"])
            ax.bar(x, max(v, 1e-17), color=col, width=0.8)
            ax.text(x, max(v, 1e-17) * 1.8, f"{v:.0e}", ha="center", fontsize=7, rotation=90)
            ticks.append(x)
            labels.append(lab)
            xs.append(x)
            x += 1
        ax.text(np.mean(xs), 3e-3, g, ha="center", fontsize=9, weight="bold")
        x += 0.8
    ax.set_yscale("log")
    ax.set_ylim(1e-17, 1e-1)
    ax.set_xticks(ticks, labels, rotation=55, ha="right", fontsize=8)
    ax.set_ylabel("max |difference|")
    ax.axhline(1e-12, color="k", lw=0.6, ls=":")
    ax.set_title("T601a three-engine consistency (MJ: MuJoCo MJCF; MJu: MuJoCo URDF import; PB0: PyBullet, flange mass 0)", fontsize=9)
    fig.tight_layout()
    fig.savefig(MEDIA / f"{TAG}_consistency.png", dpi=130)
    plt.close(fig)

    # 圖 2：法蘭佔位質量 → PyBullet 與 RNE 的力矩差
    fig, ax = plt.subplots(figsize=(4.6, 4.2))
    a, b = idpairs[:, 0, :].ravel(), idpairs[:, 1, :].ravel()
    ax.scatter(a * 1e6, b * 1e6, s=4, color=C["PB"], alpha=0.6)
    lim = np.abs(np.concatenate([a, b])).max() * 1e6 * 1.05
    ax.plot([-lim, lim], [-lim, lim], "k--", lw=0.8)
    ax.set_xlabel("MJf − MJ (flange 1e-6 kg effect) [µN·m]")
    ax.set_ylabel("PyBullet − robot.py RNE [µN·m]")
    ax.set_title("ID difference = flange placeholder mass", fontsize=9)
    fig.tight_layout()
    fig.savefig(MEDIA / f"{TAG}_flange.png", dpi=130)
    plt.close(fig)

    # 圖 3：自由擺動分離與混沌
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.8))
    for key, col, lab in (("MJ_rk4_vs_robot_rk4_1ms", C["MJ"], "MuJoCo RK4 vs robot.py RK4 (1 ms)"),
                          ("PB_vs_MJu_euler_0.1ms", C["PB"], "PyBullet vs MuJoCo-URDF, Euler 0.1 ms"),
                          ("PB0_vs_MJ_euler_1ms", "#b5651d", "PyBullet(flange 0) vs MuJoCo Euler 1 ms"),
                          ("MJf_vs_MJ_euler_1ms", "#9b59b6", "flange 1e-6 kg only (MuJoCo Euler 1 ms)"),
                          ("MJ_euler_vs_rk4_1ms", C["robot"], "Euler vs RK4 (1 ms)"),
                          ("PB_0.1ms_vs_robot_rk4_1ms", "k", "T002: PyBullet 0.1 ms vs robot.py RK4 1 ms")):
        a, b, _ = SWING_PAIRS[key]
        t, s = separation(swing[a], swing[b])
        ax[0].semilogy(t, np.maximum(s, 1e-17), color=col, lw=1.1, label=lab)
    for d0 in (1e-12, 1e-9, 1e-6):
        t, s = separation(swing[f"chaos_{d0:g}"], swing["MJ_rk4_0.1ms"])
        ax[0].semilogy(t, s, color=C["chaos"], lw=0.8, ls="--")
    ax[0].text(0.55, 1.5e-10, "dashed: initial δ0 = 1e-12 / 1e-9 / 1e-6\n(MuJoCo RK4 0.1 ms, chaos gain)", fontsize=7,
               color=C["chaos"])
    ax[0].set_xlabel("t [s]")
    ax[0].set_ylabel("max |Δq| [rad]")
    ax[0].set_ylim(1e-17, 10)
    ax[0].legend(fontsize=6.5, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2)
    ax[0].set_title("Free swing: trajectory separation", fontsize=9)
    mj = MJRobot(SixAxisRobot())
    for key, col, lab, ls in (("robot_rk4_1ms", C["robot"], "robot.py RK4 1 ms", "-"),
                              ("MJ_rk4_1ms", C["MJ"], "MuJoCo RK4 1 ms", "--"),
                              ("PB_1ms", C["PB"], "PyBullet 1 ms", "-"), ("MJ_euler_1ms", "#1f3f7a", "MuJoCo Euler 1 ms", ":"),
                              ("PB_0.1ms", "#f0b58a", "PyBullet 0.1 ms", "-"),
                              ("MJ_euler_0.1ms", "#7aa6f0", "MuJoCo Euler 0.1 ms", ":")):
        v = swing[key]
        E = np.array([sum(mj.energy(a, b)) for a, b in zip(v["q"][::10], v["qd"][::10])])
        ax[1].plot(v["t"][::10], E - E[0], color=col, lw=1.3, ls=ls, label=lab)
    ax[1].set_xlabel("t [s]")
    ax[1].set_ylabel("E(t) − E(0) [J]")
    ax[1].legend(fontsize=7)
    ax[1].set_title("Free swing: total energy (no friction, zero torque)", fontsize=9)
    fig.tight_layout()
    fig.savefig(MEDIA / f"{TAG}_swing.png", dpi=130)
    plt.close(fig)

    # 圖 4：精度–速度
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    sty = {"MJ_euler": ("#7aa6f0", "o"), "MJ_rk4": (C["MJ"], "s"), "MJ_implicitfast": ("#1f3f7a", "^"),
           "PB0": (C["PB"], "D"), "robot_rk4": (C["robot"], "v")}
    for k, v in M["accuracy_speed"]["methods"].items():
        d = [x["dt_s"] for x in v["rows"]]
        e = [max(x["err_rad"], 1e-16) for x in v["rows"]]
        w = [x["wall_per_sim_s"] for x in v["rows"]]
        col, mk = sty[k]
        ax[0].loglog(d, e, marker=mk, color=col, label=f"{k} (order {v['observed_order']:.2f})")
        ax[1].loglog(w, e, marker=mk, color=col, label=k)
    ax[0].set_xlabel("time step dt [s]")
    ax[0].set_ylabel(f"max |q − q_ref| at t = {M['accuracy_speed']['T_s']} s [rad]")
    ax[0].legend(fontsize=7)
    ax[0].set_title("Accuracy vs time step (reference: MuJoCo RK4 1e-5 s)", fontsize=9)
    ax[1].set_xlabel("wall time per simulated second [s]")
    ax[1].legend(fontsize=7)
    ax[1].set_title("Accuracy vs computational cost (Erez et al. 2015 style)", fontsize=9)
    fig.tight_layout()
    fig.savefig(MEDIA / f"{TAG}_accuracy_speed.png", dpi=130)
    plt.close(fig)

    # 圖 5：計算力矩控制，兩引擎
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.4))
    for k, col, ls in (("PB", C["PB"], "-"), ("MJ_euler", C["MJ"], "--"), ("MJ_rk4", "#1f3f7a", "-")):
        v = ctc[k]
        ax[0].semilogy(v["t"], np.maximum(np.abs(v["q"] - v["qref"]).max(axis=1), 1e-16), color=col, lw=1.2, ls=ls,
                       label=k)
    ax[0].set_ylim(1e-8, 1e-3)
    ax[0].set_title("CTC tracking error max_i |q_i − q_d,i|", fontsize=9)
    ax[0].set_xlabel("t [s]")
    ax[0].legend(fontsize=7)
    for i in range(6):
        ax[1].plot(ctc["PB"]["t"], ctc["PB"]["tau"][:, i], lw=1, label=f"τ{i + 1}")
    ax[1].set_title("CTC torques (PyBullet plant)", fontsize=9)
    ax[1].set_xlabel("t [s]")
    ax[1].legend(fontsize=6, ncol=3)
    for a, b, col in (("PB", "MJ_euler", C["PB"]), ("PB", "MJ_rk4", "#1f3f7a")):
        ax[2].semilogy(ctc[a]["t"], np.maximum(np.abs(ctc[a]["tau"] - ctc[b]["tau"]).max(axis=1), 1e-16), color=col,
                       lw=1, label=f"|τ_{a} − τ_{b}|")
    ax[2].set_ylim(1e-8, 1)
    ax[2].set_title("Torque difference between plants", fontsize=9)
    ax[2].set_xlabel("t [s]")
    ax[2].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(MEDIA / f"{TAG}_ctc.png", dpi=130)
    plt.close(fig)


def main():
    rng = np.random.default_rng(20261220)
    r = SixAxisRobot()
    mj, mjf, mju = MJRobot(r), MJRobot(r, flange_mass=FLANGE_MASS), MJRobot(r, source="urdf")
    pbr, pb0 = PBRobot(r), pb_massless_flange(r)
    t_start = time.perf_counter()
    M = {"date": DATE, "task": TASK,
         "versions": {"python": platform.python_version(), "numpy": np.__version__, "mujoco": mujoco.__version__,
                      "pybullet": version("pybullet")},
         "flange_mass_kg": FLANGE_MASS}
    M["params"] = model_params(r, mj, mju, pbr)
    M["fk"] = fk_compare(r, mj, mju, pbr, rng)
    M["jacobian"] = jac_compare(r, mj, pbr, rng)
    M["ik"] = ik_compare(r, mj, rng)
    M["mass_matrix"] = mass_compare(r, mj, mju, pbr, pb0, rng)
    M["inverse_dynamics"], idpairs = id_compare(r, mj, mjf, mju, pbr, pb0, rng)
    M["forward_dynamics"] = fd_compare(r, mj, mjf, pbr, pb0, rng)
    print("static comparisons done", time.perf_counter() - t_start)
    swing = swing_runs(r)
    M["swing"] = swing_metrics(r, swing)
    print("swing done", time.perf_counter() - t_start)
    M["accuracy_speed"] = accuracy_speed(r)
    print("accuracy-speed done", time.perf_counter() - t_start)
    ctc = {p: ctc_run(r, p) for p in ("PB", "MJ_euler", "MJ_rk4")}
    M["ctc"] = ctc_metrics(r, ctc)
    M["perf_us"] = perf(r, mj, pbr, rng)
    M["wall_total_s"] = time.perf_counter() - t_start
    plots(M, swing, idpairs, ctc)
    DATA.mkdir(parents=True, exist_ok=True)
    (DATA / f"{TAG}.json").write_text(json.dumps(M, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: M[k] for k in ("inverse_dynamics", "swing")}, indent=1)[:4000])
    print("total", M["wall_total_s"])


if __name__ == "__main__":
    main()
