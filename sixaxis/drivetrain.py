"""F011 驅動系統模型選項：關節馬達轉子的反射慣量、手指速度上限（預設皆關閉，逐位元不變）。

為什麼需要（F010）：原模型每個關節只有連桿慣量，腕關節 6 約 4.7e-4 kg·m²；實機的馬達轉子經減速比 N
反射到關節側為 N²J（N ≈ 100 → 約 0.2 kg·m²）。手指也沒有速度上限（實測約 3.2 m/s，URDF 的 0.15 m/s
PyBullet 不強制）。兩者使夾爪接觸時腕部得到不合實際的高速。

轉子慣量數值（2026-12-29 查核全文，見 docs/test-reports/2026-12-29_F011a.md §2.1）
* `ROTOR_UR5`（預設參考值；本專案的手臂是 UR5）：Raviola et al. 2023, Robotics 12(3):71,
  doi:10.3390/robotics12030071——Table 2 轉子 J_M ＝ 1.877e-4（關節 1–3）、2.076e-5 kg·m²（關節 4–6）；
  Table 3 波產生器 J_WG ＝ 2.60e-5／2.21e-6；減速比 N ＝ 101
  （Z_CS/(Z_CS − Z_FS) ＝ 202/2）。波產生器與馬達軸同轉 → D ＝ N²(J_M + J_WG)。
* `ROTOR_UR5E`（交叉核對）：Clochiatti et al. 2024, Robotica, doi:10.1017/S0263574724000833——
  Table IV 辨識的馬達＋減速機慣量，減速比 100。兩者腕部相差約 10 %，基座三軸相差 17–30 %。

模型
----
真實轉子 j 的動能 ½J(N q̇_j + z_j·ω_{j−1})² ＝ ½D_j(q̇_j + z_j·ω_{j−1}/N)²，N ≈ 100 時耦合項可忽略
→ 質量矩陣 M(q) + diag(D)（MuJoCo 的 `armature` 同此式）。**PyBullet 沒有這個參數**，本模組以兩部分近似：

1. 接觸響應：連桿 j 的慣性張量加上只有關節軸向的分量 D_j z_j z_jᵀ（半正定；不滿足剛體的三角不等式，
   但正動力學 ABA 只需要半正定）。動能多出 ½D_j(z_j·ω_j)²，即 M'(q) ＝ M + Aᵀdiag(D)A，A 為單位下三角
   （A_ji ＝ z_j·z_i）。與 M + diag(D) 的差別只在非對角耦合。
2. 自由運動：`plant_torque` 把馬達力矩 τ 換成施加於受控體的力矩，使沒有接觸時的加速度與精確模型
   q̈* ＝ (M + diag(D))⁻¹(τ − h) 完全相同：
       τ' ＝ τ + [ID_ax(q, q̇, q̈*) − D∘q̈*]，ID_ax 為軸向張量的逆動力學（封閉式，見 `axial_id`）。
   因此力矩、能耗與飽和判定都以馬達力矩計，只有接觸衝量的分配 M'⁻¹Jᵀf 是近似
   （工具朝下取物姿態：水平衝量的關節速度峰值與精確模型差約 5 % 以內，垂直向偏低約 28 %；`contact_error`）。

逆動力學：PyBullet 的逆動力學樹在第一次使用時建立並快取，之後改連桿慣量不會反映（移除物件也不會重建，
測試檢查）。安裝時先觸發一次 → 之後 `calculateInverseDynamics`／`calculateMassMatrix` 都是**不含轉子**的
標稱模型，計算力矩控制器另加 D∘q̈（控制器知道自己的馬達慣量；Clochiatti 2024 §3.2 的 UR 前饋亦含此項）。
"""

from __future__ import annotations

from math import cos, sin

import numpy as np
import pybullet as pb

GEAR_UR5 = 101
J_MOTOR = (1.877e-4,) * 3 + (2.076e-5,) * 3  # 馬達轉子 [kg·m²]（馬達側）
J_WG = (2.60e-5,) * 3 + (2.21e-6,) * 3  # 諧波減速機波產生器（與馬達軸同轉）
ROTOR_UR5 = GEAR_UR5**2 * (np.array(J_MOTOR) + np.array(J_WG))
ROTOR_UR5E = 100**2 * (np.array([6.6119, 4.6147, 7.9773, 1.2249, 1.1868, 1.1981]) * 1e-5
                       + np.array([10.7] * 3 + [0.91] * 3) * 1e-5)
V_FINGER = 0.15  # 單指速度上限 [m/s]（robots/ur5_gripper.urdf 的 velocity；2F-85 規格 20–150 mm/s 的上限）


# F011b：修正後模型上從頭訓練 RL 的環境設定。加速度上限＝0.5 × min over 工作區 (τ_max − |g|)/(M_jj + D_j)
# （400 個工具朝下姿態，`scripts/f011b_report.py --limits` 重算並檢查）；位置誤差夾限＝同一加速度對應的
# ω_n² e（ω_n = 25 rad/s）。所有軸同時達到上限時，力矩（含重力與慣量耦合）仍 ≤ 0.8 × 額定
ACC_TRAIN = (20.0, 12.0, 24.0, 56.0, 59.0, 59.0)  # [rad/s²]
E_TRAIN = tuple(round(a / 25.0**2, 4) for a in ACC_TRAIN)  # [rad]
TRAIN_KW = {"rotor": 1.0, "finger_vmax": V_FINGER, "acc_max": list(ACC_TRAIN), "e_max": list(E_TRAIN),
            "release_fix": True}


def rotor_inertia(rotor) -> np.ndarray | None:
    """選項 → 每軸反射慣量 D [kg·m²]：None＝關閉；純量 s＝s × `ROTOR_UR5`；6 個值＝直接指定。"""
    if rotor is None:
        return None
    D = np.asarray(rotor, float)
    D = float(D) * ROTOR_UR5 if D.ndim == 0 else D.copy()
    if D.shape != (6,) or not np.all(D > 0):
        raise ValueError(f"rotor 須為 None、正的倍率或 6 個正值，得到 {rotor!r}")
    return D


# -------------------------------------------------------------------- 軸向張量的封閉式動力學
def axial_map(q) -> np.ndarray:
    """A(q)：s ＝ A q̇ 為各連桿繞自身關節軸的角速度 z_j·ω_j
    （UR 構型：z₂ ∥ z₃ ∥ z₄ ⟂ z₁、z₅ ⟂ z₄、z₆ ⟂ z₅）。"""
    th = q[1] + q[2] + q[3]
    A = np.eye(6)
    A[2, 1] = A[3, 1] = A[3, 2] = 1.0
    A[4, 0] = -cos(th)
    A[5, 0] = -sin(th) * sin(q[4])
    A[5, 1:4] = cos(q[4])
    return A


def axial_mass(D, q) -> np.ndarray:
    """軸向張量對質量矩陣的貢獻 Aᵀ diag(D) A。"""
    A = axial_map(q)
    return A.T @ (np.asarray(D, float)[:, None] * A)


def axial_id(D, q, qd, qdd) -> np.ndarray:
    """軸向張量的逆動力學：T ＝ ½ Σ D_j s_j² 的 Lagrange 方程 τ_i ＝ d/dt ∂T/∂q̇_i − ∂T/∂q_i。

    令 θ ＝ q₂+q₃+q₄、w ＝ θ̇：s₁ ＝ q̇₁、s₂ ＝ q̇₂、s₃ ＝ q̇₂+q̇₃、s₄ ＝ w、
    s₅ ＝ q̇₅ − cosθ q̇₁、s₆ ＝ q̇₆ + cos q₅ w − sinθ sin q₅ q̇₁。"""
    th = q[1] + q[2] + q[3]
    s, c, s5, c5 = sin(th), cos(th), sin(q[4]), cos(q[4])
    v1, v5 = qd[0], qd[4]
    w, wd = qd[1] + qd[2] + qd[3], qdd[1] + qdd[2] + qdd[3]
    S5, S6 = v5 - c * v1, qd[5] + c5 * w - s * s5 * v1
    S5d = qdd[4] - c * qdd[0] + s * w * v1
    S6d = qdd[5] + c5 * wd - s5 * v5 * w - s * s5 * qdd[0] - (c * s5 * w + s * c5 * v5) * v1
    p5, p6, p5d, p6d = D[4] * S5, D[5] * S6, D[4] * S5d, D[5] * S6d
    x = p6d * c5 - p6 * s5 * v5 - p5 * s * v1 + p6 * c * s5 * v1  # θ 的廣義力（關節 2–4 共用）
    t4 = D[3] * wd + x
    t3 = D[2] * (qdd[1] + qdd[2]) + t4
    return np.array([
        D[0] * qdd[0] - p5d * c + p5 * s * w - p6d * s * s5 - p6 * (c * s5 * w + s * c5 * v5),
        D[1] * qdd[1] + t3, t3, t4,
        p5d + p6 * (s * c5 * v1 + s5 * w),
        p6d])


# -------------------------------------------------------------------- PyBullet 受控體
class RotorInertia:
    """安裝到 `PBRobot`（含或不含夾爪）的轉子反射慣量。安裝後 `pbr.apply_torques(τ)` 的 τ 是馬達力矩。"""

    def __init__(self, pbr, D):
        if getattr(pbr, "rotor", None) is not None:
            raise RuntimeError("rotor 已安裝")
        self.pbr, self.cid, self.id = pbr, pbr.cid, pbr.id
        self.D = rotor_inertia(D)
        self._Dm = np.diag(self.D)
        n = pb.getNumJoints(self.id, physicsClientId=self.cid)
        self.extra = [j for j in range(6, n)
                      if pb.getJointInfo(self.id, j, physicsClientId=self.cid)[2] != pb.JOINT_FIXED]  # 手指
        self._z = [0.0] * (6 + len(self.extra))
        # 先觸發逆動力學樹的建立與快取（標稱模型），再改連桿慣量
        q0 = [s[0] for s in pb.getJointStates(self.id, [*range(6), *self.extra], physicsClientId=self.cid)]
        pb.calculateInverseDynamics(self.id, q0, self._z, self._z, physicsClientId=self.cid)
        pb.calculateMassMatrix(self.id, q0, physicsClientId=self.cid)
        for j in range(6):
            info = pb.getDynamicsInfo(self.id, j, physicsClientId=self.cid)
            R = np.array(pb.getMatrixFromQuaternion(info[4])).reshape(3, 3)  # 主慣性軸 → 連桿座標
            ax = np.abs(R[2])  # 關節軸（連桿 z）在主慣性軸座標的分量；本模型的連桿必與某一主軸重合
            k = int(np.argmax(ax))
            if abs(ax[k] - 1.0) > 1e-6:
                raise ValueError(f"連桿 {j + 1} 的關節軸不是慣性主軸")
            d = list(info[2])
            d[k] += float(self.D[j])
            pb.changeDynamics(self.id, j, localInertiaDiagonal=d, physicsClientId=self.cid)
        pbr.rotor = self

    def plant_torque(self, tau) -> np.ndarray:
        """馬達力矩 τ → 施加於受控體的力矩 τ'（見模組說明第 2 點）。"""
        st = pb.getJointStates(self.id, [*range(6), *self.extra], physicsClientId=self.cid)
        q, qd = [s[0] for s in st], [s[1] for s in st]
        h = pb.calculateInverseDynamics(self.id, q, qd, self._z, physicsClientId=self.cid)
        M = np.array(pb.calculateMassMatrix(self.id, q, physicsClientId=self.cid))[:6, :6]
        a = np.linalg.solve(M + self._Dm, np.asarray(tau, float) - np.array(h[:6]))
        return np.asarray(tau, float) + axial_id(self.D, q, qd, a) - self.D * a


def install(pbr, rotor=None, gripper=None, finger_vmax: float | None = None) -> None:
    """依選項安裝；兩者皆 None 時不做任何事（逐位元不變）。"""
    if rotor is not None:
        RotorInertia(pbr, rotor)
    if finger_vmax is not None:
        if gripper is None or not finger_vmax > 0:
            raise ValueError("finger_vmax 須為正值，且場景須有夾爪")
        gripper.v_max = float(finger_vmax)


# -------------------------------------------------------------------- 力矩夾限與停止（F012）
def stop_1dof(v0: float, J: float, tau_lim: float | None = None, wn: float = 60.0, ahead: bool = True,
              dt: float = 1e-3, T: float = 0.4) -> dict:
    """單一關節的停止：以速度 v0 運動時設定點改為 x_d（零速度）。

    計算力矩需求 τ ＝ J(−2ω_n ẋ − ω_n²(x − x_d))，施加 clip(τ, ±τ_lim)，半隱式歐拉（同 PyBullet）。
    x_d ＝ v0/ω_n（ahead，F002 預觸停止）或 0（目前姿態，失手急停）。

    不夾限的連續解：ahead x ＝ (v0/ω_n)(1 − e^{−ω_n t})，行程 v0/ω_n、峰值需求 J ω_n v0；
    目前姿態 x ＝ v0 t e^{−ω_n t}，行程 v0/(e ω_n)、峰值需求 2 J ω_n v0。
    需求 r ＝ 峰值需求/τ_lim > 1 時，減速度先受限於 a ＝ τ_lim/J。
    回傳行程（最大位移）、最終位置、需求峰值、飽和時間。"""
    x, v, xd, xs, need, sat = 0.0, float(v0), v0 / wn if ahead else 0.0, [0.0], 0.0, 0
    for _ in range(int(round(T / dt))):
        tau = J * (-2 * wn * v - wn**2 * (x - xd))
        need = max(need, abs(tau))
        if tau_lim is not None and abs(tau) > tau_lim:
            sat += 1
            tau = float(np.clip(tau, -tau_lim, tau_lim))
        v += tau / J * dt
        x += v * dt
        xs.append(x)
    return {"travel": max(xs), "end": x, "need": need, "sat_ms": 1e3 * dt * sat, "x": xs}


def stop_trial(motion: str = "down", v: float = 0.5, stop: str = "ahead", rotor=1.0,
               tau_clip: float | None = None, T_after: float = 0.3) -> dict:
    """受控停止試驗（工具朝下、空手，`GraspScene` 1 ms、ω_n ＝ 60 rad/s，私有 URDF 可平行）。

    motion：down／up ＝ TCP 以等速 v [m/s] 鉛直移動；swing ＝ 只有關節 1 以等速 v [rad/s] 轉動（搬運）。
    先以 3 m/s²（關節 6 rad/s²）加速到等速，再下達停止：stop ＝ ahead（設定點 q + q̇/ω_n，F002 預觸）
    或 here（設定點 ＝ 目前姿態，T208d 失手急停與升級停止）。tau_clip 同 `GraspScene`。
    回傳：沿運動方向的停止行程、偏離原路徑的最大距離、力矩需求峰值／額定與超過額定的時間、
    0.2 s 後的關節速度（失手恢復程序等 0.2 s 才張開夾爪）、逐毫秒紀錄。"""
    import tempfile
    from pathlib import Path

    from .graspsim import PED_X, WN, GraspScene, tool_pose

    def path(s):  # 路徑參數 → 關節角
        if motion == "swing":
            q = q0.copy()
            q[0] += s
            return q
        return scene.r.ik(tool_pose([PED_X, 0.12, z0 + (s if motion == "up" else -s)]), scene._q_cmd)[0]

    with tempfile.TemporaryDirectory() as td:
        scene = GraspScene(urdf_path=Path(td) / "a.urdf", rotor=rotor, tau_clip=tau_clip)
        z0 = {"down": 0.36, "up": 0.22, "swing": 0.30}[motion]
        q0 = scene.r.ik(tool_pose([PED_X, 0.12, z0]), scene.q_grasp)[0]
        scene.sim.set_state(q0)
        scene._hold(q0)
        scene.wait(0.05)
        need, apply = [], scene.sim.apply_torques

        def spy(tau):
            need.append(np.asarray(tau if scene.tau_lim is None else scene.tau_need, float) / scene.r.tau_max)
            apply(tau)

        scene.sim.apply_torques = spy
        dt, s, vs, q, qd0 = scene.dt, 0.0, 0.0, q0.copy(), np.zeros(6)
        s_end, acc = (0.45, 6.0) if motion == "swing" else (0.13, 3.0)
        while s < s_end:
            vs = min(v, vs + acc * dt)
            s += vs * dt
            q1 = path(s)
            qd = (q1 - q) / dt
            scene._hold(q1, qd, (qd - qd0) / dt)
            q, qd0 = q1, qd
            scene.step()
        cruise = float(np.abs(need).max())
        n0, qa, qda = len(need), *scene.sim.get_state()
        p0 = scene.g.tcp_pos()
        scene._hold(qa + qda / WN if stop == "ahead" else qa)
        Q, P, V = [], [], []
        for _ in range(int(round(T_after / dt))):
            scene.step()
            a, b = scene.sim.get_state()
            Q.append(a)
            V.append(b)
            P.append(scene.g.tcp_pos())
        r, Q, P, V = np.array(need[n0:]), np.array(Q), np.array(P), np.array(V)
        if motion == "swing":  # 路徑＝半徑 R 的水平圓弧
            along, R0 = Q[:, 0] - qa[0], float(np.hypot(*p0[:2]))
            dev = np.hypot(np.hypot(P[:, 0], P[:, 1]) - R0, P[:, 2] - p0[2])
            M = pb.calculateMassMatrix(scene.sim.id, [*map(float, qa), *scene.g.finger_pos()],
                                       physicsClientId=scene.cid)
            J = float(M[0][0]) + (0.0 if scene.sim.rotor is None else float(scene.sim.rotor.D[0]))
        else:
            along, R0, J = (P[:, 2] - p0[2]) * (1 if motion == "up" else -1), None, None
            dev = np.hypot(P[:, 0] - p0[0], P[:, 1] - p0[1])
        k = int(round(0.2 / dt)) - 1
        out = {"motion": motion, "v": v, "stop": stop, "rotor": rotor, "clip": tau_clip,
               "travel": float(along.max()), "back": float(along.max() - along[-1]),
               "dev_mm": 1e3 * float(dev.max()), "need": float(np.abs(r).max()), "need_cruise": cruise,
               "joint": int(np.abs(r).max(axis=0).argmax()) + 1,
               "over_ms": 1e3 * dt * int((np.abs(r).max(axis=1) > 1.0).sum()),
               "qd_200ms": float(np.abs(V[k]).max()), "R0": R0, "J1": J,
               "trace": {"along": along.tolist(), "need": np.abs(r).max(axis=1).tolist()}}
        scene.close()
    return out


# -------------------------------------------------------------------- 近似誤差
def contact_error(M, q, Jv, D) -> dict:
    """TCP（或指墊）受單位衝量時，近似受控體 M' 與精確模型 M + diag(D) 的關節速度跳變 Δq̇ ＝ M⁻¹J_vᵀ n̂。

    M：標稱 6×6 質量矩陣；Jv：接觸點的 3×6 線速度 Jacobian。每個世界軸向 n̂ 各一列：
    peak_*＝max_i |Δq̇_i| [deg/s per N·s]；mobility_*＝n̂ᵀJ_v M⁻¹J_vᵀn̂（接觸點有效質量的倒數 [1/kg]）。"""
    D = rotor_inertia(D)
    out: dict = {k: [] for k in ("peak_none", "peak_exact", "peak_plant", "mobility_none", "mobility_exact",
                                 "mobility_plant")}
    for k, Mi in (("none", M), ("exact", M + np.diag(D)), ("plant", M + axial_mass(D, q))):
        X = np.linalg.solve(Mi, Jv.T)
        out[f"peak_{k}"] = np.degrees(np.abs(X).max(axis=0)).tolist()
        out[f"mobility_{k}"] = np.einsum("ij,ji->i", Jv, X).tolist()
    return out


__all__ = ["GEAR_UR5", "J_MOTOR", "J_WG", "ROTOR_UR5", "ROTOR_UR5E", "RotorInertia", "V_FINGER", "axial_id",
           "axial_map", "axial_mass", "contact_error", "install", "rotor_inertia", "stop_1dof", "stop_trial"]
