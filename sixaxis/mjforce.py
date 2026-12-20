"""T601b2：力控接觸的跨引擎比較——T109 倒角滑入力比、T108 力控觸地超越量（PyBullet／自寫模型 vs MuJoCo vs 解析）。

T109 與 T108 的接觸力**本來就不是 PyBullet 算的**：T109 的銷–孔接觸是 `insertion.PegBody` 的罰函數＋錨點摩擦（Python，
20 kHz 子步），T108 的研磨墊是 `finishing.PadModel` 的 Winkler 彈性基礎（解析力以外力施加）。PyBullet 只負責手臂剛體動力學
（T601a 已證與 MuJoCo 一致到捨入誤差）。所以本項要回答的是：這兩個結論若改由一般物理引擎的接觸模型計算，是否仍成立。

A. 倒角滑入台（T109 §4.1，無手臂）
------------------------------------
手部（RCC 上板）以 2 mm/s 等速下壓、側向固定在偏移 e；銷體（m = 0.25 kg）以 `PegBody._rcc` 的 6 自由度 RCC 彈簧–阻尼
（同一函式、同一參數）連到手部。三種接觸：

* penalty：T109 原模型（`PegBody.advance`，罰函數＋錨點切向彈簧，20 kHz）。`chamfer_penalty` 與 T109 報告腳本的
  `chamfer_bench` 為同一序列。
* MuJoCo：銷＝圓柱 geom、孔＝`N_SEC` 個凸扇形網格（每片的 (r, z) 剖面＝孔壁/45° 倒角/頂面/外緣的凸多邊形，頂點半徑乘
  1/cos(π/N) 使每片中線上的面恰在理想半徑，偏移方向 +x 正對第 0 片中線）。銷為自由體，RCC 力/力矩以 `xfrc_applied`
  施加（作用於質心：力矩加 (C − x_c) × F）。時間步 50 µs（＝T109 子步）。接觸變體 `CONTACT`：T601b1 的 6 種
  （mjgrasp.CONTACT）＋ solref 時間常數 1 ms 的硬接觸 pyr_tc1／ell_tc1。
* PyBullet 原生接觸（只做探測，`chamfer_pb_probe`）：同一扇形凸包（`createCollisionShape(GEOM_MESH)`）＋圓柱或凸包銷。

量測（每 1 ms）：手部受力 F_h = −F_RCC（子步平均）；側向力 F_lat = −F_h,x，接觸軸向力 F_ax = F_h,z + m g（扣除銷體靜重）；
滑動段（深度 0.2–0.8 w_c 且 F_lat > 0.3 N）的 F_ax/F_lat 中位數。解析（Whitney 1982）：
F_z/F_x = (1 + μ tanα)/(tanα − μ)，α = 45° 時 (1 + μ)/(1 − μ)；側向力峰值 K_lat(e − c)。

MuJoCo 軟接觸的兩個偏差來源（實測於報告；`slide_contacts` 讀逐點接觸力）：
1. 接觸弧展開：軟接觸允許穿透 δ，圓形銷緣與圓錐倒角的接觸由單點展開成方位角 |φ| ≲ √(2δ/e) 的弧；各點法向的側向分量
   乘 cos φ 互相部分抵消、軸向分量不變 → 軸向/側向比變大（純法向時 1/⟨cos φ⟩）。
2. 摩擦未飽和：MuJoCo 摩擦列的參考加速度只有阻尼項（T601b1 §2.3），滑移速度 v 時摩擦 ≈ Σ(B/R)(u·ŝ)² v，
   若小於 μN 則摩擦不到錐邊界 → 有效 μ 降低、力比變小（金字塔錐的 B/R 較小，T601b1 蠕滑 pyr 5.5 vs ell 3.0 mm/s）。
   兩者都隨 solref 時間常數縮小而消失（穿透 ∝ tc²、B/R ∝ 1/tc³）。

B. 力控觸地（T108 §5.2，手臂閉迴路）
------------------------------------
`MJFinishCell` 是 `finishing.FinishCell` 的 MuJoCo 對應：同一手臂（`build_mjcf` 由 DH 產生）＋同質量/質心/慣量的研磨主軸、
同一計算力矩控制（ω_n = 60 rad/s，ID＝`mj_step1` 後 M(q)a + qfrc_bias）、同一力前饋 −J_TCPᵀw_m、同一導納外環與感測
（`FinishCell._adm_step/_ref_from` 直接共用、雜訊亂數序列相同）。`touchdown_seq` 是 `FinishCell.finish()` 從規劃到觸地
完成的同一序列（PyBullet 上與原函式觸地段逐位元相同，`tests/test_mjforce.py`）。接觸變體：

* pb_w：原 T108（PyBullet 手臂＋Winkler 外力）。
* mj_w：MuJoCo 手臂＋同一 Winkler 外力（`xfrc_applied`，作用點 TCP）→ 只換手臂引擎。
* mj_wd：同 mj_w，但力感測器晚 1 步（原生接觸的約束力取決於本步施加的力矩，只能在步後讀出 → 力前饋必然晚 1 步；
  本變體把這個時序差單獨隔離出來）。
* mj_def：MuJoCo 原生接觸、預設 solref (0.02, 1)／solimp (0.9, 0.95, 0.001, 0.5, 2)；研磨墊＝TCP 處半徑 PAD_R 的球
  （單點接觸、condim 1 無摩擦——觸地暫態只看法向）。
* mj_m90／mj_m01：原生接觸，solimp 定值阻抗 d₀ = 0.9／0.01、solref 直接指定 (−K·d_max², 0)，K 使靜態剛性 = k_e
  （下式），無接觸阻尼（同 Winkler）。

MuJoCo 軟接觸的一維模型（本項推導，`predict_touchdown_1d(law="soft")`）：單一接觸列 r（穿透 x = −r > 0），約束力解
(A + R) f = a_ref − a₀，a_ref = −B ṙ − K·d(r)·r，R = (1 − d)/d · Â（Â＝efc_diagA，常數）。沿法向
A = 1/Λ_n（TCP 的操作空間質量，同 T108 伺服柔度模型）、a₀＝無接觸時的加速度（計算力矩參考 z̈ − 2ω_n ė − ω_n² e ＋
力前饋 F_m/Λ_n）：

    F = max(0, (K d x + B ẋ + a₀) / (1/Λ_n + R))，  Λ_n ẍ = Λ_n a₀ − F

靜態剛性 k_static = K d / R = K d² / ((1 − d) Â)；d → 0（且 K d² 固定）時 F → k_static x + (B/R) ẋ，即彈簧–阻尼；
d 大時 F 含 d·Λ_n a₀/(1 + …) 的「瞬時傳遞」項（約束直接吸收施加力的一部分），不再是彈簧。K、B 由 efc_KBIP、Â 由
efc_diagA 讀出，d(r) 用 MuJoCo 文件的 solimp 函數（`impedance`），故無擬合參數。
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import mujoco
import numpy as np

from .finishing import (
    PAD_R,
    POL_COM,
    POL_L,
    POL_MASS,
    T_POL,
    T_POL_INV,
    FinishCell,
    FinishParams,
    ForceParams,
    PadModel,
    Surface,
    tool_rot,
)
from .insertion import ContactSpec, Hole, HoleSpec, PegBody, PegSpec, RCCSpec, chamfer_forces, chamfer_ratio
from .mjgrasp import CONTACT as GRASP_CONTACT
from .mjsim import _f, _v, build_mjcf
from .robot import G, SixAxisRobot
from .spraying import plan_spray
from .welding import BENCH_TOP, HOME_TCP, Q_SEED, WN, WeldCell

# ====================================================================== A. 倒角滑入台
N_SEC = 72  # 孔的凸扇形片數（每片 5°）
CH_DT = 5e-5  # 50 µs ＝ T109 銷體子步（20 kHz）
CH_V = 0.002  # 手部下壓速度 [m/s]（T109 §4.1）
CH_Z0 = 0.0008  # 手部起始高度（銷端名目位置在頂面上方 0.8 mm）
R_OUT, SEC_DEPTH = 0.030, 0.010  # 扇形外半徑、深度（倒角台只用到 3 mm 深）
CONTACT = {**GRASP_CONTACT,
           "pyr_tc1": {"cone": "pyramidal", "impratio": 1.0, "noslip": 0, "tc": 0.001},
           "ell_tc1": {"cone": "elliptic", "impratio": 1.0, "noslip": 0, "tc": 0.001}}
TC0 = 0.02
PEG, HOLE, RCC = PegSpec(), HoleSpec(), RCCSpec()


def sector_vertices(k: int, hole: HoleSpec = HOLE, n: int = N_SEC, r_out: float = R_OUT,
                    depth: float = SEC_DEPTH) -> np.ndarray:
    """第 k 片扇形（中線方位 k·360°/n）的 10 個頂點：剖面 (r, z) 凸多邊形
    (R, −depth)、(R, −w_c)、(R + w_c, 0)、(r_out, 0)、(r_out, −depth) 在兩條邊界方位上，半徑乘 1/cos(π/n)。"""
    ca = 1.0 / np.cos(np.pi / n)
    sec = [(hole.R, -depth), (hole.R, -hole.w_c), (hole.R + hole.w_c, 0.0), (r_out, 0.0), (r_out, -depth)]
    V = []
    for ph in (np.radians(360.0 / n * (k - 0.5)), np.radians(360.0 / n * (k + 0.5))):
        for r, z in sec:
            V.append((r * ca * np.cos(ph), r * ca * np.sin(ph), z))
    return np.array(V)


def chamfer_mjcf(mu: float, contact: str = "pyr", dt: float = CH_DT, visual: bool = False) -> str:
    c = CONTACT[contact]
    opt = f'cone="{c["cone"]}" impratio="{_f(c["impratio"])}"'
    if c["noslip"]:
        opt += f' noslip_iterations="{int(c["noslip"])}"'
    tc = c.get("tc", TC0)
    sr = f' solref="{_f(tc)} 1"' if tc != TC0 else ""
    fr = f'friction="{_f(mu)} 0.005 0.0001"'
    L = ["<mujoco model=\"t601b2_chamfer\">",
         f'  <option timestep="{_f(dt)}" integrator="implicitfast" gravity="0 0 {_f(-G)}" {opt}/>',
         '  <visual><quality shadowsize="2048"/><headlight ambient="0.45 0.45 0.45" diffuse="0.5 0.5 0.5"/></visual>',
         "  <asset>"]
    for k in range(N_SEC):
        L.append(f'    <mesh name="sec{k}" vertex="{" ".join(_f(x) for x in sector_vertices(k).ravel())}"/>')
    L.append("  </asset>")
    L.append("  <worldbody>")
    L.append('    <light pos="0.05 -0.05 0.15" dir="-0.3 0.3 -1" diffuse="0.7 0.7 0.7"/>')
    for k in range(N_SEC):
        L.append(f'    <geom name="sec{k}" type="mesh" mesh="sec{k}" {fr}{sr} rgba="0.62 0.64 0.68 1"/>')
    L.append(f'    <body name="peg" pos="0 0 {_f(CH_Z0 + 0.01)}">')
    L.append("      <freejoint/>")
    L.append(f'      <inertial pos="0 0 {_f(PEG.h_com)}" mass="{_f(PEG.mass)}" '
             f'diaginertia="{_f(PEG.I_xx)} {_f(PEG.I_xx)} {_f(PEG.I_zz)}"/>')
    L.append(f'      <geom name="peg" type="cylinder" size="{_f(PEG.r)} {_f(PEG.length / 2)}" '
             f'pos="0 0 {_f(PEG.length / 2)}" {fr}{sr} rgba="0.85 0.55 0.15 1"/>')
    L.append("    </body>")
    L.append("  </worldbody>")
    L.append("</mujoco>")
    return "\n".join(L)


class MJChamferBench:
    """MuJoCo 倒角滑入台（見檔頭 A）。step() 推進 1 個 CH_DT，回傳本步作用於銷體的 RCC 力。"""

    def __init__(self, e: float, mu: float, contact: str = "pyr", dt: float = CH_DT, visual: bool = False):
        self.e, self.mu, self.contact = float(e), float(mu), contact
        self.m = mujoco.MjModel.from_xml_string(chamfer_mjcf(mu, contact, dt, visual))
        self.d = mujoco.MjData(self.m)
        self.dt = dt
        self.bid = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, "peg")
        self.peg_geom = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_GEOM, "peg")
        self.hole = Hole((0, 0, 0), HOLE)
        self.b = PegBody(PEG, RCC, ContactSpec(mu=mu), self.hole)
        self.T = np.eye(4)
        self.T[:3, :3] = np.diag([1.0, -1.0, -1.0])
        self.T[:3, 3] = [e, 0.0, CH_Z0]
        self.b.reset(self.T)  # 準靜態（重力下垂）
        self.d.qpos[:3] = self.b.p
        self.d.qpos[3:7] = (1.0, 0.0, 0.0, 0.0)
        mujoco.mj_forward(self.m, self.d)
        self._vel = np.zeros(6)

    def _sync(self):
        """PegBody 的狀態 ← MuJoCo（銷端位置、姿態、質心線速度與角速度）。"""
        b, d = self.b, self.d
        b.p = d.xpos[self.bid].copy()
        b.R = d.xmat[self.bid].reshape(3, 3).copy()
        mujoco.mj_objectVelocity(self.m, d, mujoco.mjtObj.mjOBJ_BODY, self.bid, self._vel, 0)
        b.w, b.v = self._vel[:3].copy(), self._vel[3:].copy()

    def step(self, v_h) -> np.ndarray:
        self.T[:3, 3] += v_h * self.dt
        self._sync()
        com = self.d.xipos[self.bid].copy()
        ph, Rn = self.b.nominal(self.T)
        Fs, Ms, Cp = self.b._rcc(ph, Rn, v_h, np.zeros(3), com)
        self.d.xfrc_applied[self.bid, :3] = Fs
        self.d.xfrc_applied[self.bid, 3:] = Ms + np.cross(Cp - com, Fs)
        mujoco.mj_step(self.m, self.d)
        return Fs

    def depth(self) -> float:
        return float(-self.d.xpos[self.bid][2])

    def slide_contacts(self) -> dict:
        """銷–孔接觸的逐點量測：作用於銷的合力、點數、方位角範圍、摩擦飽和度 η = |f_t|/(μ f_n)、最大穿透。"""
        m, d = self.m, self.d
        f6 = np.zeros(6)
        tot, phis, fns, fts, pen = np.zeros(3), [], [], [], 0.0
        for i in range(d.ncon):
            c = d.contact[i]
            if self.peg_geom not in (c.geom1, c.geom2):
                continue
            mujoco.mj_contactForce(m, d, i, f6)
            fr = np.array(c.frame).reshape(3, 3)
            sgn = -1.0 if c.geom2 != self.peg_geom else 1.0  # 接觸力作用於 geom2 為 +
            tot += sgn * (fr.T @ f6[:3])
            phis.append(float(np.degrees(np.arctan2(c.pos[1], c.pos[0]))))
            fns.append(float(f6[0]))
            fts.append(float(np.hypot(f6[1], f6[2])))
            pen = max(pen, float(-c.dist))
        fn = np.array(fns)
        act = fn > 1e-6
        eta = float(np.sum(np.array(fts)[act]) / (self.mu * fn[act].sum())) if act.any() and self.mu > 0 else float("nan")
        ph = np.array(phis)[act] if act.any() else np.zeros(0)
        return {"F": tot, "n": int(act.sum()), "phi_span_deg": float(np.abs(ph).max()) if len(ph) else 0.0,
                "phi_rms_deg": float(np.sqrt(np.average(ph**2, weights=fn[act]))) if len(ph) else 0.0,
                "eta": eta, "pen_mm": pen * 1e3}

    # --- 渲染
    def renderer(self, width: int = 400, height: int = 300):
        return mujoco.Renderer(self.m, height, width)

    def render(self, rend, eye, target):
        f = np.asarray(target, float) - np.asarray(eye, float)
        dist = float(np.linalg.norm(f))
        cam = mujoco.MjvCamera()
        cam.lookat[:] = target
        cam.distance = dist
        cam.azimuth = float(np.degrees(np.arctan2(f[1], f[0])))
        cam.elevation = float(np.degrees(np.arcsin(f[2] / dist)))
        rend.update_scene(self.d, camera=cam)
        return rend.render().copy()


def chamfer_metrics(fl, fa, dd, e: float, mu: float) -> dict:
    """倒角台量測（同 T109 定義）：側向力峰值、全程/倒角段軸向峰值、滑動段力比中位數與四分位距。"""
    fl, fa, dd = map(np.asarray, (fl, fa, dd))
    sl = (dd > 0.2 * HOLE.w_c) & (dd < 0.8 * HOLE.w_c) & (fl > 0.3)
    ch = (dd > 0) & (dd < HOLE.w_c)
    r = fa[sl] / fl[sl] if sl.any() else np.zeros(0)
    return {"e_mm": e * 1e3, "mu": mu, "F_lat_peak": float(fl.max()), "F_ax_peak": float(fa.max()),
            "F_ax_ch": float(fa[ch].max()) if ch.any() else float("nan"),
            "ratio_med": float(np.median(r)) if len(r) else float("nan"),
            "ratio_p25": float(np.percentile(r, 25)) if len(r) else float("nan"),
            "ratio_p75": float(np.percentile(r, 75)) if len(r) else float("nan"), "n_slide": int(sl.sum()),
            "depth_max_mm": float(dd.max() * 1e3),
            "pred": chamfer_forces(e, PEG, HOLE, RCC, mu), "ratio_pred": chamfer_ratio(mu)}


def chamfer_penalty(e: float, mu: float, v: float = CH_V, series: bool = False) -> dict:
    """T109 原倒角台（罰函數接觸，`PegBody.advance` 1 ms／20 子步）——與 `scripts/t109_report.py::chamfer_bench` 同一序列。"""
    h = Hole((0, 0, 0), HOLE)
    b = PegBody(PEG, RCC, ContactSpec(mu=mu), h)
    T = np.eye(4)
    T[:3, :3] = np.diag([1.0, -1.0, -1.0])
    T[:3, 3] = [e, 0, CH_Z0]
    b.reset(T)
    vv = np.array([0, 0, -v])
    W = PEG.mass * 9.81
    fl, fa, dd = [], [], []
    for _ in range(int(0.006 / v / 1e-3)):
        T[:3, 3] += vv * 1e-3
        F, _ = b.advance(T, vv, np.zeros(3), 1e-3, 20)
        fl.append(-F[0])
        fa.append(F[2] + W)
        dd.append(h.depth_of(b.p))
        if dd[-1] > 0.003:
            break
    out = {"engine": "penalty", "contact": "penalty", **chamfer_metrics(fl, fa, dd, e, mu)}
    if series:
        out["series"] = {"depth": dd, "F_lat": fl, "F_ax": fa}
    return out


def chamfer_mj(e: float, mu: float, contact: str = "pyr", v: float = CH_V, series: bool = False,
               probe_every: int = 1) -> dict:
    """MuJoCo 倒角台：同一手部運動與 RCC，每 1 ms 記錄（子步平均的手部受力）；滑動段每 probe_every ms 讀逐點接觸。"""
    s = MJChamferBench(e, mu, contact)
    vv = np.array([0, 0, -v])
    W = PEG.mass * 9.81
    nsub = int(round(1e-3 / s.dt))
    fl, fa, dd, probes = [], [], [], []
    for k in range(int(0.006 / v / 1e-3)):
        acc = np.zeros(3)
        for _ in range(nsub):
            acc += s.step(vv)
        F = -acc / nsub
        fl.append(-F[0])
        fa.append(F[2] + W)
        dd.append(s.depth())
        if 0.2 * HOLE.w_c < dd[-1] < 0.8 * HOLE.w_c and fl[-1] > 0.3 and k % probe_every == 0:
            sc = s.slide_contacts()
            Fc = sc.pop("F")
            sc["ratio_contact"] = float(Fc[2] / -Fc[0]) if Fc[0] < 0 else float("nan")
            probes.append(sc)
        if dd[-1] > 0.003:
            break
    out = {"engine": "mj", "contact": contact, **chamfer_metrics(fl, fa, dd, e, mu)}
    if probes:
        for key in ("n", "phi_span_deg", "phi_rms_deg", "eta", "pen_mm", "ratio_contact"):
            out[f"slide_{key}"] = float(np.nanmedian([p[key] for p in probes]))
    if series:
        out["series"] = {"depth": dd, "F_lat": fl, "F_ax": fa}
    return out


def chamfer_pb_probe(e: float = 0.0008, mu: float = 0.3, peg_shape: str = "cylinder", margin: float | None = None,
                     v: float = CH_V, dt: float = CH_DT, T_max: float = 3.0) -> dict:
    """PyBullet 原生接觸的探測：同一扇形凸包與 RCC。peg_shape＝"cylinder"（GEOM_CYLINDER）或 "hull"（72 邊凸包）；
    margin＝None 用預設碰撞邊界，否則 changeDynamics(collisionMargin=margin)。回傳停止深度、軸向峰值與接觸點的半徑。"""
    import pybullet as pb

    cid = pb.connect(pb.DIRECT)
    try:
        pb.setGravity(0, 0, -G, physicsClientId=cid)
        pb.setTimeStep(dt, physicsClientId=cid)
        cols = [pb.createCollisionShape(pb.GEOM_MESH, vertices=sector_vertices(k).tolist(), physicsClientId=cid)
                for k in range(N_SEC)]
        n = N_SEC
        hole = pb.createMultiBody(0, -1, -1, [0, 0, 0], linkMasses=[0] * n, linkCollisionShapeIndices=cols,
                                  linkVisualShapeIndices=[-1] * n, linkPositions=[[0, 0, 0]] * n,
                                  linkOrientations=[[0, 0, 0, 1]] * n, linkInertialFramePositions=[[0, 0, 0]] * n,
                                  linkInertialFrameOrientations=[[0, 0, 0, 1]] * n, linkParentIndices=[0] * n,
                                  linkJointTypes=[pb.JOINT_FIXED] * n, linkJointAxis=[[0, 0, 1]] * n,
                                  physicsClientId=cid)
        if peg_shape == "cylinder":
            pc = pb.createCollisionShape(pb.GEOM_CYLINDER, radius=PEG.r, height=PEG.length,
                                         collisionFramePosition=[0, 0, PEG.length / 2 - PEG.h_com], physicsClientId=cid)
        else:
            a = np.linspace(0, 2 * np.pi, 72, endpoint=False)
            pv = [[PEG.r * np.cos(x), PEG.r * np.sin(x), z - PEG.h_com] for x in a for z in (0.0, PEG.length)]
            pc = pb.createCollisionShape(pb.GEOM_MESH, vertices=pv, physicsClientId=cid)
        h = Hole((0, 0, 0), HOLE)
        b = PegBody(PEG, RCC, ContactSpec(mu=mu), h)
        T = np.eye(4)
        T[:3, :3] = np.diag([1.0, -1.0, -1.0])
        T[:3, 3] = [e, 0, CH_Z0]
        b.reset(T)
        peg = pb.createMultiBody(PEG.mass, pc, -1, list(b.com()), [0, 0, 0, 1], physicsClientId=cid)
        pb.changeDynamics(peg, -1, localInertiaDiagonal=[PEG.I_xx, PEG.I_xx, PEG.I_zz], lateralFriction=mu,
                          linearDamping=0, angularDamping=0, physicsClientId=cid)
        for j in range(-1, n):  # 摩擦取乘積：孔 1.0 × 銷 μ
            pb.changeDynamics(hole, j, lateralFriction=1.0, physicsClientId=cid)
        if margin is not None:
            for j in range(-1, n):
                pb.changeDynamics(hole, j, collisionMargin=margin, physicsClientId=cid)
            pb.changeDynamics(peg, -1, collisionMargin=margin, physicsClientId=cid)
        vv = np.array([0, 0, -v])
        W = PEG.mass * G
        nsub = int(round(1e-3 / dt))
        fl, fa, dd = [], [], []
        for _ in range(int(T_max / 1e-3)):
            acc = np.zeros(3)
            for _ in range(nsub):
                T[:3, 3] += vv * dt
                com, qq = pb.getBasePositionAndOrientation(peg, physicsClientId=cid)
                lin, ang = pb.getBaseVelocity(peg, physicsClientId=cid)
                com = np.array(com)
                Rm = np.array(pb.getMatrixFromQuaternion(qq)).reshape(3, 3)
                b.R, b.p, b.v, b.w = Rm, com - Rm[:, 2] * PEG.h_com, np.array(lin), np.array(ang)
                ph, Rn = b.nominal(T)
                Fs, Ms, Cp = b._rcc(ph, Rn, vv, np.zeros(3), com)
                pb.applyExternalForce(peg, -1, Fs.tolist(), com.tolist(), pb.WORLD_FRAME, physicsClientId=cid)
                pb.applyExternalTorque(peg, -1, (Ms + np.cross(Cp - com, Fs)).tolist(), pb.WORLD_FRAME,
                                       physicsClientId=cid)
                pb.stepSimulation(physicsClientId=cid)
                acc += Fs
            F = -acc / nsub
            fl.append(-F[0])
            fa.append(F[2] + W)
            dd.append(h.depth_of(b.p))
            if dd[-1] > 0.003:
                break
        pts = [p for p in pb.getContactPoints(peg, physicsClientId=cid) if p[9] > 0]
        rad = [float(np.hypot(p[6][0], p[6][1]) * 1e3) for p in pts]
        out = {"engine": "pb_native", "peg_shape": peg_shape, "margin": margin, "e_mm": e * 1e3, "mu": mu,
               "depth_max_mm": float(max(dd) * 1e3), "depth_end_mm": float(dd[-1] * 1e3),
               "F_ax_peak": float(max(fa)), "F_lat_peak": float(max(fl)), "inserted": bool(dd[-1] > 0.003),
               "n_contacts_end": len(pts), "contact_r_mm": [min(rad), max(rad)] if rad else None,
               "t_end_s": len(dd) * 1e-3}
        return out
    finally:
        pb.disconnect(cid)


# ====================================================================== B. 力控觸地
TD_CONTACT = ("pb_w", "mj_w", "mj_wd", "mj_m01", "mj_m90", "mj_def")
SOLIMP_DEF = (0.9, 0.95, 0.001, 0.5, 2.0)
TOOL_COL = 'contype="0" conaffinity="0"'  # 手臂與主軸外殼不參與接觸（觸地只看研磨墊）


def impedance(x: float, solimp=SOLIMP_DEF) -> float:
    """MuJoCo solimp 阻抗 d(r)（文件 Computation › Soft constraints：x = |r|/width，power 次的 S 曲線）。"""
    d0, d1, width, mid, p = solimp
    if width <= 0 or d0 == d1:
        return float(d1 if x >= width else d0) if d0 != d1 else float(d0)
    xx = min(abs(x) / width, 1.0)
    if xx >= 1.0:
        return float(d1)
    if p == 1:
        y = xx
    elif xx <= mid:
        y = xx**p / mid ** (p - 1)
    else:
        y = 1 - (1 - xx) ** p / (1 - mid) ** (p - 1)
    return float(d0 + y * (d1 - d0))


def polisher_tool_xml(native: bool) -> str:
    """研磨主軸（`finishing.polisher_xml` 的同一質量/質心/慣量）；native 時加 TCP 處的研磨墊球（無摩擦）。"""
    Lt = POL_MASS * 0.19**2 / 12
    vis = 'contype="0" conaffinity="0" group="1"'
    L = [f'          <inertial pos="{_v(POL_COM)}" mass="{_f(POL_MASS)}" diaginertia="{_f(Lt)} {_f(Lt)} 8e-4"/>']
    for z0, z1, r, rgba, x in ((0.0, 0.022, 0.036, "0.72 0.74 0.78 1", 0.0), (0.022, 0.140, 0.032, "0.85 0.45 0.10 1", 0.0),
                               (0.060, 0.110, 0.008, "0.18 0.18 0.20 1", 0.036), (0.140, 0.172, 0.018, "0.18 0.18 0.20 1", 0.0),
                               (0.172, 0.184, 0.0135, "0.72 0.74 0.78 1", 0.0), (0.184, POL_L, PAD_R, "0.55 0.20 0.15 1", 0.0)):
        L.append(f'          <geom type="cylinder" size="{_f(r)} {_f((z1 - z0) / 2)}" pos="{_f(x)} 0 {_f((z0 + z1) / 2)}" '
                 f'{vis} rgba="{rgba}"/>')
    L.append(f'          <site name="tcp" pos="0 0 {_f(POL_L)}" size="0.003"/>')
    if native:
        L.append(f'          <geom name="pad" type="sphere" size="{_f(PAD_R)}" pos="0 0 {_f(POL_L - PAD_R)}" '
                 'contype="1" conaffinity="1" condim="1" group="3" rgba="0.9 0.3 0.3 0.3"/>')
    return "\n".join(L)


def finish_world_xml(surf: Surface, thick: float, native: bool) -> str:
    """工作台（只供渲染）＋工件塊（頂面＝名目平面；native 時與研磨墊接觸）＋支柱。"""
    from scipy.spatial.transform import Rotation

    vis = 'contype="0" conaffinity="0"'
    q = Rotation.from_matrix(surf.panel.rotation()).as_quat()
    qw = _v((q[3], q[0], q[1], q[2]))
    c = surf.c - surf.n * thick / 2
    col = 'contype="1" conaffinity="1" condim="1"' if native else vis
    L = [f'    <geom name="bench" type="box" size="0.30 0.35 {_f(BENCH_TOP / 2)}" pos="0.50 0 {_f(BENCH_TOP / 2)}" '
         f'{vis} rgba="0.45 0.47 0.52 1"/>',
         f'    <geom name="work" type="box" size="{_f(surf.L / 2)} {_f(surf.W / 2)} {_f(thick / 2)}" pos="{_v(c)}" '
         f'quat="{qw}" {col} rgba="0.62 0.64 0.68 1"/>']
    lo = surf.c - surf.n * thick
    if lo[2] > BENCH_TOP + 0.01:
        h = lo[2] - BENCH_TOP
        L.append(f'    <geom type="box" size="0.04 0.03 {_f((h - 1e-3) / 2)}" pos="{_f(lo[0])} {_f(lo[1])} '
                 f'{_f(BENCH_TOP + h / 2)}" {vis} rgba="0.35 0.36 0.40 1"/>')
    return "\n".join(L)


class MJFinishCell:
    """`finishing.FinishCell` 的 MuJoCo 對應（觸地用；見檔頭 B）。contact：TD_CONTACT 中 mj_* 之一。"""

    _adm_reset = FinishCell._adm_reset
    _adm_step = FinishCell._adm_step
    _ref_from = FinishCell._ref_from
    _jac_tcp = FinishCell._jac_tcp
    fseries = FinishCell.fseries
    move_j = WeldCell.move_j
    wait = WeldCell.wait

    def __init__(self, pad: PadModel | None = None, seed: int = 0, contact: str = "mj_w", dt: float = 1e-3,
                 render: bool = False):
        if contact not in TD_CONTACT or contact == "pb_w":
            raise ValueError(f"contact 需為 {TD_CONTACT[1:]}")
        self.r = SixAxisRobot()
        self.dt, self.wn, self.contact, self.render_on = dt, WN, contact, render
        self.native = contact not in ("mj_w", "mj_wd")
        self.sensor_delay = contact == "mj_wd"
        self._w_prev = None
        self.T_tcp, self.T_tcp_inv = T_POL, T_POL_INV
        self.pad = pad or PadModel()
        self.surf: Surface | None = None
        self.ext = (np.zeros(3), np.zeros(3))
        self.w_meas = np.zeros(6)
        self.fp = ForceParams()
        self.force_on, self.spin = False, False
        self.rng = np.random.default_rng(seed)
        self.frec = {k: [] for k in ("t", "Fn", "Fm", "z", "zd", "h_true", "nc", "dmax", "phase", "s")}
        self.phase, self._s = "idle", 0.0
        Th = np.eye(4)
        Th[:3, :3] = np.diag([1.0, -1.0, -1.0])
        Th[:3, 3] = HOME_TCP
        self.q_home = self.r.ik(Th @ self.T_tcp_inv, Q_SEED)[0]
        self._ref = (self.q_home.copy(), np.zeros(6), np.zeros(6))
        self.t = 0.0
        self.rec = {k: [] for k in ("t", "q", "qd", "tau", "q_ref", "tcp")}
        self.m = self.d = None
        self.soft = {}

    # --- 場景
    def add_surface(self, surf: Surface, thick: float = 0.02):
        self.surf = surf
        opt = ""
        xml = build_mjcf(self.r, name="t601b2_finish", visual=self.render_on, collision=False, floor=self.render_on,
                         contact=self.native, integrator="implicitfast", timestep=self.dt,
                         tool_xml=polisher_tool_xml(self.native), world_xml=finish_world_xml(surf, thick, self.native),
                         option_attrs=opt, collision_attrs=TOOL_COL)
        self.m = mujoco.MjModel.from_xml_string(xml)
        if self.render_on:
            fl = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_GEOM, "floor")
            self.m.geom_contype[fl] = self.m.geom_conaffinity[fl] = 0
        self.d = mujoco.MjData(self.m)
        nid = mujoco.mj_name2id
        jid = [nid(self.m, mujoco.mjtObj.mjOBJ_JOINT, f"joint{i + 1}") for i in range(6)]
        self.qadr = np.array([self.m.jnt_qposadr[j] for j in jid])
        self.dof = np.array([self.m.jnt_dofadr[j] for j in jid])
        self.site = nid(self.m, mujoco.mjtObj.mjOBJ_SITE, "tcp")
        self.tool = nid(self.m, mujoco.mjtObj.mjOBJ_BODY, "tool")
        self.pad_geom = nid(self.m, mujoco.mjtObj.mjOBJ_GEOM, "pad") if self.native else -1
        self.work_geom = nid(self.m, mujoco.mjtObj.mjOBJ_GEOM, "work")
        if self.contact in ("mj_m90", "mj_m01"):
            self._set_matched(0.9 if self.contact == "mj_m90" else 0.01)
        self.set_state(self.q_home)
        self._vec = np.zeros(self.m.nv)
        self._res = np.zeros(self.m.nv)
        return self

    def _set_matched(self, d0: float):
        """定值阻抗 d₀、無阻尼、靜態剛性 = k_e：K = k_e (1 − d₀) Â / d₀²；solref = (−K d_max², 0)（MuJoCo 對負值
        solref 取 K = −solref[0]/d_max²，以 efc_KBIP 回讀驗證）。Â＝efc_diagA 由一次穿透探測讀出。"""
        m = self.m
        for g in (self.pad_geom, self.work_geom):
            m.geom_solimp[g] = (d0, d0, 0.001, 0.5, 2.0)
        A_hat = self._probe_diag()
        K = self.pad.k_e * (1 - d0) * A_hat / d0**2
        for g in (self.pad_geom, self.work_geom):
            m.geom_solref[g] = (-K * d0 * d0, 0.0)
        self.soft = {"d0": d0, "A_hat": A_hat, "K_target": K}

    def _probe_diag(self) -> float:
        """把研磨墊放到工件下 0.1 mm 的姿態做一次 mj_forward，讀接觸列的 efc_diagA（常數，取自 body_invweight0）。"""
        s = self.surf
        Tt = np.eye(4)
        Tt[:3, :3] = tool_rot(s)
        Tt[:3, 3] = s.c - s.n * 1e-4
        q = self.r.ik(Tt @ self.T_tcp_inv, Q_SEED)[0]
        self.set_state(q)
        d = self.d
        rows = [int(d.contact[i].efc_address) for i in range(d.ncon)]
        if not rows:
            raise RuntimeError("探測姿態無接觸")
        return float(d.efc_diagA[rows[0]])

    # --- 狀態/量測
    def set_state(self, q, qd=None):
        self.d.qpos[self.qadr] = q
        self.d.qvel[self.dof] = 0.0 if qd is None else qd
        mujoco.mj_forward(self.m, self.d)

    def get_state(self):
        return self.d.qpos[self.qadr].copy(), self.d.qvel[self.dof].copy()

    def tcp_pose(self) -> np.ndarray:
        T = np.eye(4)
        T[:3, :3] = self.d.site_xmat[self.site].reshape(3, 3)
        T[:3, 3] = self.d.site_xpos[self.site]
        return T

    # --- 控制與步進
    def step(self, q_ref=None, qd_ref=None, qdd_ref=None):
        if q_ref is not None:
            z = np.zeros(6)
            self._ref = (np.asarray(q_ref, float), z if qd_ref is None else np.asarray(qd_ref, float),
                         z if qdd_ref is None else np.asarray(qdd_ref, float))
        m, d = self.m, self.d
        mujoco.mj_step1(m, d)
        q, qd = self.get_state()
        qr, qdr, qddr = self._ref
        a = qddr + 2 * self.wn * (qdr - qd) + self.wn**2 * (qr - q)
        self._vec[:] = 0.0
        self._vec[self.dof] = a
        mujoco.mj_mulM(m, d, self._res, self._vec)
        tau = np.clip(self._res[self.dof] + d.qfrc_bias[self.dof], -self.r.tau_max, self.r.tau_max)
        if self.fp.force_ff and np.any(self.w_meas):
            tau = np.clip(tau - self._jac_tcp(q).T @ self.w_meas, -self.r.tau_max, self.r.tau_max)
        d.qfrc_applied[self.dof] = tau
        F, M = self.ext
        if not self.native and (F.any() or M.any()):
            p = self.tcp_pose()[:3, 3]
            d.xfrc_applied[self.tool, :3] = F
            d.xfrc_applied[self.tool, 3:] = M + np.cross(p - d.xipos[self.tool], F)
        else:
            d.xfrc_applied[self.tool] = 0.0
        mujoco.mj_step2(m, d)
        self.t += self.dt
        Fn_c, Fw, Mw, nc, dmax = self._native_force() if self.native else (0.0, None, None, 0, 0.0)
        mujoco.mj_kinematics(m, d)  # 新狀態的 TCP（不動 efc_*：本步接觸力已讀出）
        T = self.tcp_pose()
        q1, qd1 = self.get_state()
        for key, v in zip(self.rec, (self.t, q1, qd1, tau, self._ref[0], T[:3, 3].copy()), strict=True):
            self.rec[key].append(v)
        self._contact_update(T, q1, qd1, (Fn_c, Fw, Mw, nc, dmax))

    def _native_force(self):
        """本步研磨墊–工件接觸力（作用於工具）：法向力、世界力、對 TCP 力矩、點數、最大穿透。"""
        m, d = self.m, self.d
        f6 = np.zeros(6)
        F, Mo, n, dmax = np.zeros(3), np.zeros(3), 0, 0.0
        p = d.site_xpos[self.site]
        for i in range(d.ncon):
            c = d.contact[i]
            if self.pad_geom not in (c.geom1, c.geom2):
                continue
            mujoco.mj_contactForce(m, d, i, f6)
            fr = np.array(c.frame).reshape(3, 3)
            fw = (fr.T @ f6[:3]) * (1.0 if c.geom2 == self.pad_geom else -1.0)
            F += fw
            Mo += np.cross(c.pos - p, fw)
            n += 1
            dmax = max(dmax, float(-c.dist))
        return float(F @ self.surf.n), F, Mo, n, dmax

    def _contact_update(self, T, q, qd, native):
        s = self.surf
        if s is None:
            return
        if self.native:
            Fn, F, M, nc, dmax = native
        else:
            v = self._jac_tcp(q)[:3] @ qd
            Fn, F, M, nc, dmax = self.pad.contact(s, T[:3, 3], T[:3, 2], v, self.dt, self.spin)
            self.ext = (F, M)
        w = np.concatenate([F, M])
        if self.sensor_delay:  # mj_wd：感測器讀到上一步的接觸力
            w, self._w_prev = (np.zeros(6) if self._w_prev is None else self._w_prev), w
        if self.fp.sigma_F > 0:
            w = w + np.concatenate([s.n * self.rng.normal(0, self.fp.sigma_F), np.zeros(3)])
        a = self.dt / (self.dt + 1 / (2 * np.pi * self.fp.f_c))
        self.w_meas = self.w_meas + a * (w - self.w_meas)
        u, ww, h = s.local(T[:3, 3])
        win = s.window(u, ww, 1e-9 + s.res)
        h_true = float(s.H[win[0], win[1]].max()) if win is not None else 0.0
        r = self.frec
        for k, val in zip(r, (self.t, Fn, float(self.w_meas[:3] @ s.n), getattr(self, "_z", 0.0),
                              getattr(self, "_zd", 0.0), h_true, nc, dmax, self.phase, self._s), strict=True):
            r[k].append(val)

    def normal_mass(self, q, n) -> float:
        """TCP 沿 n 的操作空間質量 Λ_n = 1/(nᵀ J_v M⁻¹ J_vᵀ n)（MuJoCo 質量矩陣，含主軸；同 `finishing.normal_mass`）。"""
        q0, qd0 = self.get_state()
        self.set_state(q)
        m, d = self.m, self.d
        Mq = np.zeros((m.nv, m.nv))
        mujoco.mj_fullM(m, d, Mq)
        jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
        mujoco.mj_jacSite(m, d, jp, jr, self.site)
        Jn = np.asarray(n) @ jp
        lam = float(1.0 / (Jn @ np.linalg.solve(Mq, Jn)))
        self.set_state(q0, qd0)
        return lam

    def soft_params(self) -> dict:
        """目前接觸列的 K、B、阻抗、R、Â（efc_KBIP／efc_R／efc_diagA）；無接觸回傳空 dict。"""
        d = self.d
        for i in range(d.ncon):
            c = d.contact[i]
            if self.pad_geom in (c.geom1, c.geom2):
                j = int(c.efc_address)
                K, B, imp, pos = (float(x) for x in d.efc_KBIP[j])
                return {"K": K, "B": B, "imp": imp, "pos": pos, "R": float(d.efc_R[j]),
                        "A_hat": float(d.efc_diagA[j]), "solref": self.m.geom_solref[self.pad_geom].tolist(),
                        "solimp": self.m.geom_solimp[self.pad_geom].tolist()}
        return {}

    def close(self):
        pass

    # --- 渲染
    def renderer(self, width: int = 400, height: int = 300):
        return mujoco.Renderer(self.m, height, width)

    def render(self, rend, eye, target):
        f = np.asarray(target, float) - np.asarray(eye, float)
        dist = float(np.linalg.norm(f))
        cam = mujoco.MjvCamera()
        cam.lookat[:] = target
        cam.distance = dist
        cam.azimuth = float(np.degrees(np.arctan2(f[1], f[0])))
        cam.elevation = float(np.degrees(np.arcsin(f[2] / dist)))
        rend.update_scene(self.d, camera=cam)
        return rend.render().copy()


def pb_finish_cell(pad: PadModel | None = None, seed: int = 0, render: bool = False):
    """原 T108 `FinishCell`（私有暫存 URDF，可與 pytest 平行）。"""
    td = tempfile.TemporaryDirectory()
    c = FinishCell(render=render, pad=pad, seed=seed, urdf_path=Path(td.name) / "ur5_polisher.urdf")
    c._td = td
    close0 = c.close

    def close():
        close0()
        td.cleanup()

    c.close = close
    return c


def make_finish_cell(contact: str, pad: PadModel | None = None, seed: int = 0, render: bool = False):
    if contact == "pb_w":
        return pb_finish_cell(pad, seed, render)
    return MJFinishCell(pad, seed, contact, render=render)


def touchdown_seq(c, seam, prm: FinishParams, spin: bool = True) -> dict:
    """`FinishCell.finish()` 自路徑規劃到觸地完成的同一序列（兩引擎共用）。回傳觸地段量測（同 T108 §5.2 定義）。"""
    fp = c.fp = prm.force
    s = c.surf
    plan = plan_spray(c.r, seam, tool_rot(s), prm.speed, Q_SEED, prm.t_ramp, prm=prm, t_tool_inv=T_POL_INV)
    if plan.ik_fail or not plan.ok:
        raise RuntimeError("觸地路徑規劃失敗")
    z6 = np.zeros(6)
    c._adm_reset(-prm.approach)
    q0n = plan.q[0]
    c.phase, c._s = "approach", 0.0
    c.move_j(c._ref_from(q0n, z6, z6)[0])
    c.spin = spin
    z_start = -fp.z_app if fp.mode == "admittance" else fp.F_d / c.pad.k_e
    n_app = int(round(0.6 / c.dt))
    for k in range(1, n_app + 1):
        x = k / n_app
        sm = 10 * x**3 - 15 * x**4 + 6 * x**5
        c._z = -prm.approach + (z_start + prm.approach) * sm
        c.step(*c._ref_from(q0n, z6, z6))
    c._zd = 0.0
    c.phase = "land"
    fl0 = len(c.frec["t"])
    t_land, ok_cnt, landed = 0.0, 0, False
    n_need = int(round(fp.t_settle / c.dt))
    while t_land < (fp.t_land_max if fp.mode == "admittance" else 0.2):
        c._adm_step()
        c.step(*c._ref_from(q0n, z6, z6))
        t_land += c.dt
        Fn = c.frec["Fn"][-1]
        ok_cnt = ok_cnt + 1 if abs(Fn - fp.F_d) <= fp.settle_tol * fp.F_d else 0
        if ok_cnt >= n_need:
            landed = True
            break
    fl1 = len(c.frec["t"])
    F = np.array(c.frec["Fn"][fl0:fl1])
    k0 = int(np.argmax(F > 0)) if (F > 0).any() else 0
    Fl = F[k0:]
    return {"landed": landed, "land_s": t_land, "sim_os": float(Fl.max() / fp.F_d - 1) if len(Fl) else -1.0,
            "F_peak": float(Fl.max()) if len(Fl) else 0.0, "tail_std": float(Fl[-100:].std()) if len(Fl) else 0.0,
            "fl0": fl0, "fl1": fl1, "k0": k0, "F": Fl, "q0n": q0n}


def predict_touchdown_1d(law: str, lam: float, M: float, D: float, F_d: float, v_app: float, f_c: float = 50.0,
                         k_e: float = 0.0, K: float = 0.0, B: float = 0.0, A_hat: float = 1.0, solimp=SOLIMP_DEF,
                         delay: float = 0.0, wn: float = 60.0, force_ff: bool = True, dt: float = 2e-5,
                         T: float = 1.0, series: bool = False) -> dict:
    """觸地一維模型（沿 n）：導納 M z̈ + D ż = F_d − F_m（|ż| ≤ v_app）、感測一階低通 f_c 且純延遲 delay 秒、
    計算力矩伺服柔度 Λ(ë + 2ω_n ė + ω_n² e) = −F + F_m（力前饋）、實際穿透 x = z + e。接觸律：
    law="spring"：F = k_e·max(x, 0)（T108；delay = 0 時與 `finishing.predict_touchdown` 逐位元相同）；
    law="soft"：MuJoCo 軟約束 F = max(0, (K d x + B ẋ + a₀)/(1/Λ + R))，R = (1 − d)/d·Â，
    a₀ = z̈ − 2ω_n ė − ω_n² e + F_m/Λ（無接觸時的加速度，見檔頭 B）。"""
    z, zd, zacc, e, ed, Fm, t = 0.0, v_app, 0.0, 0.0, 0.0, 0.0, 0.0
    tau = 1 / (2 * np.pi * f_c)
    a = dt / (dt + tau)
    nd = int(round(delay / dt))
    buf = [0.0] * nd
    Fs = []
    while t < T:
        x = z + e
        ffv = Fm if force_ff else 0.0
        if law == "spring":
            F = k_e * max(x, 0.0)
        elif x > 0:
            dd = impedance(x, solimp)
            Rr = (1 - dd) / dd * A_hat
            a0 = zacc - 2 * wn * ed - wn * wn * e + ffv / lam
            F = max(0.0, (K * dd * x + B * (zd + ed) + a0) / (1 / lam + Rr))
        else:
            F = 0.0
        edd = -2 * wn * ed - wn * wn * e + (-F + ffv) / lam
        ed += edd * dt
        e += ed * dt
        if nd:
            buf.append(F)
            Fin = buf.pop(0)
        else:
            Fin = F
        Fm += a * (Fin - Fm)
        zdd = (F_d - Fm - D * zd) / M
        zd_new = float(np.clip(zd + zdd * dt, -v_app, v_app))
        zacc = (zd_new - zd) / dt
        zd = zd_new
        z += zd * dt
        Fs.append(F)
        t += dt
    Fs = np.array(Fs)
    tail = Fs[-max(int(0.1 / dt), 1):]
    out = {"F_peak": float(Fs.max()), "overshoot": float(Fs.max() / F_d - 1), "osc_std": float(tail.std()),
           "F_end": float(tail.mean())}
    if series:
        k0 = int(np.argmax(Fs > 0)) if (Fs > 0).any() else 0
        out.update(t=np.arange(len(Fs) - k0) * dt, F=Fs[k0:])
    return out


def static_stiffness(K: float, A_hat: float, d: float) -> float:
    """軟約束靜態剛性 k = K d / R = K d² / ((1 − d) Â) [N/m]。"""
    return float(K * d * d / ((1 - d) * A_hat))


__all__ = ["CH_DT", "CONTACT", "MJChamferBench", "MJFinishCell", "N_SEC", "TD_CONTACT", "chamfer_metrics",
           "chamfer_mj", "chamfer_mjcf", "chamfer_pb_probe", "chamfer_penalty", "impedance", "make_finish_cell",
           "pb_finish_cell", "predict_touchdown_1d", "sector_vertices", "static_stiffness", "touchdown_seq"]
