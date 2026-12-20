"""T601b1：T005 夾持力轉折與 F003 鬆爪鎖死的 MuJoCo 版（跨引擎接觸比較）。

`MJGraspScene` 是 `graspsim.GraspScene` 的 MuJoCo 對應：同一手臂（`mjsim.build_mjcf` 由 DH 直接產生，T601a 已證
剛體動力學與 PyBullet 一致到捨入誤差）＋同尺寸/質量/慣量的 T005 平行夾爪（`gripper.py` 常數）＋台面＋物件，
介面相同（`step/wait/move_to/lift_pose/peak_tcp_accel/_ik/q_grasp/z_grasp/rec/t`、`g.open/close/finger_pos/
obj_pose/tcp_pos/contact_forces`），因此 `graspsim.run_pick_lift(scene=...)` 與本檔的 `hold_slip`/`release_seq`
可在兩個引擎上逐步執行同一個指令序列。

對應關係（PyBullet → MuJoCo）
* 手臂計算力矩控制：PB `calculateInverseDynamics`（含夾爪、指加速度 0）→ MJ `mj_step1` 後的 M(q)·[a, 0] + qfrc_bias
  （同一定義：無外力/接觸力的 τ = M q̈ + c；`mj_step1`/`mj_step2` 拆步，控制用步首狀態，與 PB 相同）。ω_n = 60 rad/s。
* 指驅動：PB 位置馬達＋力上限 F（接觸後法向力 ≈ F）→ MJ `<position>` 致動器 kp = 2e4 N/m、kv = 100 N·s/m、
  `forcerange = ±F`（接觸時 kp·誤差 ≫ F 而飽和於 F；kv 由 implicitfast 隱式積分）。兩指連動：PB GEAR 約束 → MJ 關節
  等式約束 q_l = q_r。
* 摩擦：PB 取兩體 lateralFriction 乘積（指墊 1.0 × 物件 0.8 = 0.8）並開 frictionAnchor；MJ 取兩 geom 摩擦的最大值，
  所以指墊/掌/台面/物件都設 0.8 → 任何與物件的接觸 μ = 0.8（condim 3：只有滑動摩擦，同 PB 無扭轉/滾動摩擦）。
* 凸體碰撞（圓柱–方塊）：MuJoCo 4.x 預設啟用 multiCCD（`mjDSBL_MULTICCD` 為停用旗標），圓柱側面線接觸可產生多點。
* 自碰撞：PB 預設不做同一 multibody 內的碰撞 → MJ 機器人 geom contype 2/conaffinity 1、台面與物件 1/3。
* 積分：兩者 1 ms；PB 半隱式歐拉＋序列脈衝約束（100 次迭代，T005 設定）；MJ implicitfast（無阻尼時同 Euler，T601a）
  ＋凸最佳化約束求解（Newton）。接觸模型本質不同：PB 為硬約束＋ERP 穿透修正＋持久接觸流形（最多 4 點，F003 機制）；
  MJ 為軟約束（solref 時間常數 0.02 s、solimp 阻抗 0.9–0.95，Todorov 2014），每步由幾何重新產生接觸。

MuJoCo 接觸變體 `CONTACT`（摩擦錐/阻抗比/noslip，MuJoCo 文件 Modeling › Contact、Computation › Constraint model）：
pyr＝預設金字塔錐、pyr_ns＝金字塔錐＋noslip 後處理、ell＝橢圓錐、ell10＝橢圓錐＋impratio 10（文件建議抓取用，摩擦較「硬」）、
ell_ns＝橢圓錐＋noslip（noslip：以無正則化的 PGS 重解摩擦方向，消除軟約束滑移）、ell_tc4＝橢圓錐＋solref 時間常數
0.004 s（預設 0.02；文件要求 ≥ 2·dt）。另可以 `MJGraspScene(tc=, impratio=)` 覆寫。

軟約束蠕滑的預測（`creep_prediction`）：MuJoCo 的約束力解 (A + R) f = a_ref − J a₀；摩擦列的參考加速度只有阻尼項
a_ref = −B·(J v)（摩擦列沒有位置誤差）。等速滑移穩態（約束加速度 J a₁ = J a₀ + A f = 0）代入得每列 R_j f_j = −B_j (J_j v)。
物件以速度 v（鉛直）相對靜止指墊滑移時，鉛直摩擦合力 = −Σ_j (B_j/R_j)(u_j·ẑ)² v（u_j＝該列在世界座標的切向方向：
橢圓錐為切向單位向量 t_j、金字塔錐為 ±μ t_j，法向分量對鉛直滑移無貢獻）；與物重平衡 →
  v_creep = m g / Σ_j (B_j/R_j)(u_j·ẑ)²，
式中不含夾持力 F（F 只經由穿透深度改變阻抗 I(r)、進而改變 R，影響弱；只要不在錐邊界）。R、B 取自 MuJoCo 執行中的 efc_R、efc_KBIP，故此式無擬合參數。
金字塔錐的限制：每個接觸的法向力由兩對邊（沿 t1 = 鉛直、沿 t2 = 水平）分擔；鉛直對的反向邊 f₋ 須 > 0 上式才成立。
若法向力平分給兩對，f₋ = (F/2 − T/μ)/2·(1/n) ≥ 0 ⇔ F ≥ 2T/μ = 2 F_min（T＝每指承擔的物重 mg/2）；低於此值反向邊被夾到 0，
蠕滑速度增大到力平衡為止（實測見 T601b1 報告）。
"""

from __future__ import annotations

import mujoco
import numpy as np

from .graspsim import PED_TOP, PED_X, Q_REF, WN, tool_pose
from .gripper import (
    CUBE,
    FINGER_MASS,
    PAD_L,
    PAD_T,
    PAD_W,
    PAD_Z0,
    PALM_MASS,
    S_MAX,
    T_TCP,
    TCP_Z,
    W0,
    ObjectSpec,
)
from .mjsim import _f, _v, build_mjcf
from .robot import G, SixAxisRobot
from .trajectory import joint_ptp

MU = 0.8  # PB 指墊 1.0 × 物件 0.8；MJ 各 geom 0.8（max 組合）
KP_F, KV_F = 2.0e4, 100.0  # MJ 指位置致動器
CONTACT = {
    "pyr": {"cone": "pyramidal", "impratio": 1.0, "noslip": 0},
    "pyr_ns": {"cone": "pyramidal", "impratio": 1.0, "noslip": 20},
    "ell": {"cone": "elliptic", "impratio": 1.0, "noslip": 0},
    "ell10": {"cone": "elliptic", "impratio": 10.0, "noslip": 0},
    "ell_ns": {"cone": "elliptic", "impratio": 1.0, "noslip": 20},
    "ell_tc4": {"cone": "elliptic", "impratio": 1.0, "noslip": 0, "tc": 0.004},
}
TC0 = 0.02  # MuJoCo 預設 solref 時間常數 [s]
ROBOT_COL = 'contype="2" conaffinity="1"'
WORLD_COL = 'contype="1" conaffinity="3"'


def _inertia(spec: ObjectSpec) -> tuple[float, float, float]:
    """均質方塊/圓柱主慣量（PyBullet createMultiBody 由碰撞形狀算出的同一公式）。"""
    m = spec.mass
    if spec.shape == "box":
        x, y, z = spec.size
        return m * (y * y + z * z) / 12, m * (x * x + z * z) / 12, m * (x * x + y * y) / 12
    r, h = spec.size
    return m * (3 * r * r + h * h) / 12, m * (3 * r * r + h * h) / 12, m * r * r / 2


def gripper_tool_xml(mu: float = MU) -> str:
    """T005 夾爪（`gripper.gripper_xml` 的同一幾何/質量）於法蘭座標系（z＝工具方向）。"""
    pz = PAD_Z0 + PAD_L / 2
    col = f'{ROBOT_COL} friction="{_f(mu)} 0.005 0.0001" group="3" rgba="0.9 0.3 0.3 0.4"'
    vis = 'contype="0" conaffinity="0" group="1"'
    L = ['        <body name="gripper_base">',
         '          <inertial pos="0 0 0.03" mass="%s" diaginertia="1e-4 1e-4 5e-5"/>' % _f(PALM_MASS)]
    for sz, c in (((0.075, 0.110, 0.030), (0, 0, 0.015)), ((0.060, 0.100, 0.020), (0, 0, 0.040))):
        h = _v(np.asarray(sz) / 2)
        L.append(f'          <geom name="palm{len(L)}" type="box" size="{h}" pos="{_v(c)}" {col}/>')
        L.append(f'          <geom type="box" size="{h}" pos="{_v(c)}" {vis} rgba="0.12 0.12 0.14 1"/>')
    for nm, sg in (("finger_l", +1), ("finger_r", -1)):
        L.append(f'          <body name="{nm}" pos="0 {_f(W0 * sg)} 0">')
        L.append(f'            <joint name="{nm}" type="slide" axis="0 {-sg} 0" range="0 {_f(S_MAX)}" damping="0"/>')
        L.append(f'            <inertial pos="0 0 0.03" mass="{_f(FINGER_MASS)}" diaginertia="1e-4 1e-4 5e-5"/>')
        L.append(f'            <geom type="box" size="{_f(PAD_W / 2)} 0.007 0.03" pos="0 {_f(0.012 * sg)} 0.055" {vis} '
                 'rgba="0.75 0.77 0.80 1"/>')
        hp = _v((PAD_W / 2, PAD_T / 2, PAD_L / 2))
        L.append(f'            <geom name="pad_{nm[-1]}" type="box" size="{hp}" pos="0 0 {_f(pz)}" {col}/>')
        L.append(f'            <geom type="box" size="{hp}" pos="0 0 {_f(pz)}" {vis} rgba="0.9 0.35 0.1 1"/>')
        L.append("          </body>")
    L.append("        </body>")
    return "\n".join(L)


def world_xml(spec: ObjectSpec, pos, mu: float = MU) -> str:
    """台面（T005 基座：中心 x = PED_X、頂面 PED_TOP、半寬 0.15 m）＋自由物件。"""
    fr = f'friction="{_f(mu)} 0.005 0.0001"'
    L = []
    L.append(f'    <geom name="table" type="box" size="0.15 0.15 {_f(PED_TOP / 2)}" pos="{_f(PED_X)} 0 {_f(PED_TOP / 2)}" '
             f'{WORLD_COL} {fr} rgba="0.55 0.57 0.6 1"/>')
    ix = _v(_inertia(spec))
    L.append(f'    <body name="obj" pos="{_v(pos)}">')
    L.append('      <freejoint name="obj"/>')
    L.append(f'      <inertial pos="0 0 0" mass="{_f(spec.mass)}" diaginertia="{ix}"/>')
    rgba = _v(spec.rgba)
    if spec.shape == "box":
        g = f'type="box" size="{_v(np.asarray(spec.size) / 2)}"'
    else:
        g = f'type="cylinder" size="{_f(spec.size[0])} {_f(spec.size[1] / 2)}"'
    L.append(f'      <geom name="obj" {g} {WORLD_COL} {fr} rgba="{rgba}"/>')
    L.append("    </body>")
    return "\n".join(L)


def tail_xml(force: float = 50.0) -> str:
    """兩指連動（等式約束）＋位置致動器（力上限＝夾持力，執行中改 actuator_forcerange）。"""
    a = (f'kp="{_f(KP_F)}" kv="{_f(KV_F)}" forcelimited="true" forcerange="{_f(-force)} {_f(force)}" '
         f'ctrllimited="true" ctrlrange="0 {_f(S_MAX)}"')
    return "\n".join([
        "  <equality>",
        '    <joint joint1="finger_l" joint2="finger_r" polycoef="0 1 0 0 0" solref="0.004 1"/>',
        "  </equality>",
        "  <actuator>",
        f'    <position name="finger_l" joint="finger_l" {a}/>',
        f'    <position name="finger_r" joint="finger_r" {a}/>',
        "  </actuator>",
    ])


def grasp_mjcf(spec: ObjectSpec = CUBE, contact: str = "pyr", dt: float = 1e-3, robot: SixAxisRobot | None = None,
               visual: bool = False, obj_pos=None) -> str:
    c = CONTACT[contact]
    opt = f'cone="{c["cone"]}" impratio="{_f(c["impratio"])}"'
    if c["noslip"]:
        opt += f' noslip_iterations="{int(c["noslip"])}"'
    pos = obj_pos if obj_pos is not None else (PED_X, 0.0, PED_TOP + spec.height / 2)
    return build_mjcf(robot, name="sixaxis_grasp", visual=visual, collision=True, floor=visual, contact=True,
                      integrator="implicitfast", timestep=dt, tool_xml=gripper_tool_xml(),
                      world_xml=world_xml(spec, pos), tail_xml=tail_xml(), option_attrs=opt,
                      collision_attrs=ROBOT_COL)


def _quat_xyzw(q_wxyz) -> np.ndarray:
    return np.array([q_wxyz[1], q_wxyz[2], q_wxyz[3], q_wxyz[0]])


class MJGripper:
    """`gripper.Gripper` 的 MuJoCo 對應（同名方法）。"""

    def __init__(self, scene: MJGraspScene):
        self.s = scene
        m = scene.m
        nid = mujoco.mj_name2id
        self.jnt = [nid(m, mujoco.mjtObj.mjOBJ_JOINT, n) for n in ("finger_l", "finger_r")]
        self.qadr = [int(m.jnt_qposadr[j]) for j in self.jnt]
        self.act = [nid(m, mujoco.mjtObj.mjOBJ_ACTUATOR, n) for n in ("finger_l", "finger_r")]
        self.pads = [nid(m, mujoco.mjtObj.mjOBJ_GEOM, n) for n in ("pad_l", "pad_r")]
        self.fbody = [nid(m, mujoco.mjtObj.mjOBJ_BODY, n) for n in ("finger_l", "finger_r")]
        self.obj_geom = nid(m, mujoco.mjtObj.mjOBJ_GEOM, "obj")
        jo = nid(m, mujoco.mjtObj.mjOBJ_JOINT, "obj")
        self.obj_q = int(m.jnt_qposadr[jo])
        self.obj_v = int(m.jnt_dofadr[jo])
        self.release_fix = None  # 介面相容（MuJoCo 不需要 F003 修正）

    def finger_pos(self) -> np.ndarray:
        return self.s.d.qpos[self.qadr].copy()

    def command(self, target: float, force: float):
        for a in self.act:
            self.s.m.actuator_forcerange[a] = (-float(force), float(force))
            self.s.d.ctrl[a] = float(target)

    def open(self, force: float = 50.0):
        self.command(0.0, force)

    def close(self, force: float):
        self.command(S_MAX, force)

    def obj_pose(self):
        q = self.s.d.qpos
        return q[self.obj_q:self.obj_q + 3].copy(), _quat_xyzw(q[self.obj_q + 3:self.obj_q + 7])

    def set_obj_pose(self, pos, quat_xyzw):
        x, y, z, w = quat_xyzw
        self.s.d.qpos[self.obj_q:self.obj_q + 3] = pos
        self.s.d.qpos[self.obj_q + 3:self.obj_q + 7] = (w, x, y, z)
        self.s.d.qvel[self.obj_v:self.obj_v + 6] = 0.0
        mujoco.mj_forward(self.s.m, self.s.d)

    def tcp_pos(self) -> np.ndarray:
        d, st = self.s.d, self.s.site
        return d.site_xpos[st] + d.site_xmat[st].reshape(3, 3) @ T_TCP[:3, 3]

    def _pad_obj(self):
        """(接觸索引, 指墊序號 0/1, 法向（物件→指墊）) 的清單。"""
        d = self.s.d
        out = []
        for i in range(d.ncon):
            c = d.contact[i]
            for k, pg in enumerate(self.pads):
                if {c.geom1, c.geom2} == {pg, self.obj_geom}:
                    n = np.array(c.frame[:3])  # geom1 → geom2
                    out.append((i, k, n if c.geom1 == self.obj_geom else -n))
        return out

    def contact_forces(self) -> tuple[float, float]:
        f6, out = np.zeros(6), [0.0, 0.0]
        for i, k, _n in self._pad_obj():
            mujoco.mj_contactForce(self.s.m, self.s.d, i, f6)
            out[k] += float(f6[0])
        return out[0], out[1]

    def pad_contacts(self) -> list[dict]:
        """指墊–物件接觸點的法向與指墊內面外法向 n_face 的夾角（同 `contactfix.pad_contacts` 的定義）。"""
        d, f6, res = self.s.d, np.zeros(6), []
        for i, k, n in self._pad_obj():
            R = d.xmat[self.fbody[k]].reshape(3, 3)
            n_face = (+1.0 if k == 0 else -1.0) * R[:, 1]
            c = float(n @ n_face)
            mujoco.mj_contactForce(self.s.m, d, i, f6)
            res.append({"link": k, "cos": c, "angle_deg": float(np.degrees(np.arccos(np.clip(c, -1, 1)))),
                        "fn": float(f6[0]), "d_mm": float(d.contact[i].dist * 1e3)})
        return res


class MJGraspScene:
    """`graspsim.GraspScene` 的 MuJoCo 對應（見檔頭）。contact：`CONTACT` 的鍵。"""

    def __init__(self, spec: ObjectSpec = CUBE, dt: float = 1e-3, contact: str = "pyr", render: bool = False,
                 tc: float | None = None, impratio: float | None = None):
        self.r = SixAxisRobot()
        self.spec, self.dt, self.contact = spec, dt, contact
        self.z_grasp = PED_TOP + spec.height / 2
        self.m = mujoco.MjModel.from_xml_string(grasp_mjcf(spec, contact, dt, self.r, visual=render,
                                                           obj_pos=(PED_X, 0.0, self.z_grasp)))
        if render:  # 渲染用地坪（build_mjcf floor=True）不參與碰撞，使有無渲染的物理相同
            fl = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_GEOM, "floor")
            self.m.geom_contype[fl] = self.m.geom_conaffinity[fl] = 0
        tc = CONTACT[contact].get("tc", TC0) if tc is None else tc
        if tc != TC0:  # 所有 geom 同值 → 接觸對的 solref 即此值（solmix 混合同值不變）
            self.m.geom_solref[:, 0] = tc
        if impratio is not None:
            self.m.opt.impratio = float(impratio)
        self.d = mujoco.MjData(self.m)
        nid = mujoco.mj_name2id
        jid = [nid(self.m, mujoco.mjtObj.mjOBJ_JOINT, f"joint{i + 1}") for i in range(6)]
        self.qadr = np.array([self.m.jnt_qposadr[j] for j in jid])
        self.dof = np.array([self.m.jnt_dofadr[j] for j in jid])
        self.site = nid(self.m, mujoco.mjtObj.mjOBJ_SITE, "flange")
        self.g = MJGripper(self)
        self.q_grasp = self._ik([PED_X, 0, self.z_grasp])
        self.set_state(self.q_grasp)
        self.obj = self.g.obj_geom
        self.rec = {"t": [], "tcp": [], "obj": [], "fL": [], "fR": [], "q": []}
        self.t = 0.0
        self._vec = np.zeros(self.m.nv)
        self._res = np.zeros(self.m.nv)
        self._hold(self.q_grasp)

    # --- 手臂 ---
    def set_state(self, q, qd=None):
        self.d.qpos[self.qadr] = q
        self.d.qvel[self.dof] = 0.0 if qd is None else qd
        mujoco.mj_forward(self.m, self.d)

    def get_state(self):
        return self.d.qpos[self.qadr].copy(), self.d.qvel[self.dof].copy()

    def _ik(self, tcp_xyz):
        sols = self.r.ik(tool_pose(tcp_xyz), Q_REF)
        if not sols:
            raise RuntimeError("IK 無解")
        return sols[0]

    def _hold(self, q, qd=None, qdd=None):
        self._q_cmd = np.asarray(q, float)
        self._qd_cmd = np.zeros(6) if qd is None else np.asarray(qd, float)
        self._qdd_cmd = np.zeros(6) if qdd is None else np.asarray(qdd, float)

    def _arm_torque(self):
        """mj_step1 之後呼叫：τ = M(q)[a, 0] + c(q, q̇)（同 PB calculateInverseDynamics(q, q̇, [a, 0, 0])）。"""
        q, qd = self.get_state()
        a = self._qdd_cmd + 2 * WN * (self._qd_cmd - qd) + WN**2 * (self._q_cmd - q)
        self._vec[:] = 0.0
        self._vec[self.dof] = a
        mujoco.mj_mulM(self.m, self.d, self._res, self._vec)
        return self._res[self.dof] + self.d.qfrc_bias[self.dof]

    def step(self, n: int = 1):
        for _ in range(n):
            mujoco.mj_step1(self.m, self.d)
            self.d.qfrc_applied[self.dof] = self._arm_torque()
            mujoco.mj_step2(self.m, self.d)
            self.t += self.dt
            fl, fr = self.g.contact_forces()
            self.rec["t"].append(self.t)
            self.rec["tcp"].append(self.g.tcp_pos())
            self.rec["obj"].append(self.g.obj_pose()[0])
            self.rec["fL"].append(fl)
            self.rec["fR"].append(fr)
            self.rec["q"].append(self.get_state()[0])

    def wait(self, T: float):
        self.step(int(round(T / self.dt)))

    def move_to(self, q1, T: float, kind: str = "quintic", frame_cb=None, cb_every: int = 25):
        q0 = self.get_state()[0]
        tr = joint_ptp(q0, q1, T, kind)
        n = int(round(T / self.dt))
        for k in range(1, n + 1):
            st = tr.state(k * self.dt)
            self._hold(st[0], st[1], st[2])
            self.step()
            if frame_cb and k % cb_every == 0:
                frame_cb(self)
        self._hold(q1)

    def lift_pose(self, dz: float):
        return self._ik([PED_X, 0, self.z_grasp + dz])

    def peak_tcp_accel(self, q0, q1, T: float) -> float:
        tr = joint_ptp(q0, q1, T, "quintic")
        ts = np.arange(0.0, T + 1e-9, 0.002)
        p = np.array([self.r.fk(tr.state(t)[0])[:3, :3] @ T_TCP[:3, 3] + self.r.fk(tr.state(t)[0])[:3, 3]
                      for t in ts])
        a = np.diff(p, 2, axis=0) / 0.002**2
        return float(np.max(np.linalg.norm(a, axis=1)))

    # --- 試驗共用（PB 版見 PBGraspScene） ---
    def set_obj_yaw(self, deg: float):
        p, _ = self.g.obj_pose()
        a = np.radians(deg)
        self.g.set_obj_pose(p, (0.0, 0.0, np.sin(a / 2), np.cos(a / 2)))

    def pad_contacts(self) -> list[dict]:
        return self.g.pad_contacts()

    def creep_prediction(self) -> dict:
        """目前狀態下軟約束蠕滑速度的預測（見檔頭；只用指墊–物件接觸列）。"""
        m, d = self.m, self.d
        mujoco.mj_forward(m, d)
        ell = m.opt.cone == int(mujoco.mjtCone.mjCONE_ELLIPTIC)
        S, rows = 0.0, 0
        for i, _k, _n in self.g._pad_obj():
            c = d.contact[i]
            a0, dim = int(c.efc_address), int(c.dim)
            fr = np.array(c.frame).reshape(3, 3)
            if ell:  # 第 0 列法向、1..dim-1 列切向 t_j
                for j in range(1, dim):
                    w = fr[j, 2] ** 2
                    S += d.efc_KBIP[a0 + j, 1] / d.efc_R[a0 + j] * w
                    rows += 1
            else:  # 金字塔：2(dim−1) 條邊 n ± μ t_j
                mu = float(c.friction[0])
                for j in range(1, dim):
                    for e in (2 * (j - 1), 2 * (j - 1) + 1):
                        w = (mu * fr[j, 2]) ** 2
                        S += d.efc_KBIP[a0 + e, 1] / d.efc_R[a0 + e] * w
                        rows += 1
        v = self.spec.mass * G / S if S > 0 else float("nan")
        return {"v_pred_mm_s": v * 1e3, "rows": rows, "n_contacts": len(self.g._pad_obj())}

    # --- 渲染 ---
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

    def close(self):
        pass


# ---------------------------------------------------------------------- PyBullet 側（原 T005/F003 場景）
def pb_scene(spec: ObjectSpec = CUBE, render: bool = False, dt: float = 1e-3):
    """原 `GraspScene`（私有暫存 URDF，可平行）加上本檔試驗需要的兩個方法。"""
    import tempfile
    from pathlib import Path

    import pybullet as pb

    from .contactfix import pad_contacts
    from .graspsim import GraspScene

    td = tempfile.TemporaryDirectory()
    s = GraspScene(spec, dt=dt, render=render, urdf_path=Path(td.name) / "arm_gripper.urdf")
    s._td = td

    def set_obj_yaw(deg: float):
        p, _ = s.g.obj_pose()
        a = np.radians(deg)
        pb.resetBasePositionAndOrientation(s.g.obj, p.tolist(), [0, 0, np.sin(a / 2), np.cos(a / 2)],
                                           physicsClientId=s.cid)

    s.set_obj_yaw = set_obj_yaw
    s.pad_contacts = lambda: pad_contacts(s.cid, s.g.id, s.g.obj)
    close0 = s.close

    def close():
        close0()
        td.cleanup()

    s.close = close
    return s


def make_scene(engine: str, spec: ObjectSpec = CUBE, contact: str = "pyr", render: bool = False, dt: float = 1e-3,
               **kw):
    """engine＝"pb"（PyBullet，原 T005 場景）或 "mj"（MuJoCo，contact 變體；kw → MJGraspScene 的 tc/impratio）。"""
    if engine == "pb":
        return pb_scene(spec, render=render, dt=dt)
    return MJGraspScene(spec, dt=dt, contact=contact, render=render, **kw)


# ---------------------------------------------------------------------- 兩引擎共用的試驗序列
def hold_slip(s, force: float, hold_T: float = 1.0, sample: float = 0.01) -> dict:
    """`graspsim.static_slip` 的同一序列（60 N 預夾 → 抬 5 cm → 降到 force → 0.1 s → 靜止 hold_T）。
    slip_mm 與 static_slip 回傳值定義相同（正值＝下滑）；另回傳下滑時間序列與末 0.5 s 的平均滑移速度。"""
    s.g.close(60.0)
    s.wait(0.4)
    s.move_to(s.lift_pose(0.05), 0.8)
    s.wait(0.3)
    s.g.close(force)
    s.wait(0.1)
    rel = lambda: float(s.g.obj_pose()[0][2] - s.g.tcp_pos()[2])  # noqa: E731
    z0 = rel()
    n = int(round(hold_T / s.dt))
    every = max(1, int(round(sample / s.dt)))
    ts, sl = [0.0], [0.0]
    for k in range(1, n + 1):
        s.step()
        if k % every == 0 or k == n:
            ts.append(k * s.dt)
            sl.append(z0 - rel())
    ts, sl = np.array(ts), np.array(sl)
    late = ts >= hold_T - 0.5
    v = float(np.polyfit(ts[late], sl[late], 1)[0]) if late.sum() > 2 else float("nan")
    fl, fr = s.g.contact_forces()
    return {"force_N": float(force), "slip_mm": float(sl[-1] * 1e3), "v_late_mm_s": v * 1e3,
            "fL_N": fl, "fR_N": fr, "t": ts.tolist(), "slip_series_mm": (sl * 1e3).tolist()}


def release_seq(s, dpsi_deg: float = 180.0, yaw_off_deg: float = 0.0, z_rel: float = 0.0, force: float = 40.0,
                f_open: float = 50.0, t_open: float = 0.4) -> dict:
    """`contactfix.release_trial` 的同一序列（fix=False）：夾 → 抬 5 cm → 只轉 J6 Δψ → 下降 → 張開 t_open 秒。"""
    from .contactfix import COS_STALE, lock_predicted

    g = s.g
    if yaw_off_deg:
        s.set_obj_yaw(yaw_off_deg)
    g.open()
    s.wait(0.3)
    g.close(force)
    s.wait(0.5)
    stroke_hold = float(np.mean(g.finger_pos()))
    q_up = s.lift_pose(0.05)
    s.move_to(q_up, 1.0)
    dq = np.radians(dpsi_deg)
    q_rot = q_up.copy()
    q_rot[5] += dq
    if abs(dq) > 0:
        s.move_to(q_rot, max(0.8, abs(dq) / 1.5))
    q_low = np.array(s._ik([PED_X, 0.0, s.z_grasp + z_rel]), float)
    q_low[5] += dq
    s.move_to(q_low, 1.0)
    s.wait(0.2)
    pre = s.pad_contacts()
    st = [c for c in pre if c["cos"] <= COS_STALE]
    p0 = g.obj_pose()[0].copy()
    g.open(f_open)
    s.wait(t_open)
    fp = g.finger_pos()
    stroke = float(np.mean(fp))
    p1 = g.obj_pose()[0]
    links = sorted({c["link"] for c in pre}) or [0, 1]
    side = [sum(1 for c in st if c["link"] == lk) for lk in links]
    return {"dpsi_deg": float(dpsi_deg), "yaw_off_deg": float(yaw_off_deg), "z_rel_mm": z_rel * 1e3,
            "stroke_hold_mm": stroke_hold * 1e3, "n_pad_pts": len(pre), "n_stale": len(st),
            "both_pads": bool(len(side) == 2 and min(side) > 0),
            "max_angle_deg": max((c["angle_deg"] for c in pre), default=0.0),
            "stroke_open_mm": stroke * 1e3, "locked": bool(stroke > 0.002),
            "obj_shift_mm": float(np.linalg.norm(p1 - p0) * 1e3),
            "obj_dxy_mm": float(np.hypot(*(p1 - p0)[:2]) * 1e3),
            "predicted": lock_predicted(dpsi_deg, has_stale=True),
            "stroke_L_mm": float(fp[0] * 1e3), "stroke_R_mm": float(fp[1] * 1e3)}


__all__ = ["CONTACT", "MJGraspScene", "MJGripper", "MU", "TCP_Z", "grasp_mjcf", "hold_slip", "make_scene",
           "pb_scene", "release_seq"]
