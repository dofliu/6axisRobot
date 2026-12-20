"""MuJoCo 介面（T601a 跨引擎驗證）：由 DH 參數直接產生 MJCF，提供與 `PBRobot` 對應的運動學/動力學查詢。

模型依據
--------
* 引擎：MuJoCo（Todorov, Erez & Tassa 2012, IROS；refs.bib `todorov2012mujoco`）——廣義座標遞迴動力學，
  `mj_inverse` 回傳 τ = M(q)q̈ + c(q, q̇)（無約束、無被動力時），`mj_fullM` 回傳質量矩陣，
  `mj_jacSite` 回傳世界座標、參考點為 site 原點的幾何 Jacobian（與 `SixAxisRobot.jacobian` 同定義）。
* 座標系：與 `sixaxis/urdf.py` 相同的分組——第 i 關節＝固定轉換 F_i = Tz(d_{i-1})Tx(a_{i-1})Rx(α_{i-1}) 後繞 z 轉 θ_i；
  法蘭為 link6 內的 site（F_7）。MJCF 由 `SixAxisRobot` 的 `pF/RF/com/R_in/I_diag/m` **直接**產生，不經 URDF。
* 慣性：`<inertial pos quat mass diaginertia>`＝等效圓柱主慣量（`robot.py`），`inertiafromgeom="false"`
  使視覺/碰撞幾何不影響質量；法蘭不帶質量（`robot.py` 的 RNE 也不含；URDF 的 1e-6 kg 佔位質量見 `flange_mass`）。
* 無關節阻尼/摩擦/電樞慣量（armature）；預設 `limited=False`（同 T002 放寬 PyBullet 限位）與 `contact=False`
  （同 PyBullet 預設不做自碰撞）——T601a 只比較剛體動力學；T601b 的接觸比較另開。
* 積分器：MuJoCo `Euler` 為半隱式歐拉（q̇ ← q̇ + h q̈、q ← q + h q̇，與 PyBullet 相同族）、`RK4` 為四階 Runge–Kutta
  （與 `SixAxisRobot.simulate` 相同）、`implicitfast`。

`MJRobot(source="urdf")` 以 MuJoCo 的 URDF 匯入器載入 `robots/ur5_like.urdf`（含 1e-6 kg 法蘭、`fusestatic=false`
保留法蘭 body），作為「同一 URDF、不同引擎」的第四個實作。渲染需 OpenGL（無 GPU 時
`apt-get install libosmesa6` 後設 `MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa`，須在匯入 mujoco 之前設定）。
"""

from __future__ import annotations

import time
from pathlib import Path

import mujoco
import numpy as np

from .appearance import MATERIALS, Prim, base_prims, link_prims
from .meshgen import mesh_name, write_mesh
from .robot import G, SixAxisRobot, rot_z_to
from .urdf import all_prims

ROOT = Path(__file__).resolve().parents[1]
MJCF_PATH = ROOT / "robots" / "ur5_like.xml"
URDF_PATH = ROOT / "robots" / "ur5_like.urdf"
MESH_DIR = ROOT / "robots" / "meshes"
FLOOR_TEXTURE = ROOT / "robots" / "textures" / "floor.png"
FLANGE = 6
INTEGRATORS = {
    "euler": mujoco.mjtIntegrator.mjINT_EULER,
    "rk4": mujoco.mjtIntegrator.mjINT_RK4,
    "implicitfast": mujoco.mjtIntegrator.mjINT_IMPLICITFAST,
}


def _f(x) -> str:
    return repr(float(x))


def _v(p) -> str:
    return " ".join(_f(x) for x in p)


def mat2quat(R: np.ndarray) -> np.ndarray:
    """旋轉矩陣 → MuJoCo 四元數 (w, x, y, z)。"""
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.ascontiguousarray(R, float).reshape(9))
    return q


def _geom_xml(p: Prim, visual: bool) -> str:
    """appearance.Prim → MJCF geom（視覺：網格或基本形狀；碰撞：基本形狀）。"""
    pos, quat = _v(p.center), _v(mat2quat(rot_z_to(p.axis)))
    if visual:
        cls = 'class="visual"'
        if p.mesh is not None:
            name = mesh_name(p.mesh, *p.size)[:-4]
            return f'<geom {cls} type="mesh" mesh="{name}" pos="{pos}" quat="{quat}" material="{p.material}"/>'
        extra = f'material="{p.material}"'
    else:
        cls = 'class="collision"'
        extra = ""
    if p.kind == "cylinder":
        g = f'type="cylinder" size="{_f(p.size[1])} {_f(p.size[0] / 2)}"'
    elif p.kind == "box":
        g = f'type="box" size="{_v(np.asarray(p.size) / 2)}"'
    else:
        g = f'type="sphere" size="{_f(p.size[0])}"'
    return f'<geom {cls} {g} pos="{pos}" quat="{quat}" {extra}/>'


def build_mjcf(
    robot: SixAxisRobot | None = None,
    name: str = "sixaxis_ur5like",
    *,
    visual: bool = True,
    collision: bool = True,
    floor: bool = False,
    limited: bool = False,
    contact: bool = False,
    integrator: str = "rk4",
    timestep: float = 1e-3,
    meshdir: Path | str = MESH_DIR,
    flange_mass: float = 0.0,
    tool_xml: str = "",
    world_xml: str = "",
    tail_xml: str = "",
    option_attrs: str = "",
    collision_attrs: str = "",
) -> str:
    """由 DH/慣性參數產生 MJCF 字串（見檔頭）。flange_mass > 0 時法蘭為帶點質量的 body（重現 URDF 佔位質量）。

    T601b 接觸情境用的插入點（預設皆空，輸出與 T601a 逐字相同）：tool_xml＝法蘭座標系下的工具 body 內容
    （包在 `<body name="tool">` 內，接在 link6）、world_xml＝worldbody 內其他物體、tail_xml＝`</worldbody>` 之後的
    區段（equality／actuator／contact…）、option_attrs＝`<option>` 額外屬性（cone、impratio、noslip_iterations…）、
    collision_attrs＝手臂碰撞幾何預設類別的額外屬性（contype／conaffinity／friction…）。"""
    robot = robot or SixAxisRobot()
    p = robot.p
    integ = {"euler": "Euler", "rk4": "RK4", "implicitfast": "implicitfast"}[integrator]
    L = [f'<mujoco model="{name}">']
    L.append(f'  <compiler angle="radian" inertiafromgeom="false" autolimits="true" meshdir="{Path(meshdir)}"/>')
    flags = f'<flag contact="{"enable" if contact else "disable"}" energy="enable"/>'
    oa = f" {option_attrs}" if option_attrs else ""
    L.append(f'  <option timestep="{_f(timestep)}" integrator="{integ}" gravity="0 0 {_f(-G)}"{oa}>{flags}</option>')
    L.append('  <visual><quality shadowsize="4096"/><headlight ambient="0.45 0.45 0.45" diffuse="0.5 0.5 0.5"/></visual>')
    L.append("  <default>")
    L.append('    <joint type="hinge" axis="0 0 1" damping="0" armature="0" frictionloss="0"/>')
    L.append('    <default class="visual"><geom contype="0" conaffinity="0" group="1"/></default>')
    ca = f" {collision_attrs}" if collision_attrs else ""
    L.append(f'    <default class="collision"><geom group="3" rgba="0.9 0.3 0.3 0.4"{ca}/></default>')
    L.append("  </default>")
    L.append("  <asset>")
    for mname, rgba in MATERIALS.items():
        L.append(f'    <material name="{mname}" rgba="{_v(rgba)}" specular="0.3" shininess="0.4"/>')
    if visual:
        seen = set()
        for prim in all_prims(robot):
            if prim.mesh is not None:
                fn = mesh_name(prim.mesh, *prim.size)
                if fn not in seen:
                    seen.add(fn)
                    L.append(f'    <mesh name="{fn[:-4]}" file="{fn}"/>')
    if visual:  # 渲染用漸層天空（同 PBRobot.render 的廠房背景色）
        L.append('    <texture name="sky" type="skybox" builtin="gradient" rgb1="0.23 0.26 0.31" rgb2="0.59 0.63 0.67" width="256" height="256"/>')
    if floor:  # 渲染用地坪貼圖
        if FLOOR_TEXTURE.exists():
            L.append(f'    <texture name="floor" type="2d" file="{FLOOR_TEXTURE}"/>')
            L.append('    <material name="floor" texture="floor" texrepeat="4 4" reflectance="0.0"/>')
        else:
            L.append('    <texture name="floor" type="2d" builtin="checker" rgb1=".55 .55 .55" rgb2=".45 .45 .45" width="512" height="512"/>')
            L.append('    <material name="floor" texture="floor" texrepeat="8 8"/>')
    L.append("  </asset>")
    L.append("  <worldbody>")
    L.append('    <light name="key" pos="1.2 -1.0 2.5" dir="-0.4 0.35 -1" diffuse="0.6 0.6 0.58" castshadow="true"/>')
    if floor:
        L.append('    <geom name="floor" type="plane" size="4 4 0.05" material="floor"/>')
    L.append('    <body name="base_link">')
    for prim in base_prims():
        if visual:
            L.append("      " + _geom_xml(prim, True))
        if collision and prim.collision:
            L.append("      " + _geom_xml(prim, False))
    ind = "    "
    for i in range(6):
        ind += "  "
        L.append(f'{ind}<body name="link{i + 1}" pos="{_v(robot.pF[i])}" quat="{_v(mat2quat(robot.RF[i]))}">')
        rng = f' range="{_f(p.q_min[i])} {_f(p.q_max[i])}"' if limited else ""
        L.append(f'{ind}  <joint name="joint{i + 1}"{rng}/>')
        L.append(
            f'{ind}  <inertial pos="{_v(robot.com[i])}" quat="{_v(mat2quat(robot.R_in[i]))}" '
            f'mass="{_f(robot.m[i])}" diaginertia="{_v(robot.I_diag[i])}"/>'
        )
        for prim in link_prims(robot, i):
            if visual:
                L.append(f"{ind}  " + _geom_xml(prim, True))
            if collision and prim.collision:
                L.append(f"{ind}  " + _geom_xml(prim, False))
    fpos, fquat = _v(robot.pF[6]), _v(mat2quat(robot.RF[6]))
    if flange_mass > 0:
        L.append(f'{ind}  <body name="flange" pos="{fpos}" quat="{fquat}">')
        L.append(f'{ind}    <inertial pos="0 0 0" mass="{_f(flange_mass)}" diaginertia="1e-12 1e-12 1e-12"/>')
        L.append(f'{ind}    <site name="flange" size="0.005"/>')
        L.append(f"{ind}  </body>")
    else:
        L.append(f'{ind}  <site name="flange" pos="{fpos}" quat="{fquat}" size="0.005"/>')
    if tool_xml:
        L.append(f'{ind}  <body name="tool" pos="{fpos}" quat="{fquat}">')
        L.append(tool_xml)
        L.append(f"{ind}  </body>")
    for i in range(6):
        L.append(ind + "</body>")
        ind = ind[:-2]
    L.append("    </body>")
    if world_xml:
        L.append(world_xml)
    L.append("  </worldbody>")
    if tail_xml:
        L.append(tail_xml)
    L.append("</mujoco>\n")
    return "\n".join(L)


def write_mjcf(robot: SixAxisRobot | None = None, path: str | Path = MJCF_PATH) -> Path:
    """寫出 MJCF（網格路徑相對 robots/meshes，與 URDF 共用同一組 OBJ）。"""
    robot = robot or SixAxisRobot()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    for p in all_prims(robot):
        if p.mesh is not None:
            write_mesh(path.parent / "meshes", p.mesh, *p.size)
    path.write_text(build_mjcf(robot, meshdir="meshes"), encoding="utf-8")
    return path


def urdf_for_mujoco(urdf: Path = URDF_PATH) -> str:
    """在 URDF 中插入 MuJoCo 擴充標籤：保留固定法蘭 body（fusestatic=false）、丟棄視覺網格。"""
    text = Path(urdf).read_text(encoding="utf-8")
    tag = (
        f'<mujoco><compiler fusestatic="false" discardvisual="true" balanceinertia="false" '
        f'meshdir="{Path(urdf).parent / "meshes"}"/></mujoco>'
    )
    i = text.index("<robot")
    j = text.index(">", i) + 1
    return text[:j] + "\n  " + tag + text[j:]


class MJRobot:
    """MuJoCo 版手臂（對應 `pbsim.PBRobot` 的查詢介面）。

    source="mjcf"：由 `build_mjcf` 直接產生（預設，法蘭無質量）；source="urdf"：MuJoCo URDF 匯入器載入
    `robots/ur5_like.urdf`（法蘭 1e-6 kg，與 PyBullet 載入的是同一檔案）。
    """

    def __init__(
        self,
        robot: SixAxisRobot | None = None,
        source: str = "mjcf",
        integrator: str = "rk4",
        timestep: float = 1e-3,
        visual: bool = False,
        floor: bool = False,
        flange_mass: float = 0.0,
        xml: str | None = None,
    ):
        self.robot = robot or SixAxisRobot()
        self.source = source
        if xml is not None:
            self.m = mujoco.MjModel.from_xml_string(xml)
        elif source == "mjcf":
            self.m = mujoco.MjModel.from_xml_string(
                build_mjcf(self.robot, visual=visual, floor=floor, flange_mass=flange_mass)
            )
        elif source == "urdf":
            self.m = mujoco.MjModel.from_xml_string(urdf_for_mujoco(URDF_PATH))
            self.m.jnt_limited[:] = 0  # 同 PBRobot.make_frictionless：放寬 ±2π 限位
            self.m.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_CONTACT)
            self.m.opt.enableflags |= int(mujoco.mjtEnableBit.mjENBL_ENERGY)
            self.m.opt.gravity[:] = (0.0, 0.0, -G)
        else:
            raise ValueError(source)
        self.set_integrator(integrator, timestep)
        self.d = mujoco.MjData(self.m)
        self.body = [mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, f"link{i + 1}") for i in range(6)]
        self.site = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_SITE, "flange")
        self.flange_body = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, "flange")
        self.dof = np.array([self.m.jnt_dofadr[mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_JOINT, f"joint{i + 1}")]
                             for i in range(6)])
        self.qadr = np.array([self.m.jnt_qposadr[mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_JOINT, f"joint{i + 1}")]
                              for i in range(6)])
        self._M = np.zeros((self.m.nv, self.m.nv))
        self._jp = np.zeros((3, self.m.nv))
        self._jr = np.zeros((3, self.m.nv))

    def set_integrator(self, integrator: str = "rk4", timestep: float | None = None):
        self.m.opt.integrator = int(INTEGRATORS[integrator])
        if timestep is not None:
            self.m.opt.timestep = float(timestep)

    # --- 狀態 ---
    def set_state(self, q, qd=None):
        qd = np.zeros(6) if qd is None else qd
        self.d.qpos[self.qadr] = q
        self.d.qvel[self.dof] = qd
        self.d.qacc[:] = 0.0
        self.d.qfrc_applied[:] = 0.0
        mujoco.mj_forward(self.m, self.d)

    def get_state(self):
        return self.d.qpos[self.qadr].copy(), self.d.qvel[self.dof].copy()

    def _kin(self, q):
        self.d.qpos[self.qadr] = q
        mujoco.mj_kinematics(self.m, self.d)

    def link_pose(self, link: int = FLANGE, q=None) -> np.ndarray:
        """連桿座標系位姿 (4x4)：link=0..5 為 link1..6 的 body 座標系，6 為法蘭。q 給定時先做運動學。"""
        if q is not None:
            self._kin(q)
        T = np.eye(4)
        if link < 6:
            b = self.body[link]
            T[:3, :3], T[:3, 3] = self.d.xmat[b].reshape(3, 3), self.d.xpos[b]
        elif self.site >= 0:
            T[:3, :3], T[:3, 3] = self.d.site_xmat[self.site].reshape(3, 3), self.d.site_xpos[self.site]
        else:
            b = self.flange_body
            T[:3, :3], T[:3, 3] = self.d.xmat[b].reshape(3, 3), self.d.xpos[b]
        return T

    def fk(self, q) -> np.ndarray:
        return self.link_pose(FLANGE, q)

    def com_positions(self, q) -> list[np.ndarray]:
        self._kin(q)
        return [self.d.xipos[b].copy() for b in self.body]

    def jacobian(self, q) -> np.ndarray:
        """法蘭幾何 Jacobian（世界座標，上 3 列線速度、下 3 列角速度）。"""
        self._kin(q)
        mujoco.mj_comPos(self.m, self.d)
        if self.site >= 0:
            mujoco.mj_jacSite(self.m, self.d, self._jp, self._jr, self.site)
        else:
            mujoco.mj_jacBody(self.m, self.d, self._jp, self._jr, self.flange_body)
        return np.vstack([self._jp[:, self.dof], self._jr[:, self.dof]])

    # --- 動力學 ---
    def inverse_dynamics(self, q, qd, qdd) -> np.ndarray:
        """τ = M(q)q̈ + c(q, q̇)（無約束、無被動力）。"""
        self.d.qpos[self.qadr], self.d.qvel[self.dof], self.d.qacc[self.dof] = q, qd, qdd
        mujoco.mj_inverse(self.m, self.d)
        return self.d.qfrc_inverse[self.dof].copy()

    def mass_matrix(self, q) -> np.ndarray:
        self._kin(q)
        mujoco.mj_comPos(self.m, self.d)
        mujoco.mj_crb(self.m, self.d)
        mujoco.mj_fullM(self.m, self.d, self._M)
        return self._M[np.ix_(self.dof, self.dof)].copy()

    def bias_torque(self, q, qd) -> np.ndarray:
        """c(q, q̇) = C(q, q̇)q̇ + g(q)（MuJoCo qfrc_bias）。"""
        self.d.qpos[self.qadr], self.d.qvel[self.dof] = q, qd
        mujoco.mj_forward(self.m, self.d)
        return self.d.qfrc_bias[self.dof].copy()

    def gravity_torque(self, q) -> np.ndarray:
        return self.bias_torque(q, np.zeros(6))

    def forward_dynamics(self, q, qd, tau) -> np.ndarray:
        self.d.qpos[self.qadr], self.d.qvel[self.dof] = q, qd
        self.d.qfrc_applied[:] = 0.0
        self.d.qfrc_applied[self.dof] = tau
        mujoco.mj_forward(self.m, self.d)
        out = self.d.qacc[self.dof].copy()
        self.d.qfrc_applied[:] = 0.0
        return out

    def energy(self, q, qd) -> tuple[float, float]:
        """(動能, 位能)，位能零點為基座平面（同 `SixAxisRobot.energy`）。"""
        self.d.qpos[self.qadr], self.d.qvel[self.dof] = q, qd
        mujoco.mj_forward(self.m, self.d)
        return float(self.d.energy[1]), float(self.d.energy[0])

    # --- 模擬 ---
    def apply_torques(self, tau):
        self.d.qfrc_applied[:] = 0.0
        self.d.qfrc_applied[self.dof] = tau

    def step(self):
        mujoco.mj_step(self.m, self.d)

    def free_swing(self, q0, qd0, dt: float, steps: int, integrator: str | None = None, sample_every: int = 1):
        """零力矩模擬，回傳 (t, q, qd)（同 `PBRobot.free_swing`）。"""
        if integrator is not None:
            self.set_integrator(integrator)
        self.m.opt.timestep = float(dt)
        mujoco.mj_resetData(self.m, self.d)
        self.set_state(q0, qd0)
        ts, qs, qds = [0.0], [np.array(q0, float)], [np.array(qd0, float)]
        for k in range(1, steps + 1):
            mujoco.mj_step(self.m, self.d)
            if k % sample_every == 0:
                q, qd = self.get_state()
                ts.append(k * dt)
                qs.append(q)
                qds.append(qd)
        return np.array(ts), np.array(qs), np.array(qds)

    # --- 渲染（需 OpenGL，見檔頭） ---
    def renderer(self, width: int = 400, height: int = 300):
        return mujoco.Renderer(self.m, height, width)

    def render(self, rend, q, lookat=(0.0, 0.0, 0.4), distance=1.6, azimuth=135.0, elevation=-25.0):
        """以 MuJoCo 內建渲染器畫出姿態 q（需先以 visual=True 建模型）。"""
        self._kin(q)
        mujoco.mj_forward(self.m, self.d)
        cam = mujoco.MjvCamera()
        cam.lookat[:] = lookat
        cam.distance, cam.azimuth, cam.elevation = distance, azimuth, elevation
        rend.update_scene(self.d, camera=cam)
        return rend.render().copy()


def timeit(f, n: int) -> float:
    """平均單次耗時（秒）。"""
    t = time.perf_counter()
    for _ in range(n):
        f()
    return (time.perf_counter() - t) / n


if __name__ == "__main__":
    print("wrote", write_mjcf())
