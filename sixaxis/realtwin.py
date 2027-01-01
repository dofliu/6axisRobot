"""T609 虛擬實機：以模擬產生「看起來像實機」的合成 session，用來測試 `realrobot` 的資料管線。

**這裡的輸出都是合成資料，不是實機結果**；產生的 manifest 一律 ``synthetic = true``。

兩種層級
--------
* 物理層（`rehearse`）：照 plan.csv 逐項在 PyBullet 執行（E2 伺服、E3F 夾持、E4 取放、E5 移動、E6Y 偏移、
  E6D 延遲），輸出 RTDE 格式的紀錄檔與 trials.csv，再走一次完整的匯入→檢查→分析。
  E1（重複精度、絕對精度）與 E3M／E3C（斜面、力校正）不是剛體模擬能回答的量，由 `Truth` 的參數加雜訊產生。
* 統計層（`draw_metrics`）：只產生估計式需要的數值（不跑物理、不寫檔），供蒙地卡羅檢查
  信賴區間涵蓋率、判定錯誤率與樣本數。

`Truth` 是虛擬實機的「真值」，分析程式看不到；分析結果再與它比對。
"""

from __future__ import annotations

import csv
import dataclasses
import json
import tempfile
from dataclasses import dataclass
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pybullet as pb
from scipy.interpolate import CubicHermiteSpline
from scipy.spatial.transform import Rotation

from . import realrobot as R
from .gripper import BASE_LINK, Gripper, ObjectSpec, make_arm_with_gripper
from .robot import G, RobotParams, SixAxisRobot
from .trajectory import LinePath, Trapezoid, joint_ptp, sample_cartesian

WN = 60.0  # 取放類試驗的手臂追蹤頻寬（同 graspsim）


@dataclass(frozen=True)
class Truth:
    """虛擬實機的真值。預設＝「與模擬模型一致、只有規格等級的雜訊」。"""

    sigma_rep: float = 0.006  # 手臂重複誤差，每軸標準差 [mm]；UR5e 規格 0.03 mm ÷ 3.616 = 0.0083
    sigma_inst: float = 0.002  # 儀器雜訊，每軸標準差 [mm]
    sigma_ext: float = 0.05  # 絕對位置量測（追蹤儀／相機）雜訊 [mm]
    dh_a: tuple = (0.0,) * 6  # DH 誤差 [mm]／[deg]
    dh_d: tuple = (0.0,) * 6
    dh_theta: tuple = (0.0,) * 6
    calibrated: bool = True  # 控制器是否知道 DH 誤差（出廠校正）
    wn: float = 60.0  # 伺服：臨界阻尼二階＋純延遲
    td: float = 0.012
    gain: float = 1.0  # 實際夾持力／命令
    mu: float = 0.3  # 斜面量到的摩擦係數
    mu_ratio: float = 1.0  # 夾持面的實際摩擦／斜面值（油汙、表面差異）
    place_bias: tuple = (0.0, 0.0)  # 放置區座標系的配準誤差 [mm]
    jig_sigma: float = 0.15  # 工件放入取料治具的重複性 [mm]
    meas_sigma: float = 0.05  # 放置位置量測雜訊 [mm]
    speed_scale: float = 1.0  # 速度滑桿或安全限速造成的時間縮放
    t_over: float = 0.030  # 每個動作指令的固定時間 [s]
    opening_mm: float = 80.0  # 夾爪實際開口

    def params(self, p: RobotParams) -> RobotParams:
        """真實手臂的 DH（名目＋誤差）；關節零點誤差另以 `dh_theta` 加在關節角。"""
        return dataclasses.replace(
            p,
            a=tuple(np.add(p.a, np.multiply(self.dh_a, 1e-3))),
            d=tuple(np.add(p.d, np.multiply(self.dh_d, 1e-3))),
        )

    def fk(self, st: R.Setup, q) -> np.ndarray:
        return SixAxisRobot(self.params(st.spec.params)).fk(np.asarray(q) + np.radians(self.dh_theta))


#: A：沒有偏差（只有規格等級雜訊）。B：每一組都注入一個已知偏差。
TRUTH_A = Truth()
TRUTH_B = Truth(
    sigma_rep=0.045,
    dh_a=(0.0, 3.0, -2.0, 0.0, 0.0, 0.0),
    dh_d=(0.0, 0.0, 0.0, 2.0, 1.6, 0.0),
    dh_theta=(0.0, 1.0, -1.5, 1.0, 0.8, 0.0),
    calibrated=False,
    wn=6.0,
    td=0.080,
    gain=0.70,
    mu_ratio=0.65,
    place_bias=(1.3, -0.9),
    speed_scale=0.90,
    t_over=0.060,
    opening_mm=76.0,
)


# ---------------------------------------------------------------------- 物理層
class Twin:
    """手臂＋夾爪＋台面＋一個工件；動作為 UR 式梯形速度 `movej`/`movel`。"""

    def __init__(
        self, st: R.Setup, tr: Truth, spec: ObjectSpec, mu: float = 0.8, obj_xy=(0.40, 0.0), dt=1e-3
    ):
        self.st, self.tr, self.dt, self.t = st, tr, dt, 0.0
        self.tau = np.zeros(6)  # 最近一步的馬達力矩
        self.r = st.spec.model()
        self._td = tempfile.TemporaryDirectory()
        self.sim = make_arm_with_gripper(self.r, urdf_path=Path(self._td.name) / "arm.urdf")
        self.cid, self.spec = self.sim.cid, spec
        self.sim.make_frictionless()
        pb.setTimeStep(dt, physicsClientId=self.cid)
        pb.setPhysicsEngineParameter(numSolverIterations=100, physicsClientId=self.cid)
        self.g = Gripper(self.sim)
        he = [0.25, 0.35, st.table_z / 2]
        col = pb.createCollisionShape(pb.GEOM_BOX, halfExtents=he, physicsClientId=self.cid)
        vis = pb.createVisualShape(
            pb.GEOM_BOX, halfExtents=he, rgbaColor=[0.55, 0.57, 0.6, 1], physicsClientId=self.cid
        )
        self.table = pb.createMultiBody(0, col, vis, [0.45, 0, st.table_z / 2], physicsClientId=self.cid)
        pb.changeDynamics(self.table, -1, lateralFriction=1.0, physicsClientId=self.cid)
        self.z0 = st.table_z + spec.height / 2
        self.frame_cb = None
        self.q = R._ik_near(self.r, R.flange_of([*obj_xy, R.E4_Z["clear"]], R._tool(0, 0)), R.Q_REF)
        self.sim.set_state(self.q)
        self.obj = self.g.spawn(spec, [*obj_xy, self.z0])
        pb.changeDynamics(self.obj, -1, lateralFriction=mu, physicsClientId=self.cid)
        self.cmd = (self.q, np.zeros(6), np.zeros(6))
        self.open()
        self.wait(0.15)
        self.home = self.q

    def close(self):
        self.sim.close()
        self._td.cleanup()

    def open(self):
        """張開到實際開口（`Truth.opening_mm`；模型全開 80 mm）。"""
        self.g.command(max(0.0, (80.0 - self.tr.opening_mm) / 2e3), 50.0)

    def _step(self):
        q, qd = self.sim.get_state()
        fp = self.g.finger_pos()
        qc, qdc, qddc = self.cmd
        a = qddc + 2 * WN * (qdc - qd) + WN**2 * (qc - q)
        tau = pb.calculateInverseDynamics(
            self.sim.id,
            [*map(float, q), *map(float, fp)],
            [*map(float, qd), 0.0, 0.0],
            [*map(float, a), 0.0, 0.0],
            physicsClientId=self.cid,
        )
        self.tau = np.asarray(tau[:6])
        self.sim.apply_torques(self.tau)
        pb.stepSimulation(physicsClientId=self.cid)
        self.t += self.dt
        if self.frame_cb:
            self.frame_cb(self)

    def pressing(self) -> float:
        """指墊／掌體由上方壓在工件上的力 [N]（接觸法向的鉛直分量 > 0.5 者）。"""
        c = pb.getContactPoints(self.sim.id, self.obj, physicsClientId=self.cid)
        return sum(x[9] for x in c if abs(x[7][2]) > 0.5)

    def palm_force(self) -> float:
        """掌體與工件的接觸力 [N]；正常夾持應為 0。"""
        c = pb.getContactPoints(self.sim.id, self.obj, BASE_LINK, -1, physicsClientId=self.cid)
        return sum(x[9] for x in c)

    def wait(self, T: float):
        for _ in range(int(round(T / self.dt))):
            self._step()

    def _play(self, fn, T):
        """以真實時間縮放播放：名目 T → T/speed_scale，前後加固定時間。"""
        k = self.tr.speed_scale
        n = max(int(round(T / k / self.dt)), 1)
        self.wait(self.tr.t_over / 2)
        for i in range(1, n + 1):
            q, qd, qdd = fn(min(i * self.dt * k, T))
            self.cmd = (q, qd * k, qdd * k * k)
            self._step()
        self.cmd = (fn(T)[0], np.zeros(6), np.zeros(6))
        self.q = self.cmd[0]
        self.wait(self.tr.t_over / 2)

    def movej(self, q1, v: float, a: float):
        d = float(np.max(np.abs(q1 - self.q)))
        if d < 1e-9:  # 已在目標
            return
        T = float(R.trap_time(d, v, a))
        tr = joint_ptp(self.q, q1, T, "trapezoid", accel_frac=min(v / a / T, 0.499))
        self._play(tr.state, T)

    def movel(self, tcp, v: float, a: float, quintic_T: float | None = None):
        T0 = self.r.fk(self.q)
        T1 = R.flange_of(tcp, T0[:3, :3])
        d = float(np.linalg.norm(T1[:3, 3] - T0[:3, 3]))
        T = quintic_T or float(R.trap_time(d, v, a))
        if quintic_T:
            from .trajectory import Quintic

            prof = Quintic(T)
        else:
            prof = Trapezoid(T, min(v / a / T, 0.499))
        s = sample_cartesian(self.r, LinePath(T0, T1), prof, self.q, 0.01)
        sp = CubicHermiteSpline(s.t * T / s.t[-1], s.q, s.qd)
        d1, d2 = sp.derivative(1), sp.derivative(2)
        self._play(lambda t: (sp(t), d1(t), d2(t)), T)

    def obj_xyz(self) -> np.ndarray:
        return self.g.obj_pose()[0]


def _noise(rng, s, n=3):
    return rng.normal(0.0, s, n)


SLIP_MM = 10.0  # E3F 判準：保持後相對 TCP 的總滑移
#: E3F 夾持點在工件中心上方 [m]。掌體底面在 TCP 上方 45 mm，以中心夾 100 mm 高的工件時頂面會穿入掌體 5 mm，
#: 抬升時被推開，看起來像滑移（開發中由動畫發現；`Twin.palm_force` 供測試檢查）
GRIP_UP = 0.02


def run_grip(st: R.Setup, tr: Truth, F_cmd: float, rng, hold: float = 1.0, scene_cb=None) -> dict:
    """E3F：以命令力閉合 → 五次多項式慢速抬升 50 mm（1.5 s，峰值 0.13 m/s²）→ 保持 → 滑移 < SLIP_MM 為成功。
    工件為 50×50×100 mm、`grip_mass`（鋼塊 7.85 g/cm³ 時 1.96 kg）。摩擦每次 ±3 %（1σ）。
    判準用 10 mm：F/F_min 在 1.02–1.08 時離台瞬間滑 2–8 mm 後停住（保持 1 s 與 3 s 相同），≥ 1.1 時約 1 mm；
    要判的是「夾不夾得住」，不是有沒有微滑移。"""
    spec = ObjectSpec("steel", "box", (0.05, st.width_mm * 1e-3, 0.10), st.grip_mass)
    mu = tr.mu * tr.mu_ratio * (1 + rng.normal(0, 0.03))
    s = Twin(st, tr, spec, mu=mu)
    try:
        if scene_cb:
            scene_cb(s)
        s.movel([0.40, 0.0, s.z0 + GRIP_UP], st.speed_line, st.tcp_acc)
        s.g.close(F_cmd * tr.gain * (1 + rng.normal(0, 0.01)))
        s.wait(0.5)
        z = s.obj_xyz()[2] - s.g.tcp_pos()[2]
        s.movel([0.40, 0.0, s.z0 + GRIP_UP + 0.05], 0, 0, quintic_T=1.5)
        s.wait(hold)
        slip = float(z - (s.obj_xyz()[2] - s.g.tcp_pos()[2])) * 1e3
        return {"slip_mm": slip, "success": int(slip < SLIP_MM)}
    finally:
        s.close()


class _Blocked(Exception):
    """下降途中指墊壓到工件。"""


CUBE50 = ObjectSpec("cube50", "box", (0.05, 0.05, 0.05), 0.20)


def run_place(st: R.Setup, tr: Truth, pick, place, rng, scene_cb=None) -> dict:
    """E4：一次取放（`e4_segments` 的 6 個動作＋夾持＋釋放）。回傳放置誤差 [mm]、週期、是否成功。"""
    jig = rng.normal(0, tr.jig_sigma * 1e-3, 2)
    s = Twin(st, tr, CUBE50, obj_xy=np.asarray(pick) + jig)
    try:
        q0 = R._ik_near(s.r, R.flange_of([*pick, R.E4_Z["clear"]], R._tool(0, 0)), s.q)
        s.movej(q0, st.joint_speed, st.joint_acc)
        if scene_cb:
            scene_cb(s)
        t0 = s.t
        bias = np.asarray(tr.place_bias) * 1e-3 + rng.normal(0, tr.sigma_rep * 1e-3, 2)
        for seg in R.e4_segments(st, pick, place):
            if seg["cmd"] == "grip":
                s.g.close(40.0)
                s.wait(0.5 + abs(rng.normal(0, 0.01)))
            elif seg["cmd"] == "release":
                s.open()
                s.wait(0.4 + abs(rng.normal(0, 0.01)))
            else:
                p = np.array(seg["tcp"], float)
                if np.allclose(p[:2], place):
                    p[:2] += bias
                if seg["cmd"] == "movel":
                    s.movel(p, st.speed_line, st.tcp_acc)
                else:
                    s.movej(R._ik_near(s.r, R.flange_of(p, R._tool(0, 0)), s.q), st.joint_speed, st.joint_acc)
        cyc = s.t - t0
        o, quat = s.g.obj_pose()
        e = (o[:2] - np.asarray(place)) * 1e3
        flat = abs(o[2] - s.z0) < 2e-3
        m = e + rng.normal(0, tr.meas_sigma, 2)
        return {
            "true": e.tolist(),
            "x_mm": float(m[0]),
            "y_mm": float(m[1]),
            "cycle": cyc,
            "success": int(flat and np.hypot(*e) <= 5.0),
        }
    finally:
        s.close()


def run_offset(st: R.Setup, tr: Truth, off_mm: float, rng, scene_cb=None) -> dict:
    """E6Y：取料點沿夾爪閉合方向偏 off_mm → 下降（50 mm/s）→ 閉合 → 抬升 50 mm；工件跟著抬起為成功。
    下降途中指墊壓到工件（> 5 N，實機以保護停止或力感測判定）立即停止並記為失敗——
    否則模擬會把方塊壓翻 90° 再夾起來，看起來像成功。"""
    jig = rng.normal(0, tr.jig_sigma * 1e-3, 2)
    x = 0.40
    s = Twin(st, tr, CUBE50, obj_xy=(x + jig[0], jig[1]))
    try:
        if scene_cb:
            scene_cb(s)
        y = off_mm * 1e-3
        s.movej(R._ik_near(s.r, R.flange_of([x, y, 0.20], R._tool(0, 0)), s.q), st.joint_speed, st.joint_acc)

        def guard(tw):
            if tw.pressing() > 5.0:
                raise _Blocked

        prev, s.frame_cb = s.frame_cb, (lambda tw: (guard(tw), prev and prev(tw)))
        try:
            s.movel([x, y, s.z0], 0.05, 0.4)
        except _Blocked:
            return {"lift_mm": 0.0, "success": 0, "blocked": True}
        finally:
            s.frame_cb = prev
        s.g.close(40.0)
        s.wait(0.5)
        s.movel([x, y, s.z0 + 0.05], 0.10, 0.4)
        s.wait(0.2)
        return {"lift_mm": float((s.obj_xyz()[2] - s.z0) * 1e3), "success": int(s.obj_xyz()[2] - s.z0 > 0.04)}
    finally:
        s.close()


def effective_servo(wn: float, dt: float = 2e-3) -> tuple[float, float]:
    """`run_servo` 的等效連續時間 (ω_n, ζ)：設定為臨界阻尼 ω_n 的控制律以步長 dt 離散執行
    （q̇⁺ = q̇ − dt(2ω_n q̇ + ω_n² q)，q⁺ = q + dt q̇⁺），離散極點 z 換回 s = ln z/dt。
    ω_n dt 不小時與設定值有差：60 rad/s、2 ms → 64.2 rad/s、ζ 1.069；6 rad/s → 6.037。"""
    a, b = 1 - 2 * wn * dt, -wn * wn * dt
    s = np.log(np.linalg.eigvals([[a, b], [dt * a, 1 + dt * b]]).astype(complex)) / dt
    w = float(np.sqrt(np.prod(s)).real)
    return w, float(-s.sum().real / (2 * w))


def run_servo(st: R.Setup, tr: Truth, joint: int, q0, periods: int, rate: float, rng, path) -> None:
    """E2：單軸多正弦命令 → 純延遲 → 計算力矩臨界阻尼內環（PyBullet 剛體動力學，2 ms）→ RTDE 紀錄。"""
    dt = 2e-3
    s = Twin(st, tr, CUBE50, dt=dt)
    try:
        pb.removeBody(s.obj, physicsClientId=s.cid)
        q0 = np.asarray(q0, float)
        s.sim.set_state(q0)
        D, every = int(round(tr.td / dt)), int(round(1 / rate / dt))
        n = int(round((periods + 1) / R.E2_F0 / dt))
        tt = np.arange(n + 1) * dt
        u = R.e2_command(tt)
        ud = np.gradient(u, dt)
        buf = []
        for k in range(n):
            j = max(k - D, 0)
            qc, qdc = q0.copy(), np.zeros(6)
            qc[joint - 1] += u[j]
            qdc[joint - 1] = ud[j]
            q, qd = s.sim.get_state()
            if k % every == 0:
                c = q0.copy()
                c[joint - 1] += u[k]
                buf.append((tt[k], q, qd, c))
            fp = s.g.finger_pos()
            a = 2 * tr.wn * (-qd) + tr.wn**2 * (qc - q)  # 無速度前饋：命令→實際為標準二階
            tau = pb.calculateInverseDynamics(
                s.sim.id,
                [*map(float, q), *map(float, fp)],
                [*map(float, qd), 0.0, 0.0],
                [*map(float, a), 0.0, 0.0],
                physicsClientId=s.cid,
            )
            s.sim.apply_torques(np.asarray(tau[:6]))
            pb.stepSimulation(physicsClientId=s.cid)
        _write(st, tr, path, buf, rng, drop=0.01)
    finally:
        s.close()


def run_move(st: R.Setup, tr: Truth, qa, qb, v, a, rate: float, rng, path) -> float:
    """E5：一次 movej，寫出含標記的 RTDE 紀錄；回傳真實佔用時間。"""
    s = Twin(st, tr, CUBE50)
    try:
        pb.removeBody(s.obj, physicsClientId=s.cid)
        s.q = np.asarray(qa, float)
        s.sim.set_state(s.q)
        s.cmd = (s.q, np.zeros(6), np.zeros(6))
        buf, mark = [], [0]
        every = int(round(1 / rate / s.dt))
        k = [0]

        def rec(_):
            if k[0] % every == 0:
                q, qd = s.sim.get_state()
                buf.append((s.t, q, qd, s.cmd[0], mark[0]))
            k[0] += 1

        s.frame_cb = rec
        s.wait(0.1)
        mark[0], t0 = 1, s.t
        s.movej(np.asarray(qb, float), v, a)
        T = s.t - t0
        mark[0] = 0
        s.wait(0.1)
        _write(st, tr, path, buf, rng, drop=0.005, keep_edges=True)
        return T
    finally:
        s.close()


def _write(st, tr, path, buf, rng, drop, keep_edges=False):
    """RTDE 紀錄：編碼器雜訊 2e-5 rad、時間戳抖動 ±5 % 週期、隨機掉包。"""
    t = np.array([b[0] for b in buf])
    q, qd, c = (np.array([b[i] for b in buf]) for i in (1, 2, 3))
    t = t + 100.0 + rng.uniform(-0.05, 0.05, len(t)) * (t[1] - t[0])
    q = q + rng.normal(0, 2e-5, q.shape)
    qd = qd + rng.normal(0, 5e-4, qd.shape)
    mk = np.array([b[4] if len(b) > 4 else 1 for b in buf], float)
    keep = rng.random(len(t)) > drop
    keep[[0, -1]] = True
    if keep_edges:
        keep |= np.abs(np.gradient(mk)) > 0
    R.write_log(
        path,
        t[keep],
        {
            "actual_q": q[keep],
            "actual_qd": qd[keep],
            "actual_TCP_pose": _tcp_pose(st, tr, q[keep]),
            "cmd": c[keep],
            R.MARK: mk[keep],
            "speed_scaling": np.full(keep.sum(), tr.speed_scale),
            "safety_status": np.ones(keep.sum()),
        },
    )


def _tcp_pose(st, tr, q) -> np.ndarray:
    """控制器回報的 TCP：出廠校正過就用真實 DH，否則用名目 DH。"""
    q = np.asarray(q, float)
    if tr.calibrated:
        F = R.fk_batch(SixAxisRobot(tr.params(st.spec.params)), q + np.radians(tr.dh_theta))
    else:
        F = R.fk_batch(st.spec.model(), q)
    F = F @ R.T_TCP
    return np.column_stack([F[:, :3, 3], Rotation.from_matrix(F[:, :3, :3]).as_rotvec()])


def run_delay(level_ms: float, seed: int, extra_ms: float) -> int:
    """E6D：T205 腳本取放（RandPlaceEnv 標稱版，與 T303 相同）加延遲；外加值之外另有手臂本身的延遲。"""
    from .robust import Perturbation, make_env, run_robust_episode

    lv = round((level_ms + extra_ms) / 2) * 2e-3
    env, pol = make_env("randplace", "scripted")
    try:
        p = Perturbation(env, "delay", lv)
        return int(run_robust_episode("randplace", env, pol, seed, "delay", lv, p)["success"])
    finally:
        env.close()


def _job(a):
    kind, st, tr, row, d, seed, rate = a
    rng = np.random.default_rng([seed, 6091, row["order"]])
    x = {f"d_{k}": v for k, v in R.parse_detail(row["detail"]).items()}
    tid, out = row["trial_id"], {"trial_id": row["trial_id"], "done": 1}
    log = f"logs/{tid}.csv.gz"
    if kind == "E2":
        run_servo(st, tr, int(x["d_joint"]), x["d_q0"], int(x["d_periods"]), rate, rng, Path(d) / log)
        out["log"] = log
    elif kind == "E5":
        run_move(st, tr, x["d_qa"], x["d_qb"], x["d_v"], x["d_a"], rate, rng, Path(d) / log)
        out["log"] = log
    elif kind == "E3F":
        out["value"] = row["F_cmd"]
        out["success"] = run_grip(st, tr, row["F_cmd"], rng)["success"]
    elif kind == "E4":
        r = run_place(st, tr, x["d_pick"], x["d_place"], rng)
        out |= {
            "x_mm": round(r["x_mm"], 3),
            "y_mm": round(r["y_mm"], 3),
            "value": round(r["cycle"], 3),
            "success": r["success"],
        }
    elif kind == "E6Y":
        out["success"] = run_offset(st, tr, float(row["level"]), rng)["success"]
    elif kind == "E6D":
        out["success"] = run_delay(float(row["level"]), 1000 + int(row["rep"]) - 1, tr.td * 1e3)
    return out


PHYSICS = ("E2", "E5", "E3F", "E4", "E6Y", "E6D")


def rehearse(
    path,
    st: R.Setup,
    tr: Truth,
    seed: int = 609,
    procs: int = 4,
    n: dict | None = None,
    skip_gate: bool = True,
    log=print,
) -> Path:
    """依計畫產生一個完整的合成 session。E2 未過關卡時 E6D 記為 gate_failed（照協定不執行）。"""
    d = R.write_session(
        path,
        st,
        seed,
        n,
        synthetic=True,
        date="2027-01-01",
        operator_code="SIM",
        instrument={"name": "synthetic", "uncertainty_mm": 2 * tr.sigma_inst},
        safety=dict.fromkeys(R.SAFETY_ITEMS, True),
        controller_version="PyBullet 3.2.7",
    )
    rate = st.spec.rate
    plan = list(csv.DictReader((d / "plan.csv").open(encoding="utf-8")))
    res: dict = _light(d, st, tr, plan, seed, rate)
    _set_grip_force(st, plan, res)
    jobs = {k: [(k, st, tr, p, str(d), seed, rate) for p in plan if p["exp"] == k] for k in PHYSICS}
    with get_context("spawn").Pool(procs) as pool:
        for k in PHYSICS:
            if k == "E6D" and skip_gate and not _gate(d, plan, res, rate):
                res |= {
                    j[3]["trial_id"]: {"trial_id": j[3]["trial_id"], "done": 0, "reason": "gate_failed"}
                    for j in jobs[k]
                }
                continue
            for r in pool.imap_unordered(_job, jobs[k], chunksize=1):
                res[r["trial_id"]] = r
            log(f"  {k}: {len(jobs[k])} 次")
    _save_trials(d, plan, res)
    (d / "truth.json").write_text(
        json.dumps(dataclasses.asdict(tr), ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return d


def _gate(d, plan, res, rate) -> bool:
    """以 E2 的紀錄檔做關卡判定（與操作員在現場的做法相同：先分析 E2）。"""
    exp = R.load_expected(EXPECTED, None)["metrics"]
    fits = {}
    for p in plan:
        if p["exp"] == "E2":
            j = int(p["level"][1:])
            fits.setdefault(j, []).append(
                R.servo_from_log(R.read_log(d / res[p["trial_id"]]["log"], rate), j)
            )
    for f in fits.values():
        td = R.mean_ci([x["td"] * 1e3 for x in f])
        wn = R.geo_ci([x["wn"] for x in f])
        if "differ" in (R.verdict(td, exp["td_ms"]["band"]), R.verdict(wn, exp["wn"]["band"])):
            return False
    return True


EXPECTED = Path(__file__).resolve().parents[1] / "docs" / "realrobot" / "data" / "expected.json"


def _light(d, st, tr, plan, seed, rate) -> dict:
    """不需剛體模擬的組別：E1（FK＋DH 誤差＋雜訊）、E3M、E3C、E5G。"""
    rng = np.random.default_rng([seed, 6092])
    out = {}
    Rw = Rotation.from_euler(
        "xyz", [1.5, -2.0, 37.0], degrees=True
    ).as_matrix()  # 量測座標系（未知的剛體轉換）
    tw = np.array([812.0, -455.0, 120.0])
    for p in plan:
        tid, x = p["trial_id"], R.parse_detail(p["detail"])
        o = {"trial_id": tid, "done": 1}
        if p["exp"] == "E1R":
            v = _noise(rng, tr.sigma_rep) + _noise(rng, tr.sigma_inst)
        elif p["exp"] == "E1U":
            v = _noise(rng, tr.sigma_inst)
        elif p["exp"] == "E1A":
            q = np.asarray(x["q"]) + rng.normal(0, 1e-5, 6)
            v = (
                Rw @ ((tr.fk(st, q) @ R.T_TCP)[:3, 3] * 1e3 + _noise(rng, tr.sigma_rep))
                + tw
                + _noise(rng, tr.sigma_ext)
            )
            m = int(0.4 * rate)
            t = np.arange(m) / rate + 100.0
            Q = np.tile(q, (m, 1))
            log = f"logs/{tid}.csv.gz"
            R.write_log(
                d / log,
                t,
                {
                    "actual_q": Q,
                    "actual_qd": np.zeros_like(Q),
                    "actual_TCP_pose": np.tile(_tcp_pose(st, tr, q[None])[0], (m, 1)),
                    "safety_status": np.ones(m),
                },
            )
            o["log"] = log
        elif p["exp"] == "E3M":
            o["value"] = round(float(np.degrees(np.arctan(tr.mu * (1 + rng.normal(0, 0.05))))), 2)
            out[tid] = o
            continue
        elif p["exp"] == "E3C":
            o["value"] = round(float(x["F_cmd"]) * tr.gain * (1 + rng.normal(0, 0.03)), 2)
            out[tid] = o
            continue
        elif p["exp"] == "E5G":
            o["value"] = round(0.9 + abs(rng.normal(0, 0.01)) + abs(rng.normal(0, 0.01)), 3)
            out[tid] = o
            continue
        else:
            continue
        out[tid] = o | dict(zip(("x_mm", "y_mm", "z_mm"), (round(float(a), 5) for a in v), strict=True))
    return out


def quick_session(
    path, st: R.Setup, tr: Truth, seed: int = 0, n: dict | None = None, rate: float | None = None
) -> Path:
    """不跑剛體模擬的合成 session（數秒內完成）：檔案格式與 `rehearse` 相同，成敗由轉折機率抽樣、
    伺服紀錄由解析頻率響應產生。供資料檢查的錯誤注入試驗與單元測試使用。"""
    d = R.write_session(
        path,
        st,
        seed,
        n,
        synthetic=True,
        date="2027-01-01",
        operator_code="SIM",
        instrument={"name": "synthetic", "uncertainty_mm": 2 * tr.sigma_inst},
        safety=dict.fromkeys(R.SAFETY_ITEMS, True),
        controller_version="quick",
        log_rate_hz=rate or st.spec.rate,
    )
    rate = rate or st.spec.rate
    rng = np.random.default_rng([seed, 6093])
    plan = list(csv.DictReader((d / "plan.csv").open(encoding="utf-8")))
    res = _light(d, st, tr, plan, seed, rate)
    _set_grip_force(st, plan, res)
    F50 = R.f_min_pred(st.grip_mass, tr.mu * tr.mu_ratio) / tr.gain
    half = (tr.opening_mm - st.width_mm) / 2
    w = 2 * np.pi * R.E2_F0 * np.asarray(R.E2_LINES, float)
    k = np.arange(1, len(w) + 1)
    ph, amp, H = -np.pi * k * (k - 1) / len(w), R.E2_VEL / w, R.servo_model(w, tr.wn, 1.0, tr.td)
    for p in plan:
        tid, x = p["trial_id"], R.parse_detail(p["detail"])
        if tid in res:
            continue
        o = {"trial_id": tid, "done": 1}
        hit = lambda z: int(rng.random() < 1 / (1 + np.exp(np.clip(-z, -50, 50))))  # noqa: E731
        if p["exp"] in ("E2", "E5"):
            q0 = np.asarray(x["q0"] if p["exp"] == "E2" else x["qa"])
            if p["exp"] == "E2":
                t = np.arange(int((x["periods"] + 1) / R.E2_F0 * rate)) / rate
                a = np.multiply.outer(t, w) + ph
                c, q = np.tile(q0, (len(t), 1)), np.tile(q0, (len(t), 1))
                j = int(x["joint"]) - 1
                c[:, j] += (amp * np.sin(a)).sum(1)
                q[:, j] += (amp * np.abs(H) * np.sin(a + np.angle(H))).sum(1)
                mk = np.ones(len(t))
            else:
                T = x["T_model"] / tr.speed_scale + tr.t_over + rng.normal(0, 2e-3)
                t = np.arange(int((T + 0.2) * rate)) / rate
                u = np.clip((t - 0.1) / T, 0, 1)[:, None]
                q = c = q0 + (np.asarray(x["qb"]) - q0) * (3 * u**2 - 2 * u**3)
                mk = ((t >= 0.1) & (t < 0.1 + T)).astype(float)
            o["log"] = f"logs/{tid}.csv.gz"
            buf = list(zip(t, q, np.gradient(q, t, axis=0), c, mk, strict=True))
            _write(st, tr, d / o["log"], buf, rng, drop=0.01, keep_edges=True)
        elif p["exp"] == "E3F":
            o |= {"value": p["F_cmd"], "success": hit((p["F_cmd"] / F50 - 1) / 0.03)}
        elif p["exp"] == "E4":
            e = np.asarray(tr.place_bias) + [0.25, 0.3] + rng.normal(0, 0.1, 2)
            T = x["T_moves"] / tr.speed_scale + x["n_moves"] * tr.t_over + 0.916 + rng.normal(0, 0.01)
            o |= {"x_mm": round(e[0], 3), "y_mm": round(e[1], 3), "value": round(T, 3), "success": 1}
        elif p["exp"] == "E6Y":
            o["success"] = hit((half - abs(float(p["level"]))) / 0.1)
        elif p["exp"] == "E6D":
            o["success"] = hit((162 - tr.td * 1e3 - float(p["level"])) / 12)
        res[tid] = o
    _save_trials(d, plan, res)
    return d


def _set_grip_force(st: R.Setup, plan: list, res: dict) -> None:
    """照協定由 E3M、E3C 的量測值換算每次 E3F 的命令力（寫入計畫列的 F_cmd）。"""
    v = lambda e: [(p, res[p["trial_id"]]["value"]) for p in plan if p["exp"] == e]  # noqa: E731
    mu = R.friction_from_incline([x for _, x in v("E3M")])["value"]
    g = R.force_gain([float(p["level"]) for p, _ in v("E3C")], [x for _, x in v("E3C")])["value"]
    for p in plan:
        if p["exp"] == "E3F":
            p["F_cmd"] = R.grip_command(float(p["level"]), st.grip_mass, mu, g)


def _save_trials(d: Path, plan: list, res: dict) -> None:
    with (d / "trials.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, R.TRIAL_COLS, lineterminator="\n")
        w.writeheader()
        w.writerows(res[p["trial_id"]] for p in plan)


# ---------------------------------------------------------------------- 統計層
_POOL: dict = {}


def _pose_pool(st: R.Setup, n: int = 1500) -> np.ndarray:
    """E1A 位姿母體的關節角（蒙地卡羅重抽用；每個行程只算一次 IK）。"""
    if st not in _POOL:
        ps = R.accuracy_poses(st, n, np.random.default_rng([1, 77]))
        _POOL[st] = np.array([p["q"] for p in ps])
    return _POOL[st]


def _tcp_points(st: R.Setup, tr: Truth | None) -> np.ndarray:
    """位姿母體的 TCP 位置 [mm]；tr=None 為名目 DH。"""
    key = (st, tr)
    if key not in _POOL:
        f = st.spec.model().fk if tr is None else (lambda q: tr.fk(st, q))
        _POOL[key] = np.array([(f(q) @ R.T_TCP)[:3, 3] for q in _pose_pool(st)]) * 1e3
    return _POOL[key]


def true_abs_rms(st: R.Setup, tr: Truth) -> float:
    """絕對精度的母體真值：1500 個位姿下名目 DH 與真實手臂的配準殘差 RMS [mm]。"""
    return R._rms(_tcp_points(st, None), _tcp_points(st, tr))


def draw_repeat(rng, sigma: float, cycles: int, poses: int = 5) -> dict:
    return R.repeatability([rng.normal(0, sigma, (cycles, 3)) for _ in range(poses)])


def draw_abs(rng, st: R.Setup, tr: Truth, poses: int, visits: int) -> dict:
    """由位姿母體抽 poses 個位姿，加上量測與重複誤差（visits 次平均）。"""
    k = rng.choice(len(_pose_pool(st)), poses, replace=False)
    s = np.sqrt((tr.sigma_ext**2 + tr.sigma_rep**2) / visits)
    return R.abs_accuracy(_tcp_points(st, None)[k], _tcp_points(st, tr)[k] + rng.normal(0, s, (poses, 3)))


def draw_servo(
    rng,
    wn: float,
    td: float,
    rate: float,
    reps: int,
    noise: float = 2e-5,
    zeta: float = 1.0,
    drop: float = 0.01,
) -> dict:
    """解析頻率響應＋編碼器雜訊、時間戳抖動與掉包（不經剛體模擬）；回傳 td、wn 的區間。"""
    w = 2 * np.pi * R.E2_F0 * np.asarray(R.E2_LINES, float)
    k = np.arange(1, len(w) + 1)
    ph, amp = -np.pi * k * (k - 1) / len(w), R.E2_VEL / w
    H = R.servo_model(w, wn, zeta, td)
    fits = []
    for _ in range(reps):
        t = np.arange(int(R.E2_PERIODS / R.E2_F0 * rate)) / rate
        t = t[rng.random(len(t)) > drop]
        a = np.multiply.outer(t, w) + ph  # 命令與實際為同一筆封包：真實時刻相同，抖動只影響時間戳
        u = (amp * np.sin(a)).sum(1)
        y = (amp * np.abs(H) * np.sin(a + np.angle(H))).sum(1) + rng.normal(0, noise, len(t))
        ts = t + rng.uniform(-0.05, 0.05, len(t)) / rate
        X = R.harmonic_fit(ts, np.column_stack([u, y]), w)
        fits.append(R.servo_fit(w, X[:, 1] / X[:, 0]))
    return {"td_ms": R.mean_ci([f["td"] * 1e3 for f in fits]), "wn": R.geo_ci([f["wn"] for f in fits])}


def draw_dose(rng, levels, reps: int, x50: float, width: float, sign: int = 1) -> dict:
    """每個水準 reps 次；成功機率 1/(1 + e^{−s(x − x₅₀)/w})，w＝轉折寬度（機率 27–73 % 的半寬）。"""
    x = np.repeat(np.asarray(levels, float), reps)
    p = 1 / (1 + np.exp(-sign * (x - x50) / width))
    return R.logistic50(x, (rng.random(len(x)) < p).astype(float))


def draw_kappa(
    rng, st: R.Setup, kappa: float, n: dict, width: float = 0.04, mu: float = 0.3, gain: float = 1.0
) -> dict:
    F50 = kappa * st.grip_mass * G / (2 * mu) / gain
    m = R.friction_from_incline(np.degrees(np.arctan(mu * (1 + rng.normal(0, 0.05, n["E3M"])))))
    cmd = np.repeat(R.E3C_FORCES, n["E3C_reps"])
    g = R.force_gain(cmd, cmd * gain * (1 + rng.normal(0, 0.03, len(cmd))))
    lv = [R.grip_command(x, st.grip_mass, m["value"], g["value"]) for x in R.E3F_RATIOS]
    f = draw_dose(rng, lv, n["E3F_reps"], F50, width * F50)
    if not np.isfinite(f["value"]):
        return R.est(np.nan, -np.inf, np.inf, f["n"])
    return R.grip_ratio(f, m, g, st.grip_mass)


def draw_jaw(rng, st: R.Setup, half: float, n: dict, width: float = 0.15, centre: float = 0.0) -> dict:
    w0 = R.jaw_margin(st)
    neg = draw_dose(rng, [-(w0 + d) for d in R.E6Y_STEPS], n["E6Y_reps"], centre - half, width, 1)
    pos = draw_dose(rng, [w0 + d for d in R.E6Y_STEPS], n["E6Y_reps"], centre + half, width, -1)
    if not (np.isfinite(neg["value"]) and np.isfinite(pos["value"])):
        return R.est(np.nan, -np.inf, np.inf, 0)
    return R.half_width(neg, pos)[0]


def draw_place(rng, n: int, bias=(0.0, 0.0), sigma: float = 0.16) -> dict:
    e = rng.normal(0, sigma, (n, 2)) + np.asarray(bias)
    return R.mean_ci(np.hypot(*e.T))


def draw_time(rng, T_model, beta: float, c: float, reps: int, sd: float = 0.01) -> dict:
    """每個條件的固定偏差與重複雜訊各 sd [s]。"""
    T = np.asarray(T_model, float)
    y = beta * T + c + rng.normal(0, sd, len(T))
    t = np.repeat(T, reps)
    return R.time_law(t, np.repeat(y, reps) + rng.normal(0, sd, len(t)), np.repeat(np.arange(len(T)), reps))[
        "beta"
    ]


__all__ = [
    "EXPECTED",
    "TRUTH_A",
    "TRUTH_B",
    "Truth",
    "Twin",
    "effective_servo",
    "quick_session",
    "rehearse",
    "run_delay",
    "run_grip",
    "run_move",
    "run_offset",
    "run_place",
    "run_servo",
    "true_abs_rms",
]
