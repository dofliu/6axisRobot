"""T206a Gymnasium 環境：有障礙物的取放（`SixAxisObstPlace-v0`）。

場景沿用 T204 `PlaceEnv`（手臂＋T005 平行夾爪＋工作台＋50 mm 方塊，yaw = 0；4 維動作 = TCP 線速度＋夾爪；
工具朝下姿態保持＋DLS → q_ref → 計算力矩內環；目標條件化 36 維觀測、分階段 max 獎勵、成功＝放好＋鬆爪退離）。
本環境把物件姿態固定（不用 T205 的 yaw 隨機/DR），以便把「避障」單獨拿出來量測。

障礙物（每回合重新取樣，`sample_obstacles`）：工作台上 1–3 個靜態方塊，兩類：
  * 立柱 post：截面半邊長 15–30 mm、高出台面 0.12–0.30 m（多數高於搬運高度 → 必須繞行）；
  * 矮牆 wall：厚 16 mm、半長 50–100 mm、高 0.05–0.10 m，方向約垂直於「物件→目標」連線（±20°；
    可從上方越過或從側面繞過）。
  放在物件→目標連線的走廊上：中心 c = p_obj + s(g − p_obj) + n·w，s ~ U(0.3, 0.7)、w ~ U(−0.06, 0.06)
  （n 為連線法向）。拒絕取樣條件：障礙物足印（旋轉矩形）到物件中心與目標中心的距離 ≥ r_keep（預設 0.085 m：
  張開的指外緣離 TCP 約 0.052 m ＋ 指寬餘裕 → 夾爪可垂直下降取放而不碰障礙物）、到台緣 ≥ 0、
  彼此中心距 ≥ 0.07 m。
  物件與目標相距 d_min = 0.20 m（T204 為 0.12 m）使走廊容得下障礙物。

觀測（64 維）＝ T204 36 維
  ＋ 每個障礙物槽 8 維 × 3：[存在旗標, c_x − p_tcp,x, c_y − p_tcp,y, z_top − p_tcp,z, a, b, cos 2ψ, sin 2ψ]
    （a ≥ b 為足印長/短半邊、ψ 為長邊方位；矩形具 π 對稱 → 用 2ψ；槽依沿連線投影 s 排序，空槽全 0）
  ＋ 間隙 4 維：d_min（手臂/夾爪/物件到障礙物最近距離，getClosestPoints，上限 D_OBS = 0.30 m）與
    單位向量 n̂（障礙物最近點 → 機器人最近點）。

碰撞（終止，−R_coll）：T203 的手臂碰地/碰台，另加「任何機器人連桿（含夾爪與指）或物件」與障礙物接觸。
避障塑形（hazard shaping）：r −= c_clear · max(0, 1 − d_min/d_safe)，d_safe = 0.03 m；
只在接近障礙物時給負獎勵（類 artificial potential field 的排斥位能，Khatib 1986），遠離時為 0，
故不改變遠處的最佳策略。

傳統基準 `PlannedPlacePolicy`：T204 腳本 FSM 的接近與搬運兩段改用 T110 規劃器
（`CollisionChecker` 保證式邊檢查＋k-nearest Informed RRT*＋捷徑＋逐段五次多項式 rest-to-rest 時間律），
經 `set_joint_target` 直接給 q_ref（同一個計算力矩內環執行），
其餘下降/閉合/抬升/放下/鬆爪/退離仍為笛卡兒比例控制。
搬運段把夾持中的方塊以 `attach` 併入手臂幾何。

課程學習（T206b 第四輪，Bengio et al. 2009 "Curriculum Learning"；Narvekar et al. 2020 JMLR 綜述）：
`CURRICULUM` 依序為 (0) 1 道矮牆、(1) 1 個任意障礙物（p_wall = 0.35）、(2) 1–3 個（＝標準分佈）。
`set_stage(k)` 只改變障礙物取樣的 (n_obstacles, p_wall)，觀測/動作/獎勵不變 → 同一策略網路可沿課程接續訓練；
升級規則在 `rltrain.train(curriculum=...)`（階段評估集成功率 ≥ 門檻，或時間到強制升級）。
"""

from __future__ import annotations

import time

import gymnasium as gym
import numpy as np
import pybullet as pb
from gymnasium import spaces

from .planning import Box, CollisionChecker, RRTStar, goal_configs, shortcut, time_path
from .rlenv import pose
from .rlpick import TABLE_C, TABLE_HALF, TABLE_TOP, tcp_pose
from .rlplace import PlaceEnv, ScriptedPlacePolicy

N_OBS = 3
OBS_SLOT = 8
D_OBS = 0.30  # 間隙觀測上限 [m]
# 課程階段（T206b 第四輪）：(n_obstacles 範圍, p_wall)；最後一階＝標準分佈
CURRICULUM = (
    {"n_obstacles": (1, 1), "p_wall": 1.0},
    {"n_obstacles": (1, 1), "p_wall": 0.35},
    {"n_obstacles": (1, 3), "p_wall": 0.35},
)
TABLE_BOX = Box((float(TABLE_C[0]), float(TABLE_C[1]), TABLE_TOP / 2),
                (float(TABLE_HALF[0]), float(TABLE_HALF[1]), TABLE_TOP / 2), "table")


def rect_distance(p_xy, box: Box) -> float:
    """點到（繞 z 轉 yaw 的）矩形足印的距離（內部為 0）。"""
    c, s = np.cos(box.yaw), np.sin(box.yaw)
    d = np.asarray(p_xy, float) - np.asarray(box.center[:2])
    loc = np.array([c * d[0] + s * d[1], -s * d[0] + c * d[1]])
    return float(np.linalg.norm(np.maximum(np.abs(loc) - np.asarray(box.half[:2]), 0.0)))


def footprint_corners(box: Box) -> np.ndarray:
    c, s = np.cos(box.yaw), np.sin(box.yaw)
    R = np.array([[c, -s], [s, c]])
    loc = np.array([[sx * box.half[0], sy * box.half[1]] for sx in (-1, 1) for sy in (-1, 1)])
    return loc @ R.T + np.asarray(box.center[:2])


def sample_obstacles(rng, obj_xy, goal_xy, n_range=(1, 3), p_wall: float = 0.35, r_keep: float = 0.085,
                     max_tries: int = 200) -> list[Box]:
    """在物件→目標走廊上取樣 1–3 個立柱/矮牆（見模組說明）；回傳世界座標 Box（底面在台面）。"""
    obj_xy, goal_xy = np.asarray(obj_xy, float), np.asarray(goal_xy, float)
    u = goal_xy - obj_xy
    L = float(np.linalg.norm(u))
    u = u / max(L, 1e-9)
    nrm = np.array([-u[1], u[0]])
    ang = float(np.arctan2(u[1], u[0]))
    n = int(rng.integers(n_range[0], n_range[1] + 1))
    out: list[Box] = []
    for k in range(n):
        for _ in range(max_tries):
            wall = bool(rng.random() < p_wall)
            c = obj_xy + rng.uniform(0.3, 0.7) * L * u + rng.uniform(-0.06, 0.06) * nrm
            if wall:
                half = (0.008, float(rng.uniform(0.05, 0.10)))
                h = float(rng.uniform(0.05, 0.10))
                yaw = ang + float(rng.uniform(-np.deg2rad(20), np.deg2rad(20)))
            else:
                half = tuple(float(x) for x in rng.uniform(0.015, 0.030, 2))
                h = float(rng.uniform(0.12, 0.30))
                yaw = float(rng.uniform(-np.pi / 2, np.pi / 2))
            b = Box((float(c[0]), float(c[1]), TABLE_TOP + h / 2), (half[0], half[1], h / 2),
                    f"{'wall' if wall else 'post'}{k}", yaw)
            cor = footprint_corners(b)
            on_table = bool(np.all(np.abs(cor - TABLE_C) <= TABLE_HALF))
            keep = min(rect_distance(obj_xy, b), rect_distance(goal_xy, b)) >= r_keep
            apart = all(np.linalg.norm(np.asarray(b.center[:2]) - o.center[:2]) >= 0.07 for o in out)
            if on_table and keep and apart:
                out.append(b)
                break
    return out


class ObstPlaceEnv(PlaceEnv):
    def __init__(self, max_steps: int = 200, d_min: float = 0.20, n_obstacles=(1, 3), p_wall: float = 0.35,
                 r_keep: float = 0.085, c_clear: float = 0.5, d_safe: float = 0.03, q0_clear: float = 0.05,
                 **kw):
        super().__init__(max_steps=max_steps, d_min=d_min, **kw)
        self.n_obstacles, self.p_wall, self.r_keep = tuple(n_obstacles), p_wall, r_keep
        self.c_clear, self.d_safe, self.q0_clear = c_clear, d_safe, q0_clear
        self.observation_space = spaces.Box(-10.0, 10.0, (36 + N_OBS * OBS_SLOT + 4,), np.float32)
        self.obstacles: list[Box] = []
        self.obs_ids: list[int] = []
        self.slot: list[int] = []
        self.last_clear = D_OBS
        self._q_target = None
        # 示範用動作空間內的避障 FSM（T206b）：PlannedPlacePolicy 走關節目標，動作標籤與執行不一致
        self.demo_policy = ViaPointPlacePolicy

    # ------------------------------------------------------------ 課程
    def set_stage(self, k: int, stages=CURRICULUM):
        """切換課程階段 k（只改障礙物取樣分佈；下一次 reset 生效）。"""
        st = stages[int(k)]
        self.stage = int(k)
        self.n_obstacles, self.p_wall = tuple(st["n_obstacles"]), float(st["p_wall"])

    # ------------------------------------------------------------ 障礙物
    def set_obstacles(self, boxes: list[Box]):
        for b in self.obs_ids:
            pb.removeBody(b, physicsClientId=self.cid)
        self.obstacles, self.obs_ids = list(boxes), []
        for b in self.obstacles:
            col = pb.createCollisionShape(pb.GEOM_BOX, halfExtents=list(b.half), physicsClientId=self.cid)
            rgba = [0.85, 0.55, 0.15, 1] if b.name.startswith("post") else [0.25, 0.45, 0.85, 1]
            vis = pb.createVisualShape(pb.GEOM_BOX, halfExtents=list(b.half), rgbaColor=rgba,
                                       physicsClientId=self.cid)
            bid = pb.createMultiBody(0, col, vis, list(b.center), b.quat, physicsClientId=self.cid)
            pb.changeDynamics(bid, -1, lateralFriction=0.5, physicsClientId=self.cid)
            self.obs_ids.append(bid)
        # 觀測槽順序：沿物件→目標連線的投影
        if not self.obstacles:
            self.slot = []
            return
        u = self.goal[:2] - self.obj_xy0
        proj = [float(np.dot(np.asarray(b.center[:2]) - self.obj_xy0, u)) for b in self.obstacles]
        order = np.argsort(proj)
        self.slot = [int(i) for i in order]

    def clearance(self):
        """機器人（手臂連桿 1–6、夾爪、指）與物件到障礙物的最近距離與方向（障礙物 → 機器人）。"""
        best, nvec = D_OBS, np.zeros(3)
        for bid in self.obs_ids:
            for body in (self.body, self.obj):
                for c in pb.getClosestPoints(body, bid, D_OBS, physicsClientId=self.cid):
                    if body == self.body and c[3] < 1:
                        continue
                    if c[8] < best:
                        best = float(c[8])
                        v = np.array(c[5]) - np.array(c[6])
                        nv = np.linalg.norm(v)
                        nvec = v / nv if nv > 1e-9 else np.array(c[7])
        return best, nvec

    def arm_clearance(self) -> float:
        """手臂（連桿 1–6＋夾爪）到障礙物的最近距離（不含物件）。"""
        d = D_OBS
        for bid in self.obs_ids:
            for c in pb.getClosestPoints(self.body, bid, D_OBS, physicsClientId=self.cid):
                if c[3] >= 1:
                    d = min(d, float(c[8]))
        return d

    def obstacle_contact(self) -> bool:
        for bid in self.obs_ids:
            if pb.getContactPoints(self.body, bid, physicsClientId=self.cid):
                return True
            if pb.getContactPoints(self.obj, bid, physicsClientId=self.cid):
                return True
        return False

    def _collision(self) -> bool:
        return bool(super()._collision() or self.obstacle_contact())

    def _obs(self, m):
        o = super()._obs(m)
        slots = np.zeros((N_OBS, OBS_SLOT))
        for j, i in enumerate(self.slot[:N_OBS]):
            b = self.obstacles[i]
            a, bb, psi = b.half[0], b.half[1], b.yaw
            if bb > a:
                a, bb, psi = bb, a, psi + np.pi / 2
            top = b.center[2] + b.half[2]
            slots[j] = [1.0, b.center[0] - m["p"][0], b.center[1] - m["p"][1], top - m["p"][2], a, bb,
                        np.cos(2 * psi), np.sin(2 * psi)]
        d, nv = self.clearance()
        self.last_clear = d
        extra = np.concatenate([slots.ravel(), [d], nv])
        return np.concatenate([o, np.clip(extra, -10, 10).astype(np.float32)])

    # ------------------------------------------------------------ 關節目標（規劃基準用）
    def set_joint_target(self, q):
        """下一步以 q 作為 q_ref（忽略動作的線速度部分；夾爪仍由 a[3] 決定）；None 恢復 TCP 速度模式。"""
        self._q_target = None if q is None else np.asarray(q, float)

    def joint_cmd(self, v) -> np.ndarray:
        if self._q_target is not None:
            return (self._q_target - self.q_ref) / self.dt_c
        return super().joint_cmd(v)

    # ------------------------------------------------------------ Gym API
    def reset(self, *, seed=None, options=None):
        options = dict(options or {})
        gym.Env.reset(self, seed=seed)
        if "obj_xy" not in options:
            options["obj_xy"] = self.sample_obj()
        if "goal_xy" not in options:
            options["goal_xy"] = self.sample_goal(options["obj_xy"])
        self._q_target = None
        # 先清除舊障礙物再呼叫 PlaceEnv.reset（物件重建、q0 取樣）；障礙物取樣用同一亂數流 → 決定性
        self.set_obstacles([])
        obs, info = super().reset(seed=None, options=options)
        if "obstacles" in options:
            self.set_obstacles(list(options["obstacles"]))
        else:
            # 拒絕取樣：起始姿態的手臂離障礙物 ≥ q0_clear（避免一開場就碰撞/無解）
            for _ in range(50):
                boxes = sample_obstacles(self.np_random, self.obj_xy0, self.goal[:2], self.n_obstacles,
                                         self.p_wall, self.r_keep)
                self.set_obstacles(boxes)
                if self.arm_clearance() >= self.q0_clear:
                    break
        obs = self._obs(self.last)
        info.update({"obstacles": list(self.obstacles), "clearance": self.last_clear})
        return obs, info

    def step(self, action):
        obs, r, terminated, truncated, info = super().step(action)
        d = self.last_clear
        r -= self.c_clear * max(0.0, 1.0 - d / self.d_safe)
        info["clearance"] = d
        info["obstacle_hit"] = bool(info["collision"] and self.obstacle_contact())
        return obs, float(r), terminated, truncated, info

    def render(self):
        if self.render_mode != "rgb_array":
            return None
        return self.pbr.render(target=(0.47, 0.0, 0.22), distance=1.35, yaw=60, pitch=-30,
                               size=self.render_size, supersample=1)


# ---------------------------------------------------------------- 傳統基準：規劃＋腳本
class PlannedPlacePolicy(ScriptedPlacePolicy):
    """T204 FSM，其中 APPROACH 與 CARRY 由 T110 規劃器產生無碰撞關節路徑：
    PLAN_APP → (執行) → DESCEND → CLOSE → LIFT → PLAN_CARRY（attach 物件）→ (執行) → LOWER → OPEN → RETREAT。
    規劃起點用目前 q_ref（即內環的參考），碰撞模型 = 工作台＋障礙物（＋接近段的物件），安全餘裕 m_obs。
    若直線關節邊已可證明無碰撞（edge_free）就不跑 RRT*。規劃失敗 → 退回純笛卡兒（T204 行為）並記錄。
    noise > 0 只加在笛卡兒段（供示範收集）。
    RRT* 以迭代數 max_iter 為上限（plan_time 只是安全上限，正常不會觸發）
    → 結果與 CPU 速度無關、可逐回合重現。"""

    def __init__(self, env: ObstPlaceEnv, m_obs: float = 0.015, plan_time: float = 30.0, max_iter: int = 120,
                 vel_frac: float = 0.5, qdd_max: float = 4.0, dz_wall: float = 0.03, n_retry: int = 3,
                 m_desc: float = 0.005, **kw):
        kw.setdefault("h_carry", 0.08)
        super().__init__(env, **kw)
        self.m_obs, self.plan_time, self.max_iter = m_obs, plan_time, max_iter
        self.vel_frac, self.qdd_max = vel_frac, qdd_max
        self.h_carry0, self.dz_wall, self.n_retry, self.m_desc = self.h_carry, dz_wall, n_retry, m_desc
        self.cc = None
        self.stats: dict = {}

    def reset(self):
        super().reset()
        self.phase = "plan_app"
        self.traj, self.ti = None, 0
        self.carry_planned = False
        if self.cc is not None:
            self.cc.close()
        e = self.env
        self.cc = CollisionChecker([TABLE_BOX, *e.obstacles], m_obs=self.m_obs)
        # 搬運高度：教導點慣例「越過矮牆的安全高度」——物件底面高於最高矮牆頂 dz_wall
        # （立柱太高，交給規劃器繞行）
        walls = [b.center[2] + b.half[2] for b in e.obstacles if b.name.startswith("wall")]
        half_z = e.part.size[2] / 2
        self.h_carry = self.h_carry0
        if walls:
            self.h_carry = max(self.h_carry0, max(walls) + self.dz_wall + half_z - e.z_obj0)
        self.stats = {"t_plan": 0.0, "n_plan": 0, "n_rrt": 0, "plan_fail": 0, "path_len": 0.0,
                      "n_goal_drop": 0}

    def close(self):
        if self.cc is not None:
            self.cc.close()
            self.cc = None

    def _plan(self, p_tcp_goal, p_tcp_next=None) -> list | None:
        """規劃 q_ref → 「TCP 在 p_tcp_goal、工具朝下」的任一 IK 解。p_tcp_next 給定時（接著的垂直下降點），
        優先保留「從該解到下降點同分支 IK 解的關節直線也可證明無碰撞」的目標解（笛卡兒短直線 ≈ 關節直線，
        剩餘偏差由安全餘裕 m_obs 吸收），避免下降時腕部掃到鄰近立柱。"""
        e, cc = self.env, self.cc
        t0 = time.perf_counter()
        q0 = e.q_ref.copy()
        T = tcp_pose(p_tcp_goal)
        goals = goal_configs(cc, T, q0)
        if p_tcp_next is not None and goals:
            ok = []
            mov = list(cc.movable)
            cc.set_movable([])  # 下降段只檢查對障礙物/台面（接近段的物件本來就要被夾爪包住）
            m_obs, cc.m_obs = cc.m_obs, self.m_desc  # 下降段速度低、路徑短：用較小餘裕
            for g in goals:
                sol = cc.r.ik(tcp_pose(p_tcp_next), g)
                if sol and np.linalg.norm(sol[0] - g) < 0.5 and cc.edge_free(g, sol[0]):
                    ok.append(g)
            cc.set_movable(mov)
            cc.m_obs = m_obs
            self.stats["n_goal_drop"] = self.stats.get("n_goal_drop", 0) + len(goals) - len(ok)
            goals = ok or goals
        path = None
        if goals and cc.in_bounds(q0) and cc.free(q0):
            goals.sort(key=lambda g: float(np.linalg.norm(g - q0)))
            if cc.edge_free(q0, goals[0]):
                path = [q0, goals[0]]
            else:
                for j in range(self.n_retry):  # RRT* 為機率完備：失敗則換種子重試
                    res = RRTStar(cc, seed=int(e.k) + 7 + 101 * j).plan(q0, goals, max_iter=self.max_iter,
                                                                        time_limit=self.plan_time)
                    self.stats["n_rrt"] += 1
                    if res.success:
                        path = shortcut(cc, res.path, iters=100, seed=0)
                        break
        self.stats["t_plan"] += time.perf_counter() - t0
        self.stats["n_plan"] += 1
        if path is None:
            self.stats["plan_fail"] += 1
            return None
        self.stats["path_len"] += float(np.sum(np.linalg.norm(np.diff(np.array(path), axis=0), axis=1)))
        _, smp = time_path(e.robot, path, vel_frac=self.vel_frac, qdd_max=self.qdd_max, dt=e.dt_c)
        q = np.asarray(smp.q)
        return [q[i] for i in range(1, len(q))] + [np.asarray(path[-1], float)]

    def _follow(self, grip: float):
        e = self.env
        if self.ti < len(self.traj):
            e.set_joint_target(self.traj[self.ti])
            self.ti += 1
            return np.array([0.0, 0.0, 0.0, grip]), False
        e.set_joint_target(None)
        return None, True

    def __call__(self, obs):
        e = self.env
        m = e.last
        if self.phase == "plan_app":
            cube = Box(tuple(float(x) for x in m["po"]), tuple(s / 2 for s in e.part.size), "cube")
            self.cc.set_movable([cube])
            self.traj, self.ti = self._plan(m["po"] + [0, 0, self.z_app], m["po"] + [0, 0, 0.02]), 0
            self.cc.set_movable([])
            self.phase = "exec_app" if self.traj is not None else "approach"
        if self.phase == "exec_app":
            a, done = self._follow(-1.0)
            if not done:
                return a
            self.phase = "approach"
        if self.phase == "plan_carry":
            off = m["p"] - m["po"]  # TCP 相對物件（世界座標）
            T_to = np.eye(4)
            T_to[:3, 3] = m["R"].T @ (m["po"] - m["p"])  # 物件在 TCP 座標中的位置（attach 用）
            self.cc.attach(tuple(s / 2 for s in e.part.size), T_to)
            g = e.goal
            self.off = off
            p_up = np.array([*(g[:2] + off[:2]), e.z_obj0 + self.h_carry])
            p_dn = np.array([*(g[:2] + off[:2]), e.z_obj0 + 0.02 + off[2]])  # 物件底面離台面 2 cm（> m_obs）
            self.traj, self.ti = self._plan(p_up, p_dn), 0
            self.cc.detach()
            self.phase = "exec_carry" if self.traj is not None else "carry"
        if self.phase == "exec_carry":
            a, done = self._follow(1.0)
            if not done:
                return a
            self.phase = "carry"
        a = super().__call__(obs)
        if self.phase == "carry" and not self.carry_planned:
            # 父類別 LIFT 完成剛進入 CARRY：插入規劃段（每回合一次）
            self.carry_planned = True
            self.phase = "plan_carry"
            return self.__call__(obs)
        return a


class RandomObstPolicy:
    def __init__(self, env: ObstPlaceEnv, seed: int = 0):
        self.env, self.rng = env, np.random.default_rng(seed)

    def reset(self):
        pass

    def __call__(self, obs):
        return self.rng.uniform(-1, 1, 4)


def run_obst_episode(env: ObstPlaceEnv, policy, seed: int, record: bool = False, frames: bool = False,
                     options: dict | None = None, frame_every: int = 1):
    """T204 `run_place_episode` 指標＋避障指標：最小間隙 clear_min、是否碰障礙物、
    能耗 ∫|τ·q̇|dt（取各控制週期最後子步的 τ、q̇ 近似）、規劃統計（若策略有 stats）。"""
    from .rlplace import run_place_episode

    clear, energy = [], [0.0]
    hit = [False]
    orig_step = env.step

    def step(a):
        out = orig_step(a)
        info = out[4]
        clear.append(info["clearance"])
        hit[0] = hit[0] or info["obstacle_hit"]
        _, qd = env.pbr.get_state()
        energy[0] += float(np.abs(np.asarray(info["tau"]) @ qd)) * env.dt_c
        return out

    env.step = step
    try:
        out = run_place_episode(env, policy, seed, record=record, frames=frames, options=options,
                                frame_every=frame_every)
    finally:
        env.step = orig_step
    out.update({"clear_min": float(min(clear)) if clear else D_OBS, "obstacle_hit": hit[0],
                "energy": energy[0], "n_obstacles": len(env.obstacles),
                "kinds": [b.name[:4] for b in env.obstacles]})
    st = getattr(policy, "stats", None)
    if st:
        out["plan"] = dict(st)
    return out


# ---------------------------------------------------------------- T206b：動作空間內的避障示範策略
def visibility_path(p0_xy, p1_xy, boxes: list[Box], r: float, eps: float = 0.004) -> list[np.ndarray]:
    """2D 可視圖最短路徑（Lozano-Pérez & Wesley 1979）：障礙物足印外擴 r（Minkowski 和以外擴矩形近似，
    頂點再外推 eps），節點＝起點、終點、外擴矩形 4 角；邊＝線段不穿過任何外擴矩形（以 5 mm 取樣、
    rect_distance ≥ r − 1 mm 判定）；Dijkstra。起訖點離障礙物 < r 時該障礙物外擴量縮小到起訖點距離 − 2 mm。
    回傳不含起點、含終點的路徑點；無解時退回直線 [p1]。"""
    p0, p1 = np.asarray(p0_xy, float), np.asarray(p1_xy, float)
    if not boxes:
        return [p1]
    # 起訖點離某障礙物 < r 時，該障礙物的外擴量縮為 min(r, 起訖點距離) − 2 mm（仍繞行，只是餘裕較小）
    rs = [max(min(r, rect_distance(p0, b), rect_distance(p1, b)) - 0.002, 0.0) for b in boxes]
    nodes = [p0, p1]
    for b, rb in zip(boxes, rs, strict=True):
        grown = Box(b.center, (b.half[0] + rb + eps, b.half[1] + rb + eps, b.half[2]), b.name, b.yaw)
        nodes.extend(footprint_corners(grown))

    def free(i, j):
        a, c = nodes[i], nodes[j]
        n = max(int(np.linalg.norm(c - a) / 0.005), 1)
        for b, rb in zip(boxes, rs, strict=True):
            for t in np.linspace(0.0, 1.0, n + 1):
                if rect_distance(a + t * (c - a), b) < rb - 1e-3:
                    return False
        return True

    N = len(nodes)
    dist = np.full(N, np.inf)
    prev = [-1] * N
    dist[0] = 0.0
    done = np.zeros(N, bool)
    for _ in range(N):
        i = int(np.argmin(np.where(done, np.inf, dist)))
        if not np.isfinite(dist[i]) or i == 1:
            break
        done[i] = True
        for j in range(N):
            if not done[j]:
                d = dist[i] + float(np.linalg.norm(nodes[j] - nodes[i]))
                if d < dist[j] and free(i, j):
                    dist[j], prev[j] = d, i
    if not np.isfinite(dist[1]):
        return [p1]
    out, i = [], 1
    while i != 0:
        out.append(nodes[i])
        i = prev[i]
    return out[::-1]


class ViaPointPlacePolicy(ScriptedPlacePolicy):
    """T206b 示範／基準：在 RL 的 4 維 TCP 速度動作空間內避障的取放 FSM（與 RL 同一動作介面，
    示範轉移 (o, a, r, o′) 的動作標籤與實際執行一致）。
    APPROACH 與 CARRY 兩段改為「先升到安全高度 → 沿可視圖路徑（繞立柱）水平移動 → 到目標上方」：
      安全高度 z_safe：越過所有矮牆（牆頂 + dz_wall，搬運段以物件底面計），且不低於 T204 的 z_app／h_carry；
      立柱足印外擴 r_app（張開指外緣 ≈ 52 mm＋餘裕）／r_carry（再加物件半對角線）。
    其餘段（DESCEND/CLOSE/LIFT/LOWER/OPEN/RETREAT）同 T204。"""

    def __init__(self, env: ObstPlaceEnv, r_app: float = 0.08, r_carry: float = 0.09, dz_wall: float = 0.035,
                 tol_via: float = 0.02, **kw):
        kw.setdefault("h_carry", 0.08)
        super().__init__(env, **kw)
        self.r_app, self.r_carry, self.dz_wall, self.tol_via = r_app, r_carry, dz_wall, tol_via
        self.h_carry0 = self.h_carry

    def reset(self):
        super().reset()
        e = self.env
        walls = [b.center[2] + b.half[2] for b in e.obstacles if b.name.startswith("wall")]
        self.posts = [b for b in e.obstacles if b.name.startswith("post")]
        half_z = e.part.size[2] / 2
        self.h_carry = self.h_carry0
        self.z_app_abs = e.z_obj0 + self.z_app
        if walls:
            self.h_carry = max(self.h_carry0, max(walls) + self.dz_wall + half_z - e.z_obj0)
            self.z_app_abs = max(self.z_app_abs, max(walls) + self.dz_wall + 0.03)
        self.via, self.via_phase = [], None

    def _vias(self, p, tgt, r):
        z = tgt[2]
        pts = [np.array([*p[:2], max(p[2], z)])]
        pts += [np.array([*xy, z]) for xy in visibility_path(p[:2], tgt[:2], self.posts, r)]
        return pts

    def _p_action(self, tgt, p, grip):
        e = self.env
        v = self.kp * (tgt - p)
        n = np.linalg.norm(v)
        if n > e.v_max:
            v *= e.v_max / n
        a = np.clip(v / e.v_max, -1, 1)
        if self.noise > 0:
            a = np.clip(a + self.rng.normal(0.0, self.noise, 3), -1, 1)
        return np.array([*a, grip])

    def __call__(self, obs):
        e = self.env
        m = e.last
        p = m["p"]
        if self.phase in ("approach", "carry") and self.via_phase != self.phase:
            self.via_phase = self.phase
            if self.phase == "approach":
                tgt = np.array([*m["po"][:2], self.z_app_abs])
                self.via = self._vias(p, tgt, self.r_app)
            else:
                g = e.goal
                tgt = np.array([*(g[:2] + self.off[:2]), e.z_obj0 + self.h_carry])
                self.via = self._vias(p, tgt, self.r_carry)
            self.via = self.via[:-1]  # 最後一點交給父類別（同一目標，含原本的到達判據）
        if self.phase in ("approach", "carry") and self.via:
            grip = -1.0 if self.phase == "approach" else 1.0
            if np.linalg.norm(self.via[0] - p) < self.tol_via:
                self.via.pop(0)
            if self.via:
                return self._p_action(self.via[0], p, grip)
        return super().__call__(obs)


gym.register(id="SixAxisObstPlace-v0", entry_point="sixaxis.rlobst:ObstPlaceEnv", max_episode_steps=None)

__all__ = ["CURRICULUM", "D_OBS", "N_OBS", "ObstPlaceEnv", "PlannedPlacePolicy", "RandomObstPolicy",
           "TABLE_BOX", "ViaPointPlacePolicy", "footprint_corners", "pose", "rect_distance",
           "run_obst_episode", "sample_obstacles", "visibility_path"]
