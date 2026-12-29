"""F010 關節速度稽核：在既有 RL 環境的回合中，逐 2 ms 物理子步量測關節速度並與模型上限比較。

背景：Phase 3 的環境只限制 TCP 速度指令（|v| ≤ v_max 或 |u| ≤ ω_max）與關節力矩（|τ| ≤ τ_max），
沒有限制「實際」關節速度；T207 的比較只報告力矩使用率。`RobotParams.qd_max` ＝ 每軸 180 deg/s，
與 Universal Robots 的 UR5 技術規格表相同（Base…Wrist 3 的 Maximum speed 皆為 ±180°/Sec.）。
實機上這是安全功能（UR 使用手冊 SF4 Joint Speed Limit：超過任何設定上限前即啟動 robot stop，
容許差 1.15 °/s）→ 本稽核的主要判定「任一子步任一關節 |q̇_i| > q̇_max,i 即視為該回合失敗」對應「機器人停止」。

量測（只讀，不改變回合；測試逐位元比對）：
* `SpeedMeter` 掛在環境既有的 `substep_cb`（每次 stepSimulation 之後呼叫），記錄 q̇、接觸與力矩飽和；
  不呼叫任何會改變模擬狀態的函式。原本的 `substep_cb` 會繼續被呼叫。
* 事件＝max_i |q̇_i|/q̇_max,i > 1 的連續子步區間。每個事件記錄起點時間、關節、峰值、長度、
  起點前 T_W = 1/ω_n（內環臨界阻尼時間常數；ω_n = 25 rad/s → 40 ms）窗內出現過的接觸與是否力矩飽和、
  該控制步的參考速度 |u_ref| = |Δq_ref|/Δt 與當時的回合階段。
  取 1/ω_n：誤差動態 ë + 2ω_n ė + ω_n² e = d(t) 對脈衝的速度響應 ė(t) = d₀(1 − ω_n t)e^{−ω_n t}
  在 t = 1/ω_n 過零，更早的接觸衝量對目前速度已沒有同向貢獻。
* 夾爪：每個事件記錄距上一次夾爪指令改變的時間；每次閉合記錄當下物件在工具座標的偏移（y ＝ 指閉合方向）、
  閉合後 100 ms 內的關節速度峰值與手指速度峰值。
* `longest_ms[α]`：超過 α·q̇_max 的最長連續時間，供門檻／持續時間的敏感度分析（不需重跑）。

接觸分類（法向力 > 0 的接觸點）：LINK_ENV 手臂連桿 1–6 對環境（地面／工作台／障礙物）、
TOOL_ENV 夾爪（掌體、指）對環境、TOOL_OBJ 夾爪對物件、OBJ_ENV 夾爪接觸物件的同時物件也接觸環境。

機制假說（評估前寫下；F010 的結果：只解釋關節 4、5 的超限，不是主因）：
手指馬達只有力上限、沒有速度上限，實際以約 4 m/s 撞上物件（T601b1；URDF 標稱 0.15 m/s
未被 PyBullet 強制）。物件偏離兩指中線 y_off 時只有一指先接觸，衝量 J 經力臂 r（TCP 到腕軸）使腕部關節得到
Δq̇ ≈ J r / I；對中時兩指同時接觸、淨衝量 ≈ 0。`limit_finger_speed` 只改手指速度上限，作為反事實檢驗。
"""

from __future__ import annotations

import numpy as np
import pybullet as pb

from .compare import mcnemar_exact, paired_stats
from .pbsim import FLANGE
from .stats import paired_diff_ci, wilson

LINK_ENV, TOOL_ENV, TOOL_OBJ, OBJ_ENV = 1, 2, 4, 8
MASK_NAMES = {LINK_ENV: "link-env", TOOL_ENV: "tool-env", TOOL_OBJ: "tool-obj", OBJ_ENV: "obj-env"}
ALPHAS = (1.0, 1.05, 1.1, 1.25, 1.5, 2.0)  # 門檻倍率（×q̇_max），供敏感度分析
V_FINGER = 0.15  # 夾爪 URDF 的指速度標稱上限 [m/s]（robots/ur5_gripper.urdf；PyBullet 不強制）
CLOSE_WIN = 0.10  # 閉合指令後歸為「閉合撞擊」的時間窗 [s]


def runs(mask) -> list[tuple[int, int]]:
    """布林序列中 True 的連續區間 [(起點, 終點＋1), …]。"""
    m = np.concatenate([[False], np.asarray(mask, bool), [False]])
    d = np.flatnonzero(m[1:] != m[:-1])
    return [(int(a), int(b)) for a, b in zip(d[::2], d[1::2], strict=True)]


def limit_finger_speed(env, v_max: float = V_FINGER):
    """反事實：手指位置馬達加上速度上限（力上限、增益、目標不變）。回傳還原函式。"""
    g = env.g

    def command(target, force):
        for lk in g.fingers:
            pb.setJointMotorControl2(g.id, lk, pb.POSITION_CONTROL, targetPosition=target, targetVelocity=0.0,
                                     force=force, positionGain=0.2, velocityGain=1.0, maxVelocity=v_max,
                                     physicsClientId=g.cid)

    g.command = command

    def undo():
        del g.command

    return undo


def add_wrist_inertia(env, inertia: float = 0.1) -> None:
    """探索試驗：連桿 6 加一片薄圓盤（繞工具軸 inertia、橫向各 inertia/2 [kg·m²]，不加質量）。

    原模型只有連桿慣量，關節 6 約 5e-4 kg·m²；實機還有馬達轉子經減速比 N 反射的 N²J_m。
    參考值 0.1：MuJoCo Menagerie 的 UR5e 模型每軸 armature。橫向 inertia/2 是剛體三角不等式的
    下限（PyBullet 逆動力學會檢查），因此關節 4、5 也會增加；是近似而非逐軸 armature。
    內環的逆動力學用同一個模型；其樹在第一次使用時建立並快取，必須在環境第一次 step 之前呼叫。"""
    lk = env.pbr.joints[5]
    d = pb.getDynamicsInfo(env.body, lk, physicsClientId=env.cid)[2]  # 慣性主軸＝連桿座標軸，關節軸 z
    diag = [d[0] + inertia / 2, d[1] + inertia / 2, d[2] + inertia]
    pb.changeDynamics(env.body, lk, localInertiaDiagonal=diag, physicsClientId=env.cid)


class SpeedMeter:
    """逐子步記錄關節速度與接觸（只讀）。用法：attach() → 執行回合 → summary(row) → detach()。"""

    def __init__(self, env):
        self.env = env
        self.dt = float(env.dt)
        self.lim = np.asarray(env.robot.qd_max, float)
        self._step0 = self._cb0 = None

    # ---------------------------------------------------------------- hook
    def attach(self):
        env = self.env
        self._step0, self._cb0 = env.step, env.substep_cb
        self.reset()

        def cb(*a):
            self._sample()
            if self._cb0 is not None:
                self._cb0(*a)

        def step(action):
            q_ref0 = env.q_ref.copy()
            last = getattr(env, "last", {})
            grasped0 = bool(last.get("grasped", False))
            grip0 = getattr(env, "grip_cmd", 0.0)
            out = self._step0(action)
            grip1 = getattr(env, "grip_cmd", 0.0)
            if grip1 != grip0:
                off = last["R"].T @ (last["po"] - last["p"])
                i = len(self.ref) * env.n_sub
                self.grip.append((i, grip1 > 0, 1e3 * float(off[0]), 1e3 * float(off[1])))
            self.ref.append((env.q_ref - q_ref0) / env.dt_c)
            self.sat.append(float(out[4]["tau_ratio"]) >= 1.0 - 1e-9)
            self.grasp.append(grasped0)
            return out

        env.substep_cb, env.step = cb, step
        return self

    def detach(self):
        self.env.step, self.env.substep_cb = self._step0, self._cb0

    def reset(self):
        self.qd, self.q, self.mask = [], [], []  # 逐子步
        self.ref, self.sat, self.grasp = [], [], []  # 逐控制步
        self.finger = []  # 逐子步：手指速度 [m/s]
        self.grip = []  # 夾爪指令改變：(子步, 閉合?, 物件偏移 x, y [mm]（工具座標）)

    def _sample(self):
        q, qd = self.env.pbr.get_state()
        self.q.append(q)
        self.qd.append(qd)
        self.mask.append(self.contacts())
        if hasattr(self.env, "g"):
            js = pb.getJointStates(self.env.body, self.env.g.fingers, physicsClientId=self.env.cid)
            self.finger.append(max(abs(js[0][1]), abs(js[1][1])))

    def contacts(self) -> int:
        env = self.env
        obj = getattr(env, "obj", None)
        m, touch = 0, False
        for c in pb.getContactPoints(env.body, physicsClientId=env.cid):
            if c[9] <= 0.0:
                continue
            a_is_arm = c[1] == env.body
            lk, other = (c[3], c[2]) if a_is_arm else (c[4], c[1])
            if other == env.body:
                continue
            if other == obj:
                if lk > FLANGE:
                    m, touch = m | TOOL_OBJ, True
            elif lk > FLANGE:
                m |= TOOL_ENV
            elif lk >= 1:  # 基座與 link1 之前的固定外殼貼地，不列入（同 _collision）
                m |= LINK_ENV
        if touch:
            for c in pb.getContactPoints(obj, physicsClientId=env.cid):
                if c[9] > 0.0 and env.body not in (c[1], c[2]):
                    m |= OBJ_ENV
                    break
        return m

    # ---------------------------------------------------------------- 彙總
    def summary(self, t_success: float | None = None) -> dict:
        qd = np.abs(np.array(self.qd))
        n_sub, dt = self.env.n_sub, self.dt
        ratio = qd / self.lim
        r = ratio.max(axis=1)
        mask = np.array(self.mask, int)
        win = max(int(round(1.0 / np.sqrt(self.env.kp) / dt)), 1)
        k_s = len(r) if t_success is None else int(round(t_success / self.env.dt_c)) * n_sub
        ref = np.degrees(np.abs(np.array(self.ref)).max(axis=1))
        ever = np.cumsum(self.grasp) > 0
        ev = []
        for a, b in runs(r > 1.0):
            k = a // n_sub
            seg = ratio[a:b]
            j = int(np.argmax(ratio[a]))  # 最先超限的關節
            jp = int(np.unravel_index(np.argmax(seg), seg.shape)[1])
            if t_success is not None and a >= k_s:
                phase = "done"
            elif self.grasp[k]:
                phase = "held"
            else:
                phase = "post" if ever[k] else "pre"
            w = mask[max(0, a - win):a + 1]
            cmd = [g for g in self.grip if g[0] <= a]
            ev.append({"t": round((a + 1) * dt, 4), "joint": j + 1, "joint_peak": jp + 1,
                       "peak": round(float(np.degrees(qd[a:b].max())), 1), "ms": round((b - a) * dt * 1e3, 1),
                       "mask": int(np.bitwise_or.reduce(w)), "mask_now": int(mask[a]),
                       "sat": bool(self.sat[k] or (k > 0 and a - k * n_sub < win and self.sat[k - 1])),
                       "ref": round(float(ref[k]), 1), "phase": phase,
                       "grip": None if not cmd else ("close" if cmd[-1][1] else "open"),
                       "since_grip_ms": None if not cmd else round((a - cmd[-1][0]) * dt * 1e3, 1)})
        longest = {}
        for al in ALPHAS:
            rr = runs(r > al)
            longest[str(al)] = round(max((b - a for a, b in rr), default=0) * dt * 1e3, 1)
        fin, nw, closes = np.array(self.finger), int(round(CLOSE_WIN / dt)), []
        for i, shut, x, y in self.grip:
            if shut:
                closes.append({"t": round(i * dt, 3), "x": round(x, 2), "y": round(y, 2),
                               "v": round(float(fin[i:i + nw].max()), 3),
                               "peak": round(float(np.degrees(qd[i:i + nw].max())), 1)})
        return {"sat_steps": int(sum(self.sat)), "peak": round(float(np.degrees(qd.max())), 1),
                "peak_joint": np.round(np.degrees(qd.max(axis=0)), 1).tolist(),
                "over": bool(r.max() > 1.0), "over_cycle": bool(r[:k_s].max() > 1.0),
                "n_close": len(closes), "closes": closes[:3],
                "over_ms": round(float((r > 1.0).sum()) * dt * 1e3, 1), "longest_ms": longest,
                "ref_peak": round(float(ref.max()), 1), "n_events": len(ev), "events": ev[:20]}


def close_bench(y_mm: float, v_max: float | None = None, steps: int = 20,
                rotor=None) -> tuple[dict, list[float]]:
    """受控試驗：手臂靜止於取物姿態、物件沿指閉合方向（工具 y）偏 y_mm，閉合並保持 steps 個控制步。
    v_max＝手指速度上限、rotor＝轉子反射慣量（F011；None＝原模型）。回傳 (稽核彙總, 最終兩指墊法向力 [N])。"""
    from .rlpick import PickEnv, tcp_pose

    env = PickEnv(max_steps=steps + 1, q0_noise=0.0, rotor=rotor)
    if v_max is not None:
        limit_finger_speed(env, v_max)
    m = SpeedMeter(env).attach()
    env.reset(seed=0, options={"obj_xy": [0.45, 0.0]})
    q = env.robot.ik(tcp_pose([0.45, y_mm * 1e-3, env.z_obj0]), env.q_home)[0]  # R_DOWN：工具 y ＝ −世界 y
    env.pbr.set_state(q, np.zeros(6))
    env.q_ref = q.copy()
    env.last = env._measure()
    for _ in range(steps):
        env.step(np.array([0.0, 0.0, 0.0, 1.0]))
    out = m.summary(), list(env.last["fc"])
    m.detach()
    env.close()
    return out


def impulse_response(env, q) -> np.ndarray:
    """TCP 沿指閉合方向（世界 y）受單位衝量時的關節速度跳變 Δq̇ = M(q)⁻¹ J_vᵀ ŷ
    [deg/s per N·s]（剛體衝量–動量關係）。"""
    from .gripper import T_TCP

    M = np.array(pb.calculateMassMatrix(env.body, [*map(float, q), 0.0, 0.0], physicsClientId=env.cid))
    M = M[:6, :6]
    J = env.robot.jacobian(q)
    r = env.robot.fk(q)[:3, :3] @ T_TCP[:3, 3]
    Jv = J[:3] + np.cross(J[3:].T, r).T
    return np.degrees(np.linalg.solve(M, Jv[1]))


def run_audit_episode(task: str, env, policy, seed: int) -> dict:
    """T207 的 `run_compare_episode`（指標不變）＋關節速度稽核（欄位 `speed`）。"""
    from .compare import run_compare_episode

    meter = SpeedMeter(env).attach()
    try:
        row = run_compare_episode(task, env, policy, seed)
    finally:
        meter.detach()
    row["speed"] = meter.summary(row["t_cycle"])
    return row


class CellSpeedMeter:
    """F011a 工作站（`GraspScene`，1 ms 子步）的關節速度與馬達力矩稽核（只讀）。

    包住 `scene.sim.apply_torques`：每個子步送出力矩時讀取當下 q̇（＝前一步的結果）與指速；
    只留彙總與超限事件，長時程班次不累積逐步資料。事件的接觸分類看起點當下的夾爪接觸（工作站場景的
    環境體很多，只分「夾爪有接觸／手臂連桿有接觸／無接觸」），並記距上一次夾爪指令的時間。
    τ/τ_max 以控制器的「需求」計，> 1 代表超過額定；有夾限時（F012 `tau_clip`）讀夾限前的 `tau_need`。"""

    def __init__(self, scene):
        self.s, self.sim, self.g = scene, scene.sim, scene.g
        self.lim, self.tmax = np.asarray(scene.r.qd_max, float), np.asarray(scene.r.tau_max, float)
        self.peak, self.tau, self.v_finger = np.zeros(6), np.zeros(6), 0.0
        self.n = self.n_tau = self.n_close = 0
        self.events: list[dict] = []
        self.tau_events: list[dict] = []  # 力矩需求超過額定的連續區間
        self._cur, self._cur_tau, self._cmd = None, None, None  # 進行中的事件、上一個夾爪指令 (t, 目標)
        self._apply, self._command = self.sim.apply_torques, self.g.command
        self.sim.apply_torques, self.g.command = self._on_torque, self._on_command

    def _on_command(self, target, force):
        self._cmd = (self.s.t, "close" if target > 0.0 else "open")
        self.n_close += int(target > 0.0)
        return self._command(target, force)

    def _on_torque(self, tau):
        st = pb.getJointStates(self.sim.id, [*range(6), *self.g.fingers], physicsClientId=self.sim.cid)
        qd = np.abs([x[1] for x in st])
        self.v_finger = max(self.v_finger, float(qd[6:].max()))
        qd, r = qd[:6], float((qd[:6] / self.lim).max())
        need = tau if getattr(self.s, "tau_lim", None) is None else self.s.tau_need
        t = np.abs(np.asarray(need, float)) / self.tmax
        np.maximum(self.peak, qd, out=self.peak)
        np.maximum(self.tau, t, out=self.tau)
        self.n += 1
        self.n_tau += int(t.max() > 1.0)
        if t.max() > 1.0:
            if self._cur_tau is None:
                self._cur_tau = {"t": round(self.s.t, 3), "joint": int(np.argmax(t)) + 1, "ratio": 0.0,
                                 "ms": 0.0}
                self.tau_events.append(self._cur_tau)
            self._cur_tau["ratio"] = max(self._cur_tau["ratio"], round(float(t.max()), 3))
            self._cur_tau["ms"] += 1e3 * self.s.dt
        else:
            self._cur_tau = None
        if r > 1.0:
            if self._cur is None:
                cs = pb.getContactPoints(self.sim.id, physicsClientId=self.sim.cid)
                lk = [c[3] for c in cs if c[9] > 0.0]
                cmd, at = (None, None) if self._cmd is None else (self._cmd[1], self._cmd[0])
                self._cur = {"t": round(self.s.t, 3), "joint": int(np.argmax(qd / self.lim)) + 1, "peak": 0.0,
                             "ms": 0.0, "contact": "tool" if any(k > FLANGE for k in lk) else (
                                 "link" if any(k >= 1 for k in lk) else "none"),
                             "grip": cmd,
                             "since_grip_ms": None if at is None else round(1e3 * (self.s.t - at), 1)}
                self.events.append(self._cur)
            self._cur["peak"] = max(self._cur["peak"], round(float(np.degrees(qd.max())), 1))
            self._cur["ms"] += 1e3 * self.s.dt
        else:
            self._cur = None
        return self._apply(tau)

    def detach(self) -> dict:
        self.sim.apply_torques, self.g.command = self._apply, self._command
        return {"peak": round(float(np.degrees(self.peak.max())), 1),
                "peak_joint": np.round(np.degrees(self.peak), 1).tolist(),
                "tau_max": round(float(self.tau.max()), 3), "tau_joint": np.round(self.tau, 3).tolist(),
                "tau_over_ms": round(1e3 * self.s.dt * self.n_tau, 1), "v_finger": round(self.v_finger, 3),
                "n_close": self.n_close, "sim_s": round(self.n * self.s.dt, 1),
                "n_events": len(self.events), "events": self.events[:50], "tau_events": self.tau_events[:50]}


# -------------------------------------------------------------------- 判定
def strict(rows: list[dict], scope: str = "episode", alpha: float = 1.0, min_ms: float = 0.0) -> list[dict]:
    """「超限即視為失敗」的逐回合結果：success ∧ ¬超限，其餘欄位不變。

    scope＝"episode"（主要；整回合任一子步）或 "cycle"（只看首次成功以前）；
    alpha、min_ms：超過 α·q̇_max 的最長連續時間 > min_ms 才算（只適用 episode）。"""
    out = []
    for r in rows:
        s = r["speed"]
        if scope == "cycle":
            bad = s["over_cycle"]
        elif min_ms > 0.0 or alpha != 1.0:
            bad = s["longest_ms"][str(alpha)] > min_ms
        else:
            bad = s["over"]
        out.append({**r, "success": bool(r["success"] and not bad)})
    return out


def rate(k: int, n: int) -> dict:
    lo, hi = wilson(k, n)
    return {"k": int(k), "n": int(n), "rate": k / n if n else None, "lo": lo, "hi": hi}


def summarize_speed(rows: list[dict]) -> dict:
    """單一方法的超限統計。"""
    n = len(rows)
    ok = [r for r in rows if r["success"]]
    ng = [r for r in rows if not r["success"]]
    pk = np.array([r["speed"]["peak"] for r in rows])
    first = [r["speed"]["events"][0] for r in rows if r["speed"]["over"]]
    return {
        "over": rate(sum(r["speed"]["over"] for r in rows), n),
        "over_cycle": rate(sum(r["speed"]["over_cycle"] for r in rows), n),
        "over_in_success": rate(sum(r["speed"]["over"] for r in ok), len(ok)) if ok else None,
        "over_in_fail": rate(sum(r["speed"]["over"] for r in ng), len(ng)) if ng else None,
        "peak_median": float(np.median(pk)), "peak_p95": float(np.percentile(pk, 95)),
        "peak_max": float(pk.max()),
        "peak_joint_max": np.max([r["speed"]["peak_joint"] for r in rows], axis=0).tolist(),
        "ref_peak_max": float(max(r["speed"]["ref_peak"] for r in rows)),
        "n_events": int(sum(r["speed"]["n_events"] for r in rows)),
        "event_ms_median": float(np.median([e["ms"] for e in first])) if first else None,
        "event_ms_max": float(max(r["speed"]["longest_ms"]["1.0"] for r in rows)) if first else None,
        "first": count_first(first),
        "close": close_stats(rows),
        "success": rate(len(ok), n), "strict": rate(sum(r["success"] for r in strict(rows)), n),
        "strict_cycle": rate(sum(r["success"] for r in strict(rows, "cycle")), n),
    }


def close_stats(rows: list[dict]) -> dict | None:
    """各回合第一次閉合：偏心量 |y|、手指速度、閉合後 100 ms 內關節速度峰值，以及兩者的 Spearman 相關。"""
    from scipy.stats import spearmanr

    c = [r["speed"]["closes"][0] for r in rows if r["speed"]["closes"]]
    if len(c) < 3:
        return None
    y, pk = np.abs([x["y"] for x in c]), np.array([x["peak"] for x in c])
    rho = spearmanr(y, pk)
    return {"n": len(c), "y_median": float(np.median(y)), "y_p95": float(np.percentile(y, 95)),
            "v_median": float(np.median([x["v"] for x in c])), "peak_median": float(np.median(pk)),
            "rho": float(rho.statistic), "p": float(rho.pvalue)}


def cause(e: dict) -> str:
    """事件歸因：閉合／張開指令後 CLOSE_WIN 內且窗內有夾爪–物件接觸 → close-impact／open；
    其餘依接觸分類（contact_class），窗內完全無接觸為 free。"""
    if e["mask"] & TOOL_OBJ and e["since_grip_ms"] is not None and e["since_grip_ms"] <= 1e3 * CLOSE_WIN:
        return "close-impact" if e["grip"] == "close" else "open"
    return contact_class(e["mask"])


def contact_class(mask: int) -> str:
    """窗內接觸 → 互斥分類（依與環境碰撞的優先序）。"""
    if mask & LINK_ENV:
        return "link-env"
    if mask & TOOL_ENV:
        return "tool-env"
    if mask & TOOL_OBJ:
        return "obj-env" if mask & OBJ_ENV else "tool-obj"
    return "free"


def count_first(first: list[dict]) -> dict:
    """各回合「第一次超限事件」的關節、接觸分類、階段、是否由參考速度造成。"""
    c = {"cause": {}, "contact": {}, "phase": {}, "joint": {}, "ref_over": 0, "sat": 0, "n": len(first)}
    for e in first:
        for k, v in (("cause", cause(e)), ("contact", contact_class(e["mask"])), ("phase", e["phase"]),
                     ("joint", str(e["joint"]))):
            c[k][v] = c[k].get(v, 0) + 1
        c["ref_over"] += int(e["ref"] > 180.0)
        c["sat"] += int(e["sat"])
    return c


def compare_strict(trad: list[dict], rl: list[dict], scope: str = "episode") -> dict:
    """同情境配對：原判定與嚴格判定（兩方法都套用）的成敗差，以及兩者皆（嚴格）成功情境的週期等指標。"""
    out = {}
    for name, (a, b) in {"orig": (trad, rl), "strict": (strict(trad, scope), strict(rl, scope))}.items():
        m = mcnemar_exact([r["success"] for r in a], [r["success"] for r in b])
        p = paired_stats(a, b)
        out[name] = {"mcnemar": m, **paired_diff_ci(m["n10"], m["n01"], len(a)), "n_both": p["n_both"],
                     **{k: p[k] for k in ("t_cycle", "E_cycle", "tau_max_cycle", "acc_mm")}}
    return out
