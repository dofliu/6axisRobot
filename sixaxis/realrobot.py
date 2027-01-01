"""T609 實機驗證：實驗計畫產生、資料匯入檢查、估計式與「與模擬是否一致」的判定。

本模組不連線、不控制機器人；只處理「計畫 → 操作員執行 → 檔案 → 分析」中檔案的兩端。
協定本文見 `docs/realrobot/PROTOCOL.md`，合成資料（虛擬實機）見 `sixaxis/realtwin.py`。

一次實驗（session）的資料夾
---------------------------
* ``manifest.json``  機器人、夾爪、量測儀器、安全確認、計畫的 SHA-256、``synthetic`` 旗標
* ``plan.csv``       執行前由 `make_plan` 產生並鎖定（雜湊寫入 manifest）；每列一次試驗
* ``trials.csv``     操作員填寫；每個 ``trial_id`` 一列，未執行或剔除都要寫原因
* ``logs/*.csv[.gz]`` UR RTDE `record.py` 格式（空白分隔、向量展開成 ``name_0…name_5``）

估計式與依據
------------
* 位姿重複精度（ISO 9283）：l_j = |x_j − x̄|，RP = l̄ + 3 S_l，S_l 以 n − 1 計算。
  各位姿的 l 乘 √(n/(n−1)) 修正「重心由同一批資料估計」，五個位姿合併；信賴區間用 delta method：
  m_k 為 l 的 k 階中央動差，Var(RP) ≈ [m₂ + 9(m₄ − m₂²)/(4m₂) + 3 m₃/√m₂]/N
  （由 Var(l̄) = m₂/N、Var(S) = (m₄ − m₂²)/(4 m₂ N)、Cov(l̄, S) = m₃/(2√m₂ N) 展開）。
  各軸獨立同分布 N(0, σ²) 時 l 為 Maxwell 分布，RP = σ(√(8/π) + 3√(3 − 8/π)) ≈ 3.616 σ（`rp_maxwell`）。
* 絕對精度：量測座標系與基座的關係未知，先以 Kabsch/SVD 剛體配準（不含比例）再看殘差；
  配準用掉 6 個自由度，RMS = √(Σ|r_i|²/(N − 2))（3N − 6 個自由度、每點 3 軸）。區間以「逐位姿刪除」jackknife。
* 伺服：穩態多正弦激勵，各頻率以最小平方擬合 sin/cos（不需等間隔取樣，掉包不影響），
  H(jω) = Y/U，擬合 H = e^{−jωT_d} ω_n²/(ω_n² − ω² + 2ζω_n jω)。每次重複擬合一次，重複間做 t 區間。
* 成敗轉折點（夾持力、偏移、延遲）：logistic 迴歸＋Firth（1993）懲罰概似 ½ln|I|；
  轉折常常幾乎沒有重疊區（完全分離），一般最大概似會發散，Firth 仍有有限估計
  （Heinze & Schemper 2002）。x₅₀ 的區間為懲罰輪廓概似（χ²₁）。
* 多個獨立估計的組合（κ、半寬）：MOVER（Zou & Donner 2008）由各自的區間合成。
* 週期：UR `movej`/`movel` 為梯形速度，T = d/v + v/a（d ≥ v²/a）否則 2√(d/a)；
  以 T_meas = c + β T_model 擬合，c 為每段固定時間、β 為時間尺度。

判定（`verdict`）：95 % 區間完全在事先訂定的容許帶內＝一致（agree）；完全在外＝不同（differ）；
其他＝資料不足以判定（inconclusive）。p ≥ 0.05 不代表一致，所以不用「沒有顯著差異」下結論。
"""

from __future__ import annotations

import csv
import gzip
import hashlib
import io
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy import optimize, stats
from scipy.spatial.transform import Rotation

from .gripper import T_TCP
from .robot import G, RobotParams, SixAxisRobot
from .stats import wilson

PROTOCOL = "T609-1.0"
CONF = 0.95

# ---------------------------------------------------------------------- 機器人規格
#: UR5e 的 DH、質量：UR 官方「DH Parameters for calculations of kinematics and dynamics」（UR5e/UR7e 表）
UR5E_PARAMS = RobotParams(
    a=(0.0, -0.425, -0.3922, 0.0, 0.0, 0.0),
    d=(0.1625, 0.0, 0.0, 0.1333, 0.0997, 0.0996),
    mass=(3.761, 8.058, 2.846, 1.37, 1.3, 0.365),
)


@dataclass(frozen=True)
class RobotSpec:
    """規格表數值（來源見 docs/realrobot/data/sources.json）。rate＝RTDE 最高輸出頻率。"""

    name: str
    params: RobotParams
    rate: float
    rp_mm: float

    def model(self) -> SixAxisRobot:
        return SixAxisRobot(self.params)


ROBOTS = {
    "ur5": RobotSpec("ur5", RobotParams(), 125.0, 0.1),
    "ur5e": RobotSpec("ur5e", UR5E_PARAMS, 500.0, 0.03),
}


@dataclass(frozen=True)
class Setup:
    """實驗設定。數值在現場量測後填入；預設值對應模擬夾爪與 T102 工件。"""

    robot: str = "ur5"
    opening_mm: float = 80.0  # 夾爪全開時兩指墊內面間距（實測；2F-85 標稱 85）
    width_mm: float = 50.0  # 工件在閉合方向的寬度（實測）
    grip_mass: float = 2.0  # 夾持力試驗的總質量 [kg]（實測）
    grip_mu: float = 0.3  # 預估摩擦係數（只用來決定測試的力範圍；分析用斜面實測值）
    speed_tcp: float = 0.25  # TCP 速度上限（控制器安全設定）[m/s]
    speed_line: float = 0.20  # movel 速度 [m/s]；要低於 speed_tcp
    joint_speed: float = 0.3  # movej 導引軸速度上限 [rad/s]；TCP 仍須 ≤ speed_tcp（`tcp_speeds` 檢查）
    joint_acc: float = 0.8  # movej 導引軸加速度 [rad/s²]
    tcp_acc: float = 0.8  # movel 加速度 [m/s²]
    table_z: float = 0.10  # 工作台頂面高度（基座座標）
    centre: tuple = (0.45, 0.0, 0.32)  # E1 量測立方體中心（TCP）
    side: float = 0.20  # E1 量測立方體邊長

    @property
    def spec(self) -> RobotSpec:
        return ROBOTS[self.robot]


# ---------------------------------------------------------------------- 實驗組別與樣本數
#: 每組 (重複數或水準) ——樣本數依據見 PROTOCOL 第 6 節（`scripts/t609_report.py --design` 的檢定力計算）
N = {
    "E1R_cycles": 30,  # ISO 9283：30 次循環
    "E1U": 30,
    "E1A_poses": 20,
    "E1A_visits": 3,
    "E2_reps": 5,
    "E3M": 10,
    "E3C_reps": 3,
    "E3F_reps": 5,
    "E4": 40,
    "E5_moves": 8,
    "E5_reps": 2,
    "E5G": 10,
    "E6Y_reps": 5,
    "E6D_reps": 10,
}
E2_JOINTS = (1, 5)
E2_F0 = 0.2  # 基頻 [Hz]，週期 5 s
E2_LINES = (1, 2, 4, 7, 11, 17, 26, 40)  # 0.2–8 Hz
E2_VEL = 0.05  # 每條譜線的速度振幅 [rad/s]
E2_PERIODS = 4
E3C_FORCES = (25.0, 40.0, 60.0, 80.0, 100.0)  # 夾持力校正 [N]
E3F_RATIOS = (0.65, 0.8, 0.9, 1.0, 1.1, 1.25, 1.6, 2.2)  # 命令力 ÷ 現場估計的下限（`grip_command`）
E5_SPEEDS = (0.25, 0.5, 1.0)  # 相對 Setup 的速度
E6Y_STEPS = (-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0)  # 相對預測邊界 [mm]
E6D_LEVELS = (0.0, 60.0, 110.0, 140.0, 170.0, 200.0, 240.0)  # 外加延遲 [ms]

PLAN_COLS = ["trial_id", "order", "exp", "level", "rep", "needs_log", "detail"]
TRIAL_COLS = [
    "trial_id",
    "done",
    "x_mm",
    "y_mm",
    "z_mm",
    "value",
    "success",
    "log",
    "exclude",
    "reason",
    "note",
]
#: 允許剔除的原因（事先列舉；「結果不好」不是理由）
EXCLUDE_REASONS = (
    "measurement_error",
    "operator_error",
    "wrong_setup",
    "protective_stop_unrelated",
    "log_lost",
)
#: 未執行的原因
SKIP_REASONS = ("gate_failed", "safety_stop", "equipment", "time")
SAFETY_ITEMS = (
    "risk_assessment_done",
    "emergency_stop_tested",
    "safeguard_or_collab_report",
    "speed_limit_set",
    "payload_and_tcp_set",
    "workspace_clear",
    "observer_present",
)


def _fmt(d: dict) -> str:
    def one(v):
        if isinstance(v, (list, tuple, np.ndarray)):
            return " ".join(f"{float(x):.6f}" for x in v)
        return f"{v:.6g}" if isinstance(v, float) else str(v)

    return ";".join(f"{k}={one(v)}" for k, v in d.items())


def parse_detail(s: str) -> dict:
    """plan.csv 的 detail 欄：``k=v;k=v``，向量以空白分隔。"""
    out: dict = {}
    for kv in filter(None, (s or "").split(";")):
        k, v = kv.split("=", 1)
        try:
            x = [float(t) for t in v.split()]
            out[k] = x[0] if len(x) == 1 else x
        except ValueError:
            out[k] = v
    return out


def _tool(tilt_x: float, tilt_y: float, yaw: float = 0.0) -> np.ndarray:
    """工具朝下，再依序繞工具 x、y、z 轉（度）。"""
    return (
        np.diag([1.0, -1.0, -1.0])
        @ Rotation.from_euler("XYZ", [tilt_x, tilt_y, yaw], degrees=True).as_matrix()
    )


def flange_of(tcp, R) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = np.asarray(tcp, float) - R @ T_TCP[:3, 3]
    return T


#: E1 五個位姿的工具傾角與偏航（度）。ISO 9283 要求位姿間所有關節都要運動；工具全程朝下時 J5 不動。
#: 這組數值由隨機搜尋取得：兩種機型相鄰位姿的每一軸位移都 ≥ 0.07 rad（測試檢查 ≥ 0.05）。
E1_TILTS = ((0, 0, 0), (13, 3, -13), (-5, 10, 13), (6, -12, -11), (-5, 0, 11))


def iso_points(centre, side) -> np.ndarray:
    """ISO 9283 的五個點：立方體的一個對角平面上，P1 為中心，P2–P5 在兩條對角線上、
    距端點為對角線長的 10 %（±2 % 內）。取平面 C1-C2-C7-C8（下緣一邊到上緣對邊）。"""
    c = np.asarray(centre, float)
    h = side / 2
    corner = np.array([[-h, -h, -h], [h, -h, -h], [h, h, h], [-h, h, h]])
    return np.vstack([c, c + corner * 0.8])


def _ik_near(r: SixAxisRobot, T, q_ref):
    s = r.ik(T, q_ref)
    return None if not s else np.asarray(s[0])


#: 工具朝下、肘向外的參考構型（同 graspsim.Q_REF）
Q_REF = np.array([0.24, -1.62, -2.14, -0.96, 1.57, -1.33])


def e1_poses(st: Setup) -> list[dict]:
    r, q = st.spec.model(), Q_REF
    out = []
    for i, (p, tilt) in enumerate(zip(iso_points(st.centre, st.side), E1_TILTS, strict=True)):
        q = _ik_near(r, flange_of(p, _tool(*tilt)), q)
        if q is None:
            raise ValueError(f"E1 位姿 P{i + 1} 無 IK 解")
        out.append({"name": f"P{i + 1}", "tcp": p, "q": q})
    return out


def accuracy_poses(st: Setup, n: int, rng) -> list[dict]:
    """E1A：量測立方體（放大 1.3 倍）內隨機位置＋±15° 傾角；σ_min(J) ≥ 0.05 避開奇異。"""
    r, out = st.spec.model(), []
    while len(out) < n:
        p = np.asarray(st.centre) + rng.uniform(-0.65, 0.65, 3) * st.side
        q = _ik_near(r, flange_of(p, _tool(*rng.uniform(-15, 15, 2))), Q_REF)
        if q is not None and r.sigma_min(q) > 0.05 and np.max(np.abs(q - Q_REF)) < 1.6:
            out.append({"name": f"A{len(out) + 1:02d}", "tcp": p, "q": q})
    return out


def ptp_moves(st: Setup, n: int, rng) -> list[dict]:
    """E5：以基座角與半徑取得不同大小的關節位移（導引軸 0.3–1.5 rad），工具朝下。"""
    r, out = st.spec.model(), []
    spans = np.linspace(0.3, 1.5, n)
    for i, s in enumerate(spans):
        while True:
            th0 = rng.uniform(-0.75, 0.75 - s / 2) if s < 1.4 else -0.75
            rad, z = rng.uniform(0.40, 0.52, 2), rng.uniform(0.28, 0.45, 2)
            pts = [
                np.array([rad[k] * np.cos(t), rad[k] * np.sin(t), z[k]]) for k, t in enumerate((th0, th0 + s))
            ]
            qa = _ik_near(r, flange_of(pts[0], _tool(0, 0)), Q_REF)
            qb = None if qa is None else _ik_near(r, flange_of(pts[1], _tool(0, 0)), qa)
            if qa is not None and qb is not None and np.max(np.abs(qb - qa)) < 1.6:
                out.append({"name": f"M{i + 1}", "qa": qa, "qb": qb})
                break
    return out


def multisine(t, lines=E2_LINES, f0=E2_F0, vel=E2_VEL):
    """多正弦激勵 (q, q̇)：各譜線速度振幅相同（高頻位移小），Schroeder（1970）相位降低峰值。"""
    t = np.asarray(t, float)
    k = np.arange(1, len(lines) + 1)
    w = 2 * np.pi * f0 * np.asarray(lines, float)
    ph = -np.pi * k * (k - 1) / len(lines)
    arg = np.multiply.outer(t, w) + ph
    return (vel / w * np.sin(arg)).sum(-1), (vel * np.cos(arg)).sum(-1)


def e2_command(t) -> np.ndarray:
    """E2 送給受測關節的位移 [rad]：多正弦減去起點值，前 1 s 線性漸增，所以由 0 開始且沒有速度階躍。"""
    t = np.asarray(t, float)
    return (multisine(t)[0] - multisine(0.0)[0]) * np.clip(t, 0, 1)


def f_min_pred(mass: float, mu: float) -> float:
    """兩指 Coulomb 夾持的靜態下限 F = m g/(2μ)（T005）。"""
    return mass * G / (2 * mu)


def grip_command(ratio: float, mass: float, mu: float, gain: float) -> float:
    """E3F 的命令力 [N]：比例 × m g/(2 μ̂ ĝ)。μ̂（E3M）與 ĝ（E3C）在現場先量，所以計畫只鎖定比例；
    若在出發前就固定命令力，夾爪實際出力偏低時會全部失敗，轉折點落在測試範圍之外。"""
    return round(ratio * f_min_pred(mass, mu) / gain, 1)


def jaw_margin(st: Setup) -> float:
    """沿閉合方向可容許的偏移 (開口 − 工件寬)/2 [mm]。"""
    return (st.opening_mm - st.width_mm) / 2


def trap_time(d, v: float, a: float):
    """梯形速度的移動時間：d/v + v/a；距離不足以到達 v 時為三角形 2√(d/a)。"""
    d = np.abs(np.asarray(d, float))
    return np.where(d >= v * v / a, d / v + v / a, 2 * np.sqrt(d / a))


# E4 取放：取料區與四個放置點（相對 T102 工作站；實機以治具定位後教點）
E4_PICK = ((0.37, 0.43), (-0.01, 0.02))
E4_PLACE = ((0.4050, -0.2150), (0.4050, -0.1250), (0.4950, -0.2150), (0.4950, -0.1250))
E4_Z = {"clear": 0.25, "pick": 0.125, "place": 0.125}  # TCP 高度（台面 0.10 m＋工件半高）


def e4_segments(st: Setup, pick, place) -> list[dict]:
    """一次取放的運動段（cmd, tcp, 預測時間）。起點為取料點上方。"""
    r = st.spec.model()
    zc, zp, zq = E4_Z["clear"], E4_Z["pick"], E4_Z["place"]
    seq = [
        ("movel", (*pick, zp)),
        ("grip", None),
        ("movel", (*pick, zc)),
        ("movej", (*place, zc)),
        ("movel", (*place, zq)),
        ("release", None),
        ("movel", (*place, zc)),
        ("movej", (*pick, zc)),
    ]
    cur, q = np.array([*pick, zc]), _ik_near(r, flange_of([*pick, zc], _tool(0, 0)), Q_REF)
    out = []
    for cmd, tcp in seq:
        seg = {"cmd": cmd, "tcp": tcp, "T": None}
        if tcp is not None:
            tcp = np.asarray(tcp, float)
            qn = _ik_near(r, flange_of(tcp, _tool(0, 0)), q)
            if cmd == "movel":
                seg["T"] = float(trap_time(np.linalg.norm(tcp - cur), st.speed_line, st.tcp_acc))
            else:
                seg["T"] = float(trap_time(np.max(np.abs(qn - q)), st.joint_speed, st.joint_acc))
            seg["q"] = qn
            cur, q = tcp, qn
        out.append(seg)
    return out


def make_plan(st: Setup, seed: int = 609, n: dict | None = None) -> list[dict]:
    """產生隨機化的試驗計畫。同一組內以「每個水準各一次」為區塊、區塊內隨機排序，
    使溫升、摩擦面磨耗等漂移不會與水準混淆；E1R 依 ISO 9283 固定循環順序。"""
    n = {**N, **(n or {})}
    rng = np.random.default_rng([seed, 609])
    rows: list[dict] = []

    def add(exp, level, rep, detail=None, log=0):
        rows.append(
            {
                "trial_id": f"{exp}-{len([x for x in rows if x['exp'] == exp]) + 1:03d}",
                "order": len(rows) + 1,
                "exp": exp,
                "level": level,
                "rep": rep,
                "needs_log": int(log),
                "detail": _fmt(detail or {}),
            }
        )

    def blocks(exp, levels, reps, detail, log=0):
        for k in range(reps):
            for i in rng.permutation(len(levels)):
                add(exp, levels[i], k + 1, detail(levels[i]), log)

    r = st.spec.model()
    q_mid = _ik_near(r, flange_of(st.centre, _tool(0, 0)), Q_REF)
    blocks(
        "E2",
        [f"J{j}" for j in E2_JOINTS],
        n["E2_reps"],
        lambda lv: {"joint": int(lv[1:]), "q0": q_mid, "periods": E2_PERIODS},
        log=1,
    )
    for k in range(n["E1U"]):
        add("E1U", "static", k + 1)
    ps = e1_poses(st)
    for k in range(n["E1R_cycles"]):
        for p in ps:
            add(
                "E1R",
                p["name"],
                k + 1,
                {"q": p["q"], "tcp": p["tcp"], "v": st.joint_speed, "a": st.joint_acc},
            )
    ap = {p["name"]: p for p in accuracy_poses(st, n["E1A_poses"], rng)}
    blocks(
        "E1A",
        list(ap),
        n["E1A_visits"],
        lambda lv: {"q": ap[lv]["q"], "tcp": ap[lv]["tcp"], "v": st.joint_speed, "a": st.joint_acc},
        log=1,
    )
    mv = {m["name"]: m for m in ptp_moves(st, n["E5_moves"], rng)}
    cells = [f"{m}@{s:g}" for m in mv for s in E5_SPEEDS]

    def e5(lv):
        m, s = lv.split("@")
        v, a = st.joint_speed * float(s), st.joint_acc
        d = float(np.max(np.abs(mv[m]["qb"] - mv[m]["qa"])))
        return {"qa": mv[m]["qa"], "qb": mv[m]["qb"], "v": v, "a": a, "T_model": float(trap_time(d, v, a))}

    blocks("E5", cells, n["E5_reps"], e5, log=1)
    for k in range(n["E5G"]):
        add("E5G", "grip+release", k + 1)
    for k in range(n["E3M"]):
        add("E3M", "incline", k + 1)
    blocks("E3C", list(E3C_FORCES), n["E3C_reps"], lambda f: {"F_cmd": f})
    blocks("E3F", list(E3F_RATIOS), n["E3F_reps"], lambda x: {"ratio": x, "mass": st.grip_mass})
    for k in range(n["E4"]):
        pick = tuple(round(float(rng.uniform(*b)), 4) for b in E4_PICK)
        place = E4_PLACE[k % 4]
        T = sum(s["T"] for s in e4_segments(st, pick, place) if s["T"] is not None)
        add("E4", f"slot{k % 4}", k // 4 + 1, {"pick": pick, "place": place, "T_moves": T, "n_moves": 6})
    w0 = jaw_margin(st)
    lv = [round(s * (w0 + d), 2) for s in (-1, 1) for d in E6Y_STEPS]
    blocks("E6Y", lv, n["E6Y_reps"], lambda y: {"offset_mm": y})
    blocks("E6D", list(E6D_LEVELS), n["E6D_reps"], lambda d: {"added_ms": d})
    return rows


def _csv(rows, cols) -> str:
    b = io.StringIO()
    w = csv.DictWriter(b, cols, lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    return b.getvalue()


def plan_hash(text: str) -> str:
    return hashlib.sha256(text.replace("\r\n", "\n").encode()).hexdigest()


def write_session(path, st: Setup, seed: int = 609, n: dict | None = None, **manifest) -> Path:
    """建立 session 資料夾：plan.csv（鎖定雜湊）、空白 trials.csv、manifest.json 樣板。"""
    d = Path(path)
    (d / "logs").mkdir(parents=True, exist_ok=True)
    text = _csv(make_plan(st, seed, n), PLAN_COLS)
    (d / "plan.csv").write_text(text, encoding="utf-8")
    rows = [{"trial_id": r["trial_id"]} for r in csv.DictReader(io.StringIO(text))]
    (d / "trials.csv").write_text(_csv(rows, TRIAL_COLS), encoding="utf-8")
    m = {
        "protocol": PROTOCOL,
        "synthetic": False,
        "session_id": d.name,
        "date": "",
        "operator_code": "",
        "setup": {**st.__dict__, "centre": list(st.centre)},
        "plan_seed": seed,
        "plan_sha256": plan_hash(text),
        "robot_serial": "",
        "controller_version": "",
        "tcp_offset": [0.0, 0.0, float(T_TCP[2, 3]), 0.0, 0.0, 0.0],
        "servo_settings": {"lookahead_time": None, "gain": None},
        "log_rate_hz": st.spec.rate,
        "instrument": {"name": "", "uncertainty_mm": None},
        "safety": dict.fromkeys(SAFETY_ITEMS, False),
    }
    m.update(manifest)
    (d / "manifest.json").write_text(json.dumps(m, ensure_ascii=False, indent=2), encoding="utf-8")
    return d


# ---------------------------------------------------------------------- RTDE 紀錄檔
LOG_VEC = ("actual_q", "actual_qd", "actual_TCP_pose")
MARK = "output_int_register_24"  # 機器人程式在動作指令前寫 1、指令返回後寫 0
CMD_COLS = [f"input_double_register_{24 + i}" for i in range(6)]


class LogError(ValueError):
    pass


@dataclass
class Log:
    t: np.ndarray
    col: dict
    meta: dict = field(default_factory=dict)

    def vec(self, name: str) -> np.ndarray:
        return np.column_stack([self.col[f"{name}_{i}"] for i in range(6)])

    @property
    def cmd(self) -> np.ndarray:
        return np.column_stack([self.col[c] for c in CMD_COLS])


def read_log(path, rate: float | None = None, need=LOG_VEC) -> Log:
    """讀 UR `record.py` 的輸出（空白或逗號分隔；.gz 亦可）。不修補資料：
    缺欄、NaN、時間倒退、單位錯誤（度／毫米）一律拋 `LogError`；掉包只記錄比例。"""
    p = Path(path)
    raw = gzip.decompress(p.read_bytes()).decode() if p.suffix == ".gz" else p.read_text(encoding="utf-8")
    lines = raw.strip().splitlines()
    if len(lines) < 3:
        raise LogError("紀錄檔沒有資料列")
    sep = "," if "," in lines[0] else None
    head = [h.strip().strip('"') for h in lines[0].split(sep)]
    try:
        A = np.array([[float(x) for x in ln.split(sep)] for ln in lines[1:]])
    except ValueError as e:
        raise LogError(f"無法解析數值：{e}") from e
    if A.ndim != 2 or A.shape[1] != len(head):
        raise LogError("資料列的欄數與表頭不同")
    col = {h: A[:, i] for i, h in enumerate(head)}
    miss = [c for c in ["timestamp", *(f"{v}_{i}" for v in need for i in range(6))] if c not in col]
    if miss:
        raise LogError(f"缺少欄位：{', '.join(miss[:4])}{'…' if len(miss) > 4 else ''}")
    if not np.all(np.isfinite(A)):
        raise LogError("含有 NaN 或 inf")
    t = col["timestamp"]
    dt = np.diff(t)
    if np.any(dt <= 0):
        raise LogError("時間戳沒有遞增")
    lg = Log(t, col)
    if "actual_q" in need and np.max(np.abs(lg.vec("actual_q"))) > 2 * np.pi + 0.05:
        raise LogError("actual_q 超過 ±360°（rad），單位可能是度")
    if "actual_TCP_pose" in need and np.max(np.abs(lg.vec("actual_TCP_pose")[:, :3])) > 3.0:
        raise LogError("actual_TCP_pose 位置超過 3 m，單位可能是毫米")
    h = 1.0 / rate if rate else float(np.median(dt))
    n_exp = (t[-1] - t[0]) / h + 1
    lg.meta = {
        "n": len(t),
        "dt_median": float(np.median(dt)),
        "drop_frac": float(max(0.0, 1 - len(t) / n_exp)),
        "gap_max_s": float(dt.max()),
    }
    if rate and not 0.8 < lg.meta["dt_median"] * rate < 1.25:
        raise LogError(f"取樣間隔 {lg.meta['dt_median'] * 1e3:.2f} ms 與 manifest 的 {rate:g} Hz 不符")
    return lg


def write_log(path, t, cols: dict) -> None:
    """以 `record.py` 格式寫檔（空白分隔）。cols：名稱 → (n,) 或 (n, 6)。"""
    head, data = ["timestamp"], [np.asarray(t, float)]
    for k, v in cols.items():
        v = np.asarray(v, float)
        if v.ndim == 1:
            head.append(k)
            data.append(v)
        else:
            head += CMD_COLS if k == "cmd" else [f"{k}_{i}" for i in range(v.shape[1])]
            data += list(v.T)
    b = io.StringIO()
    b.write(" ".join(head) + "\n")
    np.savetxt(b, np.column_stack(data), fmt="%.9g")
    p = Path(path)
    if p.suffix == ".gz":
        p.write_bytes(gzip.compress(b.getvalue().encode(), 9, mtime=0))
    else:
        p.write_text(b.getvalue(), encoding="utf-8")


def rtde_recipe() -> str:
    """`record.py --config` 用的 RTDE 輸出配方（欄位名稱依 UR RTDE 指南）。"""
    f = [
        ("timestamp", "DOUBLE"),
        ("actual_q", "VECTOR6D"),
        ("actual_qd", "VECTOR6D"),
        ("actual_TCP_pose", "VECTOR6D"),
        *((c, "DOUBLE") for c in CMD_COLS),
        (MARK, "INT32"),
        ("speed_scaling", "DOUBLE"),
        ("safety_status", "INT32"),
    ]
    body = "\n".join(f'\t\t<field name="{a}" type="{b}"/>' for a, b in f)
    return (
        f'<?xml version="1.0"?>\n<rtde_config>\n\t<recipe key="out">\n{body}\n\t</recipe>\n</rtde_config>\n'
    )


# ---------------------------------------------------------------------- 匯入與檢查
@dataclass
class Session:
    path: Path
    manifest: dict
    plan: list
    trials: dict
    errors: list = field(default_factory=list)
    warnings: list = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors

    @property
    def setup(self) -> Setup:
        d = dict(self.manifest["setup"])
        d["centre"] = tuple(d["centre"])
        return Setup(**d)

    def rows(self, exp: str) -> list[dict]:
        """某組已執行且未剔除的試驗（計畫欄＋紀錄欄）。"""
        out = []
        for p in self.plan:
            t = self.trials.get(p["trial_id"])
            if p["exp"] == exp and t and t["done"] and not t["exclude"]:
                out.append({**p, **t, **{f"d_{k}": v for k, v in parse_detail(p["detail"]).items()}})
        return out

    def log_path(self, row) -> Path:
        return self.path / row["log"]


_FIELDS = {  # 各組必填的紀錄欄位
    "E1R": ("x_mm", "y_mm", "z_mm"),
    "E1U": ("x_mm", "y_mm", "z_mm"),
    "E1A": ("x_mm", "y_mm", "z_mm"),
    "E2": (),
    "E3M": ("value",),
    "E3C": ("value",),
    "E3F": ("value", "success"),
    "E4": ("x_mm", "y_mm", "value", "success"),
    "E5": (),
    "E5G": ("value",),
    "E6Y": ("success",),
    "E6D": ("success",),
}
_RANGE = {  # 合理範圍（抓單位錯誤與筆誤；超出即錯誤，不自動換算）
    "E3M": ("value", 2.0, 60.0, "傾斜角應以度填寫"),
    "E3C": ("value", 5.0, 300.0, "夾持力應以 N 填寫"),
    "E3F": ("value", 5.0, 300.0, "命令夾持力應以 N 填寫"),
    "E4": ("value", 2.0, 120.0, "週期應以秒填寫"),
    "E5G": ("value", 0.1, 20.0, "夾持＋釋放時間應以秒填寫"),
}


def load_session(path, only: tuple | None = None) -> Session:
    """讀取並檢查一個 session。所有問題都列在 errors／warnings；有 errors 時 `analyse` 拒絕分析。
    only：只看這些組別（現場做完一組就檢查；最終分析必須讀全部）。"""
    d = Path(path)
    err, warn = [], []
    try:
        m = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
        text = (d / "plan.csv").read_text(encoding="utf-8")
        ttext = (d / "trials.csv").read_text(encoding="utf-8-sig")
    except (OSError, json.JSONDecodeError) as e:
        return Session(d, {}, [], {}, [f"無法讀取必要檔案：{e}"])
    for k in ("protocol", "synthetic", "setup", "plan_sha256", "safety", "instrument", "log_rate_hz"):
        if k not in m:
            err.append(f"manifest 缺少 {k}")
    if err:
        return Session(d, m, [], {}, err)
    if m["protocol"] != PROTOCOL:
        err.append(f"協定版本 {m['protocol']} 與程式 {PROTOCOL} 不同")
    if not isinstance(m["synthetic"], bool):
        err.append("manifest.synthetic 必須是 true 或 false")
    if m["setup"].get("robot") not in ROBOTS:
        err.append(f"未知的機器人型號 {m['setup'].get('robot')!r}")
        return Session(d, m, [], {}, err)
    if plan_hash(text) != m["plan_sha256"]:
        err.append("plan.csv 的雜湊與 manifest 不同：計畫在鎖定後被修改")
    no = [k for k in SAFETY_ITEMS if m["safety"].get(k) is not True]
    if no:
        err.append(f"安全確認未完成：{', '.join(no)}")
    u = m["instrument"].get("uncertainty_mm")
    if not isinstance(u, (int, float)) or not 0 < u < 5:
        err.append("instrument.uncertainty_mm 未填（量測不確定度，mm）")
    else:
        lim = 0.25 * ROBOTS[m["setup"]["robot"]].rp_mm
        if u > lim:
            warn.append(f"儀器不確定度 {u:g} mm 超過重複精度規格的 25 %（{lim:g} mm），E1R 的結果會偏大")
    plan = list(csv.DictReader(io.StringIO(text)))
    for p in plan:
        p["needs_log"] = int(p["needs_log"])
    ids = {p["trial_id"]: p for p in plan}
    known = set(ids)
    if only:
        plan = [p for p in plan if p["exp"] in only]
        ids = {p["trial_id"]: p for p in plan}
    trials: dict = {}
    for i, r in enumerate(csv.DictReader(io.StringIO(ttext)), start=2):
        tid = (r.get("trial_id") or "").strip()
        if tid in known and tid not in ids:
            continue
        if tid not in ids:
            err.append(f"trials.csv 第 {i} 列：計畫中沒有 {tid!r}")
            continue
        if tid in trials:
            err.append(f"trials.csv 第 {i} 列：{tid} 重複")
            continue
        trials[tid] = _trial(r, ids[tid], d, err, float(m["log_rate_hz"]))
    lost = [k for k in ids if k not in trials]
    if lost:
        err.append(f"trials.csv 少了 {len(lost)} 個計畫中的試驗（例：{lost[0]}）；未執行也要留一列並寫原因")
    for exp in dict.fromkeys(p["exp"] for p in plan):
        rs = [trials[p["trial_id"]] for p in plan if p["exp"] == exp and p["trial_id"] in trials]
        ex, done = sum(r["exclude"] for r in rs), sum(r["done"] for r in rs)
        if done and ex / done > 0.1:
            warn.append(f"{exp}：剔除 {ex}/{done} 次，超過 10 %，結論須附未剔除的結果")
    s = Session(d, m, plan, trials, err, warn)
    if not err:
        _check_spread(s)
        _check_grip(s)
        _check_fk(s)
    return s


def _check_grip(s: Session, tol: float = 0.03) -> None:
    """E3F 的命令力須等於比例 × 由 E3M、E3C 算出的下限（`grip_command`）。"""
    f, m, c = s.rows("E3F"), s.rows("E3M"), s.rows("E3C")
    if not f:
        return
    if not (len(m) > 1 and len(c) > 1):
        s.errors.append("E3F 需要先完成 E3M 與 E3C 才能換算命令力")
        return
    mu, g = _mu(m)["value"], _gain(c)["value"]
    for r in f:
        want = grip_command(float(r["level"]), s.setup.grip_mass, mu, g)
        if abs(r["value"] / want - 1) > tol:
            s.errors.append(f"{r['trial_id']}：命令力 {r['value']:g} N 與計畫比例換算的 {want:g} N 不符")
            return


def _mu(rows) -> dict:
    return friction_from_incline([r["value"] for r in rows])


def _gain(rows) -> dict:
    return force_gain([float(r["level"]) for r in rows], [r["value"] for r in rows])


def _check_spread(s: Session, lim_mm: float = 2.0) -> None:
    """E1R／E1U 同一位姿的讀數散布 > 2 mm：單位可能是 µm，或位姿編號填錯。"""
    for exp in ("E1R", "E1U"):
        g: dict = {}
        for r in s.rows(exp):
            g.setdefault(r["level"], []).append([r["x_mm"], r["y_mm"], r["z_mm"]])
        for k, v in g.items():
            a = np.array(v)
            d = np.linalg.norm(a - np.median(a, 0), axis=1).max()
            if d > lim_mm:
                s.errors.append(f"{exp} {k}：讀數散布 {d:.1f} mm，單位可能不是 mm 或位姿編號填錯")


def _num(v):
    v = (v or "").strip()
    return None if v == "" else float(v)


def _trial(r: dict, p: dict, d: Path, err: list, rate: float) -> dict:
    tid, exp = p["trial_id"], p["exp"]
    out = {
        "log": (r.get("log") or "").strip(),
        "reason": (r.get("reason") or "").strip(),
        "done": (r.get("done") or "").strip() == "1",
        "exclude": (r.get("exclude") or "").strip() == "1",
    }
    for k in ("x_mm", "y_mm", "z_mm", "value", "success"):
        try:
            out[k] = _num(r.get(k))
        except ValueError:
            err.append(f"{tid}：{k} 不是數字（{r.get(k)!r}）")
            out[k] = None
    if not out["done"]:
        if out["reason"] not in SKIP_REASONS:
            err.append(f"{tid}：未執行但 reason 不在 {SKIP_REASONS}")
        return out
    if out["exclude"]:
        if out["reason"] not in EXCLUDE_REASONS:
            err.append(f"{tid}：剔除但 reason 不在 {EXCLUDE_REASONS}")
        return out
    for k in _FIELDS[exp]:
        if out[k] is None:
            err.append(f"{tid}：缺少 {k}")
        elif not np.isfinite(out[k]):
            err.append(f"{tid}：{k} 不是有限值")
    if out["success"] is not None and out["success"] not in (0.0, 1.0):
        err.append(f"{tid}：success 只能是 0 或 1")
    if exp in _RANGE and out[_RANGE[exp][0]] is not None:
        k, lo, hi, msg = _RANGE[exp]
        if not lo <= out[k] <= hi:
            err.append(f"{tid}：{k} = {out[k]:g} 超出 [{lo:g}, {hi:g}]；{msg}")
    if exp == "E4" and out["x_mm"] is not None and out["y_mm"] is not None and out["success"] == 1:
        if np.hypot(out["x_mm"], out["y_mm"]) > 20:
            err.append(f"{tid}：記為成功但放置誤差超過 20 mm")
    if p["needs_log"]:
        f = d / out["log"]
        if not out["log"] or not f.is_file():
            err.append(f"{tid}：找不到紀錄檔 {out['log']!r}")
        elif f.resolve().parent != (d / "logs").resolve():
            err.append(f"{tid}：紀錄檔必須放在 logs/ 下")
        else:
            try:
                lg = read_log(f, rate)
                if exp == "E2" and any(c not in lg.col for c in CMD_COLS):
                    err.append(f"{tid}：E2 需要命令角 {CMD_COLS[0]}…（見 RTDE 配方）")
                if exp == "E5":
                    if MARK not in lg.col:
                        raise LogError(f"E5 需要標記欄 {MARK}")
                    motion_time(lg)
                if lg.meta["drop_frac"] > 0.2:
                    err.append(f"{tid}：掉包 {lg.meta['drop_frac']:.0%} 超過 20 %")
                if "safety_status" in lg.col and np.any(lg.col["safety_status"] != 1):
                    err.append(f"{tid}：紀錄期間安全狀態不是 NORMAL，應剔除並寫原因")
            except LogError as e:
                err.append(f"{tid}：{e}")
    return out


def check_paths(st: Setup, plan: list[dict]) -> list[str]:
    """E1／E2／E5 的關節空間移動（依計畫順序）是否全部無碰撞：手臂＋夾爪對工作台與自身，
    逐段以 T110 的保證式邊檢查證明（`CollisionChecker.edge_free`）。回傳有問題的試驗編號。"""
    from .planning import Box, CollisionChecker

    table = Box((st.centre[0], 0.0, st.table_z / 2), (0.25, 0.35, st.table_z / 2), "table")
    cc = CollisionChecker([table], robot=st.spec.model())
    try:
        bad, q = [], _ik_near(st.spec.model(), flange_of(st.centre, _tool(0, 0)), Q_REF)
        seen: dict = {}
        x = e2_command(np.arange(0, 25, 2e-3))
        e2 = (x.min(), x.max(), 0.0)  # 單軸激勵的位移範圍，做完回到 q0
        for p in plan:
            d = parse_detail(p["detail"])
            way = [d[k] for k in ("q", "qa", "qb") if k in d and p["exp"] in ("E1R", "E1A", "E5")]
            if p["exp"] == "E2":
                way = [np.array(d["q0"]) + np.eye(6)[int(d["joint"]) - 1] * x for x in e2]
            for w in way:
                key = (tuple(q), tuple(w))
                if key not in seen:
                    seen[key] = cc.edge_free(np.asarray(q), np.asarray(w))
                if not seen[key]:
                    bad.append(p["trial_id"])
                q = w
        return bad
    finally:
        cc.close()


def tcp_speeds(st: Setup, plan: list[dict]) -> dict:
    """計畫中每一次移動（E1R、E1A、E5、E4）的最大 TCP 速度 [m/s]，{組別: 最大值}；E4 含 movel。
    沿關節直線取 41 點，|v| = |J_v Δq| · (導引軸速度/導引軸位移)；TCP 含夾爪長度。"""
    r, out = st.spec.model(), {}

    def peak(qa, qb, v):
        qa, qb = np.asarray(qa, float), np.asarray(qb, float)
        d = float(np.max(np.abs(qb - qa)))
        if d < 1e-9:
            return 0.0
        p = (fk_batch(r, qa + np.linspace(0, 1, 41)[:, None] * (qb - qa)) @ T_TCP)[:, :3, 3]
        return float(np.linalg.norm(np.diff(p, axis=0), axis=1).max() * 40 * v / d)

    q = _ik_near(r, flange_of(st.centre, _tool(0, 0)), Q_REF)
    for p in plan:
        d, e = parse_detail(p["detail"]), p["exp"]
        moves = []
        if e in ("E1R", "E1A"):
            moves, q = [(q, d["q"], d["v"])], d["q"]
        elif e == "E5":
            moves, q = [(q, d["qa"], d["v"]), (d["qa"], d["qb"], d["v"])], d["qb"]
        elif e == "E4":
            out[e] = max(out.get(e, 0.0), st.speed_line)  # movel
            sg = [s for s in e4_segments(st, d["pick"], d["place"]) if "q" in s]
            moves = [
                (a["q"], b["q"], st.joint_speed)
                for a, b in zip(sg, sg[1:], strict=False)
                if b["cmd"] == "movej"
            ]
        for a, b, v in moves:
            out[e] = max(out.get(e, 0.0), peak(a, b, v))
    return out


def pose_rotvec(T) -> np.ndarray:
    """4×4 → UR 的 (x, y, z, rx, ry, rz)。"""
    return np.concatenate([T[:3, 3], Rotation.from_matrix(T[:3, :3]).as_rotvec()])


def fk_batch(r: SixAxisRobot, Q) -> np.ndarray:
    """多筆關節角的 FK，(n, 6) → (n, 4, 4)（標準 DH 連乘；與 `SixAxisRobot.fk` 相同）。"""
    Q = np.atleast_2d(np.asarray(Q, float))
    T = np.tile(np.eye(4), (len(Q), 1, 1))
    for i in range(6):
        c, s_, ca, sa = np.cos(Q[:, i]), np.sin(Q[:, i]), np.cos(r.alpha[i]), np.sin(r.alpha[i])
        A = np.zeros_like(T)
        A[:, 0] = np.column_stack([c, -s_ * ca, s_ * sa, r.a[i] * c])
        A[:, 1] = np.column_stack([s_, c * ca, -c * sa, r.a[i] * s_])
        A[:, 2, 1], A[:, 2, 2], A[:, 2, 3], A[:, 3, 3] = sa, ca, r.d[i], 1.0
        T = T @ A
    return T


def fk_tcp(r: SixAxisRobot, q, tcp_offset) -> np.ndarray:
    """以 DH 模型算 TCP 位姿（4×4）。UR 基座座標與本專案 DH 相同；法蘭後接 manifest 的 tcp_offset。"""
    off = np.eye(4)
    off[:3, :3] = Rotation.from_rotvec(tcp_offset[3:]).as_matrix()
    off[:3, 3] = tcp_offset[:3]
    return r.fk(q) @ off


def _check_fk(s: Session, lim_mm: float = 10.0) -> None:
    """以一個紀錄檔比對「DH 模型 FK(actual_q)」與控制器回報的 TCP：差 > 10 mm 表示型號、TCP 或座標設錯。"""
    r = s.setup.spec.model()
    for p in s.rows("E1A")[:1] + s.rows("E2")[:1]:
        lg = read_log(s.log_path(p))
        T = fk_tcp(r, lg.vec("actual_q")[0], s.manifest["tcp_offset"])
        e = np.linalg.norm(T[:3, 3] - lg.vec("actual_TCP_pose")[0, :3]) * 1e3
        if e > lim_mm:
            s.errors.append(
                f"{p['trial_id']}：FK 模型與控制器的 TCP 相差 {e:.1f} mm；檢查型號、TCP 偏移與單位"
            )
            return


# ---------------------------------------------------------------------- 估計式
def est(value, lo, hi, n, **kw) -> dict:
    return {"value": float(value), "lo": float(lo), "hi": float(hi), "n": int(n), **kw}


def mean_ci(x, conf: float = CONF) -> dict:
    x = np.asarray(x, float)
    h = stats.t.ppf(0.5 + conf / 2, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return est(x.mean(), x.mean() - h, x.mean() + h, len(x), sd=float(x.std(ddof=1)))


def geo_ci(x, conf: float = CONF) -> dict:
    """正值量的幾何平均與區間（對數尺度的 t 區間）。頻寬遠高於激勵頻帶時 ω_n 的散布是倍數型的。"""
    e = mean_ci(np.log(np.asarray(x, float)), conf)
    return est(*(np.exp(e[k]) for k in ("value", "lo", "hi")), e["n"])


def rp_maxwell(sigma: float) -> float:
    """各軸 N(0, σ²) 時的理論 RP＝E[l] + 3 sd[l]。"""
    return float(sigma * (np.sqrt(8 / np.pi) + 3 * np.sqrt(3 - 8 / np.pi)))


def repeatability(groups: list, conf: float = CONF) -> dict:
    """ISO 9283 RP。groups：每個位姿一個 (n, 3) 陣列 [mm]。回傳合併估計與逐位姿 RP。"""
    ls, per = [], []
    for g in groups:
        g = np.asarray(g, float)
        n = len(g)
        li = np.linalg.norm(g - g.mean(0), axis=1)
        per.append(float(li.mean() + 3 * li.std(ddof=1)))
        ls.append(li * np.sqrt(n / (n - 1)))
    x = np.concatenate(ls)
    m2, m3, m4 = (np.mean((x - x.mean()) ** k) for k in (2, 3, 4))
    rp = x.mean() + 3 * np.sqrt(m2)
    se = np.sqrt((m2 + 9 * (m4 - m2**2) / (4 * m2) + 3 * m3 / np.sqrt(m2)) / len(x))
    h = np.exp(stats.norm.ppf(0.5 + conf / 2) * se / rp)  # 對數尺度，RP > 0
    return est(rp, rp / h, rp * h, len(x), per_pose=per, rp_max=max(per))


def rigid_fit(P, Q) -> tuple[np.ndarray, np.ndarray]:
    """最小平方剛體配準 Q ≈ R P + t（Kabsch 1976 / Umeyama 1991，不含比例）。"""
    P, Q = np.asarray(P, float), np.asarray(Q, float)
    pc, qc = P.mean(0), Q.mean(0)
    U, _, Vt = np.linalg.svd((P - pc).T @ (Q - qc))
    D = np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))])
    R = Vt.T @ D @ U.T
    return R, qc - R @ pc


def _rms(P, Q) -> float:
    R, t = rigid_fit(P, Q)
    return float(np.sqrt(np.sum((Q - (P @ R.T + t)) ** 2) / (len(P) - 2)))


def abs_accuracy(P, Q, conf: float = CONF) -> dict:
    """P：模型位置 (N, 3)，Q：量測位置（各位姿已對重複取平均）。
    回傳配準殘差 RMS 與逐位姿 jackknife 區間（對數尺度）。"""
    P, Q = np.asarray(P, float), np.asarray(Q, float)
    n, th = len(P), _rms(P, Q)
    if th < 1e-9:
        return est(th, th, th, n)
    jk = np.array([np.log(_rms(np.delete(P, i, 0), np.delete(Q, i, 0))) for i in range(n)])
    se = np.sqrt((n - 1) / n * np.sum((jk - jk.mean()) ** 2))
    h = stats.t.ppf(0.5 + conf / 2, n - 1) * se
    return est(th, th * np.exp(-h), th * np.exp(h), n)


def harmonic_fit(t, x, w) -> np.ndarray:
    """對已知角頻率 w 以最小平方擬合 x(t) ≈ c0 + Re Σ X_k e^{jω_k t}，回傳複振幅 X_k。
    x 可為 (n,) 或 (n, m)（m 個訊號共用時間戳，回傳 (K, m)）。取樣涵蓋整數個週期時各行近似正交，
    正規方程的條件數接近 1，直接求解即可。"""
    t = np.asarray(t, float)
    a = np.multiply.outer(t - t[0], w)
    A = np.column_stack([np.ones(len(t)), np.cos(a), np.sin(a)])
    c = np.linalg.solve(A.T @ A, A.T @ np.asarray(x, float))
    k = len(w)
    return c[1 : k + 1] - 1j * c[k + 1 :]


def servo_model(w, wn, zeta, td):
    s = 1j * np.asarray(w, float)
    return np.exp(-s * td) * wn**2 / (s * s + 2 * zeta * wn * s + wn**2)


def servo_fit(w, H) -> dict:
    """由頻率響應擬合 (ω_n, ζ, T_d)。多個起始值，取殘差最小者。"""
    w, H = np.asarray(w, float), np.asarray(H)

    def res(p):
        e = servo_model(w, np.exp(p[0]), np.exp(p[1]), p[2]) - H
        return np.concatenate([e.real, e.imag])

    best = None
    for wn0 in (8.0, 60.0):
        for td0 in (0.005, 0.05):
            o = optimize.least_squares(
                res,
                [np.log(wn0), np.log(0.9), td0],
                bounds=([np.log(0.5), np.log(0.05), 0.0], [np.log(2000), np.log(20), 0.6]),
                x_scale=[1, 1, 0.02],
            )
            if best is None or o.cost < best.cost:
                best = o
    wn, ze = np.exp(best.x[:2])
    return {
        "wn": float(wn),
        "zeta": float(ze),
        "td": float(best.x[2]),
        "rms": float(np.sqrt(2 * best.cost / len(w))),
        "t_eq": float(best.x[2] + 2 * ze / wn),
    }


def servo_from_log(lg: Log, joint: int, lines=E2_LINES, f0=E2_F0, skip: float = 5.0) -> dict:
    """E2：去掉第一個週期（暫態），以命令角與實際角的複振幅比求 H。"""
    i = joint - 1
    k = lg.t >= lg.t[0] + skip
    w = 2 * np.pi * f0 * np.asarray(lines, float)
    X = harmonic_fit(lg.t[k], np.column_stack([lg.cmd[k, i], lg.vec("actual_q")[k, i]]), w)
    H = X[:, 1] / X[:, 0]
    return {
        **servo_fit(w, H),
        "w": w.tolist(),
        "H_abs": np.abs(H).tolist(),
        "H_arg": np.unwrap(np.angle(H)).tolist(),
    }


def logistic50(x, y, conf: float = CONF) -> dict:
    """Firth 懲罰 logistic 迴歸的 50 % 轉折點與輪廓概似區間。

    參數 (x₅₀, 斜率 b)，p = 1/(1 + e^{−b(x − x₅₀)})。|I| 用原參數 (a, b) 的 Fisher 資訊（Firth 1993 的懲罰）。
    以二維格點求輪廓（資料先依水準彙總），對完全分離的資料也有限。全部成功或全部失敗時轉折點不在量測範圍內：
    回傳 value = NaN、區間為無界，並以 ``side`` 說明在哪一側。"""
    x, y = np.asarray(x, float), np.asarray(y, float)
    lv, inv = np.unique(x, return_inverse=True)
    n = np.bincount(inv).astype(float)
    k = np.bincount(inv, y)
    if y.min() == y.max():
        return est(np.nan, -np.inf, np.inf, len(x), side="all_success" if y[0] else "all_fail")
    inc = np.corrcoef(x, y)[0, 1] >= 0
    span, gap = np.ptp(lv), np.min(np.diff(lv))
    X = np.linspace(lv[0] - 0.5 * span, lv[-1] + 0.5 * span, 401)
    for it in range(2):
        B = np.exp(np.linspace(np.log(0.5 / span), np.log(40 / gap), 81)) * (1 if inc else -1)
        e = B[None, :, None] * (lv[None, None, :] - X[:, None, None])
        lp, lq = -np.logaddexp(0, -e), -np.logaddexp(0, e)
        ll = (k * lp + (n - k) * lq).sum(-1)
        w = n * np.exp(lp + lq)
        I0, I1, I2 = w.sum(-1), (w * lv).sum(-1), (w * lv * lv).sum(-1)
        with np.errstate(divide="ignore"):
            pl = ll + 0.5 * np.log(np.maximum(I0 * I2 - I1 * I1, 1e-300))
        prof = pl.max(1)
        cut = prof.max() - stats.chi2.ppf(conf, 1) / 2
        ok = np.flatnonzero(prof >= cut)
        if it == 0:  # 第二輪縮到區間附近，提高格點解析度
            lo, hi = X[max(ok[0] - 1, 0)], X[min(ok[-1] + 1, len(X) - 1)]
            X = np.linspace(lo, hi, 401)
    j = int(prof.argmax())
    edge = [
        v
        for v, c in (("lo", ok[0] == 0 and prof[0] > cut), ("hi", ok[-1] == len(X) - 1 and prof[-1] > cut))
        if c
    ]
    return est(
        X[j],
        X[ok[0]],
        X[ok[-1]],
        len(x),
        slope=float(B[int(pl[j].argmax())]),
        open=edge,
        levels=lv.tolist(),
        n_level=n.astype(int).tolist(),
        k_level=k.astype(int).tolist(),
    )


def mover(parts: list[tuple[dict, float]], conf: float = CONF) -> dict:
    """獨立估計的線性組合 Σ c_i θ_i 的區間（MOVER；Zou & Donner 2008）。"""
    v = sum(c * e["value"] for e, c in parts)
    lo = hi = 0.0
    for e, c in parts:
        a, b = (e["lo"], e["hi"]) if c >= 0 else (e["hi"], e["lo"])
        lo += (c * (e["value"] - a)) ** 2
        hi += (c * (b - e["value"])) ** 2
    return est(v, v - np.sqrt(lo), v + np.sqrt(hi), min(e["n"] for e, _ in parts))


def _log(e: dict) -> dict:
    return {**e, **{k: float(np.log(e[k])) for k in ("value", "lo", "hi")}}


def friction_from_incline(deg, conf: float = CONF) -> dict:
    """斜面法：開始滑動的角度 θ，μ = tan θ。"""
    return mean_ci(np.tan(np.radians(np.asarray(deg, float))), conf)


def force_gain(cmd, meas, conf: float = CONF) -> dict:
    """夾持力校正 F_meas = g F_cmd（過原點；相對誤差模型，等同逐次比值的平均）。"""
    return mean_ci(np.asarray(meas, float) / np.asarray(cmd, float), conf)


def grip_ratio(F50: dict, mu: dict, gain: dict, mass: float) -> dict:
    """κ = F₅₀·g / (m g₀/(2μ))：實際轉折力與 Coulomb 下限的比值（F₅₀ 為命令值，g 為校正增益）。"""
    e = mover([(_log(F50), 1.0), (_log(mu), 1.0), (_log(gain), 1.0)])
    c = np.log(2 / (mass * G))
    return est(*(np.exp(e[k] + c) for k in ("value", "lo", "hi")), e["n"])


def half_width(neg: dict, pos: dict) -> tuple[dict, dict]:
    """兩側轉折 x₋ < 0 < x₊ → 半寬 (x₊ − x₋)/2 與中心 (x₊ + x₋)/2。"""
    return mover([(pos, 0.5), (neg, -0.5)]), mover([(pos, 0.5), (neg, 0.5)])


def motion_time(lg: Log) -> float:
    """一次動作指令的佔用時間：標記 `MARK` 為 1 的時間（含指令延遲與到位確認）。
    以標記而不是 actual_qd 計時，因為相鄰指令之間的空檔也算在週期內。"""
    k = lg.col[MARK] > 0.5
    if not k.any() or k[0] or k[-1] or np.sum(np.diff(k.astype(int)) == 1) != 1:
        raise LogError(f"{MARK} 應該剛好有一段為 1，且紀錄前後為 0")
    i = np.flatnonzero(k)
    return float(lg.t[i[-1] + 1] - lg.t[i[0]])


def time_law(T_model, T_meas, cell, conf: float = CONF) -> dict:
    """T_meas = c + β T_model。先對同一條件的重複取平均（重複之間不獨立），再做最小平方。"""
    cs = sorted(set(cell))
    cell = np.asarray(cell)
    X = np.array([np.mean(np.asarray(T_model)[cell == c]) for c in cs])
    Y = np.array([np.mean(np.asarray(T_meas)[cell == c]) for c in cs])
    r = stats.linregress(X, Y)
    q = stats.t.ppf(0.5 + conf / 2, len(X) - 2)
    res = Y - r.intercept - r.slope * X
    return {
        "beta": est(r.slope, r.slope - q * r.stderr, r.slope + q * r.stderr, len(X)),
        "c": est(
            r.intercept, r.intercept - q * r.intercept_stderr, r.intercept + q * r.intercept_stderr, len(X)
        ),
        "resid_sd_s": float(res.std(ddof=2)),
    }


def success_ci(k: int, n: int, conf: float = CONF) -> dict:
    """Wilson 區間；k = n 時上界為 1、k = 0 時下界為 0（公式的精確值，避免浮點捨入成 0.9999…）。"""
    lo, hi = wilson(k, n, conf)
    return est(k / n, 0.0 if k == 0 else lo, 1.0 if k == n else hi, n, k=int(k))


# ---------------------------------------------------------------------- 判定
def verdict(e: dict, band) -> str:
    """band = [lo, hi]（None＝無界）。見模組說明；區間為 NaN 或無界時一律 inconclusive。"""
    lo = -np.inf if band[0] is None else band[0]
    hi = np.inf if band[1] is None else band[1]
    if not (np.isfinite(e["lo"]) and np.isfinite(e["hi"])):
        return "inconclusive"
    if e["lo"] >= lo and e["hi"] <= hi:
        return "agree"
    if e["hi"] < lo or e["lo"] > hi:
        return "differ"
    return "inconclusive"


VERDICT_ZH = {"agree": "一致", "differ": "不同", "inconclusive": "無法判定", "missing": "未執行"}


def load_expected(path, st: Setup | None = None) -> dict:
    """讀模擬預期值與容許帶（`docs/realrobot/data/expected.json`），並代入與現場設定有關的兩項：
    重複精度的規格（依機型）、閉合方向容許偏移的幾何值 (開口 − 工件寬)/2。"""
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    if st is not None:
        m, half = d["metrics"], jaw_margin(st)
        m["rp_mm"] |= {"value": st.spec.rp_mm, "band": [0, st.spec.rp_mm]}
        m["jaw_half_mm"] |= {"value": half, "band": [half - 1.0, half + 1.0]}
    return d


def analyse(s: Session, expected: dict) -> dict:
    """整個 session 的分析。有檢查錯誤時拒絕（不做部分分析，避免挑資料）。"""
    if s.errors:
        raise ValueError(f"資料檢查有 {len(s.errors)} 個錯誤，先修正再分析：{s.errors[0]}")
    st, m = s.setup, s.manifest
    out: dict = {
        "session": m.get("session_id"),
        "synthetic": m["synthetic"],
        "robot": st.robot,
        "metrics": {},
        "extra": {},
        "warnings": list(s.warnings),
    }
    M, X = out["metrics"], out["extra"]
    xyz = lambda rs: np.array([[r["x_mm"], r["y_mm"], r["z_mm"]] for r in rs], float)  # noqa: E731

    if rs := s.rows("E1R"):
        g = {}
        for r in rs:
            g.setdefault(r["level"], []).append(r)
        M["rp_mm"] = repeatability([xyz(v) for v in g.values()])
        if u := s.rows("E1U"):
            X["rp_instrument_mm"] = repeatability([xyz(u)])
        X["drift_mm"] = _drift(g, xyz)
    if rs := s.rows("E1A"):
        r_, off = st.spec.model(), m["tcp_offset"]
        P, C, Q, lv, dfk = [], [], [], [], []
        for r in rs:
            lg = read_log(s.log_path(r))
            q = lg.vec("actual_q").mean(0)
            P.append(fk_tcp(r_, q, off)[:3, 3] * 1e3)
            C.append(lg.vec("actual_TCP_pose")[:, :3].mean(0) * 1e3)
            Q.append([r["x_mm"], r["y_mm"], r["z_mm"]])
            lv.append(r["level"])
            dfk.append(np.linalg.norm(P[-1] - C[-1]))
        lv = np.array(lv)
        by = lambda A: np.array([np.mean(np.array(A)[lv == k], axis=0) for k in sorted(set(lv))])  # noqa: E731
        M["abs_rms_mm"] = abs_accuracy(by(P), by(Q))
        X["abs_rms_controller_mm"] = abs_accuracy(by(C), by(Q))
        X["fk_vs_controller_mm"] = mean_ci(by(np.array(dfk)[:, None])[:, 0])
    if rs := s.rows("E2"):
        fits = [
            {**servo_from_log(read_log(s.log_path(r)), int(r["d_joint"])), "joint": int(r["d_joint"])}
            for r in rs
        ]
        per = {
            j: {
                k: (geo_ci if k in ("wn", "zeta") else mean_ci)([f[k] for f in fits if f["joint"] == j])
                for k in ("td", "wn", "zeta", "t_eq")
            }
            for j in sorted({f["joint"] for f in fits})
        }
        X["servo"] = {"per_joint": {f"J{j}": v for j, v in per.items()}, "fits": fits}
        worst = max(per, key=lambda j: per[j]["td"]["value"])
        M["td_ms"] = {
            k: (v * 1e3 if k in ("value", "lo", "hi", "sd") else v) for k, v in per[worst]["td"].items()
        }
        M["wn"] = min((v["wn"] for v in per.values()), key=lambda e: e["value"])
    mu = _mu(s.rows("E3M")) if s.rows("E3M") else None
    gain = _gain(s.rows("E3C")) if s.rows("E3C") else None
    if gain:
        M["force_gain"] = gain
    if (rs := s.rows("E3F")) and mu and gain:
        F50 = logistic50([r["value"] for r in rs], [r["success"] for r in rs])
        X["F50_cmd_N"], X["mu"] = F50, mu
        M["kappa"] = (
            grip_ratio(F50, mu, gain, st.grip_mass)
            if np.isfinite(F50["value"])
            else est(np.nan, -np.inf, np.inf, F50["n"], side=F50["side"])
        )
    if rs := s.rows("E5"):
        T = [motion_time(read_log(s.log_path(r))) for r in rs]
        tl = time_law([r["d_T_model"] for r in rs], T, [r["level"] for r in rs])
        M["time_beta"], X["time_c_s"], X["time_resid_sd_s"] = tl["beta"], tl["c"], tl["resid_sd_s"]
        X["time_points"] = [[float(r["d_T_model"]), t] for r, t in zip(rs, T, strict=True)]
    if rs := s.rows("E4"):
        e = np.array([np.hypot(r["x_mm"], r["y_mm"]) for r in rs])
        ok = np.array([r["success"] for r in rs], float)
        M["place_success"] = success_ci(int(ok.sum()), len(ok))
        if ok.sum() >= 2:
            M["place_err_mm"] = mean_ci(e[ok == 1])
        X["place_bias_mm"] = [mean_ci([r[k] for r in rs if r["success"]]) for k in ("x_mm", "y_mm")]
        if "time_beta" in M and (g5 := s.rows("E5G")):
            tg = mean_ci([r["value"] for r in g5])
            pred = np.array(
                [
                    M["time_beta"]["value"] * r["d_T_moves"]
                    + X["time_c_s"]["value"] * r["d_n_moves"]
                    + tg["value"]
                    for r in rs
                ]
            )
            X["grip_release_s"] = tg
            M["cycle_err_pct"] = mean_ci((np.array([r["value"] for r in rs]) - pred) / pred * 100)
    if rs := s.rows("E6Y"):
        side = {sg: [r for r in rs if np.sign(float(r["level"])) == sg] for sg in (-1, 1)}
        fit = {
            sg: logistic50([float(r["level"]) for r in v], [r["success"] for r in v])
            for sg, v in side.items()
        }
        X["jaw_sides"] = {"neg": fit[-1], "pos": fit[1]}
        if all(np.isfinite(f["value"]) for f in fit.values()):
            M["jaw_half_mm"], X["jaw_centre_mm"] = half_width(fit[-1], fit[1])
        else:
            M["jaw_half_mm"] = est(np.nan, -np.inf, np.inf, len(rs))
    if rs := s.rows("E6D"):
        d50 = logistic50([float(r["level"]) for r in rs], [r["success"] for r in rs])
        X["delay50_added_ms"] = d50
        base = M["td_ms"]["value"] if "td_ms" in M else 0.0
        M["delay50_ms"] = {**d50, **{k: d50[k] + base for k in ("value", "lo", "hi")}}
    for k in ("kappa", "jaw_half_mm", "delay50_ms"):
        if k in M and not np.isfinite(M[k]["value"]):
            out["warnings"].append(f"{k}：某一側全部成功或全部失敗，轉折點在測試範圍之外，需擴大水準重測")
    for k, spec in expected["metrics"].items():
        if k in M:
            M[k]["expected"], M[k]["band"] = spec["value"], spec["band"]
            M[k]["verdict"] = verdict(M[k], spec["band"])
        else:
            M[k] = {
                "value": None,
                "lo": None,
                "hi": None,
                "n": 0,
                "expected": spec["value"],
                "band": spec["band"],
                "verdict": "missing",
            }
    out["counts"] = {v: sum(x.get("verdict") == v for x in M.values()) for v in VERDICT_ZH}
    out["excluded"] = [{"trial_id": k, "reason": t["reason"]} for k, t in s.trials.items() if t["exclude"]]
    out["skipped"] = sum(not t["done"] for t in s.trials.values())
    return out


def _drift(groups: dict, xyz) -> dict:
    """E1R 漂移：各位姿前 1/3 與後 1/3 循環重心的距離（未修正雜訊；> RP 的 1/2 時應延長暖機再測）。"""
    d = []
    for v in groups.values():
        a = xyz(sorted(v, key=lambda r: int(r["rep"])))
        k = max(len(a) // 3, 1)
        d.append(float(np.linalg.norm(a[:k].mean(0) - a[-k:].mean(0))))
    return {"max": max(d), "mean": float(np.mean(d))}


def gate_delay(an: dict) -> bool:
    """E2 → E6D 的關卡：時間延遲與伺服頻寬都不是 differ 才執行閉迴路延遲試驗。"""
    return all(an["metrics"].get(k, {}).get("verdict") != "differ" for k in ("td_ms", "wn"))


def report_md(an: dict, expected: dict) -> str:
    """一個 session 的文字報告（合成資料會在標題明確標示）。"""
    tag = "（**合成資料，不是實機結果**）" if an["synthetic"] else ""
    L = [
        f"# 實機驗證分析：{an['session']}{tag}",
        "",
        f"機器人：{an['robot']}；協定：{PROTOCOL}",
        "",
        "| 指標 | 量測 [95 % 區間] | 模擬預期 | 容許帶 | n | 判定 |",
        "|---|---|---|---|---|---|",
    ]
    f = lambda v: "—" if v is None or not np.isfinite(v) else f"{v:.3g}"  # noqa: E731
    for k, sp in expected["metrics"].items():
        e = an["metrics"][k]
        b = sp["band"]
        L.append(
            f"| {sp['label']} | {f(e['value'])} [{f(e['lo'])}, {f(e['hi'])}] | {f(sp['value'])} | "
            f"{f(b[0]) if b[0] is not None else '−∞'} 到 {f(b[1]) if b[1] is not None else '∞'} | {e['n']} | "
            f"{VERDICT_ZH[e['verdict']]} |"
        )
    L += ["", f"未執行 {an['skipped']} 次；剔除 {len(an['excluded'])} 次。"]
    L += [f"* 剔除 {e['trial_id']}：{e['reason']}" for e in an["excluded"]]
    L += [f"* 注意：{w}" for w in an["warnings"]]
    return "\n".join(L) + "\n"


def setup_from(d: dict) -> Setup:
    keep = {k: v for k, v in d.items() if re.fullmatch(r"[a-z_]+", k) and k in Setup.__dataclass_fields__}
    if "centre" in keep:
        keep["centre"] = tuple(keep["centre"])
    return Setup(**keep)


__all__ = [
    "E2_LINES",
    "E6D_LEVELS",
    "EXCLUDE_REASONS",
    "PROTOCOL",
    "ROBOTS",
    "SAFETY_ITEMS",
    "SKIP_REASONS",
    "Log",
    "LogError",
    "Session",
    "Setup",
    "abs_accuracy",
    "analyse",
    "check_paths",
    "e2_command",
    "tcp_speeds",
    "gate_delay",
    "load_expected",
    "load_session",
    "logistic50",
    "make_plan",
    "read_log",
    "repeatability",
    "report_md",
    "rtde_recipe",
    "servo_fit",
    "verdict",
    "write_log",
    "write_session",
]
