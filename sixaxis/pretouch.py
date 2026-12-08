"""F002 指尖預觸（pre-touch）感測與防護下降／閉合前指間檢查。

背景（F001 機制分解）：T208d/T304 取料前推移故障中，32 次取料失敗有 23 次閉合落空、6 次夾住時已傾斜/倒下；
主因是最後下降段時物件已被推離，指尖落在物件上把它壓倒，或閉合時先接觸的指墊邊角把偏心物件推倒。
抬升後的置中檢查（T208a）與放回（F001）都在傷害發生之後。

本模組提供在傷害之前發現的只讀感測（取樣在 `TaskCell` 的子步 hook 內，不額外推進模擬）：
1. 下降段預觸（`PreTouch.read`）：兩指墊下緣各 PT_NX × PT_NY 道朝工具方向的測距光束，
   預測「到達抓取高度時指墊下緣 − 表面」間隙 c = d − Δ + PT_ORIGIN；c < δ（連續 2 次）
   → 停止（設定點前移 q̇/ω_n、零速度）→ 上升 → 重拍 → 重規劃（避開被中止的 ψ）。
2. 閉合前指間檢查（`PreTouch.read_jaw` + `jaw_verdict`）：同型光束朝內，判斷物件是否跨過指墊中線、
   閉合方向偏心、曲面切點是否落在指墊邊欄。

`push_trial`：單一物件的受控推移試驗（推移高度 h、相對夾爪的位移向量可指定），驗證停止距離模型
s(h) = v·t_lat + v/ω_n 與指間判據；供單元測試與 `scripts/f002_report.py --control`。
"""

from __future__ import annotations

import numpy as np
import pybullet as pb

from .commands import CommandError
from .gripper import FINGER_LINKS, PAD_L, PAD_T, PAD_W, PAD_Z0
from .sorting import OPEN_W

# F002：指尖預觸（pre-touch）測距與防護下降（guarded descent）。
# 感測器：每個指墊下緣一組朝工具 z（下）方向的測距光束（多區 ToF 近接感測器的等效量；
# Hsiao 等 2009 以指尖光學近接感測做反應式抓取，Koyama 等 2018 指尖高速近接感測）。
# 光束格 PT_NX × PT_NY 均布於指墊下緣 20 × 10 mm（內縮 0.5 mm，不超出指墊外形
# → 命中＝指墊本身的掃掠體積內有表面），起點在下緣下方 PT_ORIGIN 處（避免命中自身）。
# 判據：剩餘下降量 Δ（量測 TCP − 目標 TCP）下，光束 j 的測距 d_j 預測最終「指墊下緣 − 表面」間隙
#   c_j = d_j − Δ + PT_ORIGIN；c_min < PT_MARGIN（含餘裕 δ）且連續 PT_DEBOUNCE 次 → 停止。
# 標稱抓取時指墊下緣高於台面 13–33 mm、鄰物已由 T111 2.5D 檢查排除在指墊範圍外（GRIP_MARGIN 4 mm），
# 故 c_min ≥ 13 mm。
# 停止：設定點改為 q* = q₀ + q̇₀/ω_n、零速度。令 x = q − q₀，計算力矩誤差動態
#   ẍ + 2ω_n ẋ + ω_n² (x − q̇₀/ω_n) = 0、x(0) = 0、ẋ(0) = q̇₀ → x(t) = (q̇₀/ω_n)(1 − e^{−ω_n t})：
#   單調趨近、無超越，停止行程 |q̇₀|/ω_n（TCP 同理 v/ω_n；ω_n = 60 rad/s、v = 0.5 m/s → 8.3 mm），
#   峰值減速度 ω_n|q̇₀|（t = 0）。若設定點取目前姿態 q₀（x(t) = q̇₀ t e^{−ω_n t}），行程縮為 v/(e ω_n)
#   但峰值減速度加倍為 2ω_n|q̇₀|，v = 0.5 m/s 時 J2 力矩達額定 103 %（開發中實測），故不採用。
# 防護距離：推移後指墊下緣離物件頂面 h 須 > v·t_lat + v/ω_n，
#   t_lat ≤ PT_EVERY·PT_DEBOUNCE·dt（取樣＋去彈跳）。
PT_NX, PT_NY = 5, 3
PT_INSET = 0.0005
PT_ORIGIN = 0.001
PT_RANGE = 0.20  # 量程 [m]（超出 → 無回波）
PT_SIGMA = 0.001  # 測距雜訊 σ [m]（每次取樣獨立高斯；亂數 [seed, 2002]，不動情境亂數）
PT_MARGIN = 0.005  # δ [m]
PT_EVERY = 5  # 取樣週期 [子步]（dt = 1 ms → 200 Hz）
PT_DEBOUNCE = 2
PT_SETTLE = 0.1  # 停止後靜置 [s]（> 5/ω_n）
PT_MAX_ABORT = 2  # 同一物件預觸中止超過此次數 → 計為一次取料失敗（避免無限重試）
# F002 閉合前指間檢查（jaw check）：同型感測器朝內
# （指墊內面 PT_NX 欄 × JAW_NZ 列，沿閉合方向，量程＝全開內距），
# 在下降段最後 JAW_ZONE 內的取樣（hook 內，不額外推進模擬 → 標稱時間逐位元不變）取最近 JAW_N 次平均。
# 指墊 i 第 x 欄輪廓 p_i(x) = 各列最小距離（物件面向指墊的最近點）。閉合前要求：
#   (1) 兩指中央欄皆命中（物件跨過指墊中線；否則閉合落空或只夾到邊角）；
#   (2) 閉合方向偏心 e_y = |p_L(0) − p_R(0)|/2 ≤ JAW_TOL_Y（偏心 e 時先接觸的指要把物件推 e 才夾住；
#       推力作用高度 h > r/μ 時物件先傾倒而非滑動——圓柱 r = 25 mm、接觸高度 ≈ 41 mm、
#       μ = 0.8（物件 0.8 × 台面 1.0）→ r/h = 0.61 < μ）；
#   (3) 曲面切點在指墊內：各指以命中欄最小平方擬合 p(x) ≈ a + b x + c x²；c > JAW_CURV（曲面：圓柱 r = 25 mm
#       的切點附近 c = 1/(2r) = 20 /m；平面 0）時切點 x_t = −b/(2c)，|x_t| > JAW_XT 即拒絕
#       （切點落在指墊半寬 10 mm 外或附近：指墊邊角斜向接觸，法向不過物件中心 → 物件被側推/擠出/推倒）。
#       命中欄 < 3（無法擬合）時，起伏 > JAW_FLAT 視為部分覆蓋的曲面而拒絕。
#   平面（方塊面）c ≈ 0，不受 (3) 限制；方塊沿指墊寬方向偏心由抬升後的置中檢查處理（F001）。
#   雜訊：單次 σ = 1 mm、JAW_N = 4 次平均 → 0.5 mm；
#   5 欄（間距 4.75 mm）擬合 σ_c ≈ 5.9 /m、圓柱 σ(x_t) ≈ 0.8 mm。
JAW_NZ = 3
JAW_ROWS = (-0.012, 0.0, 0.012)  # 相對指墊中心（沿指長方向）
JAW_ZONE = 0.001  # 剩餘下降 < 1 mm 才取樣 [m]
JAW_N = 4
JAW_TOL_Y = 0.008
JAW_CURV = 10.0  # [1/m]
JAW_XT = 0.008  # [m]
JAW_FLAT = 0.003  # [m]


class PreTouchStop(CommandError):
    """F002：預觸判定指墊將落在表面上 → 中止目前的直線運動（Executor 視為該指令失敗）。"""

    def __init__(self, message: str):
        super().__init__(0, "move_l", "PRETOUCH", message)


class PreTouch:
    """指尖預觸測距（只讀）。兩指墊下緣各 PT_NX × PT_NY 道光束，沿指連桿 z 軸（工具方向）向外。
    `read()` 回傳各光束量測距離 [m]（無回波＝inf），`rays()` 回傳 (起點, 單位方向)。"""

    def __init__(self, cid: int, robot_id: int, rng: np.random.Generator):
        self.cid, self.robot_id, self.rng = cid, robot_id, rng
        xs = np.linspace(-PAD_W / 2 + PT_INSET, PAD_W / 2 - PT_INSET, PT_NX)
        ys = np.linspace(-PAD_T / 2 + PT_INSET, PAD_T / 2 - PT_INSET, PT_NY)
        z0 = PAD_Z0 + PAD_L + PT_ORIGIN  # 指連桿座標：指墊下緣（PAD_Z0 + PAD_L）再往外 PT_ORIGIN
        self.local = np.array([[x, y, z0] for x in xs for y in ys])

    def rays(self) -> tuple[np.ndarray, np.ndarray]:
        P, D = [], []
        for lk in FINGER_LINKS:
            s = pb.getLinkState(self.robot_id, lk, computeForwardKinematics=1, physicsClientId=self.cid)
            R = np.array(pb.getMatrixFromQuaternion(s[5])).reshape(3, 3)
            P.append(np.asarray(s[4]) + self.local @ R.T)
            D.append(np.tile(R[:, 2], (len(self.local), 1)))
        return np.vstack(P), np.vstack(D)

    def read(self, noise: bool = True) -> np.ndarray:
        P, D = self.rays()
        return self._cast(P, D, PT_RANGE, noise)

    def _cast(self, P, D, rng_max, noise) -> np.ndarray:
        res = pb.rayTestBatch(P.tolist(), (P + rng_max * D).tolist(), physicsClientId=self.cid)
        d = np.array([r[2] * rng_max if r[0] >= 0 and r[0] != self.robot_id else np.inf for r in res])
        if noise:
            d = d + PT_SIGMA * self.rng.standard_normal(len(d))
        return d

    # ---- 朝內（閉合方向）光束：指墊內面 PT_NX 欄 × JAW_NZ 列
    def jaw_rays(self) -> tuple[np.ndarray, np.ndarray]:
        xs = np.linspace(-PAD_W / 2 + PT_INSET, PAD_W / 2 - PT_INSET, PT_NX)
        pz = PAD_Z0 + PAD_L / 2
        P, D = [], []
        for lk, sgn in zip(FINGER_LINKS, (1, -1), strict=True):  # finger_l 在 +y、finger_r 在 −y
            s = pb.getLinkState(self.robot_id, lk, computeForwardKinematics=1, physicsClientId=self.cid)
            R = np.array(pb.getMatrixFromQuaternion(s[5])).reshape(3, 3)
            loc = np.array([[x, -sgn * (PAD_T / 2 + PT_ORIGIN), pz + z] for x in xs for z in JAW_ROWS])
            P.append(np.asarray(s[4]) + loc @ R.T)
            D.append(np.tile(-sgn * R[:, 1], (len(loc), 1)))
        return np.vstack(P), np.vstack(D)

    def read_jaw(self, noise: bool = True) -> np.ndarray:
        """(2, PT_NX, JAW_NZ) 距離 [m]（finger_l, finger_r；無回波＝inf；量程＝全開內距 OPEN_W）。"""
        P, D = self.jaw_rays()
        return self._cast(P, D, OPEN_W, noise).reshape(2, PT_NX, JAW_NZ)


def jaw_verdict(dist: np.ndarray) -> dict:
    """F002 閉合前指間判據（見 JAW_* 說明）。dist：(2, PT_NX, JAW_NZ) 或其多次取樣平均。"""
    p = np.min(dist, axis=2)  # (2, PT_NX) 各欄最近點
    xs = np.linspace(-PAD_W / 2 + PT_INSET, PAD_W / 2 - PT_INSET, PT_NX)
    c = PT_NX // 2
    out = {"p_mm": np.where(np.isfinite(p), p * 1e3, -1.0).round(2).tolist()}
    if not (np.isfinite(p[0, c]) and np.isfinite(p[1, c])):
        return {**out, "ok": False, "why": "jaw_absent"}
    e_y = abs(p[0, c] - p[1, c]) / 2
    out["e_y_mm"] = float(e_y * 1e3)
    if e_y > JAW_TOL_Y:
        return {**out, "ok": False, "why": "jaw_offset"}
    for i in range(2):
        hit = np.isfinite(p[i])
        if hit.sum() >= 3:
            cc, b, _ = np.polyfit(xs[hit], p[i][hit], 2)
            out[f"curv{i}"] = float(cc)
            if cc > JAW_CURV:
                xt = -b / (2 * cc)
                out[f"xt{i}_mm"] = float(xt * 1e3)
                if abs(xt) > JAW_XT:
                    return {**out, "ok": False, "why": "jaw_edge", "finger": i}
        elif float(np.max(p[i][hit]) - np.min(p[i][hit])) > JAW_FLAT:
            return {**out, "ok": False, "why": "jaw_edge", "finger": i}
    return {**out, "ok": True, "why": None}


# ---------------------------------------------------------------------- 理論
def stop_distance(v: float, wn: float, t_lat: float) -> float:
    """停止距離：偵測延遲 t_lat 期間以 v 前進，加上停止行程 v/ω_n（設定點＝前方 q̇/ω_n 的臨界阻尼趨近）。"""
    return v * t_lat + v / wn


def stop_travel_discrete(v: float, wn: float, dt: float = 1e-3, n: int = 1000) -> float:
    """離散時間版停止行程：PyBullet 以半隱式 Euler（v_{k+1} = v_k + a_k dt、x_{k+1} = x_k + v_{k+1} dt）積分、
    力矩在每個 dt 內零階保持，a_k = −2ω_n v_k − ω_n² (x_k − v/ω_n)。回傳最大位移（連續解為 v/ω_n）。"""
    x, u, xmax, xs = 0.0, v, 0.0, v / wn
    for _ in range(n):
        u += (-2 * wn * u - wn * wn * (x - xs)) * dt
        x += u * dt
        xmax = max(xmax, x)
    return xmax


def latency_bounds(dt: float = 1e-3) -> tuple[float, float]:
    """推移發生到停止指令的延遲範圍 [s]：取樣相位 0–(PT_EVERY−1)·dt，再加去彈跳 (PT_DEBOUNCE−1) 個週期。"""
    T = PT_EVERY * dt
    return (PT_DEBOUNCE - 1) * T, (PT_DEBOUNCE - 1) * T + (PT_EVERY - 1) * dt


# ---------------------------------------------------------------------- 受控推移試驗
def push_trial(cls: str = "green", h: float = 0.03, push=(0.0, 0.045), pretouch: bool = True, seed: int = 0,
               trace: bool = False, settle: float = 1.0, on_step=None) -> dict:
    """單一物件受控推移試驗。

    取料區只放一件 `cls`（位置/方位由 T111 `scatter(seed)` 決定），以 `TaskCell._pick_bench` 執行一次取料。
    最後下降段中「指墊下緣 − 物件頂面」第一次 ≤ h 的子步（夾爪張開、TCP 離物件水平 < 3 cm），把物件水平移動
    push = (沿指墊寬 x_g, 沿閉合軸 y_g)（夾爪座標，ψ 為規劃的抓取角；與 T208d `move` 同為瞬間位移）。
    推移 hook 在預觸 hook 之外層（同一子步先推移、後取樣），與 `CellFaultInjector` 相同。

    回傳：中止與否／階段、推移當下高度與 TCP 速度、指墊–物件第一次接觸（閉合指令之前）與最大法向力、
    停止紀錄（延遲、超越量、真值間隙）、物件最終傾角與位移、取料結果；`trace=True` 另回傳逐子步時間序列。
    on_step(cell, state)：每子步呼叫（只讀，動畫/曲線紀錄用）。"""
    from . import scene as S
    from .sorting import CLASSES, grasp_candidates
    from .taskcell import CellConfig, TaskCell

    c = TaskCell(ccfg=CellConfig(policy="bt", seed=seed, T_m=15.0, mix=((cls, 1),), pretouch=pretouch))
    try:
        cid, rid = c.s.cid, c.s.sim.id
        c._camera()
        det = next(d for d in c.dets if d.cls == cls)
        it = next(x for x in c.items if x.cls == cls)
        spec = CLASSES[cls].spec
        g = grasp_candidates(det, [(o.poly, o.top) for o in c.dets if o is not det])[0]
        gx = np.array([np.cos(g.psi), np.sin(g.psi)])
        gy = np.array([np.sin(g.psi), -np.cos(g.psi)])
        dxy = push[0] * gx + push[1] * gy
        top = S.BENCH_TOP + spec.height
        st = {"fired": False, "closing": False, "contact_t": None, "f_max": 0.0, "z_prev": None, "v": 0.0}
        ser = {"t": [], "tcp_z": [], "f": [], "pad_gap": []}
        g_close = c.s.g.close

        def close(force):
            st["closing"] = True
            g_close(force)

        c.s.g.close = close
        inner = c.s.wc.pre_step

        def hook():
            tcp = c.s.g.tcp_pos()
            if st["z_prev"] is not None:
                st["v"] = (st["z_prev"] - tcp[2]) / c.s.dt
            st["z_prev"] = float(tcp[2])
            pad_lo = tcp[2] - PAD_L / 2
            p = pb.getBasePositionAndOrientation(it.body, physicsClientId=cid)
            if (not st["fired"] and not st["closing"] and pad_lo - top <= h
                    and np.hypot(tcp[0] - p[0][0], tcp[1] - p[0][1]) < 0.03):
                st.update(fired=True, t_push=c.t, h_push=float(pad_lo - top), v_push=float(st["v"]))
                xyz = [p[0][0] + dxy[0], p[0][1] + dxy[1], p[0][2]]
                pb.resetBasePositionAndOrientation(it.body, xyz, p[1], physicsClientId=cid)
                pb.resetBaseVelocity(it.body, [0, 0, 0], [0, 0, 0], physicsClientId=cid)
                # 推移落點與其他物體（台面除外）的穿透深度（只讀）：
                # > 0 表示瞬移造成重疊，接觸求解會把物件推開/抬起
                skip = {rid, it.body, c.s.wc.bodies["bench"]}
                dd = [x[8] for k in range(pb.getNumBodies(physicsClientId=cid))
                      for b in [pb.getBodyUniqueId(k, physicsClientId=cid)] if b not in skip
                      for x in pb.getClosestPoints(it.body, b, 0.01, physicsClientId=cid)]
                st["overlap_mm"] = float(max(0.0, -min(dd)) * 1e3) if dd else 0.0
            f = sum(x[9] for lk in FINGER_LINKS for x in pb.getContactPoints(rid, it.body, lk, -1,
                                                                              physicsClientId=cid))
            if st["fired"] and not st["closing"]:
                if f > 0 and st["contact_t"] is None:
                    st.update(contact_t=c.t, contact_pad_gap=float(pad_lo - top))
                st["f_max"] = max(st["f_max"], float(f))
            if on_step is not None:
                on_step(c, {**st, "f": float(f), "pad_gap": float(pad_lo - top), "body": it.body})
            if trace:
                ser["t"].append(c.t)
                ser["tcp_z"].append(float(tcp[2]))
                ser["f"].append(float(f))
                ser["pad_gap"].append(float(pad_lo - top))
            inner()

        c.s.wc.pre_step = hook
        from .robot import SixAxisRobot

        tmax = np.array(SixAxisRobot().tau_max)
        ot = c.s._arm_torque
        taus = []

        def tau_rec():  # 只讀：記錄力矩/額定比（停止前後的峰值）
            tau = ot()
            taus.append((c.t, float(np.max(np.abs(tau) / tmax))))
            return tau

        c.s._arm_torque = tau_rec
        ok, psi = c._pick_bench(det, it)
        aborted = bool(c._aborted)
        st["closing"] = True  # 之後（靜置）不再記為下降段接觸
        c.s.wait(settle)
        pos, quat = pb.getBasePositionAndOrientation(it.body, physicsClientId=cid)
        R = np.array(pb.getMatrixFromQuaternion(quat)).reshape(3, 3)
        log = c.pretouch_log[-1] if c.pretouch_log else {}
        out = {
            "cls": cls, "h": h, "push": [float(v) for v in push], "pretouch": pretouch, "seed": seed,
            "psi": float(g.psi), "fired": st["fired"], "h_push": st.get("h_push"), "v_push": st.get("v_push"),
            "t_push": st.get("t_push"), "overlap_mm": st.get("overlap_mm"),
            "aborted": aborted, "stage": log.get("stage"), "ok": bool(ok),
            "contact": st["contact_t"] is not None, "contact_pad_gap": st.get("contact_pad_gap"),
            "f_max": st["f_max"],
            "tilt_deg": float(np.degrees(np.arccos(np.clip(R[2, 2], -1, 1)))),
            "where": "bench" if pos[2] > S.BENCH_TOP else "floor",
            "pick_release": c.pick_release[-1] if c.pick_release else None,
            "jaw": log.get("jaw"),
        }
        if log.get("stage") == "descent":
            tr = [r for t, r in taus if log["t"] - 1e-9 <= t <= log["t"] + 0.1]
            out["stop_tau_ratio"] = max(tr) if tr else None
            out["pre_tau_ratio"] = max((r for t, r in taus if t < st["t_push"]), default=None)
            out.update(t_stop=log["t"], latency=log["t"] - st["t_push"], travel_mm=log["travel_mm"],
                       travel_pred_mm=log["travel_pred_mm"], gap_true_mm=log["gap_true_mm"],
                       v_stop=log["v_tcp"])
        if trace:
            out["trace"] = ser
        return out
    finally:
        c.close()
