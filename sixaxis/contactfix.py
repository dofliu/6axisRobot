"""F003：鬆爪時指墊–物件接觸鎖死（PyBullet 持久接觸流形的過期法向）修正與量測。

現象（QA 2026-12-08，T208d 推移 seed 51）：藍柱以 60 mm 面夾持、運到料箱鬆爪時兩指不動；同一指墊上出現
相反法向的接觸點，淨接觸力 ≈ 張開馬達力。提高張開力、指墊摩擦設 0 都不動，只關閉指墊–物件碰撞即張開。

機制（Bullet 原始碼，btPersistentManifold.cpp `refreshContactPoints`／`getCacheEntry`；
btBoxBoxDetector.cpp 為 ODE dBoxBox 的移植）：
1. 每對碰撞體有一個持久接觸流形（最多 4 點）。每點存「兩體局部座標的接觸位置」與「世界座標的法向
   m_normalWorldOnB」。每步 refreshContactPoints 用目前位姿更新兩個位置與沿**舊法向**的距離
   d = (p_A − p_B)·n，只在 d > 斷開門檻或切向漂移 > 門檻時移除；**法向不隨物體轉動更新**。
2. box–box 偵測（dBoxBox）只回報有穿透（深度 ≥ 0）的接觸點。物件相對指墊稍有偏角時，只有一側
   指墊邊緣穿透（穿透僅 0.01–0.05 mm），每步只產生 2 個新點、取代同一側的舊點；另一側 2 點不被取代。
3. 夾持中物件與指墊相對靜止 → p_A ≈ p_B → 未取代的舊點 d ≈ 0、切向漂移 ≈ 0，永遠不會被移除，
   其世界法向停留在建立當下。夾爪持物繞鉛直軸轉 Δψ 後，舊點法向相對指墊轉了 −Δψ。
4. 舊法向與指墊內面外法向 n_face 的夾角 > 90°（cos < 0）時，張開（指墊沿 n_face 移開 δ）使
   d 變為 δ·cos < 0，接觸求解器把它當成穿透、施加把指墊推回物件的力——force 隨張開力增加
   （求解器滿足不穿透約束），所以加大張開力無效；關閉碰撞即消失。
   預測：鎖死 ⇔ 存在未取代舊點 ∧ 持物期間淨轉角 |wrap(Δψ)| > 90°（與夾持寬度、摩擦無關）。
   seed 51：取料 ψ ≈ −90°，往料箱時世界偏航轉到 ≈ +90°（Δψ ≈ 181°）→ 兩指各 2 點法向反向。

修正（接觸模型層，不是機器人感測/決策）：鬆爪指令時讀取指墊內面上的接觸點，若有法向與 n_face 相反者
（cos ≤ COS_STALE，物理上不可能：非黏著接觸只能把指墊推離物件），重建兩指連桿的寬相代理
（setCollisionFilterGroupMask 以原群組/遮罩重設 → refreshBroadphaseProxy → 銷毀該連桿所有接觸流形），
下一步由碰撞偵測重新產生與目前幾何一致的接觸點。只在偵測到反向舊點時動作，其餘回合逐位元不變。
真實夾爪的接觸法向永遠跟著表面，這等於把模擬接觸恢復成實體行為。
"""

from __future__ import annotations

import numpy as np
import pybullet as pb

from .gripper import BASE_LINK, FINGER_LINKS, PAD_T, PAD_W

# 舊法向判據：cos(法向, n_face) ≤ COS_STALE 視為不可能的拉回接觸。取 −0.02（> 91.1°）而非 0：
# 指尖頂到其他物件頂面的接觸點位於指墊下緣（也在內面平面上），法向鉛直、cos ≈ 0 ± 工具傾斜（≲ 0.2°），
# 不應誤判；靜態體（質量 0：台面、箱底）不檢查（不隨夾爪轉動，不會留下過期法向）。
COS_STALE = -0.02
FACE_TOL = 1.0e-3  # 接觸點離指墊內面平面 ≤ 1 mm 才算內面接觸
FACE_SIGN = {FINGER_LINKS[0]: +1.0, FINGER_LINKS[1]: -1.0}  # 左指在 +y、內面外法向（物件→指墊）= +y


def pad_frame(cid: int, gid: int, link: int) -> tuple[np.ndarray, np.ndarray]:
    """指連桿（URDF 連桿座標系）世界位置與旋轉矩陣。"""
    s = pb.getLinkState(gid, link, computeForwardKinematics=1, physicsClientId=cid)
    return np.array(s[4]), np.array(pb.getMatrixFromQuaternion(s[5])).reshape(3, 3)


def pad_contacts(cid: int, gid: int, body: int | None = None) -> list[dict]:
    """兩指墊內面上的接觸點（body=None：與任何其他物體）。
    cos＝接觸法向（物件→指墊）與 n_face 夾角餘弦；正常面接觸 ≈ 1，cos < 0 的點會阻止張開。"""
    out = []
    for lk in FINGER_LINKS:
        o, R = pad_frame(cid, gid, lk)
        sg = FACE_SIGN[lk]
        n_face = sg * R[:, 1]
        y_face = -sg * PAD_T / 2
        cps = (pb.getContactPoints(gid, body, lk, -1, physicsClientId=cid) if body is not None
               else pb.getContactPoints(bodyA=gid, linkIndexA=lk, physicsClientId=cid))
        for cp in cps:
            if cp[2] == gid or pb.getDynamicsInfo(cp[2], cp[4], physicsClientId=cid)[0] <= 0.0:
                continue
            loc = R.T @ (np.array(cp[5]) - o)
            if abs(loc[1] - y_face) > FACE_TOL or abs(loc[0]) > PAD_W / 2 + FACE_TOL:
                continue
            n = np.array(cp[7])
            c = float(n @ n_face)
            out.append({"link": lk, "body": cp[2], "cos": c,
                        "angle_deg": float(np.degrees(np.arccos(np.clip(c, -1, 1)))),
                        "fn": float(cp[9]), "d_mm": float(cp[8] * 1e3),
                        "loc_mm": (loc * 1e3).round(2).tolist()})
    return out


def stale_contacts(cid: int, gid: int, body: int | None = None, cos_max: float = COS_STALE) -> list[dict]:
    return [c for c in pad_contacts(cid, gid, body) if c["cos"] <= cos_max]


def purge_pads(cid: int, gid: int, group: int, mask: int):
    """重建兩指連桿的寬相代理（群組/遮罩不變）→ 銷毀其接觸流形，下一步重新偵測。"""
    for lk in FINGER_LINKS:
        pb.setCollisionFilterGroupMask(gid, lk, group, mask, physicsClientId=cid)


class ReleaseFix:
    """裝在 `Gripper` 上（`g.release_fix`）：每次張開指令前檢查並清除反向舊接觸點。
    group/mask：指連桿目前的碰撞群組/遮罩（工作站＝scene.GROUPS/MASKS["arm"]；未設群組的
    URDF 動態連桿為 Bullet 預設 (1, −1)）。log：每次清除一筆（時間由呼叫端補）。"""

    def __init__(self, group: int, mask: int, clock=None):
        self.group, self.mask = int(group), int(mask)
        self.clock = clock
        self.log: list[dict] = []
        self.n_checks = 0

    def __call__(self, g) -> bool:
        self.n_checks += 1
        st = stale_contacts(g.cid, g.id)
        if not st:
            return False
        purge_pads(g.cid, g.id, self.group, self.mask)
        self.log.append({"t": None if self.clock is None else float(self.clock()), "n_stale": len(st),
                         "max_angle_deg": max(c["angle_deg"] for c in st),
                         "fn_stale_N": float(sum(c["fn"] for c in st)),
                         "bodies": sorted({c["body"] for c in st})})
        return True


class ReleaseProbe:
    """鬆爪普查（只讀）：包住 `Gripper.close/open`，每次張開指令記一筆——持物淨轉角 Δψ（張開時的夾爪世界
    偏航 − 上次閉合時）、指墊內面接觸點數、反向舊點數（兩指各自）、最大法向夾角與物件位置。
    記錄在 `ReleaseFix` 動作之前（它在 `Gripper.open` 之內）。`settle()` 由呼叫端在退離之後呼叫，
    補上物件自張開指令以來的位移 moved_mm（鬆爪與退離期間被指墊帶動的量；含鉛直向——物件可能黏在
    單一指墊上被提起，水平位移幾乎為 0）。"""

    def __init__(self, g, clock=None):
        self.g, self.clock, self.rows, self._yaw = g, clock, [], None
        self._close, self._open = g.close, g.open
        g.close, g.open = self._on_close, self._on_open

    def _wrist_yaw(self) -> float:
        R = pad_frame(self.g.cid, self.g.id, BASE_LINK)[1]
        return float(np.degrees(np.arctan2(R[1, 0], R[0, 0])))

    def _on_close(self, force: float):
        self._yaw = self._wrist_yaw()
        return self._close(force)

    def _on_open(self, force: float = 50.0):
        pc = pad_contacts(self.g.cid, self.g.id)
        if pc:
            st = [c for c in pc if c["cos"] <= COS_STALE]
            self.rows.append({
                "t": None if self.clock is None else float(self.clock()), "body": self.g.obj,
                "dpsi": None if self._yaw is None else wrap_deg(self._wrist_yaw() - self._yaw),
                "n_pts": len(pc), "n_stale": len(st), "max_angle": max(c["angle_deg"] for c in pc),
                "stale_L": sum(c["link"] == FINGER_LINKS[0] for c in st),
                "stale_R": sum(c["link"] == FINGER_LINKS[1] for c in st),
                "p0": self.g.obj_pose()[0].tolist(), "moved_mm": None})
        return self._open(force)

    def settle(self) -> None:
        """以目前物件位置補上最後一筆的位移 [mm]（已補過或沒有紀錄時不動作）。"""
        if self.rows and self.rows[-1]["moved_mm"] is None:
            r = self.rows[-1]
            p = pb.getBasePositionAndOrientation(r["body"], physicsClientId=self.g.cid)[0]
            d = 1e3 * (np.array(p) - r["p0"])
            r.update(moved_mm=float(np.linalg.norm(d)), dxy_mm=float(np.hypot(*d[:2])), dz_mm=float(d[2]))

    def detach(self) -> list[dict]:
        self.g.close, self.g.open = self._close, self._open
        return self.rows


def wrap_deg(a: float) -> float:
    return float((a + 180.0) % 360.0 - 180.0)


def lock_predicted(dpsi_deg: float, has_stale: bool = True) -> bool:
    """機制預測：有未取代舊點且持物淨轉角 |wrap(Δψ)| > 90°（舊法向與 n_face 夾角＝|Δψ|）。"""
    return bool(has_stale and abs(wrap_deg(dpsi_deg)) > 90.0)


__all__ = ["COS_STALE", "FACE_SIGN", "ReleaseFix", "ReleaseProbe", "bench_spec", "lock_predicted",
           "pad_contacts", "pad_frame", "purge_pads", "release_trial", "stale_contacts", "wrap_deg"]


# ---------------------------------------------------------------------- 受控試驗（無工作站）
def bench_spec(kind: str):
    """受控試驗物件：cube（50 mm 方塊，夾 50）、block60（藍柱 40×60×70，以 60 mm 方向夾持，seed 51 情形）、
    block40（同藍柱以 40 mm 方向夾持）、cyl（綠圓柱 ∅50×60）。夾爪 y（閉合軸）＝物件 size[1]。"""
    from .gripper import CUBE, ObjectSpec
    from .sorting import BLOCK_S, CYL_S
    if kind == "cube":
        return CUBE
    if kind == "block60":
        return BLOCK_S
    if kind == "block40":
        sz = BLOCK_S.size
        return ObjectSpec("block40", "box", (sz[1], sz[0], sz[2]), BLOCK_S.mass, BLOCK_S.friction,
                          BLOCK_S.rgba)
    if kind == "cyl":
        return CYL_S
    raise ValueError(kind)


def release_trial(kind: str = "block60", dpsi_deg: float = 180.0, yaw_off_deg: float = 0.0,
                  z_rel: float = 0.0, fix: bool = False, force: float = 40.0, f_open: float = 50.0,
                  t_open: float = 0.4, frame_cb=None, every: int = 40) -> dict:
    """夾 → 抬 5 cm → 只轉 J6（TCP 在 J6 軸上，工具繞鉛直軸轉 Δψ）→ 下降到 TCP 高度 z_grasp + z_rel
    （0＝物件底面回到台面；< 0 下壓；> 0 懸空鬆爪）→ 張開 t_open 秒。
    回傳：張開前指墊反向舊點數/最大夾角、張開後行程、是否鎖死（行程 > 2 mm）、張開期間物件位移。
    frame_cb(scene, phase)：每 every 個子步呼叫一次（動畫/曲線用；只讀）。"""
    import tempfile
    from pathlib import Path

    from .graspsim import PED_X, GraspScene
    spec = bench_spec(kind)
    td = tempfile.TemporaryDirectory()  # 私有 URDF：可多行程平行，不改寫 robots/
    s = GraspScene(spec, urdf_path=Path(td.name) / "arm_gripper.urdf")
    phase = {"name": "grip"}
    if frame_cb is not None:
        step0, k = s.step, [0]

        def _step(n: int = 1):
            for _ in range(n):
                step0()
                k[0] += 1
                if k[0] % every == 0:
                    frame_cb(s, phase["name"])

        s.step = _step
    try:
        g = s.g
        if yaw_off_deg:
            p, _ = g.obj_pose()
            a = np.radians(yaw_off_deg)
            pb.resetBasePositionAndOrientation(g.obj, p.tolist(), [0, 0, np.sin(a / 2), np.cos(a / 2)],
                                               physicsClientId=s.cid)
        if fix:
            # 未設群組的 URDF 動態連桿：Bullet 預設群組/遮罩 (1, −1)
            g.release_fix = ReleaseFix(1, -1, clock=lambda: s.t)
        g.open()
        s.wait(0.3)
        g.close(force)
        s.wait(0.5)
        stroke_hold = float(np.mean(g.finger_pos()))
        q_up = s.lift_pose(0.05)
        phase["name"] = "lift"
        s.move_to(q_up, 1.0)
        dq = np.radians(dpsi_deg)
        q_rot = q_up.copy()
        q_rot[5] += dq
        phase["name"] = "rotate"
        if abs(dq) > 0:
            s.move_to(q_rot, max(0.8, abs(dq) / 1.5))
        q_low = np.array(s._ik([PED_X, 0.0, s.z_grasp + z_rel]), float)
        q_low[5] += dq  # TCP 在 J6 軸上：只改 J6 不動 TCP
        phase["name"] = "lower"
        s.move_to(q_low, 1.0)
        s.wait(0.2)
        pre = pad_contacts(s.cid, g.id, g.obj)
        st = [c for c in pre if c["cos"] <= COS_STALE]
        neg = [c for c in pre if c["cos"] < 0]
        p0 = g.obj_pose()[0].copy()
        phase["name"] = "open"
        g.open(f_open)
        s.wait(t_open)
        stroke = float(np.mean(g.finger_pos()))
        p1 = g.obj_pose()[0]
        side = {lk: sum(1 for c in st if c["link"] == lk) for lk in FINGER_LINKS}
        return {"kind": kind, "dpsi_deg": float(dpsi_deg), "yaw_off_deg": float(yaw_off_deg),
                "z_rel_mm": z_rel * 1e3, "fix": bool(fix), "stroke_hold_mm": stroke_hold * 1e3,
                "n_pad_pts": len(pre), "n_stale": len(st),
                "n_stale_L": side[FINGER_LINKS[0]], "n_stale_R": side[FINGER_LINKS[1]],
                "both_pads": bool(min(side.values()) > 0),
                "n_neg": len(neg), "max_angle_deg": max((c["angle_deg"] for c in pre), default=0.0),
                "fn_stale_N": float(sum(c["fn"] for c in st)), "stroke_open_mm": stroke * 1e3,
                "locked": bool(stroke > 0.002), "obj_shift_mm": float(np.linalg.norm(p1 - p0) * 1e3),
                "obj_dxy_mm": float(np.hypot(*(p1 - p0)[:2]) * 1e3),
                "purges": len(g.release_fix.log) if fix else 0,
                "predicted": lock_predicted(dpsi_deg, has_stale=True),
                "stroke_L_mm": float(g.finger_pos()[0] * 1e3), "stroke_R_mm": float(g.finger_pos()[1] * 1e3)}
    finally:
        s.close()
        td.cleanup()
