"""T302 感知閉環：以俯視 RGB-D 估測取代 RL 觀測中的真值物件位姿（T205 `RandPlaceEnv`）。

T205 的策略（腳本 FSM 與 SAC）觀測的是「模擬真值＋2 mm/2° 高斯雜訊」。本模組把這一段換成相機管線，
讓同一個策略在「看得到才知道」的條件下執行，量測成功率下降與估測誤差的關係。

1. 相機（`TableCamera`）：PyBullet TinyRenderer 針孔相機 RGB＋深度＋分割；與 T111 `OverheadCamera` 相同的
   反投影 X = (P V)⁻¹ x_ndc（OpenGL 投影管線逆運算）。兩種架設：
   * overhead：台面中心正上方 1.05 m 垂直俯視（T111 架設）；
   * oblique：台面遠端（+x）上方斜視，視線與鉛直夾 ≈ 36°，手臂（自 −x 側伸入）在影像中多落在物件「後方」。
   深度雜訊（`depth_noise=True`）：沿視線的軸向高斯雜訊，σ_z(r) = 0.0012 + 0.0019 (r − 0.4)² [m]
   （Nguyen, Izadi & Lovell 2012 "Modeling Kinect Sensor Noise for Improved 3D Reconstruction and Tracking"，
   r ∈ [0.4, 3] m；r = 1.05 m 時 σ ≈ 2.0 mm），逐像素獨立。

2. 偵測（`TableCamera.detect`，只用影像＋機器人自身模型）：
   * 前景 = ROI 內高於台面 6 mm 的反投影點（台面為已知平面背景，同 T111 背景高度圖）；
   * 機器人自我遮罩（self-filter）：已知自身 URDF 與關節角時，機器人像素可由渲染自身模型得到（ROS
     `robot_self_filter` 作法）；模擬中以分割緩衝的機器人 id 等效，並外擴 2 px 作為標定裕度；
     只用於「去除機器人像素」，物件像素不讀真值 id；
   * 8-連通標記取最大連通塊；頂面點 = z ≥ z_98% − (4 mm + 3σ_z)；
   * 方位：頂面點最小面積外接矩形（旋轉卡尺，Freeman & Shapira 1975，同 T111）；
     長邊 L、短邊 w 與中心：沿矩形兩軸的 0.5/99.5 百分位延伸（抗深度雜訊離群點）；
   * 高度 h = 頂面高 − 台面；遮擋旗標 partial = 連通塊（外擴 2 px）碰到機器人遮罩或 ROI/影像邊界。
   量化誤差理論（`quantization_model`）：邊界定位誤差 ~ U(−s/2, s/2) 兩邊獨立
   → 中心 σ = s/√24，尺寸 σ = s/√6。

3. 估測器（`ObjectEstimator`，相機＋本體感測）：
   * 相機以 1/every 的控制頻率取像（預設 every = 2 → 10 Hz），影像處理延遲 latency 個控制步
     （預設 1 = 50 ms）；
     reset 時先看一張（看完再動，look-then-move）；prelook=True 時這一張在「工件到位、手臂不在視野」時拍
     （模擬中把機器人基座暫移出視野再原值還原，不影響動力學），否則手臂停在 home 時就可能遮住物件；
   * 只接受「完整可見」（非 partial）的偵測；被手臂遮住時保持最後估測（物件未被抓時視為靜止，速度 0）；
     從未有完整可見偵測時才接受 partial（取可見像素較多者），全無偵測時用取樣區中心作先驗並記錄；
   * 持握中（夾爪指令閉合、指已停止且未閉到底＝夾住東西；只用指編碼器）改以手上運動學追蹤：
     抓住瞬間記錄物件在工具座標的偏移 r_off、R_off，之後 p̂ = p_tcp + R r_off、R̂ = R R_off、v̂ = v_tcp。
     平行夾爪齒輪連動兩指（`Gripper.gear`），閉合時把物件推到兩指中線 → r_off 沿指軸分量 = (s_r − s_l)/2；
     平面指墊夾長方塊會使接觸面與指墊貼平 → R_off 的 yaw 取最近的 kπ/2；
     持握中拍到的影像不使用；鬆爪後保持最後的手上估測，直到相機再次完整看到物件；
   * 方位連續化：新 yaw（對 π 取模）取與前一估測最接近的 θ + kπ；速度 = 相鄰兩張完整偵測的差分。

4. 觀測鉤（`PerceptionHook`）：以實例屬性覆寫 env.reset/env._obs（同 T207b/T301 作法，close() 還原），
   用估測值重建 T205 的 42 維觀測（物件位置/四元數/速度/抬升高度、目標高度 z0 = 台面 + ĥ/2、p̂ − g、
   cos/sin 2Δ̂、尺寸 (L̂, ŵ, ĥ)），並把 `env.obs_m` 換成估測（腳本 FSM 讀它）；`wrap_policy` 讓腳本在決策時
   看到估測的 z0。獎勵與成功判定仍用真值。模式：
   * camera：上述相機管線；
   * clean：真值、無雜訊（與 RandPlaceEnv(obs_noise=False) 逐位元相同）；
   * bias：真值＋每回合固定水平偏差 b（方向均勻隨機），模擬標定誤差（誤差–成功率曲線用）；
   * yawbias：真值＋每回合固定 yaw 偏差（±level，隨機正負）。
   亂數一律 `default_rng([seed, 302])`（相機雜訊另用 [seed, 302, 1]），不動 env.np_random
   → 情境（物件/目標/DR 參數/q0）與 T205 測試完全相同。

5. 誤差對成功的理論（`bias_place_error`、`capture_halfwidth`）：腳本 FSM 在閉合後記錄夾持偏移 off = p − p̂，
   放置時把 TCP 送到 g + off，因此物件實際落點 = g + (p_obj − p̂)：固定偏差 b 直接成為放置誤差 −b
   （但兩指齒輪連動會把指軸方向的偏差在閉合時推回中線，因此只有沿指墊寬度方向的分量 b_∥ 會留下；
   相機模式下手上偏移沿指軸取編碼器中線，同理）。放置容差 tol_xy = 2 cm → |b_∥| < 2 cm；
   抓取容差：指墊下降不碰物件頂面需 |b_⊥| < (開口 − w)/2（`capture_halfwidth`）。
"""

from __future__ import annotations

from dataclasses import dataclass

import gymnasium as gym
import numpy as np
import pybullet as pb
from gymnasium import spaces
from scipy import ndimage
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

from .gripper import FINGER_LINKS, S_MAX
from .rlpick import OBJ_HIGH, OBJ_LOW, TABLE_TOP, PickEnv
from .rlplace import PlaceEnv
from .rlrand import OPENING, RandPlaceEnv, finger_axis_yaw, short_axis_yaw, wrap_half_pi

# 物件/目標取樣區 [0.35, 0.60] × [−0.20, 0.20] 外擴最長半邊 5 cm＋2 cm
ROI = (0.28, 0.67, -0.27, 0.27)
CAMERAS = {
    "overhead": {"eye": (0.475, 0.0, 1.15), "target": (0.475, 0.0, TABLE_TOP), "up": (1.0, 0.0, 0.0),
                 "fov": 29.0},
    "oblique": {"eye": (1.10, 0.0, 0.95), "target": (0.475, 0.0, TABLE_TOP), "up": (0.0, 0.0, 1.0),
                "fov": 31.0},
}
FG_THRESH = 0.006  # 前景：高於台面 6 mm（同 T111）
TOP_TOL = 0.004  # 頂面點：z ≥ z_98% − (4 mm + 3σ_z)
SELF_DILATE = 2  # 機器人遮罩外擴像素（標定裕度）
MIN_PX = 40
HOLD_V = 0.01  # 指速 < 1 cm/s 視為停止
HOLD_GAP = 0.003  # 閉合未到底（s < S_MAX − 3 mm）＝夾住東西


def sigma_z(r) -> np.ndarray:
    """Kinect 類 RGB-D 軸向深度雜訊標準差 [m]（Nguyen et al. 2012）：0.0012 + 0.0019 (r − 0.4)²。"""
    r = np.asarray(r, float)
    return 0.0012 + 0.0019 * (r - 0.4) ** 2


def quantization_model(s_px: float) -> dict:
    """像素量化的邊界定位誤差 U(−s/2, s/2)（兩邊獨立）：中心 σ = s/√24、尺寸 σ = s/√6。"""
    return {"center_sigma": float(s_px / np.sqrt(24.0)), "size_sigma": float(s_px / np.sqrt(6.0))}


def capture_halfwidth(w: float, opening: float = OPENING) -> float:
    """指軸方向的抓取容差：指墊（全開內距 opening）垂直下降不碰寬 w 的物件頂面 → |b_⊥| < (opening − w)/2。"""
    return float(max(0.0, (opening - w) / 2))


def bias_place_error(b_xy, finger_yaw: float) -> float:
    """固定位置偏差 b 時腳本 FSM 的預測放置誤差：指軸分量被齒輪連動兩指推回中線，
    只剩沿指墊寬度方向（指軸的垂直方向）分量 |b_∥|。"""
    u = np.array([np.cos(finger_yaw), np.sin(finger_yaw)])
    b = np.asarray(b_xy, float)[:2]
    return float(abs(b @ np.array([-u[1], u[0]])))


def yaw_quat(yaw: float) -> np.ndarray:
    return np.array([0.0, 0.0, np.sin(yaw / 2), np.cos(yaw / 2)])


def canonical_quat(R: np.ndarray) -> np.ndarray:
    q = Rotation.from_matrix(R).as_quat()  # (x, y, z, w)
    return -q if q[3] < 0 else q


def rotz(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


@dataclass
class ObjDetection:
    xy: np.ndarray  # 頂面矩形中心
    z_top: float
    yaw: float  # 長邊方向（物件 x 軸）[−π/2, π/2)
    L: float
    w: float
    n_px: int
    partial: bool
    s_eff: float = 0.0

    @property
    def h(self) -> float:
        return float(self.z_top - TABLE_TOP)


def rect_fit(xy: np.ndarray, q: float = 0.5) -> tuple[float, np.ndarray, float, float, float]:
    """頂面點 → (長邊方向 yaw, 中心, L, w, s_eff)。方向取凸包最小面積外接矩形；
    中心與邊長取兩軸 q/100−q 百分位；s_eff = √(L w / n) 為頂面上的等效像素間距（只記錄）。
    不做像素內縮校正：頂面 4 mm 內的側面點反投影後正好落在邊界上，內縮量介於 0 與 s 之間、視方向而定。"""
    H = xy[ConvexHull(xy).vertices]
    best = None
    for i in range(len(H)):
        e = H[(i + 1) % len(H)] - H[i]
        a = np.arctan2(e[1], e[0])
        u = np.array([np.cos(a), np.sin(a)])
        pu, pv = H @ u, H @ np.array([-u[1], u[0]])
        area = np.ptp(pu) * np.ptp(pv)
        if best is None or area < best[0]:
            best = (area, a)
    a = best[1]
    u = np.array([np.cos(a), np.sin(a)])
    v = np.array([-u[1], u[0]])
    pu, pv = xy @ u, xy @ v
    lu, hu = np.percentile(pu, [q, 100 - q])
    lv, hv = np.percentile(pv, [q, 100 - q])
    c = u * (lu + hu) / 2 + v * (lv + hv) / 2
    du, dv = hu - lu, hv - lv
    s_eff = float(np.sqrt(max(du * dv, 1e-12) / len(xy)))
    if du >= dv:
        L, w, yaw = du, dv, a
    else:
        L, w, yaw = dv, du, a + np.pi / 2
    return wrap_half_pi(yaw), c, float(L), float(w), s_eff


class TableCamera:
    """RL 工作台的 RGB-D 相機（overhead/oblique），只用影像＋機器人自我遮罩偵測單一物件。"""

    def __init__(self, name: str = "overhead", size: int = 192, depth_noise: bool = True, near: float = 0.2,
                 far: float = 2.0, roi=ROI, **over):
        cfg = dict(CAMERAS[name], **over)
        self.name, self.size, self.depth_noise = name, size, depth_noise
        self.eye = np.asarray(cfg["eye"], float)
        self.target = np.asarray(cfg["target"], float)
        self.fov, self.near, self.far, self.roi = cfg["fov"], near, far, roi
        self.view = pb.computeViewMatrix(list(self.eye), list(self.target), list(cfg["up"]))
        self.proj = pb.computeProjectionMatrixFOV(self.fov, 1.0, near, far)
        PV = np.array(self.proj).reshape(4, 4).T @ np.array(self.view).reshape(4, 4).T
        self.inv = np.linalg.inv(PV)
        n = size
        u, v = np.meshgrid(np.arange(n), np.arange(n))
        # TinyRenderer 的像素 (u, v) 取樣於 NDC x = 2u/n − 1、y = 1 − 2(v + 1)/n
        # （列由下而上、取樣於像素角點；本專案實測，見 T302 報告）；
        # 以像素中心 (u + ½, v + ½) 反投影會有半像素（≈ 1 mm）系統偏差（T111 `OverheadCamera` 即用中心慣例）
        self._xn = (2 * u / n - 1).ravel()
        self._yn = (1 - 2 * (v + 1) / n).ravel()
        self.rng = np.random.default_rng(0)
        self.n_frames = 0
        self.last_view: dict | None = None

    def seed(self, seed):
        self.rng = np.random.default_rng(seed)

    def px_size_at(self, p) -> float:
        """點 p 處（垂直於視線）的像素尺寸 [m]。"""
        r = float(np.linalg.norm(np.asarray(p, float) - self.eye))
        return 2 * r * np.tan(np.radians(self.fov / 2)) / self.size

    def project(self, X) -> np.ndarray:
        """世界點 → 影像像素 (u, v)（與 deproject 同一慣例，供疊圖）。"""
        X = np.atleast_2d(np.asarray(X, float))
        PV = np.linalg.inv(self.inv)
        c = np.c_[X, np.ones(len(X))] @ PV.T
        nd = c[:, :3] / c[:, 3:4]
        n = self.size
        return np.c_[(nd[:, 0] + 1) * n / 2, (1 - nd[:, 1]) * n / 2 - 1]

    def capture(self, cid: int):
        n = self.size
        img = pb.getCameraImage(n, n, self.view, self.proj, renderer=pb.ER_TINY_RENDERER, shadow=0,
                                physicsClientId=cid)
        self.n_frames += 1
        rgb = np.reshape(img[2], (n, n, 4))[:, :, :3]
        depth = np.reshape(img[3], (n, n)).astype(np.float64)
        seg = np.reshape(img[4], (n, n))
        return rgb, depth, seg

    def deproject(self, depth) -> np.ndarray:
        X = np.c_[self._xn, self._yn, 2 * depth.ravel() - 1, np.ones(depth.size)] @ self.inv.T
        P = X[:, :3] / X[:, 3:4]
        if self.depth_noise:
            d = P - self.eye
            r = np.linalg.norm(d, axis=1)
            P = self.eye + d * (1.0 + self.rng.normal(0.0, 1.0, r.size) * sigma_z(r) / r)[:, None]
        return P.reshape(depth.shape + (3,))

    def detect(self, cid: int, robot_id: int, out: dict | None = None,
               hide: bool = False) -> ObjDetection | None:
        """hide=True：拍照時把機器人基座暫移到 10 m 外（工件到位時預先拍照、手臂不在視野內），
        拍完以原值還原。"""
        if hide:
            pos, orn = pb.getBasePositionAndOrientation(robot_id, physicsClientId=cid)
            pb.resetBasePositionAndOrientation(robot_id, [pos[0] + 10.0, pos[1], pos[2]], orn,
                                               physicsClientId=cid)
            try:
                rgb, depth, seg = self.capture(cid)
            finally:
                pb.resetBasePositionAndOrientation(robot_id, pos, orn, physicsClientId=cid)
        else:
            rgb, depth, seg = self.capture(cid)
        P = self.deproject(depth)
        x0, x1, y0, y1 = self.roi
        in_roi = (P[..., 0] > x0) & (P[..., 0] < x1) & (P[..., 1] > y0) & (P[..., 1] < y1)
        robot = (seg >= 0) & ((seg & ((1 << 24) - 1)) == robot_id)
        robot_d = ndimage.binary_dilation(robot, iterations=SELF_DILATE)
        fg = in_roi & (P[..., 2] > TABLE_TOP + FG_THRESH) & (P[..., 2] < 0.6) & ~robot_d
        self.last_view = {"rgb": rgb, "fg": fg, "robot": robot, "det": None}
        if out is not None:
            out.update(rgb=rgb, fg=fg, robot=robot)
        lab, n = ndimage.label(fg, structure=np.ones((3, 3)))
        if n == 0:
            return None
        sizes = ndimage.sum(fg, lab, index=np.arange(1, n + 1))
        k = int(np.argmax(sizes)) + 1
        if sizes[k - 1] < MIN_PX:
            return None
        m = lab == k
        pts = P[m]
        sz = float(sigma_z(np.linalg.norm(self.target - self.eye))) if self.depth_noise else 0.0
        zt = float(np.percentile(pts[:, 2], 98))
        top = pts[pts[:, 2] >= zt - (TOP_TOL + 3 * sz)]
        if len(top) < 10:
            return None
        z_top = float(np.median(top[:, 2])) if self.depth_noise else zt
        yaw, c, L, w, s_eff = rect_fit(top[:, :2])
        ring = ndimage.binary_dilation(m, iterations=SELF_DILATE + 1)
        border = np.zeros_like(m)
        border[[0, -1], :] = border[:, [0, -1]] = True
        # 被 ROI 截斷：連通塊的 3D 點離 ROI 矩形邊界 < 5 mm（以世界座標判斷；影像上斜視時物件後方的台面點
        # 可能落在 ROI 外，不能用影像鄰接判斷）
        roi_edge = bool(pts[:, 0].min() < x0 + 0.005 or pts[:, 0].max() > x1 - 0.005
                        or pts[:, 1].min() < y0 + 0.005 or pts[:, 1].max() > y1 - 0.005)
        partial = bool(np.any(ring & robot) or np.any(m & border) or roi_edge)
        det = ObjDetection(np.asarray(c, float), z_top, yaw, L, w, int(m.sum()), partial, s_eff)
        self.last_view["det"] = det
        return det


class VirtualCamera:
    """不渲染的「理想相機」：由模擬真值產生偵測（永不遮擋、無量化），再加每回合固定的標定偏差
    （水平位置 b、yaw δ）。與 `TableCamera` 走同一個 `ObjectEstimator`
    （同取像頻率、延遲、持握中跳過、手上追蹤），
    用來把「影像誤差/遮擋」與「估測器時序/手上追蹤」分開，並做誤差–成功率掃描。"""

    name = "virtual"

    def __init__(self, env, b=(0.0, 0.0, 0.0), dyaw: float = 0.0):
        self.env, self.b, self.dyaw = env, np.asarray(b, float), float(dyaw)
        self.n_frames = 0

    def seed(self, seed):
        pass

    def detect(self, cid: int, robot_id: int, out: dict | None = None, hide: bool = False) -> ObjDetection:
        e = self.env
        po, qo = pb.getBasePositionAndOrientation(e.obj, physicsClientId=cid)
        L, w, h = e.part.size
        self.n_frames += 1
        yaw = wrap_half_pi(short_axis_yaw(qo) - np.pi / 2 + self.dyaw)
        return ObjDetection(np.asarray(po[:2]) + self.b[:2], po[2] + h / 2, yaw, L, w, 1000, False)


# ---------------------------------------------------------------- T302b：不渲染的相機誤差模型（訓練用）
# 每張影像的隨機誤差取 T302a 實測（overhead、預拍、有深度雜訊，200 情境；T302a 報告 §5.1）：
# 每軸位置 σ ≈ 0.19／0.25 mm → 取 0.25 mm；yaw |e| p95 = 0.61° → σ = 0.61/1.96 ≈ 0.31°；
# 邊長偏差 L −0.72 ± 0.50 mm、w −0.36 ± 0.40 mm（最外側像素內縮）；高度 −0.03 ± 0.12 mm。
CAM_ERR = {"sxy": 0.25e-3, "syaw": np.radians(0.31), "dL": (-0.72e-3, 0.50e-3), "dw": (-0.36e-3, 0.40e-3),
           "dh": (-0.03e-3, 0.12e-3)}
# 遮擋判定外擴：偵測器把「連通塊外擴 SELF_DILATE + 1 = 3 px 碰到機器人像素」記為 partial；
# overhead 在物件頂面處像素 s = 2.69 mm → 3 s ≈ 8 mm。射線網格間距 8 mm（≲ 指墊寬）。
OCC_MARGIN = 0.008
OCC_STEP = 0.008


def occlusion_grid(po, R, size, margin: float = OCC_MARGIN, step: float = OCC_STEP) -> np.ndarray:
    """物件頂面（物件座標 z = +h/2）外擴 margin 的矩形上，間距 ≤ step 的網格點（世界座標，N × 3）。"""
    L, w, h = size
    nx = int(np.ceil((L + 2 * margin) / step)) + 1
    ny = int(np.ceil((w + 2 * margin) / step)) + 1
    x = np.linspace(-L / 2 - margin, L / 2 + margin, nx)
    y = np.linspace(-w / 2 - margin, w / 2 + margin, ny)
    X, Y = np.meshgrid(x, y)
    local = np.c_[X.ravel(), Y.ravel(), np.full(X.size, h / 2)]
    return np.asarray(po, float) + local @ np.asarray(R, float).T


class ModelCamera(VirtualCamera):
    """「估測器在迴路中」的不渲染相機誤差模型（T302b 訓練用；渲染相機每回合成本 ≈ 4.5 倍）：
    * 每回合固定的標定偏差 b（由 `PerceptionHook` 設定）；
    * 每張影像的隨機誤差（`CAM_ERR`，T302a 實測的靜態精度）；
    * 遮擋：由相機光心向物件頂面外擴網格點（`occlusion_grid`）做射線檢查
      （PyBullet `rayTestBatch`，用碰撞幾何），
      任一條射線先打到機器人 → partial（與 `TableCamera.detect` 的「連通塊外擴 3 px 碰到機器人遮罩」同一判據的
      幾何近似）；`ObjectEstimator` 因此在夾爪擋住物件時保持估測，與渲染相機相同。
      預拍（hide=True）時不判遮擋（手臂不在視野）。
    """

    name = "model"

    def __init__(self, env, b=(0.0, 0.0, 0.0), camera: str = "overhead", noise: bool = True,
                 occlusion: bool = True, margin: float = OCC_MARGIN, step: float = OCC_STEP):
        super().__init__(env, b)
        self.eye = np.asarray(CAMERAS[camera]["eye"], float)
        self.noise, self.occlusion, self.margin, self.step = noise, occlusion, margin, step
        self.rng = np.random.default_rng(0)
        self.n_occluded = 0

    def seed(self, seed):
        self.rng = np.random.default_rng(seed)

    def occluded(self, cid: int, robot_id: int) -> bool:
        e = self.env
        po, qo = pb.getBasePositionAndOrientation(e.obj, physicsClientId=cid)
        R = np.array(pb.getMatrixFromQuaternion(qo)).reshape(3, 3)
        pts = occlusion_grid(po, R, e.part.size, self.margin, self.step)
        hits = pb.rayTestBatch([self.eye.tolist()] * len(pts), pts.tolist(), physicsClientId=cid)
        return any(hh[0] == robot_id for hh in hits)

    def detect(self, cid: int, robot_id: int, out: dict | None = None, hide: bool = False) -> ObjDetection:
        det = super().detect(cid, robot_id, out, hide)
        if self.noise:
            r, c = self.rng, CAM_ERR
            det.xy = det.xy + r.normal(0.0, c["sxy"], 2)
            det.yaw = wrap_half_pi(det.yaw + r.normal(0.0, c["syaw"]))
            det.L += r.normal(*c["dL"])
            det.w += r.normal(*c["dw"])
            det.z_top += r.normal(*c["dh"])
        if self.occlusion and not hide and self.occluded(cid, robot_id):
            det.partial = True
            self.n_occluded += 1
        return det


class ObjectEstimator:
    """相機（低頻、延遲、會被遮擋）＋本體感測（指編碼器、TCP 運動學）的物件狀態估測器。"""

    def __init__(self, camera: TableCamera, every: int = 2, latency: int = 1, prelook: bool = False):
        self.cam, self.every, self.latency, self.prelook = camera, int(every), int(latency), bool(prelook)
        self.reset()

    def reset(self):
        self.p = None
        self.yaw = 0.0
        self.R = np.eye(3)
        self.v = np.zeros(3)
        self.L = self.w = self.h = None
        self.clean = False
        self.n_px = 0
        self.src = "none"
        self.queue: list = []
        self.hold = None
        self.last_det = None  # (k, p) of last applied clean detection
        self.k_seen = None  # 最後一張被採用的完整可見影像的拍攝步（T603 估測時效；只記錄，不影響估測）
        self.st = {"frames": 0, "clean": 0, "partial": 0, "none": 0, "used": 0, "skipped_hand": 0,
                   "prior": False, "first_clean_k": None, "hand_steps": 0}

    # ------------------------------------------------------------ 本體感測
    @staticmethod
    def holding(env) -> bool:
        if env.grip_cmd <= 0:
            return False
        js = pb.getJointStates(env.body, FINGER_LINKS, physicsClientId=env.cid)
        s = np.array([x[0] for x in js])
        sd = np.array([x[1] for x in js])
        return bool(np.all(s < S_MAX - HOLD_GAP) and np.all(np.abs(sd) < HOLD_V) and np.all(s > 0.001))

    # ------------------------------------------------------------ 更新
    def _apply(self, det: ObjDetection, k: int, dt: float):
        # 高度：物件靜置台面（頂面 < 台面 + 75 mm；DR 的 h ≤ 60 mm）時以頂面高更新，否則沿用
        h = det.h if (self.h is None or det.z_top < TABLE_TOP + 0.075) else self.h
        yaw = det.yaw
        if self.p is not None:  # yaw 對 π 取模：取與前一估測最接近者（連續）
            yaw = self.yaw + wrap_half_pi(yaw - self.yaw)
        p = np.array([det.xy[0], det.xy[1], det.z_top - h / 2])
        if self.last_det is not None and not det.partial and k - self.last_det[0] <= 2 * self.every:
            self.v = (p - self.last_det[1]) / ((k - self.last_det[0]) * dt)
        else:
            self.v = np.zeros(3)
        if not det.partial:
            self.last_det = (k, p.copy())
        self.p, self.yaw, self.R = p, yaw, rotz(yaw)
        self.L, self.w, self.h, self.n_px = det.L, det.w, h, det.n_px
        self.src = "partial" if det.partial else "camera"

    def update(self, env, m, first: bool = False):
        k, dt = env.k, env.dt_c
        hold_now = self.holding(env)
        if first or k % self.every == 0:
            if hold_now and not first:
                self.st["skipped_hand"] += 1  # 持握中不取像（影像不會被使用）
            else:
                det = self.cam.detect(env.cid, env.body, hide=first and self.prelook)
                self.st["frames"] += 1
                if det is None:
                    self.st["none"] += 1
                else:
                    self.st["partial" if det.partial else "clean"] += 1
                self.queue.append((k if first else k + self.latency, k, det))
        ready = [x for x in self.queue if x[0] <= k]
        self.queue = [x for x in self.queue if x[0] > k]
        for _, kc, det in ready:
            if det is None or hold_now or self.hold is not None:
                continue
            if det.partial:
                if self.clean or (self.p is not None and det.n_px <= self.n_px):
                    continue
            else:
                if not self.clean:
                    self.st["first_clean_k"] = kc
                self.clean = True
                self.k_seen = kc
            self._apply(det, kc, dt)
            self.st["used"] += 1
        if self.p is None:  # 尚無任何偵測：取樣區中心先驗
            self.st["prior"] = True
            c = (OBJ_LOW + OBJ_HIGH) / 2
            self.h, self.L, self.w = 0.0525, 0.075, 0.045
            self.p = np.array([c[0], c[1], TABLE_TOP + self.h / 2])
            self.src = "prior"
        if hold_now:
            R = m["R"]
            if self.hold is None:
                js = pb.getJointStates(env.body, FINGER_LINKS, physicsClientId=env.cid)
                s_l, s_r = js[0][0], js[1][0]
                r = R.T @ (self.p - m["p"])
                r[1] = 0.5 * (s_r - s_l)  # 兩指中線
                # 平面指墊夾長方塊 → 物件短邊軸與指軸夾角貼平到 0 或 π/2
                fy = finger_axis_yaw(R)
                dlt = wrap_half_pi(self.yaw + np.pi / 2 - fy)
                long_yaw = fy + np.round(dlt / (np.pi / 2)) * (np.pi / 2) - np.pi / 2
                long_yaw = self.yaw + wrap_half_pi(long_yaw - self.yaw)
                self.hold = (r, R.T @ rotz(long_yaw))
            r, Ro = self.hold
            self.p = m["p"] + R @ r
            self.R = R @ Ro
            self.yaw = self.yaw + wrap_half_pi(float(np.arctan2(self.R[1, 0], self.R[0, 0])) - self.yaw)
            self.v = np.asarray(m["v"], float).copy()
            self.src = "hand"
            self.st["hand_steps"] += 1
        elif self.hold is not None:  # 剛鬆爪：保持最後手上估測，物件視為靜止
            self.hold = None
            self.v = np.zeros(3)
            self.last_det = None
            self.src = "released"
        return self


class PerceptionHook:
    """在 `RandPlaceEnv` 實例上把觀測中的物件狀態換成估測值（見模組說明 4）。"""

    # bias/yawbias = VirtualCamera＋同一估測器（level 0 = 理想相機）
    # model = ModelCamera（T302b 誤差模型：每回合偏差 |b| ~ U(0, level)＋每張影像隨機誤差＋射線遮擋）
    #         ＋同一估測器
    MODES = ("camera", "clean", "bias", "yawbias", "model")

    def __init__(self, env: RandPlaceEnv, mode: str = "camera", level: float = 0.0, camera: str = "overhead",
                 size: int = 192, depth_noise: bool = True, every: int = 2, latency: int = 1,
                 prelook: bool = False, log: bool = True, cam_noise: bool = True, occlusion: bool = True):
        if mode not in self.MODES:
            raise ValueError(f"unknown mode {mode}")
        if not isinstance(env, RandPlaceEnv):
            raise TypeError("PerceptionHook 需要 RandPlaceEnv")
        self.env, self.mode, self.level, self.log = env, mode, float(level), log
        self.cam = None
        if mode == "camera":
            self.cam = TableCamera(camera, size=size, depth_noise=depth_noise)
        elif mode in ("bias", "yawbias"):
            self.cam = VirtualCamera(env)
        elif mode == "model":
            self.cam = ModelCamera(env, camera=camera, noise=cam_noise, occlusion=occlusion)
        self.est = ObjectEstimator(self.cam, every, latency, prelook) if self.cam is not None else None
        self._reset, self._obs = env.reset, env._obs
        env.reset = self.reset
        env._obs = self.obs
        self.rng = np.random.default_rng(0)
        self.b = np.zeros(3)
        self.dyaw = 0.0
        self.z0 = env.z_obj0
        self.trace: list = []
        self._first = True

    def close(self):
        for k in ("reset", "_obs"):
            self.env.__dict__.pop(k, None)

    # ------------------------------------------------------------ hooks
    def reset(self, *, seed=None, options=None):
        if self.mode == "model" and seed is None:
            # 訓練（SB3 只在第一回合給種子）：沿用亂數串流，每回合抽新的偏差與相機雜訊
            cam_seed = int(self.rng.integers(2 ** 62))
        else:
            s = 0 if seed is None else int(seed)
            self.rng = np.random.default_rng([s, 302])
            cam_seed = [s, 302, 1]
        phi = self.rng.uniform(0.0, 2 * np.pi)
        self.b = np.zeros(3)
        if self.mode == "bias":
            self.b = self.level * np.array([np.cos(phi), np.sin(phi), 0.0])
        sgn = 1.0 if self.rng.uniform() < 0.5 else -1.0
        self.dyaw = sgn * self.level if self.mode == "yawbias" else 0.0
        if self.mode == "model":  # 每回合標定偏差：大小 U(0, level)、方向均勻
            self.b = self.rng.uniform(0.0, self.level) * np.array([np.cos(phi), np.sin(phi), 0.0])
        if isinstance(self.cam, VirtualCamera):
            self.cam.b, self.cam.dyaw = self.b, self.dyaw
        if self.cam is not None:
            self.cam.seed(cam_seed)
            self.est.reset()
        self.trace = []
        self._first = True
        return self._reset(seed=seed, options=options)

    def estimate(self, m) -> dict:
        """目前的物件估測（位置、旋轉、速度、尺寸）。"""
        e = self.env
        if self.est is not None:
            est = self.est.update(e, m, first=self._first)
            return {"p": est.p.copy(), "R": est.R.copy(), "v": est.v.copy(), "L": est.L, "w": est.w,
                    "h": est.h, "src": est.src}
        L, w, h = e.part.size
        R = np.array(pb.getMatrixFromQuaternion(m["qo"])).reshape(3, 3)
        return {"p": np.asarray(m["po"], float), "R": R, "v": np.asarray(m["vo"], float), "L": L, "w": w,
                "h": h, "src": "clean"}

    def obs(self, m):
        e = self.env
        if e._psi_init:  # 同 RandPlaceEnv._obs：reset 時以實際工具方位初始化 ψ_ref
            e.psi_ref = float(np.arctan2(m["R"][1, 0], m["R"][0, 0]))
            e._psi_init = False
        est = self.estimate(m)
        self._first = False
        z0 = TABLE_TOP + est["h"] / 2
        self.z0 = z0
        p = est["p"]
        q = m["qo"] if self.mode == "clean" else canonical_quat(est["R"])
        m2 = dict(m)
        m2.update(po=p, qo=np.asarray(q, float), vo=est["v"], h=float(p[2] - z0),
                  d=float(np.linalg.norm(p - m["p"])))
        if self.mode == "clean":
            d = e.yaw_rel(m)
        else:
            d = wrap_half_pi(float(np.arctan2(est["R"][1, 1], est["R"][0, 1])) - finger_axis_yaw(m["R"]))
        m2["yaw_rel"] = d
        e.obs_m = m2
        if self.log:
            self._log(m, est, d)
        o = PickEnv._obs(e, m2)
        goal = np.array([e.goal[0], e.goal[1], z0])
        extra_p = np.clip(np.concatenate([goal, p - goal]), -10, 10).astype(np.float32)
        extra_r = [np.cos(2 * d), np.sin(2 * d), est["L"] / 0.1, est["w"] / 0.1, est["h"] / 0.1,
                   e.psi_ref / np.pi]
        return np.concatenate([o, extra_p, np.asarray(extra_r, np.float32)])

    def _log(self, m, est, d):
        e = self.env
        L, w, h = e.part.size
        y_true = short_axis_yaw(m["qo"])
        y_est = float(np.arctan2(est["R"][1, 1], est["R"][0, 1]))
        self.trace.append((e.k, *(est["p"] - m["po"]), wrap_half_pi(y_est - y_true), est["L"] - L,
                           est["w"] - w, est["h"] - h, est["src"], float(e.grip_cmd),
                           finger_axis_yaw(m["R"])))

    # ------------------------------------------------------------ 統計
    def episode_stats(self) -> dict:
        """回合估測誤差：全程、閉合前一步（抓取依據）、靜置可見期間；相機統計。"""
        tr = self.trace
        out = {"mode": self.mode, "level": self.level}
        if not tr:
            return out
        E = np.array([t[1:8] for t in tr], float)
        src = [t[8] for t in tr]
        grip = np.array([t[9] for t in tr])
        exy = np.hypot(E[:, 0], E[:, 1]) * 1e3
        eyaw = np.degrees(np.abs(E[:, 3]))
        i_close = int(np.argmax(grip > 0)) if np.any(grip > 0) else None
        j = max(i_close - 1, 0) if i_close is not None else len(tr) - 1
        out.update({
            "exy_mean": float(exy.mean()), "exy_max": float(exy.max()), "eyaw_mean": float(eyaw.mean()),
            "e0_xy": float(exy[0]), "e0_yaw": float(eyaw[0]),
            "eclose_xy": float(exy[j]), "eclose_vec": [float(E[j, 0]), float(E[j, 1])],
            "eclose_yaw": float(eyaw[j]), "eclose_L": float(E[j, 4] * 1e3), "eclose_w": float(E[j, 5] * 1e3),
            "eclose_h": float(E[j, 6] * 1e3), "closed": i_close is not None,
            "k_close": None if i_close is None else int(tr[i_close][0]), "fyaw_close": float(tr[j][10]),
            "b": self.b[:2].tolist(), "dyaw": self.dyaw, "w_true": float(self.env.part.size[1]),
            "L_true": float(self.env.part.size[0]),
            "src_frac": {s: src.count(s) / len(src) for s in sorted(set(src))}, "src0": src[0],
        })
        if self.est is not None:
            out.update({f"cam_{k}": v for k, v in self.est.st.items()})
        return out

    def wrap_policy(self, policy):
        return _PerceivedView(self, policy)


class _PerceivedView:
    """腳本策略讀 env.obs_m（已換成估測）與 env.z_obj0（真值物件中心高）：決策期間把 z_obj0 換成估測值。
    RL 策略只讀觀測向量，換不換皆同。"""

    def __init__(self, hook: PerceptionHook, policy):
        self.hook, self.policy = hook, policy

    def reset(self):
        self.policy.reset()

    def __call__(self, obs):
        e = self.hook.env
        z = e.z_obj0
        e.z_obj0 = self.hook.z0
        try:
            return self.policy(obs)
        finally:
            e.z_obj0 = z

    def __getattr__(self, k):
        return getattr(self.policy, k)


def true_obs(env: RandPlaceEnv, m) -> np.ndarray:
    """T205 的 42 維觀測以模擬真值（無雜訊）組成：非對稱 actor-critic 的 critic 特權輸入
    （`sixaxis/asym.py`）。
    PlaceEnv/PickEnv._obs 無副作用；ψ_ref 須已初始化（在策略觀測之後呼叫）。"""
    d = env.yaw_rel(m)
    o = PlaceEnv._obs(env, m)
    L, w, h = env.part.size
    extra = [np.cos(2 * d), np.sin(2 * d), L / 0.1, w / 0.1, h / 0.1, env.psi_ref / np.pi]
    return np.concatenate([o, np.asarray(extra, np.float32)]).astype(np.float32)


class PerceptRandPlaceEnv(RandPlaceEnv):
    """T302b 訓練環境（`gym.make("SixAxisPerceptPlace-v0")`）：T205 `RandPlaceEnv`（預設 DR）＋
    `PerceptionHook`，觀測中的物件狀態一律來自估測器（預設 mode="model"：每回合偏差 |b| ~ U(0, level)、
    T302a 實測的每張影像誤差、射線遮擋時保持、10 Hz／50 ms、持握中手上追蹤、預拍）。
    獎勵與成功判定仍用真值（同 PerceptionHook）。情境取樣與 T205 相同（鉤子不動 env.np_random）。
    percept=None：不裝鉤子（T205 原觀測，含 DR 的 2 mm/2° 雜訊；對照組用）。
    privileged=True：觀測 = [策略觀測 42 | 真值觀測 42]（`true_obs`），
    供非對稱 actor-critic（`sixaxis/asym.py`）。"""

    def __init__(self, percept: str | None = "model", level: float = 0.01, hook_kw: dict | None = None,
                 privileged: bool = False, **kw):
        super().__init__(**kw)
        self.hook = None
        if percept is not None:
            hk = {"prelook": True, "log": False, **(hook_kw or {})}
            self.hook = PerceptionHook(self, percept, level, **hk)
        self.privileged = bool(privileged)
        if self.privileged:
            base = self._obs  # 鉤子的 obs（實例屬性）或 RandPlaceEnv._obs

            def obs(m):
                o = base(m)
                return np.concatenate([o, true_obs(self, m)]).astype(np.float32)

            self._obs = obs
            n = int(self.observation_space.shape[0])
            self.observation_space = spaces.Box(-10.0, 10.0, (2 * n,), np.float32)


gym.register(id="SixAxisPerceptPlace-v0", entry_point="sixaxis.perception:PerceptRandPlaceEnv",
             max_episode_steps=None)


def make(name: str, mode: str = "camera", level: float = 0.0, dr: bool = True, **kw):
    """(env, policy, hook)：T205 測試環境（預設 DR）＋策略（'scripted' 或 models/ 模型名）＋觀測鉤。"""
    from . import compare as C

    env, pol = C.make("randplace", name, dr=dr)
    hook = PerceptionHook(env, mode, level, **kw)
    return env, hook.wrap_policy(pol), hook


def run_perception_episode(env, policy, hook: PerceptionHook, seed: int) -> dict:
    """單一回合：T207 統一指標（`compare.run_compare_episode`）＋估測誤差統計。"""
    from . import compare as C

    r = C.run_compare_episode("randplace", env, policy, seed)
    r.update(hook.episode_stats())
    return r


__all__ = ["CAMERAS", "ROI", "TableCamera", "ObjectEstimator", "PerceptionHook", "ModelCamera",
           "PerceptRandPlaceEnv", "occlusion_grid", "CAM_ERR", "true_obs", "make",
           "run_perception_episode", "sigma_z", "quantization_model", "capture_halfwidth", "bias_place_error"]
