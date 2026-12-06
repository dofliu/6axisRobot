"""T302 感知閉環：相機偵測精度、像素慣例、遮擋保持、手上追蹤、延遲時序、觀測鉤逐位元一致。"""

import numpy as np
import pybullet as pb
import pytest

from sixaxis import perception as P
from sixaxis.rlpick import tcp_pose
from sixaxis.rlrand import RandPlaceEnv, ScriptedRandPlacePolicy, short_axis_yaw, wrap_half_pi


@pytest.fixture(scope="module")
def env():
    e = RandPlaceEnv(dr=True)
    yield e
    e.close()


def _errors(env, det):
    m = env.last
    L, w, h = env.part.size
    yaw_true = short_axis_yaw(m["qo"]) - np.pi / 2
    ey = np.degrees(abs(wrap_half_pi(det.yaw - yaw_true))) if L - w > 0.008 else 0.0
    return (det.xy - m["po"][:2]) * 1e3, ey, (det.L - L) * 1e3, (det.w - w) * 1e3, (det.h - h) * 1e3


def test_theory():
    assert P.sigma_z(0.4) == pytest.approx(0.0012)
    assert P.sigma_z(1.4) == pytest.approx(0.0012 + 0.0019)
    q = P.quantization_model(2.4e-3)
    assert q["center_sigma"] == pytest.approx(2.4e-3 / np.sqrt(24))
    assert q["size_sigma"] == pytest.approx(2.4e-3 / np.sqrt(6))
    assert P.capture_halfwidth(0.045) == pytest.approx(0.0175)
    assert P.capture_halfwidth(0.09) == 0.0
    # 指軸 yaw = 0（指沿 x）：沿指軸的偏差被兩指推回中線，只剩垂直分量
    assert P.bias_place_error([0.01, 0.0], 0.0) == pytest.approx(0.0, abs=1e-12)
    assert P.bias_place_error([0.0, 0.01], 0.0) == pytest.approx(0.01)
    assert P.bias_place_error([0.006, 0.008], np.pi / 2) == pytest.approx(0.006)


@pytest.mark.parametrize("cam", ["overhead", "oblique"])
def test_static_detection_accuracy(env, cam):
    """手臂不在視野（prelook）時，無深度雜訊的偵測（s = 物件頂面處像素尺寸）：位置 < s、方位 < 2°、
    尺寸 < 1.5 s、高度 < 1 mm；10 個情境的平均位置誤差向量 < 0.25 s（量化誤差中心 σ = s/√24 ≈ 0.2 s 且無偏；
    半像素慣例錯誤會造成 ≈ 0.7 s 的系統偏差）。"""
    c = P.TableCamera(cam, depth_noise=False)
    V = []
    for s in range(1000, 1010):
        env.reset(seed=s)
        d = c.detect(env.cid, env.body, hide=True)
        assert d is not None and not d.partial
        px = 1e3 * c.px_size_at(env.last["po"] + [0, 0, env.part.size[2] / 2])
        exy, ey, eL, ew, eh = _errors(env, d)
        assert np.hypot(*exy) < px and ey < 2.0
        assert abs(eL) < 1.5 * px and abs(ew) < 1.5 * px and abs(eh) < 1.0
        V.append(exy)
    assert np.linalg.norm(np.mean(V, axis=0)) < 0.25 * px


def test_project_inverts_deproject(env):
    """project 為 deproject 的逆：反投影後再投影回到同一像素。"""
    c = P.TableCamera("oblique", depth_noise=False)
    env.reset(seed=1000)
    _, depth, _ = c.capture(env.cid)
    X = c.deproject(depth)
    for u, v in [(10, 20), (96, 96), (150, 40)]:
        assert np.allclose(c.project(X[v, u])[0], [u, v], atol=1e-6)


def test_depth_noise_detection(env):
    c = P.TableCamera("overhead", depth_noise=True)
    c.seed(0)
    for s in range(1000, 1006):
        env.reset(seed=s)
        d = c.detect(env.cid, env.body, hide=True)
        exy, ey, eL, ew, eh = _errors(env, d)
        assert np.hypot(*exy) < 3.0 and ey < 3.0 and abs(eL) < 5.0 and abs(ew) < 5.0 and abs(eh) < 1.5


def test_hide_restore_bitwise(env):
    """prelook 拍照時暫移機器人基座再原值還原：之後的模擬逐位元相同。"""
    c = P.TableCamera("overhead")
    acts = np.random.default_rng(0).uniform(-1, 1, (40, 5))

    def run(hide):
        env.reset(seed=1003)
        if hide:
            c.detect(env.cid, env.body, hide=True)
        return np.array([env.step(a)[0] for a in acts])

    assert np.array_equal(run(False), run(True))


def test_occlusion_hold(env):
    """夾爪停在物件正上方 8 cm：俯視影像中物件被遮住（partial 或無偵測），估測器保持先前的完整估測。"""
    env.reset(seed=1001)
    c = P.TableCamera("overhead", depth_noise=False)
    est = P.ObjectEstimator(c, every=1, latency=0, prelook=True)
    est.update(env, env.last, first=True)
    p0 = est.p.copy()
    assert est.src == "camera"
    po = env.last["po"]
    q = env.robot.ik(tcp_pose(po + [0, 0, 0.08 + env.part.size[2] / 2]), env.q_home)[0]
    env.pbr.set_state(q, np.zeros(6))
    d = c.detect(env.cid, env.body)
    assert d is None or d.partial
    env.k = 1
    est.update(env, env.last)
    assert np.array_equal(est.p, p0) and est.src == "camera"


def test_latency_timing(env):
    """every = 2、latency = 1：物件在第 k 步瞬移後，估測在第一個取像步 k_c ≥ k 的下一步才改變。"""
    hook = P.PerceptionHook(env, "camera", every=2, latency=1, prelook=True, depth_noise=False)
    try:
        env.reset(seed=1004)
        po = env.last["po"].copy()
        move_k = 3
        changed = None
        for k in range(1, 9):
            if k == move_k:
                _, qo = pb.getBasePositionAndOrientation(env.obj, physicsClientId=env.cid)
                # 往 −y 移 3 cm（遠離 home 下方，避免被手臂遮住）
                y_new = po[1] - 0.03 * np.sign(po[1] or 1)
                pb.resetBasePositionAndOrientation(env.obj, [po[0], y_new, po[2]], qo,
                                                   physicsClientId=env.cid)
            env.step(np.zeros(5))
            if changed is None and np.linalg.norm(env.obs_m["po"][:2] - po[:2]) > 0.02:
                changed = env.k
        # 取像步為偶數 k：瞬移發生在第 3 步之前，第一張含新位置的影像在 k = 4，
        # 延遲 1 步 → 第 5 步觀測才更新
        assert changed == 5
    finally:
        hook.close()


def test_clean_mode_bitwise_and_close():
    """clean 模式重建的 42 維觀測與 RandPlaceEnv(obs_noise=False) 逐位元相同；close() 還原。"""
    e = RandPlaceEnv(dr=True, obs_noise=False)
    try:
        acts = np.random.default_rng(1).uniform(-1, 1, (30, 5))

        def run():
            o, _ = e.reset(seed=1007)
            return np.array([o] + [e.step(a)[0] for a in acts])

        ref = run()
        hook = P.PerceptionHook(e, "clean")
        out = run()
        hook.close()
        assert np.array_equal(ref, out)
        assert "_obs" not in e.__dict__ and "reset" not in e.__dict__
        assert np.array_equal(ref, run())
    finally:
        e.close()


def test_bias_mode(env):
    """bias（理想相機＋固定偏差）：靜置物件的估測 = 真值 + b、|b| = level、同種子可重現；
    情境（物件/目標）不變。"""
    env.reset(seed=1010)
    obj0, goal0 = env.obj_xy0.copy(), env.goal.copy()
    hook = P.PerceptionHook(env, "bias", level=0.01)
    try:
        env.reset(seed=1010)
        assert np.array_equal(env.obj_xy0, obj0) and np.array_equal(env.goal, goal0)
        b1 = env.obs_m["po"] - env.last["po"]
        for _ in range(5):
            env.step(np.zeros(5))
            assert np.allclose(env.obs_m["po"] - env.last["po"], b1, atol=1e-4)  # 物件沉降 ~10 μm、延遲
        assert np.linalg.norm(b1[:2]) == pytest.approx(0.01) and abs(b1[2]) < 1e-9
        env.reset(seed=1010)
        assert np.allclose(env.obs_m["po"] - env.last["po"], b1)
        assert hook.episode_stats()["b"] == pytest.approx(list(b1[:2]))
    finally:
        hook.close()


def test_bias_in_hand_centering():
    """理想相機＋偏差 b 時的腳本 FSM：閉合後手上估測沿指軸的分量被兩指中線校正，
    放置誤差 ≈ b 在指墊寬度方向的分量（`bias_place_error`）。"""
    env, pol, hook = P.make("scripted", "bias", level=0.012)
    try:
        r = P.run_perception_episode(env, pol, hook, 1001)
        pred = P.bias_place_error(r["b"], r["fyaw_close"])
        assert r["acc_mm"] == pytest.approx(1e3 * pred, abs=3.0)
    finally:
        env.close()


def test_scripted_camera_in_hand_tracking():
    """腳本 FSM＋相機（prelook）：成功；持握期間手上運動學估測誤差 < 5 mm；鬆爪後保持。"""
    env, pol, hook = P.make("scripted", "camera", prelook=True)
    try:
        r = P.run_perception_episode(env, pol, hook, 1000)
        assert r["success"]
        hand = [t for t in hook.trace if t[8] == "hand"]
        assert len(hand) > 20
        assert max(np.hypot(t[1], t[2]) for t in hand) < 0.005
        assert r["cam_skipped_hand"] > 0 and r["src0"] == "camera"
        assert r["eclose_xy"] < 2.0 and set(r["src_frac"]) <= {"camera", "hand", "released"}
    finally:
        env.close()


def test_scripted_policy_reads_estimate():
    """_PerceivedView：腳本決策時 env.z_obj0 為估測值，決策後還原為真值。"""
    e = RandPlaceEnv(dr=True)
    try:
        hook = P.PerceptionHook(e, "bias", level=0.0)
        seen = []

        class Spy(ScriptedRandPlacePolicy):
            def __call__(self, obs):
                seen.append(self.env.z_obj0)
                return super().__call__(obs)

        pol = hook.wrap_policy(Spy(e))
        e.reset(seed=1002)
        pol.reset()
        hook.z0 = 0.5
        pol(None)
        assert seen == [0.5] and e.z_obj0 != 0.5
    finally:
        e.close()


# ---------------------------------------------------------------- T302b：誤差模型相機與訓練環境
def test_occlusion_grid():
    """頂面外擴網格：四角在 ±(L/2 + m, w/2 + m)、z = h/2，間距 ≤ step，隨物件旋轉。"""
    R = P.rotz(0.3)
    pts = P.occlusion_grid([0.5, 0.1, 0.8], R, (0.09, 0.04, 0.05), margin=0.008, step=0.008)
    loc = (pts - [0.5, 0.1, 0.8]) @ R
    assert np.allclose(loc[:, 2], 0.025)
    assert loc[:, 0].min() == pytest.approx(-0.053) and loc[:, 0].max() == pytest.approx(0.053)
    assert loc[:, 1].min() == pytest.approx(-0.028) and loc[:, 1].max() == pytest.approx(0.028)
    xs, ys = np.unique(np.round(loc[:, 0], 9)), np.unique(np.round(loc[:, 1], 9))
    assert np.diff(xs).max() <= 0.008 + 1e-12 and np.diff(ys).max() <= 0.008 + 1e-12


def test_model_mode_without_errors_equals_ideal():
    """model 模式關掉每張影像誤差與遮擋、偏差 0：觀測與 bias level 0（理想相機）逐位元相同。"""
    e = RandPlaceEnv(dr=True)
    try:
        acts = np.random.default_rng(2).uniform(-1, 1, (40, 5))

        def run(**kw):
            hook = P.PerceptionHook(e, prelook=True, **kw)
            o, _ = e.reset(seed=1005)
            out = np.array([o] + [e.step(a)[0] for a in acts])
            hook.close()
            return out

        ref = run(mode="bias", level=0.0)
        assert np.array_equal(ref, run(mode="model", level=0.0, cam_noise=False, occlusion=False))
        assert not np.array_equal(ref, run(mode="model", level=0.0))  # 有影像誤差時不同
    finally:
        e.close()


def test_model_occlusion_matches_rendered(env):
    """射線遮擋模型 vs 渲染偵測器（partial 或看不到）：手臂在 home 的 12 個情境＋夾爪在物件正上方。"""
    c = P.TableCamera("overhead", depth_noise=False)
    mc = P.ModelCamera(env, noise=False)
    agree, n_occ = 0, 0
    for s in range(1000, 1012):
        env.reset(seed=s)
        d = c.detect(env.cid, env.body)
        real = d is None or d.partial
        n_occ += real
        agree += real == mc.occluded(env.cid, env.body)
    assert agree >= 11 and 0 < n_occ < 12  # 兩類都出現
    env.reset(seed=1001)
    po = env.last["po"]
    q = env.robot.ik(tcp_pose(po + [0, 0, 0.08 + env.part.size[2] / 2]), env.q_home)[0]
    env.pbr.set_state(q, np.zeros(6))
    d = c.detect(env.cid, env.body)
    assert (d is None or d.partial) and mc.occluded(env.cid, env.body)
    assert not mc.detect(env.cid, env.body, hide=True).partial  # 預拍不判遮擋


def test_model_camera_noise_statistics(env):
    """每張影像誤差符合 T302a 實測：位置每軸 σ ≈ 0.25 mm、L/w 偏差 −0.72/−0.36 mm（2000 張）。"""
    env.reset(seed=1003)
    mc = P.ModelCamera(env, occlusion=False)
    mc.seed(7)
    L, w, _ = env.part.size
    D = [mc.detect(env.cid, env.body) for _ in range(2000)]
    po = env.last["po"]
    exy = np.array([d.xy - po[:2] for d in D])
    assert np.allclose(exy.mean(0), 0, atol=3e-5) and np.allclose(exy.std(0), 0.25e-3, rtol=0.08)
    assert np.mean([d.L - L for d in D]) == pytest.approx(-0.72e-3, abs=5e-5)
    assert np.mean([d.w - w for d in D]) == pytest.approx(-0.36e-3, abs=5e-5)


def test_model_mode_bias_sampling():
    """model 模式偏差：同種子可重現；SB3 式的無種子 reset 每回合重抽，|b| ~ U(0, level)。"""
    e = P.PerceptRandPlaceEnv(level=0.01)
    try:
        e.reset(seed=1000)
        b0 = e.hook.b.copy()
        e.reset(seed=1000)
        assert np.array_equal(e.hook.b, b0)
        mags = []
        for _ in range(40):
            e.reset()
            mags.append(np.linalg.norm(e.hook.b))
        mags = np.array(mags)
        assert mags.max() <= 0.01 and len(np.unique(mags)) == 40
        assert 0.003 < mags.mean() < 0.007  # U(0, 10 mm) 平均 5 mm
    finally:
        e.close()


def test_model_estimate_held_while_occluded():
    """訓練環境：夾爪擋住物件時，物件被移動 2 cm 估測仍保持；關掉遮擋則跟上（10 Hz＋50 ms 內）。"""
    out = {}
    for occ in (True, False):
        e = P.PerceptRandPlaceEnv(level=0.0, hook_kw={"occlusion": occ, "cam_noise": False})
        try:
            e.reset(seed=1001)
            po = e.last["po"]
            q = e.robot.ik(tcp_pose(po + [0, 0, 0.08 + e.part.size[2] / 2]), e.q_home)[0]
            e.pbr.set_state(q, np.zeros(6))
            e.q_ref = q.copy()
            e.step(np.zeros(5))
            p0 = e.obs_m["po"].copy()
            _, qo = pb.getBasePositionAndOrientation(e.obj, physicsClientId=e.cid)
            pb.resetBasePositionAndOrientation(e.obj, [po[0], po[1] + 0.02, po[2]], qo, physicsClientId=e.cid)
            for _ in range(4):
                e.step(np.zeros(5))
            out[occ] = np.linalg.norm(e.obs_m["po"][:2] - p0[:2])
        finally:
            e.close()
    assert out[True] < 1e-3 and out[False] > 0.015


def test_percept_env_gym_make():
    import gymnasium as gym

    e = gym.make("SixAxisPerceptPlace-v0")
    try:
        o, _ = e.reset(seed=1000)
        assert o.shape == (42,) and e.observation_space.contains(o)
        o2, r, term, trunc, info = e.step(e.action_space.sample())
        assert o2.shape == (42,) and np.isfinite(r)
        assert e.unwrapped.hook.mode == "model" and e.unwrapped.hook.level == 0.01
    finally:
        e.close()
