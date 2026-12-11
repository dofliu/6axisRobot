"""T206a：有障礙物取放環境（障礙物取樣、觀測、間隙、碰撞終止、避障塑形）與 T110 規劃基準；
T206b：可視圖避障示範策略、示範動作標籤一致性、訓練煙霧測試與已訓練模型門檻。"""

from pathlib import Path

import gymnasium as gym
import numpy as np
import pytest

from sixaxis.planning import Box
from sixaxis.rlobst import (
    D_OBS,
    ObstPlaceEnv,
    PlannedPlacePolicy,
    ViaPointPlacePolicy,
    footprint_corners,
    rect_distance,
    run_obst_episode,
    sample_obstacles,
    visibility_path,
)
from sixaxis.rlpick import TABLE_C, TABLE_HALF, TABLE_TOP
from sixaxis.rlplace import ScriptedPlacePolicy


@pytest.fixture(scope="module")
def env():
    e = ObstPlaceEnv()
    yield e
    e.close()


def test_check_env_and_make():
    from gymnasium.utils.env_checker import check_env

    import sixaxis.rlobst  # noqa: F401

    e = gym.make("SixAxisObstPlace-v0")
    check_env(e.unwrapped, skip_render_check=True)
    obs, _ = e.reset(seed=0)
    assert obs.shape == (64,) and e.action_space.shape == (4,)
    e.close()


def test_rect_distance_analytic():
    b = Box((0.5, 0.0, 0.2), (0.02, 0.10, 0.1), "wall", np.pi / 2)  # 轉 90°：x 半長 0.10、y 半長 0.02
    assert rect_distance([0.5, 0.0], b) == 0.0
    assert rect_distance([0.65, 0.0], b) == pytest.approx(0.05, abs=1e-12)
    assert rect_distance([0.5, 0.07], b) == pytest.approx(0.05, abs=1e-12)
    assert rect_distance([0.63, 0.06], b) == pytest.approx(np.hypot(0.03, 0.04), abs=1e-12)
    c = footprint_corners(b)
    assert np.allclose(np.sort(c[:, 0]), [0.4, 0.4, 0.6, 0.6]) and np.allclose(np.abs(c[:, 1]), 0.02)


def test_sample_obstacles_constraints():
    rng = np.random.default_rng(3)
    counts = []
    for _ in range(200):
        o = rng.uniform([0.35, -0.2], [0.6, 0.2])
        g = rng.uniform([0.35, -0.2], [0.6, 0.2])
        if np.linalg.norm(g - o) < 0.2:
            continue
        bs = sample_obstacles(rng, o, g)
        counts.append(len(bs))
        for b in bs:
            assert min(rect_distance(o, b), rect_distance(g, b)) >= 0.085
            assert np.all(np.abs(footprint_corners(b) - TABLE_C) <= TABLE_HALF + 1e-12)
            assert b.center[2] - b.half[2] == pytest.approx(TABLE_TOP)  # 立在台面上
            assert b.name[:4] in ("post", "wall")
        for i in range(len(bs)):
            for j in range(i):
                assert np.linalg.norm(np.subtract(bs[i].center[:2], bs[j].center[:2])) >= 0.07
    assert min(counts) >= 1 and max(counts) <= 3 and len(set(counts)) == 3


def test_reset_obs_slots_and_start_clearance(env):
    for s in range(15):
        obs, info = env.reset(seed=100 + s)
        n = len(env.obstacles)
        assert 1 <= n <= 3 and np.linalg.norm(info["goal"][:2] - info["obj_xy"]) >= env.d_min
        slots = obs[36:60].reshape(3, 8)
        assert slots[:, 0].sum() == n and np.all(slots[n:] == 0)
        p = env.last["p"]
        for j, i in enumerate(env.slot):
            b = env.obstacles[i]
            assert np.allclose(slots[j, 1:3], np.array(b.center[:2]) - p[:2], atol=1e-6)
            assert slots[j, 3] == pytest.approx(b.center[2] + b.half[2] - p[2], abs=1e-6)
            assert slots[j, 4] >= slots[j, 5]
            assert slots[j, 6] ** 2 + slots[j, 7] ** 2 == pytest.approx(1, abs=1e-6)
        assert env.arm_clearance() >= env.q0_clear  # 拒絕取樣：起始姿態不貼近障礙物
        assert 0.0 <= obs[60] <= D_OBS and np.linalg.norm(obs[61:64]) == pytest.approx(1.0, abs=1e-5)


def test_deterministic(env):
    a = np.array([0.3, -0.2, -0.5, 1.0])
    out = []
    for _ in range(2):
        _, info = env.reset(seed=11)
        for _ in range(10):
            obs, r, *_ = env.step(a)
        out.append((obs.copy(), r, [b.center for b in info["obstacles"]]))
    assert np.array_equal(out[0][0], out[1][0]) and out[0][1] == out[1][1] and out[0][2] == out[1][2]


def test_clearance_matches_geometry(env):
    """把立柱放在 TCP 正側方已知距離：間隙觀測 ≤ 夾爪外緣到立柱面的幾何距離，且隨靠近單調減少。"""
    post = Box((0.45, 0.20, TABLE_TOP + 0.15), (0.02, 0.02, 0.15), "post0")
    env.reset(seed=0, options={"obj_xy": [0.40, -0.15], "goal_xy": [0.60, 0.15], "obstacles": [post],
                               "q0": env.q_home})
    d = []
    for _ in range(6):
        obs, r, term, trunc, info = env.step(np.array([0.0, 0.5, 0.0, -1.0]))
        d.append(info["clearance"])
        if term:
            break
    assert all(b < a for a, b in zip(d[:-1], d[1:], strict=False))
    # 夾爪最外緣（指外側）離 TCP 的 y 距離 < 0.07 m → 間隙 ≥ (立柱面 y − TCP y) − 0.07
    p = info["tcp"]
    assert info["clearance"] >= (0.18 - p[1]) - 0.07 - 1e-3


def test_collision_with_obstacle_terminates(env):
    post = Box((0.45, 0.12, TABLE_TOP + 0.15), (0.02, 0.02, 0.15), "post0")
    env.reset(seed=0, options={"obj_xy": [0.40, -0.15], "goal_xy": [0.60, 0.15], "obstacles": [post],
                               "q0": env.q_home})
    for _ in range(60):
        obs, r, term, trunc, info = env.step(np.array([0.0, 1.0, 0.0, -1.0]))
        if term:
            break
    assert term and info["collision"] and info["obstacle_hit"] and info["clearance"] <= 1e-3
    assert r < -env.r_collision + 1.0  # 碰撞懲罰＋避障塑形


def test_hazard_shaping_term():
    """同一動作序列，c_clear = 0 與 0.5 的獎勵差 = 0.5·max(0, 1 − d/d_safe)。"""
    post = Box((0.45, 0.12, TABLE_TOP + 0.15), (0.02, 0.02, 0.15), "post0")
    rs = []
    for c in (0.0, 0.5):
        e = ObstPlaceEnv(c_clear=c)
        e.reset(seed=0, options={"obj_xy": [0.40, -0.15], "goal_xy": [0.60, 0.15], "obstacles": [post],
                                 "q0": e.q_home})
        rr, dd = [], []
        for _ in range(12):
            _, r, term, _, info = e.step(np.array([0.0, 0.6, 0.0, -1.0]))
            rr.append(r)
            dd.append(info["clearance"])
            if term:
                break
        rs.append((np.array(rr), np.array(dd)))
        e.close()
    (r0, d0), (r1, d1) = rs
    assert np.array_equal(d0, d1)
    expect = 0.5 * np.maximum(0.0, 1.0 - d0 / 0.03)
    assert np.allclose(r0 - r1, expect, atol=1e-9) and expect.max() > 0


def test_joint_target_mode(env):
    env.reset(seed=1)
    q_t = env.q_ref + np.array([0.02, -0.02, 0.01, 0.0, 0.0, 0.01])
    env.set_joint_target(q_t)
    env.step(np.array([1.0, 1.0, 1.0, -1.0]))  # 線速度部分被忽略
    assert np.allclose(env.q_ref, q_t, atol=1e-12)
    env.set_joint_target(None)


def test_planner_baseline_avoids_where_naive_collides(env):
    """T110 規劃基準在障礙物擋路的情境成功且全程無碰撞、間隙 > 0；T204 直線 FSM 在同情境撞上障礙物。"""
    pol, naive = PlannedPlacePolicy(env), ScriptedPlacePolicy(env)
    blocked = 0
    for s in (1000, 1002, 1005):
        r = run_obst_episode(env, pol, s)
        assert r["success"] and not r["collision"] and r["clear_min"] > 0.0
        assert r["plan"]["plan_fail"] == 0 and r["e_xy_final"] < 5e-3
        rn = run_obst_episode(env, naive, s)
        blocked += rn["obstacle_hit"]
    pol.close()
    assert blocked >= 1


# ---------------------------------------------------------------- T206b
def _seg_clear(path, p0, box):
    pts = [np.asarray(p0, float), *path]
    d = np.inf
    for a, b in zip(pts[:-1], pts[1:], strict=True):
        for t in np.linspace(0, 1, 200):
            d = min(d, rect_distance(a + t * (b - a), box))
    return d


def test_visibility_path_geometry():
    """無障礙 → 直線；障礙物擋在中間 → 繞行且全程離足印 ≥ r（容差 1 mm）、長度 ≥ 直線；
    起點太靠近障礙物時外擴量縮小但仍繞行（不直穿）。"""
    p0, p1 = np.array([0.0, 0.0]), np.array([0.4, 0.0])
    assert len(visibility_path(p0, p1, [], 0.08)) == 1
    box = Box((0.2, 0.01, 0.1), (0.03, 0.02, 0.1), "post0", 0.3)
    path = visibility_path(p0, p1, [box], 0.08)
    assert np.allclose(path[-1], p1) and len(path) >= 2
    assert _seg_clear(path, p0, box) >= 0.08 - 1e-3
    L = np.sum(np.linalg.norm(np.diff(np.array([p0, *path]), axis=0), axis=1))
    assert L > 0.4
    near = Box((0.09, 0.0, 0.1), (0.02, 0.02, 0.1), "post0")  # 起點離足印 0.07 < r
    path = visibility_path(p0, p1, [near], 0.08)
    assert _seg_clear(path, p0, near) >= 0.07 - 0.002 - 1e-3


def test_via_policy_avoids_where_naive_collides(env):
    """動作空間內的避障 FSM（T206b 示範策略）在不避障 FSM 撞上障礙物的情境成功且無碰撞。"""
    pol, naive = ViaPointPlacePolicy(env), ScriptedPlacePolicy(env)
    n_blocked = 0
    for s in (1000, 1002, 1005, 1007):
        r = run_obst_episode(env, pol, s)
        assert r["success"] and not r["collision"] and r["clear_min"] > 0.0 and r["e_xy_final"] < 5e-3
        n_blocked += run_obst_episode(env, naive, s)["obstacle_hit"]
    assert n_blocked >= 1


def test_demos_are_action_consistent():
    """示範策略預設為 ViaPointPlacePolicy（動作 = 實際執行的 TCP 速度指令，非關節目標模式），
    且收集到的示範只含成功回合、動作在 [−1, 1]。"""
    from sixaxis.rlplace import collect_demos

    e = ObstPlaceEnv()
    assert e.demo_policy is ViaPointPlacePolicy
    trans, n_ok, n_try = collect_demos(e, 2, noise=0.15, seed0=20_000)
    assert n_ok == 2 and n_try >= 2 and e._q_target is None
    A = np.array([t[1] for t in trans])
    assert A.shape[1] == 4 and np.all(np.abs(A) <= 1.0)
    assert trans[-1][4] or trans[-1][5]
    e.close()


def _replay_gap(e, pol, seed):
    """執行 pol 一回合並記錄 (a, o')；再以同種子 reset、逐步重播記錄的動作（float32，與回放緩衝相同），
    回傳（原回合成功, 重播成功, 觀測最大差）。"""
    obs, _ = e.reset(seed=seed)
    pol.reset()
    A, O, done, info = [], [], False, {}
    while not done:
        a = pol(obs)
        obs, _, te, tr, info = e.step(a)
        A.append(np.asarray(a, np.float32))
        O.append(obs)
        done = te or tr
    ok = bool(info.get("success"))
    e.reset(seed=seed)
    gap, info = 0.0, {}
    for a, o in zip(A, O, strict=True):
        obs, _, te, tr, info = e.step(a)
        gap = max(gap, float(np.max(np.abs(obs - o))))
        if te or tr:
            break
    return ok, bool(info.get("success")), gap


@pytest.mark.slow
def test_demo_actions_replay_transitions():
    """QA 2026-11-30 回歸：示範的動作標籤必須「重播即重現」——同種子下逐步重播記錄的動作，
    軌跡與成敗與原回合一致（off-policy 示範 (o, a, o′) 的必要條件）。對照：PlannedPlacePolicy
    以關節目標執行、記錄的動作是 [0,0,0,grip]，重播會發散而失敗（T206b 發現的問題）。"""
    e = ObstPlaceEnv()
    for seed in (20_000, 20_001):
        ok, ok_re, gap = _replay_gap(e, ViaPointPlacePolicy(e, noise=0.15, seed=seed), seed)
        assert ok and ok_re and gap < 0.05
    ok, ok_re, gap = _replay_gap(e, PlannedPlacePolicy(e), 20_000)
    assert ok and not ok_re and gap > 0.5
    e.close()


@pytest.mark.slow
def test_train_smoke_obstplace(tmp_path: Path):
    from sixaxis.rltrain import train

    log = train(algo="sac", task="obstplace", name="t", total_timesteps=300, eval_freq=10_000,
                eval_seeds=[5000], demo_episodes=1, models_dir=tmp_path)
    assert log["timesteps"] >= 300 and log["demo"]["episodes"] == 1 and log["task"] == "obstplace"
    assert (tmp_path / "t_best.zip").exists()


def test_curriculum_stages_change_obstacle_distribution():
    """T206b 第四輪課程：第 0 階恰 1 道矮牆、第 1 階恰 1 個（立柱與矮牆皆出現）、第 2 階＝標準 1–3 個；
    觀測維度不變（同一網路可沿課程接續）。"""
    from sixaxis.rlobst import CURRICULUM

    e = ObstPlaceEnv()
    seen = []
    for k in range(len(CURRICULUM)):
        e.set_stage(k)
        kinds = []
        for s in range(12):
            obs, info = e.reset(seed=7000 + s)
            assert obs.shape == e.observation_space.shape
            kinds.append([b.name[:4] for b in info["obstacles"]])
        seen.append(kinds)
    e.close()
    assert all(k == ["wall"] for k in seen[0])
    assert all(len(k) == 1 for k in seen[1]) and {k[0] for k in seen[1]} == {"wall", "post"}
    assert max(len(k) for k in seen[2]) >= 2 and min(len(k) for k in seen[2]) >= 1
    assert e.n_obstacles == (1, 3) and e.p_wall == 0.35  # 最後一階＝建構子預設分佈


@pytest.mark.slow
def test_train_curriculum_switch_and_resume(tmp_path: Path):
    """課程升級邏輯：門檻 0 → 每次評估升一階；force_frac 0 → 不論成功率都升；續訓沿用已達階段；
    學習曲線記錄 stage。"""
    from sixaxis.rltrain import train

    kw = dict(algo="sac", task="obstplace", name="c", eval_freq=200, eval_seeds=[5000], models_dir=tmp_path)
    cur = {"eval_seeds": [6000], "threshold": 2.0, "force_frac": [0.0, 1e9]}
    log = train(total_timesteps=200, curriculum=cur, **kw)
    sw = log["curriculum"]["switches"]
    assert [s["to"] for s in sw] == [1] and sw[0]["forced"] and log["curriculum"]["stage"] == 1
    assert [c["stage"] for c in log["curve"]] == [0, 1]
    log = train(total_timesteps=400, resume=True, curriculum={"eval_seeds": [6000], "threshold": 0.0}, **kw)
    assert log["curriculum"]["stage"] == 2 and [s["to"] for s in log["curriculum"]["switches"]] == [1, 2]
    assert not log["curriculum"]["switches"][1]["forced"]


BEST = Path(__file__).resolve().parents[1] / "models" / "T206_best.txt"


@pytest.mark.model
@pytest.mark.skipif(not BEST.exists(), reason="T206b 最終模型尚未選定")
def test_trained_obstplace_model(record_property):
    """已訓練模型門檻回歸：測試種子 1000–1019 成功率 ≥ 門檻。"""
    from sixaxis.rltrain import SB3Policy, load

    name, thr = BEST.read_text().split()
    e = ObstPlaceEnv()
    pol = SB3Policy(load(BEST.parent / f"{name}_best.zip"))
    rate = np.mean([run_obst_episode(e, pol, s)["success"] for s in range(1000, 1020)])
    e.close()
    record_property("success_rate", float(rate))
    record_property("threshold", float(thr))
    assert rate >= float(thr)
