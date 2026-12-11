"""T208b 失敗偵測：觀測器理論、相機量測、故障注入可重現性，以及各偵測器在代表情境的真值一致性。"""

import sys
from pathlib import Path

import numpy as np
import pytest

from sixaxis import compare as C
from sixaxis import detect as D

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import t208b_report as T  # noqa: E402


# ---------------------------------------------------------------------- 解析式
def test_observer_delay_formula():
    K = 25.0
    # 越過一半：t = ln 2 / K
    assert D.observer_delay(1.0, 2.0, K) == pytest.approx(np.log(2) / K)
    assert D.observer_delay(1.0, -2.0, K) == pytest.approx(np.log(2) / K)
    assert D.observer_delay(2.0, 2.0, K) == float("inf")
    # 外力越大延遲越短
    assert D.observer_delay(1.0, 10.0, K) < D.observer_delay(1.0, 3.0, K)


def test_vision_alarm_probability():
    tol = 0.02
    assert D.p_alarm_vision(0.03, tol, 0.0) == 1.0
    assert D.p_alarm_vision(0.01, tol, 0.0) == 0.0
    # 量測雜訊小時遠離容差的判定幾乎確定；在容差上約一半（Rice 分佈略偏大 → 稍大於 0.5）
    assert D.p_alarm_vision(0.005, tol, 0.001) < 1e-6
    assert D.p_alarm_vision(0.035, tol, 0.001) > 1 - 1e-6
    assert 0.5 < D.p_alarm_vision(tol, tol, 0.001) < 0.55
    # Monte Carlo 對照
    rng = np.random.default_rng(0)
    e, s = 0.019, 0.002
    x = np.array([e, 0.0]) + rng.normal(0, s, (200_000, 2))
    assert D.p_alarm_vision(e, tol, s) == pytest.approx(np.mean(np.linalg.norm(x, axis=1) > tol), abs=0.005)


def test_grip_force_limit():
    # 2 μ F ≥ m g：0.2 kg、μ = 0.8 → F_min ≈ 1.23 N；μ_min（F = 40 N）≈ 0.0245
    assert D.mu_min(0.2, 40.0) == pytest.approx(0.0245, abs=1e-4)
    assert 0.2 * 9.81 / (2 * 0.8) == pytest.approx(1.226, abs=1e-3)


def test_threshold_calibration():
    th = D.calibrate_thresholds([1.0, 2.0, 0.0, 0.1, 0.1, 0.1])
    assert th == pytest.approx([1.8, 3.3, 0.3, 0.45, 0.45, 0.45])


# ---------------------------------------------------------------------- 觀測器
def test_momentum_observer_step_response():
    """法蘭施加已知外力：r 收斂到 Jᵀ[F; r × F]，越過一半的時間 = ln2/K_O（±1 子步）。"""
    out = T.observer_step_test(forces=(5.0,), K_O=25.0)[0]
    tau_end, r_end = np.array(out["tau_ext_end"]), np.array(out["r_end"])
    assert np.max(np.abs(r_end - tau_end)) < 0.03 * np.max(np.abs(tau_end))
    assert out["t_cross"] == pytest.approx(out["t_theory"], abs=0.0021)
    assert out["err_max"] < 0.06 * out["peak"]


# ---------------------------------------------------------------------- 回合
@pytest.fixture(scope="module")
def cell():
    env, pol = C.make("place", "scripted")
    cfg = D.DetectorConfig()
    mon = D.FailureMonitor(env, cfg)
    gt = D.GroundTruth(env, cfg)
    yield env, pol, mon, gt
    mon.detach()
    env.close()


def _run(cell, fault, seed):
    env, pol, mon, gt = cell
    f = D.Fault(env, fault)
    try:
        return D.run_detect_episode(env, pol, seed, f, mon, gt)
    finally:
        f.close()


def test_nominal_no_alarm_and_camera_accuracy(cell):
    r = _run(cell, "none", 1000)
    assert r["success"]
    assert not any(r["gt"].values()) and not any(r["alarm"].values())
    assert np.all(np.array(r["max_rc"]) < D.TH_DEFAULT)
    # 俯視相機頂面中心 vs 真值（像素 ≈ 2.2 mm）
    assert np.linalg.norm(np.array(r["cam"]["xy"]) - np.array(r["xy_true"])) < 0.003


@pytest.mark.slow
def test_fault_scenario_identical_to_nominal(cell):
    """故障亂數不消耗 env.np_random：物件/目標與標稱相同；同種子故障水準可重現。"""
    env = cell[0]
    a = _run(cell, "none", 1003)
    g0 = list(env.goal[:2])
    b = _run(cell, "bump", 1003)
    assert list(env.goal[:2]) == g0
    c = _run(cell, "bump", 1003)
    assert b["level"] == c["level"] and b["e_xy"] == c["e_xy"]
    assert a["level"] is None


@pytest.mark.slow
def test_grip_force_drop_slip_matches_coulomb(cell):
    """夾持力降到 F_min ≈ 1.23 N 以下才滑落；偵測器（開口/負載）與真值一致。"""
    for seed in (1000, 1002):
        r = _run(cell, "slip", seed)
        slipped = r["level"] < 1.226
        assert r["gt"]["slip"] == slipped
        assert r["alarm"]["slip"] == slipped
        if slipped:
            assert 0 <= r["t_alarm"]["slip"] - r["t_gt"]["slip"] < 0.3


def test_perception_offset_grasp_failure_detected(cell):
    r = _run(cell, "perception", 1002)  # 偏差 31 mm → 夾空
    assert r["gt"]["grasp"] and r["alarm"]["grasp"]
    assert r["gt"]["offset"] and r["alarm"]["offset"]
    assert r["w_dec"][0] < 0.045


def test_obstacle_collision_detected_quickly(cell):
    r = _run(cell, "obstacle", 1003)  # 99 mm 高障礙物：手臂/夾持物撞上
    assert r["gt"]["collision"] and r["alarm"]["collision"]
    assert 0 <= r["t_alarm"]["collision"] - r["t_gt"]["collision"] < 0.1
    assert r["rho_col"] > 1.0


def test_confusion_counts():
    res = [{"gt": {"grasp": g}, "alarm": {"grasp": a}, "t_gt": {"grasp": 1.0}, "t_alarm": {"grasp": 1.2}}
           for g, a in [(1, 1), (1, 0), (0, 1), (0, 0), (0, 0)]]
    c = D.confusion(res, "grasp")
    assert (c["tp"], c["fn"], c["fp"], c["tn"]) == (1, 1, 1, 2)
    assert c["miss_rate"] == 0.5 and c["false_alarm_rate"] == pytest.approx(1 / 3)
    assert c["delay"] == [pytest.approx(0.2)]
