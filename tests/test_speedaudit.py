"""F010 關節速度稽核：量測只讀（逐位元不變）、超限事件與獨立計算一致、嚴格判定的定義、夾爪速度反事實。"""

import numpy as np
import pybullet as pb
import pytest

from sixaxis import speedaudit as A
from sixaxis.compare import run_compare_episode
from sixaxis.gripper import T_TCP
from sixaxis.rlpick import PickEnv, ScriptedPickPolicy, tcp_pose


class Replay:
    """固定動作序列。"""

    def __init__(self, acts):
        self.acts, self.i = acts, 0

    def reset(self):
        self.i = 0

    def __call__(self, obs):
        self.i += 1
        return self.acts[self.i - 1]


def test_runs():
    assert A.runs([0, 1, 1, 0, 1]) == [(1, 3), (4, 5)]
    assert A.runs([1, 1]) == [(0, 2)]
    assert A.runs([0, 0]) == []


def test_meter_is_read_only():
    """掛量測器前後，同一回合的所有指標逐位元相同，且 hook 完整還原。"""
    env = PickEnv(max_steps=50)
    pol = ScriptedPickPolicy(env)
    timing = ("ms_mean", "ms_max", "compute_s", "wall_s")
    a = run_compare_episode("pick", env, pol, 7000)
    assert "step" not in vars(env) or env.step.__func__ is PickEnv.step
    b = A.run_audit_episode("pick", env, pol, 7000)
    assert env.substep_cb is None
    c = run_compare_episode("pick", env, pol, 7000)
    for k in a:
        if k not in timing:
            assert a[k] == b[k] == c[k], k
    s = b["speed"]
    assert not s["over"] and s["n_events"] == 0 and 10.0 < s["peak"] < 180.0
    env.close()


def test_event_matches_impulse_response():
    """在自由空間給 q6 一個已知初速 v0：超限時間應等於誤差動態 ė = v0(1 − ω_n t)e^{−ω_n t} 高於上限的時間。

    ID 內環使 6 軸解耦，q6 的響應只由 ω_n 決定；事件必須判為 free、無參考速度、起點在第一個子步。"""
    env = PickEnv(max_steps=4, q0_noise=0.0)
    m = A.SpeedMeter(env).attach()
    env.reset(seed=0)
    v0 = np.radians(720.0)
    pb.resetJointState(env.body, env.pbr.joints[5], env.q_home[5], v0, physicsClientId=env.cid)
    for _ in range(4):
        env.step(np.array([0.0, 0.0, 0.0, -1.0]))
    s = m.summary()
    m.detach()
    wn = float(np.sqrt(env.kp))
    t = np.arange(1, 101) * env.dt
    v = v0 * (1 - wn * t) * np.exp(-wn * t)
    ms = 2.0 * float((np.abs(v) > np.pi).sum())
    assert s["over"] and s["n_events"] == 1
    e = s["events"][0]
    assert e["joint"] == 6 and A.contact_class(e["mask"]) == "free" and e["t"] == pytest.approx(env.dt)
    assert e["ms"] == pytest.approx(ms, abs=4.0)  # 半隱式歐拉 2 ms 離散化：容許 ±2 個子步
    assert e["ref"] < 30.0
    assert s["longest_ms"]["2.0"] <= s["longest_ms"]["1.0"] == e["ms"]
    env.close()


def test_contact_flags_table_and_object():
    """TCP 往下壓到台面 → TOOL_ENV；閉合夾住方塊（方塊仍在台上）→ TOOL_OBJ｜OBJ_ENV。"""
    env = PickEnv(max_steps=60, q0_noise=0.0)
    m = A.SpeedMeter(env)
    env.reset(seed=0, options={"obj_xy": [0.45, 0.0]})
    assert m.contacts() == 0
    pol = ScriptedPickPolicy(env)
    pol.reset()
    seen = set()
    for _ in range(35):
        env.step(pol(None))
        seen.add(m.contacts())
        if pol.phase == "lift":
            break
    assert any(k & A.TOOL_OBJ and k & A.OBJ_ENV for k in seen)
    assert not any(k & A.LINK_ENV for k in seen)
    env.reset(seed=0, options={"obj_xy": [0.55, 0.15]})
    for _ in range(40):
        env.step(np.array([0.0, 0.0, -1.0, -1.0]))
    assert m.contacts() & A.TOOL_ENV
    env.close()


def test_off_centre_close_is_the_cause():
    """機制：同一姿態、同一夾持力，偏心閉合超限、對中閉合不超限；手指限速 0.15 m/s 後偏心也不超限，
    且夾持力仍為 40 N（反事實只改速度上限）。"""
    centred, _ = A.close_bench(0.0)
    off, _ = A.close_bench(8.0)
    slow, fc = A.close_bench(8.0, A.V_FINGER)
    assert abs(abs(off["closes"][0]["y"]) - 8.0) < 0.5
    assert centred["closes"][0]["v"] > 1.0 and off["closes"][0]["v"] > 1.0  # 未限速：遠高於標稱 0.15 m/s
    assert not centred["over"] and off["over"]
    assert A.cause(off["events"][0]) == "close-impact"
    assert slow["closes"][0]["v"] < 1.05 * A.V_FINGER and not slow["over"]
    assert slow["peak"] < 0.5 * off["peak"]
    assert np.mean(fc) == pytest.approx(40.0, rel=0.05)


def test_added_wrist_inertia_reaches_physics_and_controller():
    """加上的慣量同時進入逆動力學（M₆₆ ＋0.1）與物理（q6 的實測角加速度 ＝ M⁻¹τ）。"""
    env = PickEnv(q0_noise=0.0)
    A.add_wrist_inertia(env, 0.1)
    env.reset(seed=0)
    q, z = env.q_home, [0.0] * 8
    kw = {"physicsClientId": env.cid}
    M = np.array(pb.calculateMassMatrix(env.body, [*q, 0.0, 0.0], **kw))[:6, :6]
    assert M[5, 5] == pytest.approx(0.1, abs=1e-3)
    tau = np.array(pb.calculateInverseDynamics(env.body, [*q, 0.0, 0.0], z, z, **kw))[:6]
    tau[5] += 0.5
    env.pbr.apply_torques(tau)
    pb.stepSimulation(**kw)
    acc = env.pbr.get_state()[1] / env.dt
    assert acc == pytest.approx(np.linalg.solve(M, 0.5 * np.eye(6)[5]), rel=0.05, abs=0.05)
    env.close()


def test_impulse_response_matches_resolved_velocity():
    """Δq̇ = M⁻¹JᵀP：由 Δq̇ 還原的動量 M Δq̇ 應為 Jᵀŷ，且腕部關節 5 的響應最大（與試驗台的超限關節一致）。"""
    env = PickEnv(q0_noise=0.0)
    q = env.robot.ik(tcp_pose([0.45, 0.0, env.z_obj0]), env.q_home)[0]
    dq = np.radians(A.impulse_response(env, q))
    eps = 1e-6  # 數值 Jacobian：TCP 的世界 y 對各關節角的偏導數
    fk = env.robot.fk
    num = [(fk(q + eps * e) @ T_TCP)[1, 3] - (fk(q - eps * e) @ T_TCP)[1, 3] for e in np.eye(6)]
    M = np.array(pb.calculateMassMatrix(env.body, [*q, 0.0, 0.0], physicsClientId=env.cid))[:6, :6]
    assert M @ dq == pytest.approx(np.array(num) / (2 * eps), abs=1e-6)
    assert int(np.argmax(np.abs(dq))) == 4
    env.close()


def _row(seed, ok, over, cyc=False, longest=0.0):
    sp = {"over": over, "over_cycle": cyc, "longest_ms": {str(a): longest for a in A.ALPHAS}}
    return {"seed": seed, "success": ok, "t_cycle": 1.0 if ok else None, "E_cycle": 1.0, "tau_max_cycle": 0.5,
            "acc_mm": 1.0, "steps": 100, "speed": sp}


def test_strict_definition():
    rows = [_row(0, True, False), _row(1, True, True, True, 6.0), _row(2, True, True, False, 2.0),
            _row(3, False, True, True, 50.0)]
    assert [r["success"] for r in A.strict(rows)] == [True, False, False, False]
    assert [r["success"] for r in A.strict(rows, "cycle")] == [True, False, True, False]
    assert [r["success"] for r in A.strict(rows, min_ms=4.0)] == [True, False, True, False]
    assert rows[1]["success"]  # 不改寫輸入
    c = A.compare_strict([_row(s, True, False) for s in range(4)], rows)
    assert c["orig"]["mcnemar"]["n10"] == 1 and c["strict"]["mcnemar"]["n10"] == 3
    assert A.contact_class(A.TOOL_OBJ | A.OBJ_ENV) == "obj-env" and A.contact_class(A.TOOL_OBJ) == "tool-obj"
    assert A.contact_class(A.TOOL_ENV | A.TOOL_OBJ) == "tool-env" and A.contact_class(0) == "free"


def test_report_json_recomputable():
    """報告 JSON：管線檢查、彙總與 J1–J4 可由逐回合資料重算；報告可由 JSON 逐字重建。"""
    import copy
    import json
    import sys
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root / "scripts"))
    import f010_report as F
    import f010_write_md as W
    from f010_text import render

    M = json.loads((F.DATA / f"{F.TAG}.json").read_text())
    again = F.analyse(copy.deepcopy(M))
    for k in ("summary", "sensitivity", "paired", "throughput", "judge", "mechanism"):
        assert json.loads(json.dumps(again[k])) == M[k], k
    assert set(M["results"]["t207"]) == set(F.C.TASKS)
    for t in F.C.TASKS:
        for n in (F.C.TRAD[t], *F.C.RL_MODELS[t]):
            rows = M["results"]["t207"][t][n]
            assert [r["seed"] for r in rows] == F.C.SEEDS
            for r in rows:
                s = r["speed"]
                assert s["over"] == (s["n_events"] > 0) == (s["longest_ms"]["1.0"] > 0)
                assert s["over"] or not s["over_cycle"]
    old = json.loads((F.DATA / f"{F.T207A}.json").read_text())["results"]
    same = [a["success"] == b["success"] for t, by in M["results"]["t207"].items() for n, v in by.items()
            for a, b in zip(old[t][n], v, strict=True)]
    assert sum(same) == sum(v["same_success"] for v in M["repro"].values())
    assert W.MD.read_text(encoding="utf-8") == render(M, M["pytest"])
