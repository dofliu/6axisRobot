"""T607：what-if 工具（`sixaxis/whatif.py`）——快速模型、解析式、站位參數與報告資料。"""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from sixaxis import ssmshift as SS
from sixaxis import whatif as W

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "docs/test-reports/data/2026-12-31_T607.json"
C = W.Components.load()


# ---------------------------------------------------------------------- 情境
def test_scenario_validation_and_parse():
    assert W.parse_set("T_m=20, swap_batch=3,safety=ssm") == {"T_m": 20.0, "swap_batch": 3, "safety": "ssm"}
    for bad in ("T_x=3", "T_m", "mix=red", "__class__=3", "T_m=abc"):
        with pytest.raises(ValueError):
            W.parse_set(bad)
    for kw in ({"bin_cap": 4}, {"safety": "stop"}, {"swap_batch": 2}, {"stand_off": 0.1}, {"T_a": 0.0},
               {"safety": "ssm", "swap_batch": 0}, {"safety": "ssm", "stand_off": -0.1}):
        with pytest.raises(ValueError):
            W.Scenario(**kw)


# ---------------------------------------------------------------------- 快速模型
def test_fast_model_matches_t305a_physics():
    """與 T305a 的 12 個物理班次（兩種來料間隔 × 種子 1–6）逐班次比較：成品最多差 1、分類最多差 2。"""
    n = 0
    for f in ("2026-12-08_T305a", "2026-12-08_T305a_heldout"):
        for r in json.loads((ROOT / f"data/{f}.json").read_text())["runs"]:
            m = W.fast_shift(W.Scenario(T_a=r["T_a"]), r["seed"], C)
            assert abs(m["finished"] - r["finished"]) <= 1, (r["cond"], r["seed"])
            assert abs(m["sorted"] - r["sorted"]) <= 2, (r["cond"], r["seed"])
            assert abs(m["arm_util"] - r["arm_util"]) < 0.02
            # 前 10 件成品的完工時刻（事件時序，不只總數）
            k = min(10, len(r["fin_times"]))
            d = np.subtract(m["fin_times"][:k], r["fin_times"][:k])
            assert np.max(np.abs(d)) < 12.0, (r["cond"], r["seed"], d)
            n += 1
    assert n == 12


@pytest.mark.parametrize("kw", [{}, {"rate_h": 40.0}, {"T_a": 10.0, "T_m": 10.0}, {"T_a": 40.0},
                                {"rate_h": 40.0, "safety": "ssm", "swap_batch": 3, "stand_off": 0.2}])
def test_fast_model_conserves_parts(kw):
    """進入的零件（含起始料盤）＝成品＋分類＋報廢＋仍在場上（班末正在執行的技能可能已跨過班末）。"""
    for s in (1, 7):
        sc = W.Scenario(**kw)
        m = W.fast_shift(sc, s, C, 3)
        left = sc.n_tray + m["n_arrived"] - m["output"] - m["wip_end"]
        assert 0 <= left <= 1, (kw, s, left)
        assert 0.0 <= m["util_machine"] <= 1.0 and 0.0 <= m["arm_util"] <= 1.0


def test_fast_model_reproducible_and_uses_common_random_numbers():
    sc = W.Scenario(rate_h=20.0)
    assert W.fast_shift(sc, 4, C, 1) == W.fast_shift(sc, 4, C, 1)
    # 沒有故障時不抽機率事件：rep 不影響結果
    assert W.fast_shift(W.Scenario(), 4, C, 1) == W.fast_shift(W.Scenario(), 4, C, 2)


def test_directions_of_the_parameters():
    """改變一個參數時產出的方向：回應越慢、故障越多、加工越久都不會增加產出；減少進場減少損失時間。"""
    S = range(1, 5)
    out = {k: W.fast_mean(W.Scenario(**kw), S, C, 4) for k, kw in {
        "b": {"rate_h": 20.0}, "slow": {"rate_h": 20.0, "t_response": 180.0}, "ok": {},
        "tm": {"T_m": 60.0}, "c": {"rate_h": 20.0, "safety": "ssm"}, "n": {"rate_h": 20.0, "safety": "none"},
        "k": {"rate_h": 20.0, "safety": "ssm", "swap_batch": 4}}.items()}
    assert out["slow"]["output"] < out["b"]["output"] < out["ok"]["output"]
    assert out["tm"]["finished"] < out["ok"]["finished"]
    assert out["n"]["t_lost"] == 0.0 < out["k"]["t_lost"] < out["c"]["t_lost"]
    assert out["n"]["output"] >= out["k"]["output"] >= out["c"]["output"]


# ---------------------------------------------------------------------- 解析式
def test_closed_form_limits():
    a = W.closed_form(W.Scenario(T_a=60.0), C)  # 來料慢：產出＝紅色到達率 × 班次長
    assert a["bottleneck"] == "arrivals" and math.isclose(a["finished"], 0.4 / 60 * 1800, rel_tol=1e-9)
    m = W.closed_form(W.Scenario(T_m=120.0), C)  # 加工久：產出＝T/T_c
    Tc = 120.0 + C.t_door + C.t["unload"] + C.t["load_tray"]
    assert m["bottleneck"] == "machine" and math.isclose(m["finished"], 1800 / Tc, rel_tol=1e-9)
    assert W.closed_form(W.Scenario(T_a=8.0, T_m=5.0), C)["bottleneck"] == "arm"
    f = W.closed_form(W.Scenario(rate_h=20.0), C)
    lam = 20.0 / 3600
    want = 1 - lam * (0.10 * 180 + 0.20 * C.p_lost_any * 150 + 0.20 * C.p_dead * 90)
    assert math.isclose(f["availability"], want, rel_tol=1e-9)
    # 任一次掉落的遺失機率 = 下料時的條件機率 × 掉落落在下料的比例（< 1）
    assert 0.0 < C.p_lost_any < C.p_lost < 1.0


# ---------------------------------------------------------------------- 站位外移與換箱批量（物理端）
def test_moved_access_and_job_timing():
    a = SS.ACCESS["binB"]
    assert SS.moved(a, 0.0) is a
    b = SS.moved(a, 0.25)
    assert np.allclose(b.stand, (-0.91, 0.30)) and b.home == a.home
    with pytest.raises(ValueError):
        SS.moved(a, 4.0)
    j = SS.HumanJob("binB", "binB", 0.0, SS.walk_time(b), 10.0, stand_off=0.25)
    p = j.path()
    assert np.allclose(p.pos(9.0), b.stand) and np.allclose(p.pos(j.t_gone + 1.0), b.home)
    assert j.t_gone < SS.HumanJob("binB", "binB", 0.0, 0.0, 10.0).t_gone


@pytest.mark.parametrize("k", [1, 3])
def test_swap_batch_dispatches_every_kth_bin(k):
    c = W.physics_cell(W.Scenario(T_shift=5.0, safety="none", swap_batch=k, stand_off=0.1), 0)
    try:
        for i in range(6):
            c.bin_used["binA"] = 2
            c._service()
            assert c.bin_swap["binA"] is not None  # 換箱計時器照常
            assert len([j for j in c.hjobs if j.kind == "binA"]) == (i + 1) // k
            c.bin_used["binA"], c.bin_swap["binA"] = 0, None
        c.pallet_n = 8
        c._service()
        assert [j.kind for j in c.hjobs][-1] == "pallet"  # 棧板每次都要走入
        assert all(j.stand_off == 0.1 for j in c.hjobs)
        assert len(c.exchanges) == 7
    finally:
        c.close()


def test_crew_config_guards():
    from sixaxis.shift import ShiftConfig

    for kw in ({"swap_batch": 0}, {"stand_off": 0.2, "wait_pose": "clear"}):
        with pytest.raises(ValueError):
            SS.CobotShiftCell(scfg=ShiftConfig(T_shift=5.0), crew=SS.CrewConfig(policy="none", **kw))


# ---------------------------------------------------------------------- 人員進場的重播
def _arm_motion():
    """門外點 ↔ 輸送帶上方來回的人工路徑（五次多項式，每段 1.5 s、停 0.5 s）。"""
    from sixaxis.sorting import ik_near
    from sixaxis.tending import P_OUT, Q_REF

    q0 = ik_near(P_OUT, 0.0, Q_REF)
    q1 = ik_near((0.45, 0.45, 0.27), 0.0, q0)
    s = np.linspace(0, 1, 151)
    u = 10 * s**3 - 15 * s**4 + 6 * s**5
    a = q0 + np.outer(u, q1 - q0)
    rest = lambda q: np.repeat(q[None], 50, 0)  # noqa: E731
    return np.vstack([np.vstack([a, rest(q1), a[::-1], rest(q0)]) for _ in range(5)])


def test_motion_segments_and_visit_loss():
    from sixaxis.ssm import SSMConfig

    q = _arm_motion()
    g = W.motion_segments(q, 0.01, 3.0)
    assert len(g) == 10 and all(1.2 < x["T"] <= 1.52 for x in g)
    assert np.allclose(np.diff([x["t0"] for x in g]), 2.01, atol=0.15) and g[0]["t0"] >= 3.0
    R = W.VisitReplay(g, (0.164, 0.485, 0.498, 0.145, 0.177, 0.205), SSMConfig(v_max=1.6))
    L = [R.loss(*W.visit_paths("pallet", 4.0, d), (0,))["lost"] for d in (0.0, 0.3, 2.0)]
    assert L[0] > 5.0 and L[0] > L[1] > L[2] >= 0.0  # 站位越遠損失越少
    assert R.loss(*W.visit_paths("pallet", 500.0, 0.0), (0,)) == {"lost": 0.0, "n": 0}


# ---------------------------------------------------------------------- 命令列與報告
def test_cli_quick_question():
    r = subprocess.run([sys.executable, "scripts/t607_whatif.py", "--set", "T_m=20", "--seeds", "3"],
                       cwd=ROOT, env={"PYTHONPATH": str(ROOT), "PATH": "/usr/bin:/bin"}, capture_output=True,
                       text=True, timeout=120)
    assert r.returncode == 0, r.stderr
    assert "基準" in r.stdout and "T_m=20" in r.stdout and "機台" in r.stdout


def test_report_json_supports_the_conclusions():
    """報告資料：預測沿用提交前的檔案；無故障逐班次最多差 2 件；M1、M4 成立，M2 有兩個、M3 有一個不成立；
    追加驗證不成立；所有 SSM 情境運動中的分離距離 ≥ C 且沒有接觸。"""
    from sixaxis.ssm import SSMConfig

    d = json.loads(REPORT.read_text(encoding="utf-8"))
    pred = json.loads(REPORT.with_name("2026-12-31_T607_predictions.json").read_text(encoding="utf-8"))
    v, cmp = d["verdicts"], d["compare"]
    assert set(cmp) == set(pred)
    for k, x in cmp.items():
        assert x["output"]["fast"] == pred[k]["fast"]["output"]
        assert x["output"]["closed"] == pred[k]["closed"]["output"]
    calm = [e[2] for k in cmp if k[0] in "bA" for e in cmp[k]["run_err"]]
    assert len(calm) == 15 and max(map(abs, calm)) <= 2
    assert v["M1_A"] <= 0.05 and v["M1_BC"] <= 0.10 and v["M4"]["fast"] < v["M4"]["closed"]
    assert sorted(k for k, x in v["M2"].items() if not (x["within3"] and x["sign"])) == ["B_tr15", "B_tr180"]
    assert [k for k, x in v["M3"].items() if x["sim"] != x["fast"]] == ["A_Tm15"]
    assert d["extra"]["delta"]["ok"] is False
    rows = [r for k in cmp if k[0] == "C" for r in cmp[k]["rows"]]
    rows += [r for k in d["six"] for r in d["six"][k]["rows"]]
    rows += [r for k in ("D0", "D_both") for r in d["extra"][k]["rows"]]
    assert min(r["min_S_moving"] for r in rows) >= SSMConfig().C
    assert all(r.get("n_contact_moving", 0) == 0 for r in rows)
    assert all(len(x["rows"]) == 6 for x in d["six"].values()) and len(d["six"]) == 4
