"""F007：抓取幾何死結（互相阻擋）的判別與升級（`sixaxis/deadlock.py`、`ShiftConfig.deadlock_fix`）。"""

import itertools

import numpy as np
import pytest

from sixaxis import scene as S
from sixaxis.deadlock import DL_ESC, analyse, closure, graspable, point_poly_dist
from sixaxis.shift import BELT_FP, BELT_YC, ShiftConfig
from sixaxis.sorting import CLASSES, ROUND_T, Detection, grasp_candidates

FRONT = 0.019  # 前緣離擋料板（ZPA 停止位置）


def det(cls, x, y, yaw=0.0):
    sp = CLASSES[cls].spec
    if sp.shape == "box":
        w, l, h, r = sp.size[0], sp.size[1], sp.size[2], 1.0
    else:
        w = l = 2 * sp.size[0]
        h, r = sp.size[1], ROUND_T - 0.1
    return Detection(cls, np.array([x, y]), yaw, w, l, h, r, 1000, np.zeros(3))


HX = {"red": 0.025, "blue": 0.020, "green": 0.025}  # yaw = 0 時沿 x 的半寬
HY = {"red": 0.025, "blue": 0.030, "green": 0.025}


def side(ca, cb, gap, yc=BELT_YC):
    """兩件並排靠擋料板（yaw = 0），俯視間隙 gap。"""
    ya = yc - (gap / 2 + HY[ca])
    yb = yc + (gap / 2 + HY[cb])
    return [det(ca, S.STOP_X - FRONT - HX[ca], ya), det(cb, S.STOP_X - FRONT - HX[cb], yb)]


def test_flag_default():
    assert ShiftConfig().deadlock_fix is True


def test_point_poly_dist():
    sq = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], float)
    assert point_poly_dist(sq, [0.5, 0.5]) == 0.0 and point_poly_dist(sq[::-1], [0.5, 0.5]) == 0.0
    assert point_poly_dist(sq, [1.5, 0.5]) == pytest.approx(0.5)
    assert point_poly_dist(sq, [2, 2]) == pytest.approx(np.sqrt(2))


def _random_scene(rng, n):
    """擋料板附近 n 件隨機位姿（密集：常出現阻擋）。"""
    ds = []
    for _ in range(n):
        c = ("red", "blue", "green")[int(rng.integers(3))]
        ds.append(det(c, float(rng.uniform(0.42, 0.48)), float(rng.uniform(0.40, 0.50)),
                      float(rng.uniform(-np.pi, np.pi))))
    return ds


@pytest.mark.slow
def test_monotone_and_order_independent():
    """單調性（移走物件不會減少任何物件的抓取候選）與閉包不動點和掃描順序無關（模組說明的證明）。"""
    rng = np.random.default_rng(7)
    n_R = 0
    for _ in range(6):
        ds = _random_scene(rng, 3)
        for d in ds:
            full = {round(g.psi, 9) for g in grasp_candidates(d, [(o.poly, o.top) for o in ds if o is not d]
                                                             + BELT_FP)}
            for o in ds:
                if o is d:
                    continue
                sub = {round(g.psi, 9) for g in grasp_candidates(
                    d, [(x.poly, x.top) for x in ds if x is not d and x is not o] + BELT_FP)}
                assert full <= sub
        Rs = set()
        for perm in itertools.permutations(range(len(ds))):
            _, R = closure([ds[i] for i in perm], [], BELT_FP)
            Rs.add(frozenset(id(x) for x in R))
        assert len(Rs) == 1
        n_R += bool(next(iter(Rs)))
    assert n_R > 0  # 隨機場景中確實出現過永久阻擋（測試有檢驗到非平凡情況）


@pytest.mark.parametrize("ca,cb", [("red", "blue"), ("blue", "blue"), ("red", "red"), ("green", "green")])
def test_side_by_side_is_mutual(ca, cb):
    """並排靠擋料板：沿 x 閉合的前指墊撞擋料板（ZPA 停止間隙 20 mm < 指墊厚＋餘裕），沿 y 閉合撞鄰件
    → 間隙 < 25 mm 兩件互相阻擋；單獨時各有沿 y 的候選（非靜態阻擋）。"""
    for gap in (0.0, 0.015):
        ds = side(ca, cb, gap)
        a = analyse(ds, [], BELT_FP)
        assert [a.status[id(d)] for d in ds] == ["mutual", "mutual"]
        assert len(a.R) == 2 and a.freed == 1 and a.suggest is not None
        assert all(graspable(d, [], BELT_FP) for d in ds)
    ds = side(ca, cb, 0.035)
    a = analyse(ds, [], BELT_FP)
    assert a.R == [] and all(a.status[id(d)] == "ok" for d in ds)


def test_temporary_vs_mutual():
    """藍/綠並排 26.25 mm：藍可抓、綠被藍擋（暫時阻擋，不在 R）→ 不升級；取走藍後綠可抓。"""
    ds = side("blue", "green", 0.02625)
    a = analyse(ds, [], BELT_FP)
    assert a.status[id(ds[0])] == "ok" and a.status[id(ds[1])] == "temporary" and a.R == []
    assert [d.cls for d in a.order] == ["blue", "green"]


def test_corner_static_and_seed1_geometry():
    """紅件卡在護欄＋擋料板角落：只有靜態體也無候選（static）。T305b λ_f = 20 seed 1 的藍#68/紅#75
    真值位姿：紅 static、藍被紅擋（mutual）→ 建議移走紅（釋放 1）、移走藍釋放 0。"""
    r = det("red", 0.47516, 0.5069, 2 * np.arctan2(-0.01877, 0.99982))
    assert not grasp_candidates(r, BELT_FP)
    b = det("blue", 0.4775, 0.44749, 2 * np.arctan2(-0.06867, 0.99764))
    a = analyse([b, r], [], BELT_FP)
    assert a.status[id(r)] == "static" and a.status[id(b)] == "mutual"
    assert a.suggest is r and a.freed == 1
    a1 = analyse([b], [r], BELT_FP)  # 紅當不可取障礙（例如不一致偵測）→ 藍為 obstacle、建議移走紅
    assert a1.status[id(b)] == "obstacle" and a1.suggest is r


@pytest.mark.slow
def test_queue_never_deadlocks():
    """標稱累積（2–4 件沿 x 排隊、間隙 20 mm、橫向 ±8 mm、yaw ±10°）：永遠沒有永久阻擋。"""
    rng = np.random.default_rng(3)
    for _ in range(12):
        x_front, ds = S.STOP_X - FRONT, []
        for _k in range(int(rng.integers(2, 5))):
            c = ("red", "blue", "green")[int(rng.integers(3))]
            yaw = float(np.radians(rng.uniform(-10, 10)))
            d = det(c, 0.0, BELT_YC + float(rng.uniform(-0.008, 0.008)), yaw)
            P = d.poly
            d.xy[0] = x_front - float(P[:, 0].max())
            ds.append(d)
            x_front = d.xy[0] + float(P[:, 0].min()) - 0.020
        a = analyse(ds, [], BELT_FP)
        assert a.R == [] and all(a.status[id(d)] == "ok" for d in ds)


# ---------------------------------------------------------------------- 班次工作站（受控試驗台）
SEED1 = [("blue", (0.4775, 0.44749), 2 * np.arctan2(-0.06867, 0.99764)),
         ("red", (0.47516, 0.5069), 2 * np.arctan2(-0.01877, 0.99982))]


def _run(placements, T, fix, **kw):
    from sixaxis.shiftfault import belt_cell

    c = belt_cell(placements, T_shift=T, deadlock_fix=fix)
    for k, v in kw.items():
        setattr(c, k, v)
    try:
        m = c.run()
        return c, m
    finally:
        c.close()


@pytest.mark.slow
def test_seed1_pair_escalates_and_is_cleared():
    """F007 開：兩件進入 R 後 > DL_ESC 升級 grasp_deadlock（建議移走紅）→ 人員移走紅 → 藍被分類；
    F007 關：兩件靜默留在帶上、無人員呼叫、班末稽核正常（舊行為）。"""
    _, m = _run(SEED1, 175.0, True)
    calls = [o for o in m["operator"] if o["why"] == "grasp_deadlock"]
    assert len(calls) == 1 and calls[0]["remove"]["cls"] == "red" and calls[0]["freed"] == 1
    assert {x["kind"] for x in calls[0]["members"]} == {"static", "mutual"}
    ent = [e for e in m["deadlocks"] if e["ev"] == "enter"]
    assert len(ent) == 2 and calls[0]["t"] - ent[0]["t"] == pytest.approx(DL_ESC, abs=1.0)
    assert [(r["cls"], r["why"]) for r in m["removed"]] == [("red", "grasp_deadlock")]
    assert m["sorted"] == 1 and m["final_audit"]["abnormal"] == []
    _, m0 = _run(SEED1, 175.0, False)
    assert m0["operator"] == [] and m0["sorted"] == 0 and m0["removed"] == []
    assert m0["final_audit"]["abnormal"] == [] and "deadlocks" in m0 and m0["deadlocks"] == []


@pytest.mark.slow
def test_audit_flags_unhandled_deadlock():
    """升級後人員未到（介入分支關閉）：班末稽核把兩件列為 deadlock；去掉死結計時且相機看不見 → hidden。"""
    from sixaxis.shiftfault import belt_cell

    c = belt_cell(SEED1, T_shift=80.0, deadlock_fix=True)
    c._pending = lambda bb: False
    try:
        m = c.run()
        bad = m["final_audit"]["abnormal"]
        assert sorted((x["cls"], x["why"]) for x in bad) == [("blue", "deadlock"), ("red", "deadlock")]
        assert [o["why"] for o in m["operator"]] == ["grasp_deadlock"]
        it = next(x for x in c.items if x.cls == "blue")
        it.dl_since = None
        assert c._stuck(it.body) is None  # 相機看得見（有一致偵測對應）→ 正常
        c._assoc_last = {}
        assert c._stuck(it.body) == "hidden"
    finally:
        c.close()


@pytest.mark.slow
def test_temporary_bench_no_escalation():
    """暫時阻擋：藍先被分類、綠接著可抓，無升級。"""
    ds = side("blue", "green", 0.02625)
    pl = [(d.cls, tuple(d.xy), 0.0) for d in ds]
    _, m = _run(pl, 30.0, True)
    assert m["operator"] == [] and m["sorted"] == 2
    assert not any(e["ev"] == "enter" for e in m["deadlocks"])


@pytest.mark.slow
def test_no_deadlock_shift_bitwise_identical():
    """無死結的故障班次片段（T305b λ_f = 20 seed 2 前 90 s）：F007 開/關逐位元相同（只讀分析）。"""
    from sixaxis.shiftfault import FaultConfig, run_fault_shift

    out = []
    for fix in (True, False):
        m = run_fault_shift(ShiftConfig(seed=2, T_a=15.0, T_shift=90.0, deadlock_fix=fix),
                            FaultConfig(rate_h=20.0))
        out.append(m)
    a, b = out
    assert a["skill_log"] == b["skill_log"] and a["alarms"] == b["alarms"]
    assert a["fin_times"] == b["fin_times"]
    assert a["sorted"] == b["sorted"] and a["t_end"] == b["t_end"]
    assert not any(e["ev"] == "enter" for e in a["deadlocks"])

TWO_STATIC = [("red", (0.476, 0.5069), 0.0), ("red", (0.476, 0.3930), 0.0)]


@pytest.mark.slow
def test_rearm_after_intervention(monkeypatch):
    """兩件各自被護欄＋擋料板卡住（static、互不阻擋，釋放數皆 0）：第一次升級只移走建議件，
    另一件仍在 R → 人員介入結束後重新計時，> DL_ESC 再升級一次
    （QA 2026-12-10：修正前已升級旗標不重設 → 永不再升級，只在班末稽核標 deadlock）。
    縮短 DL_ESC 與人員時間以加速（邏輯與時間常數無關）。"""
    import sixaxis.shift as SH
    import sixaxis.shiftfault as SF
    from sixaxis.shiftfault import OperatorModel, belt_cell

    monkeypatch.setattr(SH, "DL_ESC", 8.0)
    monkeypatch.setattr(SF, "DL_ESC", 8.0)
    c = belt_cell(TWO_STATIC, T_shift=60.0, deadlock_fix=True)
    c.fcfg.operator = OperatorModel(t_response=4.0, t_fix_default=2.0)
    try:
        m = c.run()
    finally:
        c.close()
    calls = [o for o in m["operator"] if o["why"] == "grasp_deadlock"]
    assert len(calls) == 2
    assert len(calls[0]["members"]) == 2 and calls[0]["freed"] == 0
    assert [x["kind"] for x in calls[1]["members"]] == ["static"]
    assert calls[0]["remove"]["body"] != calls[1]["remove"]["body"]
    assert [(r["cls"], r["why"]) for r in m["removed"]] == [("red", "grasp_deadlock")] * 2
    iv1_end = m["interventions"][0]["t1"] + m["t0"]
    assert calls[1]["t"] - iv1_end == pytest.approx(8.0, abs=1.0)  # 從第一次介入結束重新計時
    assert m["final_audit"]["abnormal"] == []
