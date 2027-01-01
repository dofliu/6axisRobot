"""T609：實機驗證協定與資料管線（`sixaxis/realrobot.py`、`sixaxis/realtwin.py`、scripts/t609_*）。"""

from __future__ import annotations

import csv
import dataclasses
import json
import re
import shutil
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from sixaxis import realrobot as R
from sixaxis import realtwin as T

ROOT = Path(__file__).resolve().parents[1]
DOC = ROOT / "docs" / "realrobot"
sys.path.insert(0, str(ROOT / "scripts"))


# ---------------------------------------------------------------------- 估計式
def test_repeatability_matches_iso_formula_and_maxwell():
    rng = np.random.default_rng(0)
    g = [rng.normal(0, 0.02, (4000, 3)) + [5, -3, 2] for _ in range(5)]
    e = R.repeatability(g)
    assert e["value"] == pytest.approx(R.rp_maxwell(0.02), rel=0.02)
    assert e["lo"] < R.rp_maxwell(0.02) < e["hi"]
    x = np.array([[0, 0, 0], [3, 0, 0], [0, 3, 0], [0, 0, 6.0]])  # 直接照定義算
    d = np.linalg.norm(x - x.mean(0), axis=1)
    assert R.repeatability([x])["per_pose"][0] == pytest.approx(d.mean() + 3 * d.std(ddof=1))


def test_rigid_fit_recovers_transform_and_accuracy_ignores_it():
    rng = np.random.default_rng(1)
    P = rng.uniform(-200, 200, (20, 3))
    Rt, t = Rotation.from_euler("xyz", [10, -40, 130], degrees=True).as_matrix(), np.array([500.0, -20, 3])
    R1, t1 = R.rigid_fit(P, P @ Rt.T + t)
    assert np.allclose(R1, Rt, atol=1e-9) and np.allclose(t1, t, atol=1e-6)
    assert R.abs_accuracy(P, P @ Rt.T + t)["value"] < 1e-9
    # 每軸雜訊 σ 的配準後 RMS（除以 N − 2）為 √3 σ：不因配準吃掉 6 個自由度而偏小
    v = [R._rms(P, P + rng.normal(0, 0.1, P.shape)) ** 2 for _ in range(400)]
    assert np.sqrt(np.mean(v)) == pytest.approx(0.1 * np.sqrt(3), rel=0.03)


@pytest.mark.parametrize("wn,zeta,td", [(6.0, 1.0, 0.08), (25.0, 1.0, 0.0), (40.0, 0.6, 0.03)])
def test_servo_fit_recovers_parameters_from_irregular_samples(wn, zeta, td):
    w = 2 * np.pi * R.E2_F0 * np.asarray(R.E2_LINES, float)
    rng = np.random.default_rng(2)
    t = np.sort(rng.uniform(0, 20, 3000))  # 不等間隔
    H = R.servo_model(w, wn, zeta, td)
    a = np.multiply.outer(t, w)
    X = R.harmonic_fit(
        t, np.column_stack([np.sin(a).sum(1), (np.abs(H) * np.sin(a + np.angle(H))).sum(1)]), w
    )
    f = R.servo_fit(w, X[:, 1] / X[:, 0])
    assert f["wn"] == pytest.approx(wn, rel=1e-3) and f["zeta"] == pytest.approx(zeta, rel=1e-3)
    assert f["td"] == pytest.approx(td, abs=1e-5)


def test_logistic_transition_handles_separation_direction_and_units():
    x = np.repeat([1.0, 2, 3, 4, 5, 6], 5)
    e = R.logistic50(x, x > 3.5)  # 完全分離：一般最大概似沒有有限解
    assert 3 < e["value"] < 4 and 2.5 < e["lo"] < e["value"] < e["hi"] < 4.5
    d = R.logistic50(x, x < 3.5)
    assert d["value"] == pytest.approx(e["value"], abs=0.02) and d["slope"] < 0 < e["slope"]
    k = R.logistic50(10 * x + 7, x > 3.5)
    assert k["value"] == pytest.approx(10 * e["value"] + 7, abs=0.1)
    assert k["hi"] - k["lo"] == pytest.approx(10 * (e["hi"] - e["lo"]), rel=0.02)
    none = R.logistic50(x, np.ones(len(x)))
    assert (
        np.isnan(none["value"])
        and none["side"] == "all_success"
        and R.verdict(none, [0, 10]) == "inconclusive"
    )


def test_mover_half_width_and_centre():
    a, b = R.est(-15.0, -15.4, -14.8, 9), R.est(16.0, 15.7, 16.3, 9)
    w, c = R.half_width(a, b)
    assert w["value"] == 15.5 and c["value"] == 0.5
    assert w["hi"] - w["value"] == pytest.approx(0.5 * np.hypot(0.3, 0.4))
    assert w["value"] - w["lo"] == pytest.approx(0.5 * np.hypot(0.3, 0.2))


def test_grip_ratio_is_one_for_coulomb_and_uses_actual_force():
    mu, gain, mass = 0.3, 0.7, 2.0
    F_cmd = R.f_min_pred(mass, mu) / gain  # 實際夾持力＝命令 × gain，剛好等於 Coulomb 下限
    one = lambda v: R.est(v, v * 0.99, v * 1.01, 10)  # noqa: E731
    assert R.grip_ratio(one(F_cmd), one(mu), one(gain), mass)["value"] == pytest.approx(1.0)
    assert R.grip_command(1.0, mass, mu, gain) == pytest.approx(F_cmd, abs=0.05)


def test_verdict_states():
    e = lambda lo, hi: R.est((lo + hi) / 2, lo, hi, 5)  # noqa: E731
    assert R.verdict(e(0.2, 0.8), [0, 1]) == "agree"
    assert R.verdict(e(0.2, 1.2), [0, 1]) == "inconclusive"
    assert R.verdict(e(1.1, 1.2), [0, 1]) == R.verdict(e(-2, -1), [0, 1]) == "differ"
    assert (
        R.verdict(e(10, 99), [7, None]) == "agree" and R.verdict(e(-np.inf, 3), [7, None]) == "inconclusive"
    )


def test_trapezoid_time_matches_integration():
    for d, v, a in ((1.0, 0.3, 0.8), (0.05, 0.3, 0.8)):
        T_ = float(R.trap_time(d, v, a))
        t = np.linspace(0, T_, 200001)
        qd = np.minimum(np.minimum(a * t, a * (T_ - t)), v)
        assert np.trapezoid(qd, t) == pytest.approx(d, rel=1e-6)


def test_time_law_uses_condition_means():
    T_ = np.repeat([1.0, 2, 4, 8], 3)
    r = R.time_law(T_, 0.05 + 1.1 * T_, np.repeat(range(4), 3))
    assert (
        r["beta"]["value"] == pytest.approx(1.1)
        and r["c"]["value"] == pytest.approx(0.05)
        and r["beta"]["n"] == 4
    )


def test_success_interval_bounds_are_exact():
    assert R.success_ci(60, 60)["hi"] == 1.0 and R.success_ci(0, 60)["lo"] == 0.0
    assert R.verdict(R.success_ci(34, 34), [0.9, 1]) == "inconclusive"  # 協定寫的「至少 35 次」
    assert R.verdict(R.success_ci(35, 35), [0.9, 1]) == "agree"


# ---------------------------------------------------------------------- 計畫
@pytest.mark.slow
@pytest.mark.parametrize("robot", ["ur5", "ur5e"])
def test_plan_poses_speeds_and_models(robot):
    st = R.Setup(robot=robot)
    r, plan = st.spec.model(), R.make_plan(st)
    Q = np.array([p["q"] for p in R.e1_poses(st)])
    assert np.abs(np.roll(Q, -1, 0) - Q).min() > 0.05  # ISO 9283：位姿之間所有關節都要運動
    P = R.iso_points(st.centre, st.side)
    assert np.linalg.matrix_rank(P - P[0], tol=1e-9) == 2  # 五點共面
    c = P[1:] - P[0]
    assert np.allclose(np.linalg.norm(c, axis=1) / (st.side * np.sqrt(3) / 2), 0.8)  # 距端點為對角線的 10 %
    T_ = R.fk_batch(r, Q)
    assert np.allclose(T_, [r.fk(q) for q in Q], atol=1e-12)
    assert np.allclose((T_ @ R.T_TCP)[:, :3, 3], P, atol=1e-6)
    v = R.tcp_speeds(st, plan)
    assert set(v) == {"E1R", "E1A", "E4", "E5"} and max(v.values()) < st.speed_tcp
    assert st.speed_line < st.speed_tcp and v["E4"] >= st.speed_line
    assert R.check_paths(st, plan) == []


def test_path_check_detects_a_pose_inside_the_table():
    st = R.Setup()
    plan = [p for p in R.make_plan(st) if p["exp"] == "E1R"][:5]
    low = dataclasses.replace(st, table_z=0.30)  # 工作台抬高到量測立方體內
    assert R.check_paths(st, plan) == [] and R.check_paths(low, plan)


def test_plan_is_reproducible_randomised_in_blocks_and_locked(tmp_path):
    st = R.Setup()
    a, b, c = R.make_plan(st, 1), R.make_plan(st, 1), R.make_plan(st, 2)
    assert a == b and a != c
    assert [p["order"] for p in a] == list(range(1, len(a) + 1)) and len({p["trial_id"] for p in a}) == len(a)
    e6 = [p["level"] for p in a if p["exp"] == "E6Y"]
    k = len(set(e6))
    blocks = [e6[i : i + k] for i in range(0, len(e6), k)]
    assert all(sorted(x) == sorted(set(e6)) for x in blocks) and len({tuple(x) for x in blocks}) > 1
    d = R.write_session(tmp_path / "s", st, 1)
    m = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
    assert m["synthetic"] is False and m["plan_sha256"] == R.plan_hash(
        (d / "plan.csv").read_text(encoding="utf-8")
    )
    s = R.load_session(d)  # 空白樣板不能直接分析
    assert not s.ok and any("安全確認" in e for e in s.errors)


def test_multisine_starts_from_known_lines_and_limits():
    t = np.arange(0, 5, 1e-3)
    q, qd = R.multisine(t)
    assert np.allclose(np.gradient(q, t)[1:-1], qd[1:-1], atol=2e-4)
    assert np.allclose(R.multisine(t + 5)[0], q, atol=1e-9)  # 週期 5 s
    assert np.abs(q).max() < 0.08 and np.abs(qd).max() < 0.40
    u = R.e2_command(np.arange(0, 25, 2e-3))  # 現場送出的命令：由 0 開始、沒有階躍
    assert u[0] == 0 and abs(u[1]) < 1e-5 and np.abs(u).max() < 0.09
    assert np.abs(np.diff(u)).max() / 2e-3 < 0.45


# ---------------------------------------------------------------------- 檔案與檢查
def test_log_round_trip_and_rtde_header(tmp_path):
    t = np.arange(50) / 125
    q = np.tile(np.arange(6) * 0.1, (50, 1))
    cols = {"actual_q": q, "actual_qd": 0 * q, "actual_TCP_pose": 0 * q + 0.2, "cmd": q, R.MARK: np.ones(50)}
    for f in ("a.csv", "a.csv.gz"):
        R.write_log(tmp_path / f, t, cols)
        lg = R.read_log(tmp_path / f, 125.0)
        assert np.allclose(lg.vec("actual_q"), q) and np.allclose(lg.cmd, q) and lg.meta["drop_frac"] < 1e-9
    head = (tmp_path / "a.csv").read_text().splitlines()[0].split(" ")  # UR record.py：空白分隔、向量展開
    assert head[:3] == ["timestamp", "actual_q_0", "actual_q_1"] and R.CMD_COLS[5] in head
    (tmp_path / "b.csv").write_text((tmp_path / "a.csv").read_text().replace(" ", ","))
    assert np.allclose(R.read_log(tmp_path / "b.csv").vec("actual_q"), q)
    names = re.findall(r'field name="([^"]+)"', R.rtde_recipe())
    assert {"timestamp", "actual_q", "actual_qd", "actual_TCP_pose", R.MARK, *R.CMD_COLS} <= set(names)


SMALL = {
    **{"E1R_cycles": 6, "E1U": 6, "E1A_poses": 6, "E1A_visits": 1, "E2_reps": 2, "E3M": 4, "E3C_reps": 1},
    **{"E3F_reps": 2, "E4": 8, "E5_moves": 2, "E5_reps": 1, "E5G": 3, "E6Y_reps": 2, "E6D_reps": 2},
}


@pytest.fixture(scope="module")
def clean(tmp_path_factory):
    d = tmp_path_factory.mktemp("t609") / "s"
    T.quick_session(d, R.Setup(), T.TRUTH_A, 0, SMALL)
    return d


@pytest.fixture
def work(clean, tmp_path):
    return Path(shutil.copytree(clean, tmp_path / "w"))


def test_clean_session_is_accepted_and_analysed(clean):
    s = R.load_session(clean)
    assert s.errors == []
    ex = R.load_expected(T.EXPECTED, s.setup)
    an = R.analyse(s, ex)
    assert set(an["metrics"]) == set(ex["metrics"]) and an["counts"]["differ"] == 0
    md = R.report_md(an, ex)
    assert "合成資料，不是實機結果" in md.splitlines()[0]


@pytest.mark.slow
def test_every_injected_fault_is_rejected(clean, tmp_path):
    import t609_report as P

    assert len(P.FAULTS) >= 30
    missed = []
    for i, (name, fn) in enumerate(P.FAULTS.items()):
        d = Path(shutil.copytree(clean, tmp_path / str(i)))
        fn(d)
        s = R.load_session(d)
        if s.ok:
            missed.append(name)
        else:
            with pytest.raises(ValueError, match="資料檢查"):
                R.analyse(s, {"metrics": {}})
        shutil.rmtree(d)
    assert missed == []


def _edit(d: Path, fn):
    rows = list(csv.DictReader((d / "trials.csv").open(encoding="utf-8")))
    for r in rows:
        fn(r)
    with (d / "trials.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, R.TRIAL_COLS)
        w.writeheader()
        w.writerows(rows)


def test_skipped_group_is_missing_and_exclusions_are_reported(work):
    def fn(r):
        if r["trial_id"].startswith("E6D"):
            r.update(done="", success="", reason="gate_failed")
        if r["trial_id"] in ("E4-001", "E4-002"):
            r.update(exclude="1", reason="operator_error")

    _edit(work, fn)
    s = R.load_session(work)
    assert s.errors == [] and any("E4" in w and "10 %" in w for w in s.warnings)
    ex = R.load_expected(T.EXPECTED, s.setup)
    an = R.analyse(s, ex)
    assert an["metrics"]["delay50_ms"]["verdict"] == "missing" and an["metrics"]["place_success"]["n"] == 6
    assert [e["trial_id"] for e in an["excluded"]] == ["E4-001", "E4-002"]
    assert "剔除 E4-001：operator_error" in R.report_md(an, ex)


def test_partial_check_ignores_unfinished_groups(work):
    _edit(
        work, lambda r: r["trial_id"].startswith("E4") and r.update(done="", reason="", value="", success="")
    )
    assert not R.load_session(work).ok
    s = R.load_session(work, ("E2",))
    assert s.ok and {p["exp"] for p in s.plan} == {"E2"}


@pytest.mark.slow
def test_gate_blocks_delay_trials_for_slow_servo(tmp_path):
    n = dict.fromkeys(SMALL, 0) | {"E2_reps": 3, "E5_moves": 2, "E1A_poses": 1, "E3M": 2, "E3C_reps": 1}
    ok = {}
    for name, tr in (("A", T.TRUTH_A), ("B", T.TRUTH_B)):
        d = T.quick_session(tmp_path / name, R.Setup(), tr, 3, n)
        s = R.load_session(d, ("E2",))
        ok[name] = R.gate_delay(R.analyse(s, R.load_expected(T.EXPECTED, s.setup)))
    assert ok == {"A": True, "B": False}


@pytest.mark.slow
def test_session_tool(work, tmp_path, capsys):
    import t609_session as C

    C.main(["new", str(tmp_path / "n"), "--robot", "ur5e"])
    assert "553 次試驗" in capsys.readouterr().out and (tmp_path / "n" / "rtde_recipe.xml").is_file()
    with pytest.raises(SystemExit, match="不覆寫"):
        C.main(["new", str(tmp_path / "n")])
    C.main(["check", str(work)])
    C.main(["gate", str(work)])
    C.main(["force", str(work)])
    out = capsys.readouterr().out
    assert "通過" in out and "可以做 E6D" in out and "比例 2.2" in out
    C.main(["analyse", str(work), "--out", str(tmp_path / "r")])
    assert {p.name for p in (tmp_path / "r").iterdir()} == {"report.md", "analysis.json", "summary.png"}
    (work / "plan.csv").write_text((work / "plan.csv").read_text(encoding="utf-8") + "\n", encoding="utf-8")
    with pytest.raises(SystemExit):
        C.main(["check", str(work)])


# ---------------------------------------------------------------------- 虛擬實機（剛體模擬）
def test_twin_offset_boundary_matches_jaw_geometry():
    st, tr = R.Setup(), dataclasses.replace(T.TRUTH_A, jig_sigma=0.0)
    rng = np.random.default_rng(0)
    assert R.jaw_margin(st) == 15.0
    assert [T.run_offset(st, tr, y, rng)["success"] for y in (-14.5, 14.5)] == [1, 1]
    r = T.run_offset(st, tr, 17.0, rng)  # 指墊壓在工件上緣：必須停止，不能把工件壓翻後再夾起來算成功
    assert r["success"] == 0 and r["blocked"]


def test_twin_servo_is_identified_as_its_discrete_time_equivalent(tmp_path):
    """PyBullet 伺服演練 → RTDE 紀錄 → 鑑別：應得到離散控制的等效頻寬（不是設定值）與設定的延遲。"""
    st, tr = R.Setup(), T.TRUTH_A
    q0 = R.e1_poses(st)[0]["q"]
    T.run_servo(st, tr, 1, q0, 2, 125.0, np.random.default_rng(0), tmp_path / "a.csv.gz")
    f = R.servo_from_log(R.read_log(tmp_path / "a.csv.gz", 125.0), 1)
    wn, ze = T.effective_servo(tr.wn)
    assert wn == pytest.approx(64.2, abs=0.05)
    assert f["wn"] == pytest.approx(wn, rel=0.03) and f["zeta"] == pytest.approx(ze, rel=0.03)
    assert f["td"] == pytest.approx(tr.td, abs=5e-4)


@pytest.mark.slow
def test_twin_grip_transition_follows_coulomb():
    st, tr = R.Setup(), T.TRUTH_A
    F0 = R.f_min_pred(st.grip_mass, tr.mu)
    ok = [T.run_grip(st, tr, k * F0, np.random.default_rng(0))["success"] for k in (0.85, 1.2)]
    assert ok == [0, 1]
    palm = []
    watch = lambda s: setattr(s, "frame_cb", lambda tw: palm.append(tw.palm_force()))  # noqa: E731
    T.run_grip(st, tr, 1.6 * F0, np.random.default_rng(0), scene_cb=watch)
    assert len(palm) > 2000 and max(palm) == 0.0  # 掌體不可頂到工件（穿透會被誤讀成滑移）
    weak = dataclasses.replace(tr, gain=0.7)  # 實際出力 70 %：同樣的命令夾不住
    assert T.run_grip(st, weak, 1.2 * F0, np.random.default_rng(0))["success"] == 0


# ---------------------------------------------------------------------- 文件與結果
def test_protocol_document_is_current_and_consistent():
    import t609_protocol as G

    text = (DOC / "PROTOCOL.md").read_text(encoding="utf-8")
    assert G.render(text) == text, "執行 PYTHONPATH=. python3 scripts/t609_protocol.py"
    c = Counter(p["exp"] for p in R.make_plan(R.Setup()))
    total = lambda *k: sum(c[x] for x in k)  # noqa: E731
    for name, n in (("E2 伺服鑑別", total("E2")), ("E1 精度", total("E1U", "E1R", "E1A")),
                    ("E5 移動時間", total("E5", "E5G")), ("E3 夾持力", total("E3M", "E3C", "E3F")),
                    ("E4 取放", total("E4")), ("E6 失效邊界", total("E6Y", "E6D"))):  # fmt: skip
        assert f"{name}（{n} 次）" in text
    assert f"{sum(c.values())} 次試驗" in text and R.PROTOCOL in text
    for w in (*R.SAFETY_ITEMS, *R.EXCLUDE_REASONS, *R.SKIP_REASONS):
        assert f"`{w}`" in text
    for name in re.findall(r"`realrobot\.(\w+)", text):
        assert hasattr(R, name), name
    for link in re.findall(r"\]\((?!https?:)([^)#]+)\)", text):
        assert (DOC / link).exists(), link


def test_sources_have_quotes_and_match_robot_models():
    src = {
        s["id"]: s for s in json.loads((DOC / "data" / "sources.json").read_text(encoding="utf-8"))["sources"]
    }
    assert all(
        s["url"].startswith("https://") and len(s["quote"]) >= 15 and s["checked"] for s in src.values()
    )
    assert "±0.1 mm" in src["ur5-spec"]["quote"] and R.ROBOTS["ur5"].rp_mm == 0.1
    assert "0.03 mm" in src["ur5e-spec"]["quote"] and R.ROBOTS["ur5e"].rp_mm == 0.03
    assert f"{R.UR5E_PARAMS.d[0]}" in src["ur-dh"]["quote"]
