"""F011c：由 T602 checkpoint 在修正後環境接續訓練——時間點、起點檔案、判準。"""

import json
import sys

import numpy as np
import pytest

sys.path.insert(0, "scripts")
import f011c_segment as S  # noqa: E402

from sixaxis import budget as B  # noqa: E402
from sixaxis import drivetrain as DT  # noqa: E402


def test_time_points():
    """三條鏈的時間點都在本段內、間隔 20 000 步、落在評估步數上；段起點／終點就是 T602 的段邊界。"""
    bounds = B.session_bounds(B.config("place"))
    for s, t0 in S.T0.items():
        assert (t0, S.AT[s]["end"]) in bounds
        p = [S.AT[s][f"P{i}"] for i in range(1, 6)]
        assert np.all(np.diff(p) == 20_000) and all(x % 10_000 == 0 for x in p)
        assert 20_000 <= p[0] - t0 < 30_000 and p[-1] < S.AT[s]["end"]


def _V(start, late):
    """合成的驗證集成敗：各時間點固定成功率（同一批情境，依序成功）。"""
    f = lambda r: (np.arange(200) < round(200 * r)).astype(float)  # noqa: E731
    V = {("start", s): f(start[s]) for s in S.SEEDS}
    return V | {(p, s): f(late[s]) for p in S.POINTS for s in S.SEEDS}


def test_decision_rules():
    phys = {"over": {"rate": 0.0}, "sat_frac": 0.0}
    r = {"rate_strict": {"per": {"a": 1.1, "b": 1.2, "c": 1.3}, "lo": 1.05}}
    d = S.decide(S.compare(_V([0.6, 0.85, 0.9], [0.8, 0.88, 0.9])), phys, r)
    assert d == {"D1": True, "D2": True, "D3": True, "D4": True, "continue": True}
    # 平均提高但有一條鏈變差超過 0.05 → 不建議接續
    d = S.decide(S.compare(_V([0.5, 0.85, 0.9], [0.9, 0.85, 0.8])), phys, r)
    assert d["D1"] and not d["D2"] and not d["continue"]
    # 提高不足 0.05
    assert not S.decide(S.compare(_V([0.8, 0.85, 0.9], [0.83, 0.88, 0.93])), phys, r)["D1"]
    # 超速或一條鏈的產能低於腳本
    d = S.decide(S.compare(_V([0.6, 0.85, 0.9], [0.8, 0.88, 0.9])), {"over": {"rate": 0.02}, "sat_frac": 0.0},
                 {"rate_strict": {"per": {"a": 0.9, "b": 1.5, "c": 1.5}, "lo": 1.2}})
    assert not d["D3"] and not d["D4"] and not d["continue"]


@pytest.mark.model
def test_start_files(tmp_path, monkeypatch):
    """起點＝T602 checkpoint 原檔；紀錄換成新環境、評估從空白開始，`run_session` 會接在正確的段。"""
    if B.read_log(B.T602_DIR, "place_s2")["sessions"][-1]["t1"] != S.T0[2]:
        pytest.skip("T602 已往後訓練，起點須由 git 歷史取回")
    monkeypatch.setattr(S, "DIR", tmp_path)
    S.start_files(2)
    log = B.read_log(tmp_path, "place_s2")
    assert log["cfg"] == B._jsonable(B.config("place", env_kwargs=DT.TRAIN_KW))
    assert log["best"] is None and log["curve"] == [] and log["init_from"]["env_kwargs"] == {}
    k = len(log["sessions"])
    assert B.session_bounds(log["cfg"])[k] == (S.T0[2], S.AT[2]["end"])
    assert (tmp_path / "place_s2_ckpt.pt").read_bytes() == (B.T602_DIR / "place_s2_ckpt.pt").read_bytes()
    json.dumps(log)


def _report():
    return json.loads((S.DATA / f"{S.TAG}.json").read_text())


def test_report_recomputed():
    """報告的判準由 JSON 的逐回合資料重算；所有回合都沒有超速。"""
    M = _report()
    V = {(k.split("/")[1].rsplit("_s", 1)[0], int(k[-1])): np.array([r["success"] for r in v], float)
         for k, v in M["rows"].items() if k.startswith("val/") and "scripted" not in k}
    C = S.compare(V)
    assert np.isclose(C["late"]["pooled"]["diff"], M["compare"]["late"]["pooled"]["diff"])
    late = [C["late"]["chain"][s]["diff"] for s in S.SEEDS]
    assert np.allclose(late, [M["compare"]["late"]["chain"][str(s)]["diff"] for s in S.SEEDS])
    assert np.mean(late) >= 0.05 and min(late) < -0.05  # D1 成立、D2 不成立
    assert M["decision"] == {"D1": True, "D2": False, "D3": True, "D4": False, "continue": False}
    assert not any(r["over"] or r["peak"] > 180.0 for v in M["rows"].values() for r in v)

    def busy(rows):
        return sum(r["t_cycle"] if r["success"] else 0.05 * r["steps"] for r in rows)

    ref = M["rows"]["test/scripted_s0"]
    for s in S.SEEDS:  # 失敗另加 X 秒處理時，產能與腳本相同
        x = M["rows"][f"test/best_s{s}"]
        k = sum(r["success"] for r in x)
        X = M["handling"]["best"][str(s)]
        assert np.isclose(k / (busy(x) + (200 - k) * X), 200 / busy(ref))


@pytest.mark.model
def test_model_reproduces_report():
    """models/f011c 的段內最佳策略在修正後環境逐回合重現報告（numpy 2.4.6）。"""
    from sixaxis.rlplace import PlaceEnv, run_place_episode

    env = PlaceEnv(**DT.TRAIN_KW)
    try:
        pol = S.policy(env, "best", 1)
        for r in _report()["rows"]["test/best_s1"][:6]:
            e = run_place_episode(env, pol, r["seed"])
            assert (e["success"], e["steps"]) == (r["success"], r["steps"])
    finally:
        env.close()
