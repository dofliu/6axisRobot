"""T603：判準、失敗分類與保留率的計算，以及報告數值可由逐情境資料重算。"""

import json
import sys

import numpy as np
import pytest

sys.path.insert(0, "scripts")
import t603_report as S  # noqa: E402

from sixaxis import budget as B  # noqa: E402
from sixaxis import rlhist as H  # noqa: E402


def _bits(rates, m=4):
    """合成成敗：情境 × 配對 × 時間點，各配對固定成功率。"""
    f = lambda r: np.repeat((np.arange(200) < round(200 * r))[:, None], m, 1)  # noqa: E731
    return np.stack([f(r) for r in rates], axis=1).astype(float)


def test_decision_rules():
    zero = S.contrast(_bits([0.5] * 4), _bits([0.5] * 4))
    good = S.contrast(_bits([0.5, 0.6, 0.6, 0.7]), _bits([0.6, 0.7, 0.7, 0.8]))
    used = {"age": S.contrast(_bits([0.6] * 4), _bits([0.5] * 4)), "act": zero}
    d = S.decide(good, good, used)
    assert d == {"A1": True, "A2": True, "A3": True, "n_pairs": 4, "final": True}
    d = S.decide(good, zero, {"age": zero, "act": zero})  # 相機與無誤差條件一樣變好 → 不能歸因於感知
    assert d["A1"] and not d["A2"] and not d["A3"]
    # 一對變差超過 0.05 → A1 不成立；平均未達 0.03 → 不成立；只有兩對 → 不是最終判定
    assert not S.decide(S.contrast(_bits([0.5] * 4), _bits([0.9, 0.9, 0.9, 0.4])), good, used)["A1"]
    assert not S.decide(S.contrast(_bits([0.5] * 4), _bits([0.52] * 4)), good, used)["A1"]
    assert not S.decide(S.contrast(_bits([0.5] * 2), _bits([0.7] * 2)), good, used)["final"]


def test_failure_and_retention():
    rows = [dict(success=s, eclose_xy=e, closed=c) for s, e, c in
            ((1, 0.2, 1), (1, 9.0, 1), (0, 9.0, 1), (0, 0.3, 0), (0, 0.3, 1), (0, None, 0))]
    f = S.failure(rows)
    got = [f[k] for k in ("success", "fail_frozen", "fail_noclose", "fail_other")]
    assert got == pytest.approx([2 / 6, 1 / 6, 2 / 6, 1 / 6])
    assert f["k_frozen"] == 2 and f["succ_frozen"] == 0.5 and f["succ_ok_est"] == 0.25
    r = S.retention([1, 1, 1, 0, 0], [1, 1, 0, 1, 0])
    assert [r[k] for k in ("ratio", "keep", "rescue", "gap")] == pytest.approx([1.0, 2 / 3, 0.5, 0.0])
    c = S.compact([dict(x, collision=False, t_cycle=1.234567, steps=160) for x in rows])
    assert [bool(x["success"]) for x in rows] == [x["success"] for x in S.expand(c)]
    assert c["t_cycle"][0] == 1.23


def test_training_plan():
    """兩組只差觀測；後段時間點都 ≥ 60 000 步而且是評估步；四對的起點鏈都存在。"""
    a, b = (S.env_kwargs(k) for k in ("aug", "base"))
    assert {k for k in a if a[k] != b[k]} == {"use_age", "k_act"}
    assert a["percept"] == "model" and a["rotor"] == 1.0
    assert H.n_obs(**S.ARMS["aug"]) == 63 and H.n_obs(**S.ARMS["base"]) == 42
    assert min(S.LATE) >= 60_000 and S.LATE[-1] == S.R and all(t % S.EVERY == 0 for t in S.LATE + S.EARLY)
    assert set(S.PAIRS.values()) == {0, 1, 2} and set(S.NOW) <= set(S.PAIRS)
    assert len({S.key(g) for g in S.BASE + S.trained_groups()}) == len(S.BASE + S.trained_groups())


@pytest.mark.model
def test_start_checkpoint():
    """起點＝models/f008c 的原檔；擴充後與原策略在真實觀測上輸出相同。"""
    import torch

    from sixaxis import drivetrain as DT

    ck = S.start_ckpt(1)
    assert int(ck["num_timesteps"]) == 966_000
    env = H.make_cond("model0", DT.TRAIN_KW)
    try:
        m0, _ = B._new_model("histplace", B.make_env("histplace", S.ARMS["base"]), 0, {}, buffer_size=1)
        m1, _ = B._new_model("histplace", env, 0, {}, buffer_size=1)
        B.load_weights(m0, ck)
        B.load_weights(m1, H.expand_weights(ck, 63))
        o, _ = env.reset(seed=7001)
        for _ in range(30):
            a0, a1 = m0.predict(o[:42], deterministic=True)[0], m1.predict(o, deterministic=True)[0]
            assert np.allclose(a0, a1, atol=1e-4)
            o = env.step(a0)[0]
        assert torch.equal(m0.log_ent_coef, m1.log_ent_coef)
    finally:
        env.close()


def _report():
    return json.loads((S.DATA / f"{S.TAG}.json").read_text())


def test_report_recomputed():
    """報告 JSON 的成功率、配對差與判準由逐情境成敗重算。"""
    M = _report()
    s = lambda k: np.array([int(c) for c in M["rows"][k]["success"]], float)  # noqa: E731
    for c in S.CONDS:
        v = [s(f"val/{c}/start_s{i}").mean() for i in range(3)]
        assert np.allclose(v, M["base"]["rate"][c]["values"])
    d = np.mean([s(f"val/noocc/start_s{i}") - s(f"val/model0/start_s{i}") for i in range(3)])
    assert np.isclose(d, M["base"]["loss"]["noocc-model0"]["pooled"]["diff"])
    late = {(c, arm): np.stack([[s(f"val/{c}/{arm}_t{t}_s{q}") for t in M["late"]] for q in M["now"]])
            for c in ("cam", "clean") for arm in S.ARMS}
    for c in ("cam", "clean"):
        got = (late[c, "aug"] - late[c, "base"]).mean(axis=(1, 2))
        assert np.allclose(got, [p["diff"] for p in M["trained"]["diff"][c]["pair"]])
    did = [(late[c, "aug"] - late[c, "base"]).mean() for c in ("cam", "clean")]
    assert np.isclose(did[0] - did[1], M["trained"]["did"]["pooled"]["diff"])
    assert M["trained"]["decision"]["n_pairs"] == 2 and not M["trained"]["decision"]["final"]


# ---------------------------------------------------------------------- T603b
def test_part_b_plan():
    """後兩對與前兩對不重複、合起來是四對；測試集是 T207 的 200 情境；aug 的 clean 用影子時效。"""
    assert set(S.NOW) | set(S.NOW_B) == set(S.PAIRS) and not set(S.NOW) & set(S.NOW_B)
    assert S.SETS["test"] == list(range(1000, 1200)) and not set(S.SETS["test"]) & set(S.SETS["val"])
    g = S.test_groups()
    assert len({S.key(x) for x in g}) == len(g) == 23
    assert {x[1] for x in g if x[2] == "aug_best"} == {"cam", "clean_age"}
    assert all(x[1] != "clean_age" for x in g if x[2] != "aug_best")


def test_spread():
    """種子間標準差的卡方區間與所需對數：n = 4 時區間因子為 √(3/χ²)；所需對數確實是使半寬 ≤ 0.05 的最小值。"""
    from scipy import stats

    d = [-0.1, 0.0, 0.1, 0.2]
    r = S.spread(d)
    sd = np.std(d, ddof=1)
    assert np.isclose(r["sd"], sd)
    assert np.allclose(r["sd_ci"], [sd * np.sqrt(3 / 9.348404), sd * np.sqrt(3 / 0.215795)], rtol=1e-5)
    h = lambda n: stats.t.ppf(0.975, n - 1) * sd / np.sqrt(n)  # noqa: E731
    assert h(r["n_need"]) <= 0.05 < h(r["n_need"] - 1)
    assert r["n_need_ci"][0] < r["n_need"] < r["n_need_ci"][1]


def test_merge_from_json():
    """T603a 的逐情境成敗由 JSON（精簡、四捨五入）還原後，分析結果與當時由原始紀錄算的相同。"""
    M = _report()
    R = {k: S.expand(v) for k, v in M["rows"].items()}
    T = json.loads(json.dumps(S.analyse_trained(R, M["now"]), default=float))
    for k in ("rate", "diff", "did", "blank", "retention", "failure", "decision"):
        assert T[k] == M["trained"][k], k


def test_report_b_recomputed():
    """T603b 的四對判定、種子間區間與測試集結論由兩份 JSON 的逐情境成敗重算。"""
    from scipy import stats

    A, M = _report(), json.loads((S.DATA / f"{S.TAG_B}.json").read_text())
    rows, now = {**A["rows"], **M["rows"]}, M["now"]
    assert not set(A["rows"]) & set(M["rows"]) and now == [0, 1, 2, 11]
    assert all(v == {"n": 25, "same": 25} for v in M["check"].values())

    def ok(k):
        return np.array([int(c) for c in rows[k]["success"]], float)

    def late(c, arm):
        return np.stack([[ok(f"val/{c}/{arm}_t{t}_s{q}") for t in M["late"]] for q in now]).mean(axis=1)

    def ci(x):
        w = stats.t.ppf(0.975, 199) * x.std(ddof=1) / np.sqrt(200)
        return [x.mean(), x.mean() - w, x.mean() + w]

    def val(e):
        return [e["pooled"][q] for q in ("diff", "lo", "hi")]

    cam = late("cam", "aug") - late("cam", "base")  # 配對 × 情境
    cln = late("clean", "aug") - late("clean", "base")
    cla = late("clean_age", "aug") - late("clean", "base")
    pair, got = cam.mean(axis=1), M["trained"]["diff"]["cam"]
    assert np.allclose(pair, [p["diff"] for p in got["pair"]]) and np.allclose(ci(cam.mean(axis=0)), val(got))
    h = stats.t.ppf(0.975, 3) * pair.std(ddof=1) / 2
    assert np.allclose(got["between"]["ci"], [pair.mean() - h, pair.mean() + h])
    assert np.isclose(M["spread"]["cam"]["sd"], pair.std(ddof=1))
    assert np.allclose(ci((cam - cln).mean(axis=0)), val(M["trained"]["did"]))
    assert np.allclose(ci((cam - cla).mean(axis=0)), val(M["posthoc"]["did_age"]))
    D = M["trained"]["decision"]
    assert D["final"] and D["n_pairs"] == 4
    assert D["A1"] == bool(pair.mean() >= 0.03 and val(got)[1] > 0 and pair.min() >= -0.05)
    best = {arm: np.stack([ok(f"test/cam/{arm}_best_s{q}") for q in now]) for arm in S.ARMS}
    best["start"] = np.stack([ok(f"test/cam/start_s{S.PAIRS[q]}") for q in now])
    E = M["test_set"]
    for a, b in (("aug", "base"), ("aug", "start"), ("base", "start")):
        assert np.allclose(ci((best[a] - best[b]).mean(axis=0)), val(E[f"{a}-{b}"]))
    assert E["A4"] == bool(val(E["aug-base"])[1] > 0 and val(E["aug-start"])[1] > 0)


@pytest.mark.model
def test_best_checkpoints_load():
    """四對的最佳存檔都能載入並在對應維度的觀測上輸出；重播測試情境 1000 的前 20 步不出錯。"""
    from sixaxis import drivetrain as DT

    env = H.make_cond("model0", DT.TRAIN_KW)
    try:
        for arm in S.ARMS:
            for s in S.PAIRS:
                pol = S.load_policy(env, f"{arm}_best", s)
                o, _ = env.reset(seed=1000)
                for _ in range(20):
                    a = pol(o)
                    assert np.shape(a) == (5,) and np.all(np.abs(a) <= 1)
                    o = env.step(a)[0]
    finally:
        env.close()
