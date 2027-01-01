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
