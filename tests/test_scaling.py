"""T602 收尾：縮放曲線擬合與外推（`sixaxis/scaling.py`）——以已知曲線檢查參數、所需預算與判定規則。"""

import numpy as np
import pytest

from sixaxis import scaling as S

M = np.array([0.5, 1.0, 1.5, 2.0, 3.0, 4.0])


def pts(curve, n=200, chains=3, seed=0, m=M):
    rng = np.random.default_rng(seed)
    c, mm, x = [], [], []
    for i in range(chains):
        for v in m:
            c.append(f"c{i}")
            mm.append(v)
            x.append(rng.random(n) < curve(v))
    return S.Points(c, mm, x)


@pytest.mark.parametrize("kind,true,p99", [
    ("exp", dict(s_inf=0.995, tau=0.8), -0.8 * np.log(1 - 0.99 / 0.995)),
    ("power", dict(a=0.2, b=0.75), (0.2 / 0.01) ** (1 / 0.75)),
    ("power_floor", dict(a=0.3, b=1.5, c=0.004), (0.3 / 0.006) ** (1 / 1.5)),
])
def test_noise_free_recovery(kind, true, p99):
    """無雜訊資料：參數、預測與達到 99 % 的預算回到產生資料的值（網格解析度內）。"""
    f0 = {"kind": kind, **{k: np.array([v]) for k, v in true.items()}}
    f0.setdefault("c", np.array([0.0]))
    y = S.predict(f0, M)
    f = S.fit_many(kind, M, y)
    for k, v in true.items():
        assert f[k][0] == pytest.approx(v, rel=0.02, abs=2e-3), k
    assert np.allclose(S.predict(f, M), y, atol=1e-3)
    assert S.budget_for(f0, 0.99)[0] == pytest.approx(p99, rel=1e-9)
    assert S.predict(f0, S.budget_for(f0, 0.99)[0])[0, 0] == pytest.approx(0.99, abs=1e-9)


def test_grid_solution_is_the_least_squares_minimum():
    """網格＋封閉解的 RSS 不高於 scipy 由多個起點求得的解（含邊界約束）。"""
    from scipy.optimize import minimize

    rng = np.random.default_rng(3)
    for _ in range(4):
        s = np.clip(0.75 + 0.1 * rng.standard_normal(len(M)), 0, 1)
        w = rng.integers(1, 4, len(M)).astype(float)
        for kind, fun, bnd, x0 in (
            ("exp", lambda x: x[0] * (1 - np.exp(-M / x[1])), [(0, 1), (0.02, 200)], [(0.8, 0.5), (0.9, 2)]),
            ("power", lambda x: 1 - x[0] * M ** -x[1], [(0, None), (-2, 5)], [(0.2, 0.5), (0.3, 0.0)]),
            ("power_floor", lambda x: 1 - x[2] - x[0] * M ** -x[1], [(0, None), (0.03, 5), (0, 1)],
             [(0.2, 0.5, 0.1), (0.05, 2, 0.2)]),
        ):
            f = S.fit_many(kind, M, s, w)
            ref = min(minimize(lambda x: float((w * (s - fun(x)) ** 2).sum()), q, bounds=bnd).fun for q in x0)  # noqa: B023
            own = float((w * (s - S.predict(f, M)[0]) ** 2).sum())
            assert f["rss"][0] == pytest.approx(own, abs=1e-9)
            assert own <= ref * 1.002 + 1e-9, kind


def test_unreachable_budgets_are_infinite():
    """漸近值不到 99 %、或失敗率不隨預算下降時，所需預算為 ∞，不是一個很大的數。"""
    one = lambda **k: {q: np.array([v]) if q != "kind" else v for q, v in k.items()}  # noqa: E731
    assert np.isinf(S.budget_for(one(kind="plateau", s_inf=0.75), 0.99)[0])
    assert np.isinf(S.budget_for(one(kind="exp", s_inf=0.9, tau=0.5), 0.99)[0])
    assert np.isinf(S.budget_for(one(kind="power", a=0.25, b=-0.1, c=0.0), 0.99)[0])
    assert np.isinf(S.budget_for(one(kind="power", a=0.25, b=0.0, c=0.0), 0.99)[0])
    assert np.isinf(S.budget_for(one(kind="power_floor", a=0.2, b=1.0, c=0.05), 0.99)[0])
    assert np.isnan(S.asymptote(one(kind="power", a=0.25, b=-0.1, c=0.0))[0])


def test_model_choice_and_extrapolation_rule():
    """持平的資料：選出的曲線到不了 99 %，不得引用外推值；真的呈冪律且回溯成立時才可以。"""
    flat = pts(lambda m: 0.75)
    a = S.analyse(flat, n_boot=400)
    assert not S.can_extrapolate(a, S.hindcast(flat, 2.0))["ok"]
    assert a["models"]["power"]["b_ci"][0] < 0.1
    up = pts(lambda m: 1 - 0.1 * m**-1.5, n=4000)
    b = S.analyse(up, n_boot=400)
    assert b["best"] in ("power", "power_floor", "exp")
    assert b["models"]["power"]["budget"] == pytest.approx((0.1 / 0.01) ** (1 / 1.5), rel=0.15)
    lo, _, hi = b["models"]["power"]["budget_ci"]
    assert lo < (0.1 / 0.01) ** (1 / 1.5) < hi


def test_hindcast_flags_a_curve_that_stops_improving():
    """前半段上升、後半段持平：冪律由前半段外推會高估，回溯檢驗的誤差要抓得到。"""
    p = pts(lambda m: min(0.75, 0.45 + 0.3 * m), n=2000)
    h = S.hindcast(p, 1.0)
    assert {k for k in h["models"]} == {"plateau", "exp", "power"}  # 只有 2 個預算點，三參數曲線不擬合
    assert h["models"]["power"]["mean_err"] > 0.08
    assert h["n_fit"] == 6 and h["n_test"] == 12
    fake = {"best": "power", "models": {"power": {"budget": 8.0, "budget_ci": [5.0, 8.0, 20.0]}}}
    r = S.can_extrapolate(fake, h)
    assert (r["E1"], r["E2"], r["E3"], r["ok"]) == (True, False, True, False)


def test_resample_shares_scenarios_and_weights_chains():
    """同一次重抽中各點用同一組情境：完全相同的兩點，成功率在每次重抽都相同；鏈權重總和固定。"""
    rng = np.random.default_rng(0)
    x = rng.random(200) < 0.7
    p = S.Points(["a", "a", "b"], [1, 2, 1], [x, x, rng.random(200) < 0.7])
    s, w = p.resample(500, 1)
    assert np.array_equal(s[:, 0], s[:, 1]) and not np.array_equal(s[:, 0], s[:, 2])
    assert np.array_equal(w[:, 0], w[:, 1]) and np.all(w[:, 0] + w[:, 2] == 2)
    assert s[:, 0].std() == pytest.approx(np.sqrt(x.mean() * (1 - x.mean()) / 200), rel=0.15)


def test_verdict():
    v = lambda lo, hi: S.verdict({"lo": lo, "hi": hi})  # noqa: E731
    assert [v(0.01, 0.2), v(-0.2, -0.01), v(-0.04, 0.03), v(-0.03, 0.08)] == ["up", "down", "flat", "open"]
