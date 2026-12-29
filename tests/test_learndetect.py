"""T605 學習式失敗偵測器：訊號記錄不影響監測器、特徵因果、事件計分與門檻選定的性質、線上＝離線。"""

import json
from pathlib import Path

import numpy as np
import pytest

from sixaxis import compare as C
from sixaxis import detect as D
from sixaxis import learndetect as L
from sixaxis.robot import SixAxisRobot

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "docs" / "test-reports" / "data"


def _scores(rows, t_e, eps=0.1):
    n = [len(r) for r in rows]
    return L.Scores(np.concatenate(rows).astype(float), np.r_[0, np.cumsum(n)], np.asarray(t_e, float), eps)


def _random_scores(seed, n_ep=60, n=40):
    rng = np.random.default_rng(seed)
    te = np.where(rng.random(n_ep) < 0.5, rng.uniform(0.2, 1.9, n_ep), np.inf)
    rows = [rng.normal(size=n) + 2.0 * (np.arange(n) * L.DT_C > t) for t in te]
    return _scores(rows, te)


def test_jacobian_same_bytes_as_np_cross():
    """T605 把 Jacobian 的 np.cross 換成純量外積；逐位元相同才不會改變任何既有報告。"""
    r = SixAxisRobot()
    for q in np.random.default_rng(0).uniform(-2 * np.pi, 2 * np.pi, (500, 6)):
        Ts = r.dh_frames(q)
        J = np.zeros((6, 6))
        for i in range(6):
            J[:3, i] = np.cross(Ts[i][:3, 2], Ts[6][:3, 3] - Ts[i][:3, 3])
            J[3:, i] = Ts[i][:3, 2]
        assert J.tobytes() == r.jacobian(q).tobytes()


# ---------------------------------------------------------------------- 標籤與計分
def test_event_frame_and_labels():
    assert L.event_frame(0.05) == 0 and L.event_frame(0.052) == 1 and L.event_frame(None) == np.inf
    y = L.frame_labels(1.0, 40, eps=0.25, t_pos=0.3)
    t = (np.arange(40) + 1) * L.DT_C
    assert (y[t < 0.75 - 1e-9] == 0).all()
    assert (y[(t > 0.75 - 1e-9) & (t < 1.0 - 1e-9)] == -1).all()  # 事件前 ε 內不參與訓練
    assert (y[(t > 1.0 - 1e-9) & (t < 1.3 + 1e-9)] == 1).all()
    assert (y[t > 1.3 + 1e-9] == -1).all()
    assert (L.frame_labels(None, 10, 0.1) == 0).all()


def test_outcomes_counts_early_alarm_as_false():
    a = [0, 0, 1, 0, 0, 0]  # 報警時刻 0.15 s
    sc = _scores([a, a, a, [0] * 6], [0.15, 0.25, 0.26, 0.1], eps=0.1)
    o = L.outcomes(sc, 0.5)
    assert o["hit"].tolist() == [True, True, False, False]  # 早 0.10 s 仍算命中，早 0.11 s 為誤報
    assert o["false"].tolist() == [False, False, True, False]
    r = L.rates(o)
    assert (r["hit"], r["n_event"], r["false"], r["n"]) == (2, 4, 1, 4)
    # T208b 的回合層定義不看先後
    o = L.outcomes(sc, 0.5, strict=False)
    assert o["hit"].tolist() == [True, True, True, False] and not o["false"].any()


@pytest.mark.parametrize("alpha", [0.0, 0.03, 0.1, 0.5])
def test_match_threshold_is_lowest_within_budget(alpha):
    for s in range(5):
        sc = _random_scores(s)
        t = L.match_threshold(sc, alpha)
        n = len(sc.t_e)
        assert L.rates(L.outcomes(sc, t))["false"] <= alpha * n + 1e-9
        # 再低一點點就會超過預算（分數連續、沒有同分）
        assert L.rates(L.outcomes(sc, t - 1e-9))["false"] == np.floor(alpha * n + 1e-9) + 1


def test_vectorized_scoring_matches_a_plain_loop():
    rng = np.random.default_rng(1)
    n = rng.integers(3, 50, 80)
    te = np.where(rng.random(80) < 0.5, rng.uniform(0.02, 2.4, 80), np.inf)
    rows = [np.where(rng.random(k) < 0.3, -9.0, np.round(rng.normal(size=k), 1)) for k in n]
    sc = _scores(rows, te)
    t = [(np.arange(k) + 1) * L.DT_C for k in n]
    for thr in (-np.inf, -9.0, 0.0, 1.0, np.inf):
        want = [next((b for a, b in zip(r, q, strict=True) if a > thr), np.inf)
                for r, q in zip(rows, t, strict=True)]
        assert np.array_equal(sc.first(thr), want)
    want = [max((a for a, b in zip(r, q, strict=True) if b < e - 0.1 - 1e-9), default=-np.inf)
            for r, q, e in zip(rows, t, te, strict=True)]
    assert np.array_equal(L.pre_event_max(sc), want)


def test_roc_and_pauc_bounds():
    sc = _random_scores(3)
    c = L.roc(sc)
    assert (np.diff(c["fpr"]) >= 0).all()  # 門檻下降，誤報只增不減
    assert 0 <= L.pauc(sc) <= 1
    te = np.r_[np.full(10, 0.5), np.full(10, np.inf)]
    perfect = _scores([[0] * 9 + [1] * 5] * 10 + [[0] * 14] * 10, te)
    assert L.pauc(perfect) == pytest.approx(1.0)


def test_boot_diff_resamples_seeds():
    ev = np.ones(400, bool)
    rng = np.random.default_rng(0)
    seeds = np.repeat(np.arange(100), 4)
    base = np.repeat(rng.random(100) < 0.5, 4)  # 同一種子的 4 個回合完全相關
    a = {"event": ev, "hit": base, "false": np.zeros(400, bool)}
    b = {"event": ev, "hit": base | np.repeat(rng.random(100) < 0.2, 4), "false": np.zeros(400, bool)}
    r = L.boot_diff(a, b, seeds)
    k = (b["hit"] & ~a["hit"]).sum()
    assert r["tpr"]["diff"] == pytest.approx(k / 400) and r["n01"] == k and r["n10"] == 0
    p = k / 400
    half = 1.96 * np.sqrt(p * (1 - p) / 100)  # 有效樣本數是 100 個種子，不是 400 個回合
    assert (r["tpr"]["hi"] - r["tpr"]["lo"]) / 2 == pytest.approx(half, rel=0.15)
    assert r["fpr"] == {"diff": 0.0, "lo": 0.0, "hi": 0.0}


# ---------------------------------------------------------------------- 特徵
def _fake_frames(n=50, seed=0):
    rng = np.random.default_rng(seed)
    F = rng.normal(size=(n, len(L.FRAME))).astype(np.float32)
    g = np.zeros(n)
    g[10:30] = 1
    F[:, L._I["grip"]] = g
    F[:, L._I["tc"]] = np.where(g > 0, (np.arange(n) - 9) * L.DT_C, -1.0)
    return F


def test_window_features_are_causal():
    F = _fake_frames()
    X = L.window_features(F)
    assert X.shape == (50, len(L.FEATS_B)) and np.isfinite(X).all()
    for n in (1, 5, 12, 25, 40):
        assert np.array_equal(L.window_features(F[:n]), X[:n])
    G = F.copy()
    G[31:] += 100.0
    assert np.array_equal(L.window_features(G)[:31], X[:31])


def test_feature_groups_partition_the_feature_list():
    got = [f for g in L.GROUPS.values() for f in g]
    assert sorted(got) == sorted(L.FEATS_B) and len(set(got)) == len(got)
    assert set(L.FEATS_B) - set(L.FEATS_A) == {"drv", "drv_min"}


def _episodes(n_seed=6, n=30):
    meta, F, S = [], [], []
    for s in range(n_seed):
        for p in ("a", "b"):
            rng = np.random.default_rng([s, ord(p)])
            t = 0.8 if (s + ord(p)) % 2 else None
            f = _fake_frames(n, s)
            if t:
                f[np.arange(n) * L.DT_C >= t, L._I["pk1"]] += 6
            meta.append({"seed": s, "policy": p, "t_gt": dict.fromkeys(L.KINDS, t)})
            F.append(f)
            S.append(rng.normal(size=(n * L.DEC, len(L.SIG))).astype(np.float16))
    st = np.arange(0, 2 * n_seed + 1) * n
    return L.Episodes(meta, np.concatenate(F), np.zeros((st[-1], 4)), st, np.concatenate(S))


def test_folds_keep_a_seed_together_and_subset_matches():
    ep = _episodes(10)
    f = L.folds(ep)
    for s in range(10):
        assert len(set(f[ep.col("seed") == s])) == 1
    assert len(set(f)) == 5
    sub = ep.subset(f == 2)
    i = np.flatnonzero(f == 2)[1]
    n = 30
    assert np.array_equal(sub.frames[n:2 * n], ep.frames[ep.start[i]:ep.start[i + 1]])
    a, b = ep.start[i] * L.DEC, ep.start[i + 1] * L.DEC
    assert np.array_equal(sub.sig[n * L.DEC:2 * n * L.DEC], ep.sig[a:b])
    one = L.concat([ep.subset(np.arange(20) == k) for k in np.flatnonzero(f == 2)])
    assert np.array_equal(sub.features(), one.features())


def test_cnn_windows_do_not_cross_episodes():
    ep = _episodes(3)
    idx = L.CNN()._index(ep)
    e = ep.ep_index()
    assert (idx >= ep.start[e][:, None] * L.DEC).all()
    assert (idx[:, -1] == (np.arange(ep.start[-1]) + 1) * L.DEC - 1).all()  # 最後一個樣本＝本控制步末


@pytest.mark.parametrize("name", ["lr", "gbt", "cnn"])
def test_models_are_deterministic_and_find_a_planted_event(name):
    ep = _episodes(8)
    kw = {"epochs": 2} if name == "cnn" else {"max_iter": 30, "min_samples_leaf": 5} if name == "gbt" else {}
    a, b = (L.MODELS[name](**kw).fit(ep).score(ep) for _ in range(2))
    for k in L.KINDS:
        assert np.array_equal(a[k], b[k])
    if name != "cnn":  # 事件植在 pk1；CNN 的輸入是另一組（純雜訊）訊號
        assert L.pauc(ep.scores("collision", a["collision"])) > 0.95


# ---------------------------------------------------------------------- 課程資料集與報告
@pytest.fixture(scope="module")
def dataset():
    return L.read_dataset(ROOT / "data" / "T605_detector_dataset.npz")


@pytest.fixture(scope="module")
def report():
    return json.loads((DATA / "2026-12-30_T605.json").read_text())


def test_dataset_splits_and_size(dataset, report):
    tr, te = dataset["train"], dataset["test"]
    assert (ROOT / "data" / "T605_detector_dataset.npz").stat().st_size < 20e6
    assert set(tr.col("seed")) == set(range(100)) and set(te.col("seed")) == set(range(1000, 1200))
    for ep, n, name in ((tr, 100, "train"), (te, 200, "test")):
        assert len(ep) == n * 12 == report["sets"][name]["n_ep"]
        assert len({(m["policy"], m["fault"], m["seed"]) for m in ep.meta}) == len(ep)
        for k in L.KINDS:
            assert np.isfinite(ep.t_e(k)).sum() == report["sets"][name]["events"][k]


def test_dataset_reproduces_t208b_counts(dataset, report):
    """量化後的門檻法結果＝報告；T208b 原本的回合層定義＝T208b 的 JSON（碰撞在門檻上的 1 回合受量化影響）。"""
    te = dataset["test"]
    old = json.loads((DATA / "2026-12-04_T208b.json").read_text())["results"]
    for k in L.KINDS:
        sc = te.scores(k, L.threshold_scores(te, k))
        assert L.rates(L.outcomes(sc, 1.0)) == report["dataset"]["t208b"][k]
        r = L.rates(L.outcomes(sc, 1.0, strict=False), strict=False)
        tp, fp = (sum(x["alarm"][k] and bool(x["gt"][k]) == g for x in old) for g in (True, False))
        assert abs(r["hit"] - tp) <= (k == "collision") and abs(r["false"] - fp) <= (k == "collision")
        assert report["test"]["test"][k]["t208b"]["legacy"]["hit"] == tp


@pytest.mark.slow
def test_models_trained_on_the_dataset_reproduce_the_report(dataset, report):
    tr, te = dataset["train"], dataset["test"]
    m = L.LR().fit(tr)
    s = m.score(te)
    for k in L.KINDS:
        got = L.rates(L.outcomes(te.scores(k, s[k]), report["cv"]["models"]["lr_A"][k]["thr"]))
        want = report["dataset"]["lr"][k]
        assert abs(got["hit"] - want["hit"]) <= 2 and abs(got["false"] - want["false"]) <= 3
    # 主要發現：同樣的感測器，梯度提升樹的滑落 pAUC 遠高於門檻法（單一訓練種子）
    g = L.GBT(seed=0).fit(tr, ("slip",)).score(te)["slip"]
    thr = L.pauc(te.scores("slip", L.threshold_scores(te, "slip")))
    assert L.pauc(te.scores("slip", g)) > thr + 0.2


# ---------------------------------------------------------------------- 平台
@pytest.fixture(scope="module")
def cell():
    env, pol = C.make("place", "scripted")
    cal = json.loads((DATA / "2026-12-04_T208b.json").read_text())
    cfg = D.DetectorConfig(th=np.asarray(cal["calib"]["th"]))
    mon = D.FailureMonitor(env, cfg)
    old = {(r["policy"], r["fault"], r["seed"]): r for r in cal["results"]}
    yield env, pol, mon, D.GroundTruth(env, cfg, e_sat=cal["calib"]["e_sat"]), old
    mon.detach()
    env.close()


@pytest.mark.slow
@pytest.mark.parametrize("fault,seed", [("slip", 1000), ("obstacle", 1003), ("perception", 1005)])
def test_tap_is_read_only_and_frames_reproduce_t208b_alarms(cell, fault, seed):
    env, pol, mon, gt, old = cell
    tap = L.SignalTap(mon)
    f = D.Fault(env, fault)
    try:
        tap.reset(seed)
        r = D.run_detect_episode(env, pol, seed, f, mon, gt)
        a = tap.arrays()
        # 線上版＝離線版：同一回合逐控制步的分數
        st = np.array([0, len(a["frames"])])
        ep = L.Episodes([{"seed": seed, "t_gt": r["t_gt"]}], a["frames"], a["thr"], st, a["sig"])
        models = [L.LR().fit(_episodes(4)), L.CNN(epochs=1).fit(_episodes(4))]
        want = {k: np.mean([m.score(ep)[k] for m in models], axis=0) for k in L.KINDS}
        det = L.OnlineDetector(tap, models, dict.fromkeys(L.KINDS, np.inf))
        tap.reset(seed)
        D.run_detect_episode(env, pol, seed, f, mon, gt, on_step=lambda *_: det.step())
    finally:
        f.close()
        tap.detach()
    o = old["scripted", fault, seed]
    for k in ("success", "alarm", "t_alarm", "t_gt", "max_rc", "rho_col"):
        assert r[k] == o[k], k
    for k in L.KINDS:  # 控制步統計量 > 1 ⇔ 原偵測器在該控制步報警
        s = L.threshold_scores(ep, k)
        i = np.flatnonzero(s > 1.0)
        t = o["t_alarm"][k]
        if t is None:
            assert len(i) == 0
        else:  # 子步內的報警（碰撞、負載消失）記錄的是子步開始時刻，控制步末的報警（開口）記錄的是控制步末
            sub = k == "collision" or o["alarm_info"][k].get("via") == "load"
            assert i[0] == (int(t / L.DT_C + 1e-6) if sub else L.event_frame(t)), (k, t, i[:3])
        got = np.array([x[k] for x in det.trace])
        np.testing.assert_allclose(got, want[k], rtol=1e-5, atol=1e-5)
