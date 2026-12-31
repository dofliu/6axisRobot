"""T602 收尾：存檔清單、判準的計算，以及報告數值能由 JSON 的逐情境成敗重算。"""

import json
import sys

import numpy as np
import pytest

sys.path.insert(0, "scripts")
import t602_final as F  # noqa: E402

from sixaxis import budget as B  # noqa: E402
from sixaxis import scaling as S  # noqa: E402

NAMES = {t: [c.name for c in B.CHAINS if c.task == t] for t in B.TASKS}


def _M():
    return json.loads((F.DATA / f"{F.TAG}.json").read_text())


def _x(M, env, key, strict=False):
    s = np.array(list(M["succ"][f"{env}/{key}"])) == "1"
    return (s & ~(np.array(list(M["over"][f"{env}/{key}"])) == "1") if strict else s).astype(float)


def test_contrasts_use_session_ends_only():
    """S1、S2 比較的步數都是段末，離段起點的距離相同（整段長度），前半段分界也是段末。"""
    for task, cs in F.STEPS.items():
        end = {b for a, b in B.session_bounds(B.config(task)) if b - a == B.TASKS[task]["R"]}
        assert {t for (a, b), _ in cs for t in (a, b)} | {F.SPLIT[task]} <= end


def test_contrast_reading():
    rng = np.random.default_rng(0)
    a = (rng.random((3, 200)) < 0.6).astype(float)
    b = np.maximum(a, (rng.random((3, 200)) < 0.5).astype(float))
    c = F.contrast(a, b)
    assert c["verdict"] == "up" and c["same_sign"] and c["diff"] == pytest.approx(b.mean() - a.mean())
    assert F.contrast(b, a)["verdict"] == "down"
    assert F.contrast(a, a)["verdict"] == "flat" and not F.contrast(a, a)["same_sign"]


def test_vs_script_and_handling_time():
    """J1、JA、J3 的方向；打平時間 X 的定義：每次失敗加 X 秒後，RL 的有效產能與腳本相同。"""
    rng = np.random.default_rng(1)

    def row(s, ok, t, acc, over=False):
        x = {"t_cycle": t, "E_cycle": 10.0, "tau_max_cycle": 0.5}
        return {"seed": s, "success": ok, "acc_mm": acc, "steps": 160, "speed": {"over": over},
                **{k: v if ok else None for k, v in x.items()}}

    e = lambda sd: rng.normal(0, sd)  # noqa: E731
    ref = [row(s, True, 4.0 + e(0.1), 1.0 + e(0.05)) for s in range(200)]
    rl = [row(s, s % 20 > 0, 1.5 + e(0.1), 10.0 + e(1.0), over=s % 20 == 1) for s in range(200)]
    v = F.vs_script(ref, rl)
    assert v["J1"] and v["JA"] and v["J3"] and v["thr"] > v["thr_strict"] > 1
    k = sum(r["success"] and not r["speed"]["over"] for r in rl)
    T = sum(r["t_cycle"] if r["success"] and not r["speed"]["over"] else 8.0 for r in rl)
    ref_rate = 200 / sum(r["t_cycle"] for r in ref)
    assert k / (T + (200 - k) * v["handling_s"]) == pytest.approx(ref_rate)
    assert not F.vs_script(ref, ref)["J1"] and F.vs_script(ref, ref)["handling_s"] is None


def test_clean_json():
    x = F.clean({"a": float("inf"), "b": [1.0, float("nan")], "c": np.float64(-np.inf), "d": "s", "e": 3})
    assert x == {"a": None, "b": [1.0, None], "c": None, "d": "s", "e": 3}


def test_report_scaling_recomputed():
    """S1、S2、S4 由逐情境成敗重算，與 JSON 相同；與先前報告的重評全部一致。"""
    M = _M()
    assert M["prior"]["same"] == M["prior"]["n"] > 10_000
    for task, names in NAMES.items():
        for env in F.ENVS:
            for st, lab in ((False, "raw"), (True, "strict")):
                for d in M["S1"][task][f"{env}/{lab}"]:
                    X, Y = (np.array([_x(M, env, f"end/{n}@{d[q]}", st) for n in names])
                            for q in ("t0", "t1"))
                    c = F.contrast(X, Y)
                    assert c["verdict"] == d["verdict"]
                    assert all(c[k] == pytest.approx(d[k]) for k in ("diff", "lo", "hi"))
                P, b1 = M["policies"], M["B1"][task]
                ks = F.end_keys(P, task)
                p = S.Points([P[k]["chain"] for k in ks], [P[k]["t"] / b1 for k in ks],
                             [_x(M, env, k, st) for k in ks])
                fit, h = S.analyse(p, F.P_TARGET, n_boot=200), S.hindcast(p, F.SPLIT[task] / b1)
                s2 = M["S2"][task][f"{env}/{lab}"]
                assert fit["best"] == s2["fit"]["best"]
                for k, m in fit["models"].items():
                    assert m["rmse"] == pytest.approx(s2["fit"]["models"][k]["rmse"])
                    assert F.clean(m["budget"]) == pytest.approx(s2["fit"]["models"][k]["budget"])
                for k, m in h["models"].items():
                    assert m["mean_err"] == pytest.approx(s2["hindcast"]["models"][k]["mean_err"])
                r = s2["rule"]
                assert r["ok"] == (r["E1"] and r["E2"] and r["E3"])
                assert r["E1"] == (s2["fit"]["models"][r["model"]]["budget"] is not None)


def test_report_is_current():
    """報告全文＝目前 JSON 與敘述程式的輸出。"""
    import t602_final_text as T
    import t602_final_write_md as W

    assert W.MD.read_text(encoding="utf-8") == T.body(_M())


@pytest.mark.model
def test_policies_and_replay():
    """存檔清單涵蓋六條鏈的每一段；目前 checkpoint 在兩個環境重跑，成敗與報告相同。"""
    M = _M()
    for c in B.CHAINS:
        t1 = B.read_log(B.T602_DIR, c.name)["sessions"][-1]["t1"]
        R = B.TASKS[c.task]["R"]
        ts = [v["t"] for v in M["policies"].values() if v["set"] == "end" and v["chain"] == c.name]
        assert sorted(ts) == list(range(R, t1 + 1, R))
    from sixaxis import speedaudit as A
    from sixaxis.rltrain import SB3Policy

    for task, name in (("place", "place_s0"), ("randplace", "rand_s1")):
        path = B.T602_DIR / f"{name}_ckpt.pt"
        t = B.read_log(B.T602_DIR, name)["sessions"][-1]["t1"]
        actor = F.actor_of(path)
        assert F.digest(actor) == M["policies"][f"end/{name}@{t}"]["pid"]
        for e, kw in F.ENVS.items():
            env = B.make_env(task, {**B.TEST_ENV[task], **kw})
            model, _ = B._new_model(task, env, 0, {}, buffer_size=1)
            model.policy.actor.load_state_dict(actor)
            r = [A.run_audit_episode(task, env, SB3Policy(model), s) for s in F.C.SEEDS[:3]]
            env.close()
            assert "".join(str(int(x["success"])) for x in r) == M["succ"][f"{e}/end/{name}@{t}"][:3]
            assert "".join(str(int(x["speed"]["over"])) for x in r) == M["over"][f"{e}/end/{name}@{t}"][:3]
