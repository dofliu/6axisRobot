"""T602 RL 運算預算縮放：分段協定、排程與 checkpoint（sixaxis/budget.py）。"""

from __future__ import annotations

import json

import numpy as np
import pytest

from sixaxis import budget as B


def test_default_budgets_match_ledger():
    """1× 預算取整自 T207 最終模型訓練步數平均（PLAN §7.1），誤差 < 0.3 %；段長 < 1×。"""
    for task, t in B.TASKS.items():
        assert abs(t["B1"] - t["ledger"]) / t["ledger"] < 0.003
        cfg = B.config(task)
        assert B.budget_points(cfg) == [m * t["B1"] for m in (1, 2, 4, 8)]
        assert t["R"] < t["B1"]


def test_session_bounds_cover_budget():
    for task in B.TASKS:
        cfg = B.config(task)
        bounds = B.session_bounds(cfg)
        assert bounds[0][0] == 0 and bounds[-1][1] == 8 * cfg["B1"]
        assert all(a[1] == b[0] for a, b in zip(bounds, bounds[1:]))
        assert all(0 < t1 - t0 <= cfg["R"] for t0, t1 in bounds)
    assert len(B.session_bounds(B.config("randplace"))) == 16  # 8 × 276 000 = 16 × 138 000
    assert len(B.session_bounds(B.config("place"))) == 12  # 1 264 000 = 11 × 112 000 + 32 000
    assert B.session_bounds(B.config("place"))[-1] == (1_232_000, 1_264_000)


def test_chain_names_roundtrip():
    assert [c.name for c in B.CHAINS] == ["rand_s0", "rand_s1", "rand_s2", "place_s0", "place_s1", "place_s2"]
    for c in B.CHAINS:
        assert B.Chain.parse(c.name) == c


def test_plan_slots_longest_remaining_first():
    rem = {"rand_s0": 16, "rand_s1": 16, "rand_s2": 16, "place_s0": 12, "place_s1": 12, "place_s2": 12}
    assert B.plan_slots(rem, 4) == ["rand_s0", "rand_s1", "rand_s2", "place_s0"]
    assert B.plan_slots({"a": 0, "b": 2, "c": 1}, 4) == ["b", "c"]
    # 下界 max(最長鏈, ⌈總段數 / 核數⌉) = max(16, 21) 達到
    assert B.project_runs(rem, 4) == 21
    assert B.project_runs({"a": 5, "b": 1}, 4) == 5
    assert B.project_runs({"a": 0}, 4) == 0


def test_project_runs_matches_lower_bound():
    """最長剩餘優先在單位工時鏈上達到下界 max(max r_i, ⌈Σ r_i / n⌉)（隨機案例）。"""
    rng = np.random.default_rng(0)
    for _ in range(200):
        r = {f"c{i}": int(x) for i, x in enumerate(rng.integers(0, 12, size=rng.integers(1, 8)))}
        n = int(rng.integers(1, 5))
        lb = max(max(r.values()), -(-sum(r.values()) // n))
        assert B.project_runs(r, n) == lb


def test_boundary_effects_windows_and_control():
    """段邊界統計 d＝後窗平均 − 前窗平均（t0 的評估屬前一段）；段內對照不跨邊界、前窗平均 < floor 者不計。"""
    ys = [0.0, 0.0, 0.2, 0.4, 0.5, 0.6,  # 段 0：10–60（t0 = 60）
          0.1, 0.3, 0.5, 0.7, 0.8, 0.9]  # 段 1：70–120
    curve = [{"timesteps": 10 * (i + 1), "success_rate": y} for i, y in enumerate(ys)]
    r = B.boundary_effects(curve, [60], w=2, floor=0.1)
    (b,) = r["boundaries"]
    assert b["before"] == [0.5, 0.6] and b["after"] == [0.1, 0.3] and b["after_dt"] == [10, 20]
    assert b["d"] == pytest.approx(0.2 - 0.55)
    assert b["recover_dt"] == 40  # 段 1 第一個 ≥ 0.55 的評估是 100（0.7）
    # 段 0 的位置 i = 1..3（前窗 [0,0] 低於 floor 不計）、段 1 的 i = 7..9
    exp = [np.mean(ys[i + 1:i + 3]) - np.mean(ys[i - 1:i + 1]) for i in (2, 3, 7, 8, 9)]
    assert r["control"] == pytest.approx(exp)
    assert b["pct"] == 0.0 and r["control_summary"]["n"] == 5
    # 對照不跨邊界：把邊界移除後跨邊界的位置也被計入
    assert B.boundary_effects(curve, [], w=2, floor=0.1)["control_summary"]["n"] == 8
    # 邊界後評估不足 w 次 → 不回報
    assert B.boundary_effects(curve[:7], [60])["boundaries"] == []
    # min_dt：後窗跳過離 t0 不足 min_dt 的評估
    (b2,) = B.boundary_effects(curve, [60], w=2, floor=0.1, min_dt=15)["boundaries"]
    assert b2["after"] == [0.3, 0.5] and b2["after_dt"] == [20, 30]
    assert b2["d"] == pytest.approx(0.4 - 0.55)


def test_scaling_pairs_mcnemar_and_pooling():
    """相鄰預算點配對：每鏈與合併的不一致對計數、成功率、逐鏈差；只比較兩點都有的鏈；長度不同報錯。"""
    from sixaxis.compare import mcnemar_exact

    prev = {"a": "1100", "b": "0000", "c": "1111"}
    now = {"a": "1010", "b": "0111"}  # c 尚未到新預算點
    r = B.scaling_pairs(prev, now)
    assert r["chains"] == ["a", "b"]
    assert (r["per_chain"]["a"]["n10"], r["per_chain"]["a"]["n01"]) == (1, 1)
    assert (r["per_chain"]["b"]["n10"], r["per_chain"]["b"]["n01"]) == (0, 3)
    assert r["per_chain"]["b"]["rate_prev"] == 0.0 and r["per_chain"]["b"]["rate_now"] == 0.75
    p = r["pooled"]
    assert (p["n10"], p["n01"], p["n"]) == (1, 4, 8)
    assert p["p"] == pytest.approx(mcnemar_exact([1, 1, 0, 0, 0, 0, 0, 0], [1, 0, 1, 0, 0, 1, 1, 1])["p"])
    assert r["diff"]["values"] == pytest.approx([0.0, 0.75])
    assert B.scaling_pairs({"a": "1"}, {"b": "1"})["pooled"] is None
    with pytest.raises(ValueError):
        B.scaling_pairs({"a": "10"}, {"a": "1"})


def _fake_chain(d, name: str, t: int, ckpt_t: int | None = None) -> None:
    """不訓練：寫一條鏈的紀錄、checkpoint（只含 actor 的小張量）與 best actor。"""
    import torch

    log = {"sessions": [{"t1": t, "wall_s": 3600.0}], "best": {"timesteps": t - 4000, "success_rate": 0.9},
           "curve": [{"timesteps": t - 4000, "success_rate": 0.9}]}
    (d / f"{name}_log.json").write_text(json.dumps(log))
    ck = {"actor": {"w": torch.full((2,), float(t))}, "num_timesteps": ckpt_t or t}
    torch.save(ck, d / f"{name}_ckpt.pt")
    torch.save({"w": torch.zeros(2)}, d / f"{name}_best.pt")


def test_save_eqold_equal_step_snapshot(tmp_path):
    """等步數對照快照：checkpoint 步數與舊模型訓練步數相差 ≤ 2 % 才存（last＝checkpoint actor、
    best＝目前 best）；已存在不覆寫；超出容許範圍不存；checkpoint 步數與紀錄不符報錯。
    舊模型步數取自 T207 紀錄。"""
    import torch

    assert B.old_steps("sac_place_demo_s1") == {"train_steps": 225_341, "best_steps": 200_000}
    assert B.old_steps("sac_place_demo_s0") == {"train_steps": 90_000, "best_steps": 60_000}
    assert B.old_steps("no_such_model") == {}
    old = {"model": "sac_place_demo_s1", "train_steps": 225_341, "best_steps": 200_000}
    _fake_chain(tmp_path, "place_s1", 224_000)
    m = B.save_eqold(tmp_path, "place_s1", old)
    w_last = lambda: float(torch.load(B.eqold_path(tmp_path, "place_s1", "last"), weights_only=True)["w"][0])  # noqa: E731
    assert (m["timesteps"], m["best_timesteps"], m["old_train_steps"], m["old_best_steps"]) == \
        (224_000, 220_000, 225_341, 200_000)
    assert m["last_evalset_success"] is None and m["best_evalset_success"] == 0.9
    assert set(torch.load(B.eqold_path(tmp_path, "place_s1", "last"), weights_only=True)) == {"w"}
    assert w_last() == 224_000.0
    assert float(torch.load(B.eqold_path(tmp_path, "place_s1", "best"), weights_only=True)["w"][0]) == 0.0
    _fake_chain(tmp_path, "place_s1", 336_000)  # 下一段覆寫 checkpoint：既有快照不變
    assert B.save_eqold(tmp_path, "place_s1", old) == m
    assert w_last() == 224_000.0
    _fake_chain(tmp_path, "place_s0", 224_000)  # 舊 s0 只訓練 90 000 步：不在容許範圍
    assert B.save_eqold(tmp_path, "place_s0", {**old, "train_steps": 90_000}) is None
    assert not B.eqold_path(tmp_path, "place_s0", "meta").exists()
    assert B.save_eqold(tmp_path, "place_s0", {**old, "train_steps": 229_000}) is None  # 差 5 000 > 4 580
    _fake_chain(tmp_path, "place_s2", 224_000, ckpt_t=112_000)
    with pytest.raises(RuntimeError):
        B.save_eqold(tmp_path, "place_s2", old)
    assert B.save_eqold_chain(B.Chain("place", 2), tmp_path) is None  # T207 沒有 place 的種子 2 舊模型


SMALL = dict(B1=150, R=200, mults=[1, 2], eval_freq=100, eval_seeds=[5000], demo_episodes=1)


@pytest.mark.slow
def test_session_chain_checkpoints_and_snapshots(tmp_path):
    """兩段（200 + 100 步）：步數接續、預算點快照、只存權重的 checkpoint、快照重現評估值、
    組態不同時拒絕接續。"""
    import torch

    from sixaxis.rltrain import evaluate

    r0 = B.run_session("place", 0, tmp_path, verbose=False, **SMALL)
    assert (r0["k"], r0["t0"], r0["t1"]) == (0, 0, 200)
    ck = torch.load(tmp_path / "place_s0_ckpt.pt", weights_only=True)
    assert set(ck) == {"actor", "critic", "log_ent_coef", "num_timesteps", "session"}
    assert ck["num_timesteps"] == 200
    assert (tmp_path / "place_s0_b1_last.pt").exists() and not (tmp_path / "place_s0_b2_last.pt").exists()
    with pytest.raises(ValueError):
        B.run_session("place", 0, tmp_path, verbose=False, **{**SMALL, "R": 100})
    r1 = B.run_session("place", 0, tmp_path, verbose=False, **SMALL)
    assert (r1["k"], r1["t0"], r1["t1"]) == (1, 200, 300)
    assert B.run_session("place", 0, tmp_path, verbose=False, **SMALL) == {"name": "place_s0", "done": True}

    log = json.loads((tmp_path / "place_s0_log.json").read_text())
    assert [c["timesteps"] for c in log["curve"]] == [100, 150, 200, 300]
    assert [s["sigma"] for s in log["sessions"]] == [0, 100]
    assert set(log["budgets"]) == {"1", "2"}
    assert log["budgets"]["1"]["timesteps"] == 150 and log["budgets"]["2"]["timesteps"] == 300
    # best≤B 為 B 以前評估最佳（字典序）
    for m, t in ((1, 150), (2, 300)):
        upto = [c for c in log["curve"] if c["timesteps"] <= t]
        want = max(upto, key=lambda c: (c["success_rate"], c["return_mean"]))
        assert log["budgets"][str(m)]["best"]["timesteps"] == want["timesteps"]
    # 快照讀回後在同一評估集得到相同評估值（確定性策略）
    env = B.make_env("place")
    for m in (1, 2):
        for kind in ("last", "best"):
            model = B.load_actor(B.snapshot_path(tmp_path, "place_s0", m, kind), "place", env=env)
            got = evaluate(model, env, [5000])["return_mean"]
            assert got == log["budgets"][str(m)][kind]["return_mean"]
    env.close()
    st = B.status(B.Chain("place", 0), tmp_path, **SMALL)
    got = (st["sessions_done"], st["remaining"], st["timesteps"], st["budgets_reached"])
    assert got == (2, 0, 300, [1, 2])


@pytest.mark.slow
def test_first_session_equals_rltrain_from_scratch(tmp_path):
    """第 0 段與 rltrain.train(demo_episodes) 從頭訓練逐位元相同（同種子、同超參數、同示範）。"""
    import torch

    from sixaxis.rltrain import load, train

    train(algo="sac", task="place", action_mode="place", total_timesteps=250, wall_budget_s=1e9,
          eval_freq=10_000, eval_seeds=[5000], seed=1, name="ref", models_dir=tmp_path / "a", demo_episodes=1)
    ref = load(tmp_path / "a" / "ref_last.zip", "sac")
    B.run_session("place", 1, tmp_path / "b", verbose=False, B1=250, R=250, mults=[1], eval_freq=10_000,
                  eval_seeds=[5000], demo_episodes=1)
    ck = torch.load(tmp_path / "b" / "place_s1_ckpt.pt", weights_only=True)
    for part in ("actor", "critic"):
        sd = getattr(ref.policy, part).state_dict()
        assert all(torch.equal(sd[k], ck[part][k]) for k in sd)
    assert torch.equal(ref.log_ent_coef.detach(), ck["log_ent_coef"])


@pytest.mark.slow
def test_resume_resets_target_and_optimizer(tmp_path):
    """第 1 段開始：權重＝上一段 checkpoint、critic_target＝critic、Adam 動差為空、回放緩衝只有示範。"""
    import torch

    B.run_session("place", 2, tmp_path, verbose=False, **{**SMALL, "R": 150})
    ck = torch.load(tmp_path / "place_s2_ckpt.pt", weights_only=True)
    env = B.make_env("place")
    model, _ = B._new_model("place", env, 102, {})
    B.load_weights(model, ck)
    tgt, cr = model.policy.critic_target.state_dict(), model.policy.critic.state_dict()
    assert all(torch.equal(tgt[k], cr[k]) and torch.equal(cr[k], ck["critic"][k]) for k in cr)
    assert all(torch.equal(model.policy.actor.state_dict()[k], ck["actor"][k]) for k in ck["actor"])
    assert not model.actor.optimizer.state and not model.critic.optimizer.state
    assert float(model.log_ent_coef) == float(ck["log_ent_coef"])
    env.close()


# ---- F008：跨段回放緩衝（協定 v3 存檔／v3r 重新收集） ----
def _toy_buffer(n_demo: int = 7, n: int = 60, obs_dim: int = 5, act_dim: int = 3, seed: int = 0):
    """SB3 ReplayBuffer：n_demo 筆示範＋n 筆線上轉移（回合長 4–9，結尾為終止或逾時，最後一回合未結束）。"""
    from gymnasium.spaces import Box
    from stable_baselines3.common.buffers import ReplayBuffer

    rng = np.random.default_rng(seed)
    rb = ReplayBuffer(200, Box(-np.inf, np.inf, (obs_dim,), np.float32), Box(-1, 1, (act_dim,), np.float32))
    o, left, trunc_next = rng.normal(size=obs_dim).astype(np.float32), 5, False
    for _ in range(n_demo + n):
        o2 = rng.normal(size=obs_dim).astype(np.float32)
        left -= 1
        end = left == 0
        rb.add(o[None], o2[None], rng.uniform(-1, 1, (1, act_dim)).astype(np.float32),
               np.array([rng.normal() * 5], np.float32), np.array([end]),
               [{"TimeLimit.truncated": bool(end and trunc_next)}])
        o = o2
        if end:
            o = rng.normal(size=obs_dim).astype(np.float32)
            left, trunc_next = int(rng.integers(4, 10)), not trunc_next
    return rb


TAIL_COLS = ("observations", "next_observations", "actions", "rewards", "dones", "timeouts")


@pytest.mark.parametrize("n", [1, 25, 60, 500])
def test_tail_pack_roundtrip(n):
    """存檔再讀回＝最近 n 筆線上轉移的 float16 值（next_obs 由下一筆還原或另存，逐元素相同）；示範不入檔；
    接在新緩衝的示範之後、原內容不動。"""
    rb, n_demo = _toy_buffer(), 7
    m = min(n, 60)  # 不足 n 筆時全存，不含示範
    data = B.pack_tail(rb, n, n_demo, {"name": "x", "num_timesteps": 60})
    tail = B.unpack_tail(data)
    assert tail["meta"] == {"name": "x", "num_timesteps": 60} and len(tail["observations"]) == m
    dst = _toy_buffer(n_demo, 0, seed=1)
    before = {k: getattr(dst, k)[:n_demo].copy() for k in TAIL_COLS}
    assert B.restore_tail(dst, tail) == m and dst.pos == n_demo + m
    for k in TAIL_COLS:
        want = getattr(rb, k)[rb.pos - m:rb.pos].astype(np.float16).astype(np.float32)
        assert np.array_equal(getattr(dst, k)[n_demo:n_demo + m], want), k
        assert np.array_equal(getattr(dst, k)[:n_demo], before[k]), k
    if m == 60:
        nt = rb.timeouts[n_demo:rb.pos].sum()
        assert 0 < nt < rb.dones[n_demo:rb.pos].sum() < 20  # 終止與逾時兩種結尾都涵蓋


def test_tail_pack_rejects_invalid():
    """float16 溢位、非有限值、沒有線上轉移、緩衝已繞回、容量不足都報錯，不寫出錯誤資料。"""
    rb = _toy_buffer()
    rb.rewards[20] = 1e5
    with pytest.raises(ValueError):
        B.pack_tail(rb, 60, 7)
    rb.rewards[20] = np.nan
    with pytest.raises(ValueError):
        B.pack_tail(rb, 60, 7)
    rb.rewards[20] = 0.0
    with pytest.raises(ValueError):
        B.pack_tail(rb, 10, rb.pos)
    tail = B.unpack_tail(B.pack_tail(rb, 60, 7))
    dst = _toy_buffer(100, 50)
    with pytest.raises(ValueError):
        B.restore_tail(dst, tail)
    assert dst.pos == 150
    rb.full = True
    with pytest.raises(ValueError):
        B.pack_tail(rb, 60, 7)


def test_refill_seeds_disjoint():
    """重新收集的回合種子：各（種子, 段）區間互不重疊，且與示範、暖機、評估、測試種子不重疊。"""
    starts = sorted(B.refill_seed0(s, k) for s in range(10) for k in range(16))
    assert min(np.diff(starts)) == 10_000  # 每段最多 10 000 回合（N = 100 000 約 700 回合）
    others = [20_000 + 1000 * 9 + 999, 30_000 + 1000 * 9 + 999, max(B.TEST_SEEDS), max(B.EVAL_SEEDS)]
    assert starts[0] > max(others)


def _grab_models(monkeypatch) -> list:
    """記下 run_session 建立的 SAC（檢查回放緩衝內容）。"""
    got, orig = [], B._new_model
    monkeypatch.setattr(B, "_new_model", lambda *a, **k: (lambda r: (got.append(r[0]), r)[1])(orig(*a, **k)))
    return got


def _same_ckpt(a, b) -> bool:
    import torch

    x, y = (torch.load(p, weights_only=True) for p in (a, b))
    return all(torch.equal(x[p][k], y[p][k]) for p in ("actor", "critic") for k in x[p]) and \
        torch.equal(x["log_ent_coef"], y["log_ent_coef"]) and x["num_timesteps"] == y["num_timesteps"]


V3 = dict(B1=100, R=100, mults=[1, 2], eval_freq=1000, eval_seeds=[5000], demo_episodes=1)


@pytest.mark.slow
def test_v1_unchanged_and_v3_restores_tail(tmp_path, monkeypatch):
    """v3 存檔：(1) `save_tail` 不影響訓練（兩段 v1 的 checkpoint、學習曲線逐位元相同，v1 紀錄不多出欄位）；
    (2) carry="tail" 的第 1 段緩衝＝示範｜上一段最近 N 筆（float16）｜本段線上轉移；
    (3) 存檔不是本段起點的資料時拒絕接續；
    (4) `snap_dir` 的 actor 快照同樣不影響訓練，段內者＝該次評估的策略，段末者＝checkpoint。"""
    got = _grab_models(monkeypatch)
    a, b = tmp_path / "a", tmp_path / "b"
    kw = dict(verbose=False, **{**V3, "B1": 50, "mults": [1, 2, 4]})  # 預算點 50 在段內
    B.run_session("place", 0, a, **kw)
    B.run_session("place", 0, b, save_tail=40, snap_dir=tmp_path / "snaps", **kw)
    src = got[1].replay_buffer
    assert _same_ckpt(a / "place_s0_ckpt.pt", b / "place_s0_ckpt.pt")
    assert not B.tail_path(a, "place_s0").exists() and B.tail_path(b, "place_s0").exists()
    c = tmp_path / "c"
    c.mkdir()
    for f in b.iterdir():
        (c / f.name).write_bytes(f.read_bytes())
    B.run_session("place", 0, a, **kw)
    B.run_session("place", 0, b, save_tail=40, snap_dir=tmp_path / "snaps", **kw)  # 仍為 v1（只存不接回）
    assert _same_ckpt(a / "place_s0_ckpt.pt", b / "place_s0_ckpt.pt")
    la, lb = (json.loads((d / "place_s0_log.json").read_text()) for d in (a, b))
    strip = lambda p: {k: v for k, v in p.items() if k not in ("wall_cum_s", "eval_s")}  # noqa: E731
    assert [strip(p) for p in la["curve"]] == [strip(p) for p in lb["curve"]]
    assert all(set(s) & {"protocol", "carry", "tail_saved"} == set() for s in la["sessions"])
    assert [s["tail_saved"]["n"] for s in lb["sessions"]] == [40, 40]

    import torch

    steps = sorted({p["timesteps"] for p in lb["curve"]} | {s["t1"] for s in lb["sessions"]})
    snaps = {t: B.snap_path(tmp_path / "snaps", "place_s0", t) for t in steps}
    assert steps == [50, 100, 200] and sorted((tmp_path / "snaps").iterdir()) == sorted(snaps.values())
    st = {t: torch.load(p, weights_only=True) for t, p in snaps.items()}
    end = torch.load(b / "place_s0_ckpt.pt", weights_only=True)["actor"]
    same = lambda x, y: all(torch.equal(x[k], y[k]) for k in y)  # noqa: E731
    assert same(st[steps[-1]], end) and not same(st[steps[0]], end)
    b1 = torch.load(B.snapshot_path(b, "place_s0", 1, "last"), weights_only=True)  # last@50
    assert same(st[50], b1)

    B.run_session("place", 0, c, carry="tail", **kw)
    rb = got[-1].replay_buffer
    nd = int(src.pos) - 100
    assert rb.pos == nd + 40 + 100 and got[2].replay_buffer.pos == nd + 100  # v3 多 40 筆；v1 只有示範＋本段
    for k in TAIL_COLS:
        assert np.array_equal(getattr(rb, k)[:nd], getattr(src, k)[:nd]), k  # 同一組示範
        want = getattr(src, k)[src.pos - 40:src.pos].astype(np.float16)
        assert np.array_equal(getattr(rb, k)[nd:nd + 40], want), k
    s = json.loads((c / "place_s0_log.json").read_text())["sessions"][1]
    assert (s["protocol"], s["carry"]["kind"], s["carry"]["transitions"]) == ("v3", "tail", 40)
    assert not _same_ckpt(a / "place_s0_ckpt.pt", c / "place_s0_ckpt.pt")

    B.run_session("place", 1, c, save_tail=40, **kw)
    B.tail_path(c, "place_s1").write_bytes(B.tail_path(b, "place_s0").read_bytes())
    with pytest.raises(RuntimeError):
        B.run_session("place", 1, c, carry="tail", **kw)
    with pytest.raises(ValueError):
        B.run_session("place", 1, c, carry="full", **kw)


@pytest.mark.slow
def test_v3r_refill_from_checkpoint_policy(tmp_path, monkeypatch):
    """重新收集：緩衝＝示範｜≥ N 筆（整回合）｜本段；不計入訓練步數；同設定重跑逐位元相同；第 0 段等同 v1；
    收集的動作來自 checkpoint 的隨機性策略（非決定性輸出、分量皆在 [−1, 1]）。"""
    got = _grab_models(monkeypatch)
    kw = dict(verbose=False, carry="refill", refill=120, **V3)
    a, b = tmp_path / "a", tmp_path / "b"
    B.run_session("place", 1, a, verbose=False, **V3)
    B.run_session("place", 1, b, **kw)
    assert _same_ckpt(a / "place_s1_ckpt.pt", b / "place_s1_ckpt.pt")  # 第 0 段沒有上一段
    assert json.loads((b / "place_s1_log.json").read_text())["sessions"][0]["carry"] is None
    for f in b.iterdir():
        (a / f.name).write_bytes(f.read_bytes())
    actor0 = B.load_actor(b / "place_s1_b1_last.pt", "place")
    r = B.run_session("place", 1, a, **kw)
    B.run_session("place", 1, b, **kw)
    assert (r["t0"], r["t1"]) == (100, 200) and _same_ckpt(a / "place_s1_ckpt.pt", b / "place_s1_ckpt.pt")
    s = json.loads((a / "place_s1_log.json").read_text())["sessions"][1]
    n = s["carry"]["transitions"]
    assert s["protocol"] == "v3r" and n >= 120 and s["t1"] == 200
    rb = got[-1].replay_buffer
    nd = int(rb.pos) - n - 100
    assert nd == s["demo"]["transitions"]
    act = rb.actions[nd:nd + n, 0]
    mu = np.stack([actor0.predict(o, deterministic=True)[0] for o in rb.observations[nd:nd + n, 0]])
    assert np.abs(act).max() <= 1.0 and 0.01 < np.abs(act - mu).mean()


@pytest.mark.model
def test_eval_actor_reproduces_t207a():
    """預算點評估管線＝T207a：舊 1× 模型只取 actor 權重經 `eval_actor` 評估，與 T207a JSON 的逐回合紀錄
    （成功、週期、精度、能耗、力矩使用率；牆鐘欄位除外）完全相同。RL 取放回合對 numpy 版本敏感（CLAUDE.md），
    T207a 為 numpy 2.4.6。"""
    from pathlib import Path

    if np.__version__ != "2.4.6":
        pytest.skip(f"T207a 報告為 numpy 2.4.6（目前 {np.__version__}）")
    ref = json.loads((Path(__file__).resolve().parents[1] / "docs/test-reports/data/2026-12-02_T207a.json")
                     .read_text())["results"]["randplace"]["sac_rand_demo_s2"]
    seeds = [1000, 1001, 1002, 1003]
    got = B.eval_actor(B.old_actor("randplace", 2), "randplace", seeds)
    want = {r["seed"]: r for r in ref}
    assert {want[s]["success"] for s in seeds} == {True, False}  # 成功與失敗回合都涵蓋
    for g in got:
        w = want[g["seed"]]
        assert {k: v for k, v in g.items() if k not in B.TIMING_KEYS} == \
               {k: v for k, v in w.items() if k not in B.TIMING_KEYS}


def test_report_old_protocol_comparability_and_paired_ci():
    """QA 2026-12-23：報告結論產生器（scripts/t602_write_md.py）——舊協定邊界的續訓前水準與本協定不重疊時，
    不得把續訓後的下降歸因於 Adam／目標網路重設；等步數對照只報區間、不宣稱「不劣於」。"""
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import t602_write_md as W

    old = {"rows": [{"before": [0.1, 0.3]}, {"before": [0.3, 0.46]}]}
    new = {"rows": [{"before": [0.2, 0.3]}, {"before": [0.7, 0.8]}, {"before": [0.6, 0.7]}]}
    hi = W.old_comparable(new, old)
    assert "0.20–0.38" in hi and "有 2 個邊界高於此範圍" in hi and "不能" in hi
    assert "不能" not in W.old_comparable({"rows": [{"before": [0.2, 0.3]}]}, old)
    assert "沒有邊界資料" in W.old_comparable({"rows": []}, None)
    v = {"chains": ["a", "b"], "pooled_mcnemar": {"n10": 104, "n01": 86, "p": 0.217}}
    ci = W.pooled_ci(v, {"chains": {n: {"best": {"n": 300}} for n in "ab"}})
    assert ci["diff"] == pytest.approx(-0.03) and ci["lo"] < -0.05 < ci["hi"]
    txt = W.main("2026-12-23_T602_r5", 5)
    assert "沒有本協定較差的證據" in txt and "**不劣於**" not in txt


def _f008b():
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import f008b_probe

    return f008b_probe


def test_demo_fraction_matches_buffer_sampling():
    """F008b 的示範比例公式：(1) 與逐步比例 n_d/(n_d + n + u) 的數值平均相符；
    (2) 前提（SB3 均勻抽樣）以實際緩衝檢查。"""
    from gymnasium.spaces import Box
    from stable_baselines3.common.buffers import ReplayBuffer

    f = _f008b().demo_fraction
    for n in (0, 40_000, 138_000):
        u = np.arange(20_000) + 0.5
        assert f(n, 20_000) == pytest.approx(np.mean(16_000 / (16_000 + n + u)), rel=1e-6)
    assert f(138_000, 20_000) < f(40_000, 20_000) < f(0, 20_000)
    box = Box(-1.0, 1.0, (1,), np.float32)
    rb = ReplayBuffer(1000, box, box, device="cpu", optimize_memory_usage=False)
    rb.observations[:] = (np.arange(1000) < 160)[:, None, None]  # 示範標記為 1，佔前 160 筆
    rb.pos = 560  # 示範 160＋線上 400
    np.random.seed(0)
    frac = float(np.mean([rb.sample(256).observations.numpy().mean() for _ in range(400)]))
    p = 160 / 560
    assert abs(frac - p) < 4 * np.sqrt(p * (1 - p) / (400 * 256))


def _decision_input(lo_start, d_v1, lo_40k, vs_full=0.0, vs_buf40k=0.0) -> dict:
    ch = ("rand_s0", "rand_s1", "rand_s2")
    P = {}
    for s in ("s500", "s550"):
        P[f"start->refill138k_{s}"] = {"pooled": {"lo": lo_start[s]}}
        P[f"v1_{s}->refill138k_{s}"] = {"per_chain": {c: {"diff": d_v1[s][i]} for i, c in enumerate(ch)}}
        P[f"refill40k_{s}->refill138k_{s}"] = {"pooled": {"lo": lo_40k[s]}}
    return {"chains": dict.fromkeys(ch), "margin": 0.10, "val": {"pairs": P},
            "mean": {"vs_full_s500": vs_full, "vs_buf40k_s500": vs_buf40k}}


def test_f008b_decision_rules():
    """F008b 事先訂定的判定：J1／J3 兩個 σ 都要成立、J2 逐鏈（兩個 σ 平均）、候選協定的各分支。"""
    decide = _f008b().decide
    two = lambda a, b: {"s500": a, "s550": b}  # noqa: E731
    good = two([0.3, 0.3, 0.1], [0.3, 0.3, 0.1])
    d = decide(_decision_input(two(-0.10, -0.05), good, two(0.01, 0.02)))
    assert (d["J1"], d["J2"], d["J3"], d["J4"], d["candidate"]) == (True, True, True, True, "v3r")
    d = decide(_decision_input(two(-0.05, -0.11), good, two(0.01, 0.02), vs_buf40k=0.05))
    assert not d["J1"] and d["candidate"] == "v3r"  # 未回到續訓前，但筆數有作用且優於存檔
    d = decide(_decision_input(two(-0.05, -0.11), good, two(0.01, 0.02), vs_buf40k=0.04))
    assert d["J3"] and d["candidate"] == "v3"  # 與存檔相差 < 0.05：取環境互動少者
    d = decide(_decision_input(two(-0.05, -0.11), good, two(0.01, 0.0), vs_buf40k=0.2))
    assert not d["J3"] and d["candidate"] == "v3"
    weak = two([0.3, 0.3, 0.0], [0.3, 0.3, 0.19])
    d = decide(_decision_input(two(0.0, 0.0), weak, two(0.1, 0.1), vs_full=-0.11))
    assert not d["J2"] and not d["J4"] and d["candidate"] == "v3"  # rand_s2 平均 0.095 < 0.10
    assert d["j2_chain"]["rand_s2"] == pytest.approx(0.095)


def test_f008b_report_data_consistent():
    """F008b JSON：判定可由驗證集逐情境成敗重算；引用的組別與 F008a JSON 相同。"""
    from pathlib import Path

    from sixaxis.compare import mcnemar_exact
    from sixaxis.stats import paired_diff_ci

    f = _f008b()
    M = json.loads(f.OUT.read_text())
    ref = json.loads((Path(f.OUT).with_name("2026-12-24_F008a.json")).read_text())
    V = M["val"]
    assert M["decision"] == json.loads(json.dumps(f.decide(M)))
    for c, r in V["rates"].items():
        for k in ("v1_s550", "refill40k_s500", "refill40k_s550"):
            assert r[k]["succ"] == ref["val"]["rates"][c][k]["succ"]
        assert all(len(x["succ"]) == 200 and x["k"] == x["succ"].count("1") for x in r.values())
    for name, p in V["pairs"].items():
        a, b = ("".join(V["rates"][c][r]["succ"] for c in V["rates"]) for r in name.split("->"))
        m = mcnemar_exact([x == "1" for x in a], [x == "1" for x in b])
        ci = paired_diff_ci(m["n10"], m["n01"], 600)
        assert (p["pooled"]["n10"], p["pooled"]["n01"]) == (m["n10"], m["n01"])
        assert all(p["pooled"][q] == pytest.approx(ci[q]) for q in ("diff", "lo", "hi"))
    for c, r in M["chains"].items():
        for k, run in r["runs"].items():
            n = run["refill"]["transitions"] if run["refill"] else 0
            assert (run["buffer_pos0"], run["n_steps"]) == (16_000 + n, 20_000)
            D = np.mean([e["success_rate"] for e in run["curve"]]) - ref["chains"][c]["before_mean"]
            assert r["D"][k] == pytest.approx(D)


def _scripts():
    import sys
    from pathlib import Path

    p = str(Path(__file__).resolve().parents[1] / "scripts")
    if p not in sys.path:
        sys.path.insert(0, p)


def test_train_jobs_tail_task_filter():
    """`t602_train.py --save-tail N --tail-task`：只有指定任務的鏈存轉移；省略＝全部；錯字報錯。"""
    _scripts()
    from t602_train import make_jobs

    names = ["rand_s0", "place_s2"]
    assert make_jobs(names, 40_000, "randplace") == [("rand_s0", 40_000), ("place_s2", 0)]
    assert make_jobs(names, 40_000) == [("rand_s0", 40_000), ("place_s2", 40_000)]
    assert make_jobs(names) == [("rand_s0", 0), ("place_s2", 0)]
    with pytest.raises(ValueError):
        make_jobs(names, 40_000, "rand")


def test_prediction_check_requires_exact_match():
    """QA 續訓分支的預測檢查：只比對共同的全域步數，成功率與平均回報都要完全相等；t0 以前與其他鏈不計。"""
    _scripts()
    from t602_report import prediction_check

    def cv(*pts):
        return [{"timesteps": t, "success_rate": s, "return_mean": r} for t, s, r in pts]

    qa = {"t0": 100, "chains": {"a": {"runs": {"v1": {"curve": [
        {"dt": dt, "success_rate": s, "return_mean": r} for dt, s, r in ((4, 0.1, 1.0), (10, 0.2, 2.0),
                                                                         (20, 0.3, 3.0))]}}}}}
    chains = {"a": {"curve": cv((100, 0.9, 9.0), (110, 0.2, 2.0), (120, 0.3, 3.0 + 1e-12))},
              "b": {"curve": cv((110, 0, 0))}}
    r = prediction_check(chains, qa)
    assert (r["n"], r["same"]) == (2, 1) and [x["t"] for x in r["rows"]] == [110, 120]
    assert prediction_check({}, qa)["n"] == 0


def test_seg_end_groups_and_pairs():
    """段末評估：checkpoint 未超過最高預算點者不列；同任務同步數的鏈合併，前一點＝同鏈最高預算點的 last@B。"""
    _scripts()
    import t602_report as R

    R207 = json.loads(R.T207A.read_text())["results"]
    rows = {"place_s0": R207["place"]["sac_place_demo_s1"], "place_s1": R207["place"]["scripted"]}

    def chain(t):
        return {"status": {"timesteps": t, "core_h": 1.0}, "budgets": {"1": {"timesteps": 158_000}}}

    M = {"chains": {"place_s0": chain(224_000), "place_s1": chain(224_000), "place_s2": chain(158_000),
                    "rand_s0": {"status": {"timesteps": 138_000, "core_h": 1.0}, "budgets": {}}}}
    assert R.seg_end_point(M["chains"]["place_s0"]) == (224_000, 1)
    assert R.seg_end_point(M["chains"]["place_s2"]) == R.seg_end_point(M["chains"]["rand_s0"]) == (0, 0)
    prev = R207["place"]["sac_place_demo_s1"]
    from sixaxis.compare import summarize

    last = {**summarize(prev), "succ": R._succ_str(prev), "timesteps": 158_000}
    E = {"tasks": {"place": {"points": {"1": {"chains": {n: {"last": last} for n in rows}}}}}}
    G = R.seg_end(M, {f"{n}_t224000_last": (r, True) for n, r in rows.items()}, R207, E)
    assert list(G) == ["place@224000"]
    g = G["place@224000"]
    assert list(g["chains"]) == ["place_s0", "place_s1"] and (g["prev_mult"], g["prev_t"]) == (1, 158_000)
    p0, p1 = g["vs_prev"]["per_chain"]["place_s0"], g["vs_prev"]["per_chain"]["place_s1"]
    assert (p0["n10"], p0["n01"], p0["p"]) == (0, 0, 1.0)  # 同一批回合
    assert (p1["n10"], p1["n01"]) == (0, 200 - summarize(prev)["k"])  # 腳本 200/200
    assert g["vs_prev"]["pooled"]["n"] == 400 and g["metric_diff"]["success_rate"]["n_seeds"] == 2


def test_seg_points_with_previous_round_checkpoints():
    """前一輪的 checkpoint 併入同步數的段末組：m 取該步數以前的最高預算點（目前可能已過更高的預算點）；
    剛好在預算點上者不列；縮放曲線依步數合併預算點與段末點，離段邊界步數由段界計算。"""
    _scripts()
    import t602_report as R

    from sixaxis.compare import summarize

    R207 = json.loads(R.T207A.read_text())["results"]
    bud = {"1": {"timesteps": 158_000}, "2": {"timesteps": 316_000}}
    M = {"chains": {"place_s0": {"status": {"timesteps": 448_000, "core_h": 2.0}, "budgets": bud},
                    "place_s2": {"status": {"timesteps": 336_000, "core_h": 1.0}, "budgets": bud},
                    "rand_s0": {"status": {"timesteps": 1_104_000, "core_h": 6.0},
                                "budgets": {"2": {"timesteps": 552_000}, "4": {"timesteps": 1_104_000}}}},
         "prev_ckpt": {"rev": "abc", "chains": {"place_s0": {"timesteps": 336_000, "core_h": 1.5},
                                                "rand_s0": {"timesteps": 966_000, "core_h": 5.0}}}}
    # rand_s0 的 1 104 000 步＝4× 預算點，不列
    got = [(x["chain"], x["t"], x["m"], x["rev"]) for x in R.seg_points(M)]
    assert got == [("place_s0", 336_000, 2, "abc"), ("place_s0", 448_000, 2, None),
                   ("place_s2", 336_000, 2, None), ("rand_s0", 966_000, 2, "abc")]
    assert R.prev_ckpt_dir("abc").parent == R.EVAL_DIR  # data/t602_eval/ 不入庫

    a = {**summarize(R207["place"]["scripted"]), "succ": "1" * 200}
    seg = {"task": "place", "t": 336_000, "chains": {"place_s2": {**a, "core_h": 1.0}}}
    sb = [[0, 112_000], [112_000, 224_000], [224_000, 336_000]]
    M2 = {"protocol": {"place": {"B1": 158_000, "session_bounds": sb}},
          "budget_eval": {"seg_end": {"place@336000": seg}, "tasks": {"place": {"points": {
              "1": {"chains": {"place_s0": {"core_h": 0.9, "last": {**a, "timesteps": 158_000}}}}}}}}}
    c = R.scaling_curve(M2, "2026-12-27_T602_r8")["place"]
    assert [(r["t"], r["dt"], r["src"]) for r in c] == [
        (158_000, 46_000, "2026-12-27_T602_r8"), (224_000, 112_000, "2026-12-25_T602_r6"),
        (336_000, 112_000, "2026-12-27_T602_r8")]
    r6 = json.loads((R.DATA / "2026-12-25_T602_r6.json").read_text())["budget_eval"]["seg_end"]
    r6 = r6["place@224000"]
    assert c[1]["group"]["success_rate"]["mean"] == pytest.approx(r6["group"]["success_rate"]["mean"])


def test_report_text_seed_names_and_f008_gate():
    """報告文字：F008 的協定說明只出現在 2026-12-25 起的報告（舊報告重新產生不變）；第 5 輪報告逐字可重現。"""
    _scripts()
    from pathlib import Path

    import t602_write_md as W

    assert W.f008_text("2026-12-23_T602_r5") == "" and "F008c" in W.f008_text("2026-12-25_T602_r6")
    assert "由 Dof 決定" in W.f008_text("2026-12-27_T602_r8")
    assert "由 Dof 決定" not in W.f008_text("2026-12-25_T602_r6")
    rep = Path(__file__).resolve().parents[1] / "docs" / "test-reports" / "2026-12-23_T602_r5.md"
    assert W.main("2026-12-23_T602_r5", 5) == rep.read_text()


def _check_seg_end(E: dict, n_chains: dict[str, int]) -> None:
    """段末評估各組：鏈數、逐鏈成功數、合併 McNemar 與合併差可由逐情境成敗重算。"""
    from sixaxis.compare import mcnemar_exact

    assert {k: len(g["chains"]) for k, g in E["seg_end"].items()} == n_chains
    for g in E["seg_end"].values():
        prev = E["tasks"][g["task"]]["points"][str(g["prev_mult"])]["chains"]
        a = "".join(prev[n]["last"]["succ"] for n in g["chains"])
        b = "".join(r["succ"] for r in g["chains"].values())
        assert len(a) == len(b) == 200 * len(g["chains"])
        assert all(r["k"] == r["succ"].count("1") for r in g["chains"].values())
        m = mcnemar_exact([x == "1" for x in a], [x == "1" for x in b])
        pl = g["vs_prev"]["pooled"]
        assert (pl["n10"], pl["n01"], pl["p"]) == (m["n10"], m["n01"], m["p"])
        assert pl["rate_now"] - pl["rate_prev"] == pytest.approx((m["n01"] - m["n10"]) / len(a))


def test_round8_report_data_consistent():
    """第 8 輪 JSON：主要比較（place 1× → 2× 的 last@B）與段末評估可由逐情境成敗重算；前一輪 checkpoint
    取自 git；縮放曲線的點與來源相同、第 6 輪的段末點與當輪 JSON 相同；報告可由 JSON 逐字重建。"""
    _scripts()
    from pathlib import Path

    import t602_write_md as W

    from sixaxis.compare import mcnemar_exact

    tag = "2026-12-27_T602_r8"
    M = json.loads((W.DATA / f"{tag}.json").read_text())
    E = M["budget_eval"]
    _check_seg_end(E, {"randplace@966000": 3, "place@336000": 3, "place@448000": 2})
    P = E["tasks"]["place"]["points"]
    assert list(P["2"]["chains"]) == list(P["1"]["chains"]) == ["place_s0", "place_s1", "place_s2"]
    a, b = ("".join(P[m]["chains"][n]["last"]["succ"] for n in P[m]["chains"]) for m in ("1", "2"))
    m = mcnemar_exact([x == "1" for x in a], [x == "1" for x in b])
    pl = P["2"]["vs_prev"]["last"]["pooled"]
    assert (pl["n"], pl["n10"], pl["n01"], pl["p"]) == (600, m["n10"], m["n01"], m["p"])
    back = {n: g["chains"][n]["ckpt_rev"] for g in E["seg_end"].values() for n in g["chains"]
            if "ckpt_rev" in g["chains"][n]}
    assert set(back) == set(M["prev_ckpt"]["chains"]) == {"rand_s0", "place_s0", "place_s1"}
    S = M["scaling"]
    assert [r["t"] for r in S["place"]] == [158_000, 224_000, 316_000, 336_000, 448_000]
    assert [r["t"] for r in S["randplace"]] == [276_000, 552_000, 828_000, 966_000, 1_104_000]
    r6 = json.loads((W.DATA / "2026-12-25_T602_r6.json").read_text())["budget_eval"]["seg_end"]
    for task, t in (("place", 224_000), ("randplace", 828_000)):
        row = next(r for r in S[task] if r["t"] == t)
        assert {n: c["k"] for n, c in row["chains"].items()} == {n: c["k"] for n, c in
                                                                r6[f"{task}@{t}"]["chains"].items()}
    assert W.main(tag, 8) == (Path(W.REP) / f"{tag}.md").read_text()


def test_round6_report_data_consistent():
    """第 6 輪 JSON：段末評估的配對與合併可由逐情境成敗重算；預測檢查全部相同；報告可由 JSON 逐字重建。"""
    _scripts()
    from pathlib import Path

    import t602_write_md as W

    tag = "2026-12-25_T602_r6"
    M = json.loads((W.DATA / f"{tag}.json").read_text())
    E = M["budget_eval"]
    _check_seg_end(E, {"randplace@828000": 3, "place@224000": 3})
    # place_s1 的段末 checkpoint 與等步數對照快照是同一個 actor
    seg = E["seg_end"]["place@224000"]["chains"]["place_s1"]["succ"]
    assert seg == E["equal_step"]["place_s1"]["last"]["succ"]
    assert M["prediction_check"]["same"] == M["prediction_check"]["n"] == 6
    assert W.main(tag, 6) == (Path(W.REP) / f"{tag}.md").read_text()


# ---- F008c：v3 與 v1 的整段比較 ----
def _f008c():
    _scripts()
    import f008c_segment

    return f008c_segment


def _val(v1: dict, v3: dict, end=(0.7, 0.7), start=0.7) -> dict:
    """合成驗證集資料：各鏈段內每個時間點的成功率（成功者為前 k 個情境，故兩組成敗巢狀）。"""
    F = _f008c()

    def s(p):
        return {"succ": "".join("01"[i < round(200 * p)] for i in range(200))}

    def grp(d, e):
        return {c: {**{str(t): s(p) for t in F.POINTS}, str(F.T1): s(e)} for c, p in d.items()}

    return {"start": {c: {str(F.T0): s(start)} for c in v3}, "v1": grp(v1, end[0]), "v3": grp(v3, end[1])}


def test_f008c_decision_rules():
    """事先訂定的判定：W1（3 鏈平均 ≥ +0.05、每條鏈 > 0、情境群集區間下界 > 0）且 W3（段末下界 ≥ −0.10）
    才建議 v3；v1 未齊全時不判定。"""
    F = _f008c()
    C = F.CHAINS
    v1 = dict.fromkeys(C, 0.50)

    def dec(v3, **kw):
        return F.decide(F.compare(_val(v1, dict(zip(C, v3, strict=True)), **kw)))

    d = dec((0.60, 0.56, 0.58))
    assert d["W1"] and d["W3"] and d["recommend"] == "v3"
    d = dec((0.75, 0.56, 0.495))  # 平均夠高但一條鏈變差
    assert d["W1_parts"]["mean"] and not d["W1_parts"]["all_chains"] and d["recommend"] == "v1"
    d = dec((0.54, 0.54, 0.54))  # 一致但幅度不足
    assert d["W1_parts"] == {"mean": False, "all_chains": True, "ci": True} and d["recommend"] == "v1"
    d = dec((0.60, 0.60, 0.60), end=(0.80, 0.70))  # 段末較差
    assert d["W1"] and not d["W3"] and d["recommend"] == "v1"
    x = _val({C[0]: 0.5}, dict.fromkeys(C, 0.6))
    d = F.decide(F.compare(x))
    assert d["pending"] and d["missing_v1"] == list(C[1:]) and "recommend" not in d
    c = F.compare(x)
    assert c["chains_both"] == [C[0]] and np.isclose(c["segment"]["per_chain"][C[0]]["diff"], 0.1)
    dip = {g: c["dip"][g]["pooled"]["diff"] for g in ("v3", "v1")}
    assert np.isclose(dip["v3"], -0.1) and np.isclose(dip["v1"], -0.2)


def test_f008c_null_margin_from_logs():
    """門檻 0.05 的依據（檔頭 0.033／0.027）可由第六輪結束時的紀錄重算。"""
    F = _f008c()
    logs = {}
    for c in F.CHAINS:
        L = json.loads((B.T602_DIR / f"{c}_log.json").read_text())
        logs[c] = {"curve": [e for e in L["curve"] if e["timesteps"] <= F.T0]}
    n = F.null_margin(logs)
    assert round(n["sd_within"], 3) == 0.033 and round(n["se_diff"], 3) == 0.027


def test_f008c1_report_data_consistent():
    """F008c1 JSON：比較與判定可由逐情境成敗重算；v3 與 v1 的第 6 段起訖、續訓種子相同，只差接回的轉移；
    v1 未齊全 → 不判定。併入先前執行時，起點策略的逐情境成敗不同須報錯。"""
    F = _f008c()
    M = json.loads((F.DATA / f"{F.TAG}.json").read_text())
    C = F.compare(M["val"])
    assert json.loads(json.dumps(C)) == M["compare"] and F.decide(C) == M["decision"]
    assert M["decision"] == {"pending": True, "missing_v1": ["rand_s1", "rand_s2"]}
    for g, x in M["val"].items():
        for r in x.values():
            assert all(len(e["succ"]) == 200 and e["succ"].count("1") / 200 == e["rate"] for e in r.values())
            assert set(r) == ({str(F.T0)} if g == "start" else {str(t) for t in (*F.POINTS, F.T1)})
    a, b = (M["train"][g]["rand_s0"]["session"] for g in ("v3", "v1"))
    assert all(a[k] == b[k] for k in ("k", "sigma", "t0", "t1", "numpy", "torch", "sb3"))
    assert (a["t0"], a["t1"], a["sigma"]) == (F.T0, F.T1, 600) and b["carry"] is b["protocol"] is None
    assert all(r["session"]["carry"]["transitions"] == B.TAIL_N for r in M["train"]["v3"].values())
    val, train = {"start": {"rand_s0": dict(M["val"]["start"]["rand_s0"])}}, {"v3": {}, "v1": {}}
    F.merge(val, train, M)
    assert json.loads(json.dumps(F.compare(val))) == M["compare"] and train == M["train"]
    bad = {"start": {"rand_s0": {str(F.T0): {**M["val"]["start"]["rand_s0"][str(F.T0)], "succ": "0" * 200}}}}
    with pytest.raises(RuntimeError):
        F.merge(bad, {}, M)


def test_f008c2_report_data_consistent():
    """F008c2 JSON：三條鏈齊全；比較與判定可由逐情境成敗重算、門檻未改；與 F008c1 重疊的資料相同；
    每條鏈的 v3 與 v1 起訖、續訓種子、套件版本相同，只差接回的轉移；報告可由 JSON 逐字重建。"""
    F = _f008c()
    import f008c2_write_md as W2

    tag = "2026-12-26_F008c2"
    M, M1 = (json.loads((F.DATA / f"{t}.json").read_text()) for t in (tag, F.TAG))
    C = F.compare(M["val"])
    assert C["chains_both"] == list(F.CHAINS)
    assert json.loads(json.dumps(C)) == M["compare"] and F.decide(C) == M["decision"]
    assert M["gate"] == M1["gate"] == F.GATE == {"W1_mean": 0.05, "W3_lo": -0.10}
    for g, x in M1["val"].items():
        for c, r in x.items():
            assert {t: e["succ"] for t, e in r.items()} == {t: M["val"][g][c][t]["succ"] for t in r}
    for c in F.CHAINS:
        a, b = (M["train"][g][c]["session"] for g in ("v3", "v1"))
        assert all(a[k] == b[k] for k in ("k", "sigma", "t0", "t1", "numpy", "torch", "sb3"))
        assert (a["t0"], a["t1"]) == (F.T0, F.T1) and b["carry"] is None
        assert a["carry"]["transitions"] == B.TAIL_N
    md = (F.DATA.parent / f"{tag}.md").read_text()
    tests = md.split("全套：")[1].split("，`ruff check .`")[0]
    assert W2.main(tag, tests) == md


# ---- F009：place 段邊界的協定比較（v3 vs v1） ----
def _f009():
    _scripts()
    import f009_segment

    return f009_segment


def test_f009_design_and_decision():
    """時間點以離段起點的步數對齊（各鏈起點不同）；雜訊依據（檔頭 0.038／0.031、0.056／0.046）可由紀錄重算；
    兩組齊全才判定，P2 為 8× 預算點的段內位置。"""
    S = _f009()
    dt = {c: [S.AT[c][p] - S.BOUNDS[c][0] for p in S.POINTS] for c in S.CHAINS}
    assert dt == {c: [a + 20_000 * i for i in range(5)]
                  for c, a in zip(S.CHAINS, (12_000, 12_000, 14_000), strict=True)}
    for c in S.CHAINS:  # 每個時間點都是段內評估點（有快照）
        assert all(S.AT[c][p] % 10_000 == 0 and S.AT[c][p] < S.BOUNDS[c][1] for p in S.POINTS)
    cfg = B.config("place")
    b8 = B.budget_points(cfg)[-1]
    t0 = next(a for a, b in B.session_bounds(cfg) if a < b8 <= b)
    assert b8 - t0 == 32_000 == S.AT["place_s0"][S.P8X] - S.BOUNDS["place_s0"][0]

    logs = {c: json.loads((B.T602_DIR / f"{c}_log.json").read_text()) for c in ("place_s0", "place_s1")}
    n = S.null_margin(logs)  # 只用第 2、3 段，之後新增的段不影響
    r = {k: (round(e["sd_within"], 3), round(e["se_diff"], 3)) for k, e in n.items()}
    assert r == {"5pt": (0.038, 0.031), "10pt": (0.056, 0.046)}

    def val(v1: dict, v3: dict) -> dict:
        def s(p):
            return {"succ": "".join("01"[i < round(200 * p)] for i in range(200)), "rate": p}

        def grp(d):
            return {c: {**dict.fromkeys(S.POINTS, s(p)), S.END: s(0.9)} for c, p in d.items()}

        return {"start": {c: {S.START: s(0.9)} for c in v3}, "v1": grp(v1), "v3": grp(v3)}

    v3 = dict.fromkeys(S.CHAINS, 0.85)
    C = S.compare(val({"place_s2": 0.70}, v3))
    assert S.decide(C) == {"pending": True, "missing_v1": ["place_s0", "place_s1"]}
    assert np.isclose(C["at_8x"]["per_chain"]["place_s2"], 0.15) and C["at_8x"]["pooled"]["n01"] == 30
    assert np.isclose(C["dip"]["v3"]["pooled"]["diff"], -0.05)
    assert np.isclose(C["dip"]["v1"]["pooled"]["diff"], -0.20)
    d = S.decide(S.compare(val(dict.fromkeys(S.CHAINS, 0.75), v3)))
    assert d["W1"] and d["W3"] and d["recommend"] == "v3"
    d = S.decide(S.compare(val(dict.fromkeys(S.CHAINS, 0.82), v3)))  # 一致但幅度不足
    assert not d["W1"] and d["recommend"] == "v1"


def test_f009a_report_data_consistent():
    """F009a JSON：比較與判定可由逐情境成敗重算；v3 與 v1 的起訖、續訓種子、套件版本相同，只差接回的轉移；
    v1 未齊全 → 不判定；報告可由 JSON 逐字重建。"""
    S = _f009()
    import f009_write_md as W

    M = json.loads((S.DATA / f"{S.TAG}.json").read_text())
    C = S.compare(M["val"])
    assert json.loads(json.dumps(C)) == M["compare"] and S.decide(C) == M["decision"]
    assert M["decision"] == {"pending": True, "missing_v1": ["place_s0", "place_s1"]}
    assert M["gate"] == S.GATE == {"W1_mean": 0.05, "W3_lo": -0.10} and M["at"] == S.AT
    for g, x in M["val"].items():
        for r in x.values():
            assert all(len(e["succ"]) == 200 and e["succ"].count("1") / 200 == e["rate"] for e in r.values())
            assert tuple(r) == ((S.START,) if g == "start" else (*S.POINTS, S.END))
    for c, r in M["train"]["v3"].items():
        s = r["session"]
        assert (s["t0"], s["t1"]) == S.BOUNDS[c] and s["sigma"] == int(c[-1]) + 100 * S.SESSION[c]
        assert s["carry"]["transitions"] == B.TAIL_N and s["protocol"] == "v3"
    a, b = (M["train"][g]["place_s2"]["session"] for g in ("v3", "v1"))
    assert all(a[k] == b[k] for k in ("k", "sigma", "t0", "t1", "numpy", "torch", "sb3"))
    assert b["carry"] is b["protocol"] is None
    md = (S.DATA.parent / f"{S.TAG}.md").read_text()
    tests = md.split("全套：")[1].split("，`ruff check .`")[0]
    assert W.main(S.TAG, tests) == md


def test_f009b_advice_covers_both_outcomes():
    """判定報告的文字分支在評估前寫好：以合成的成敗檢查 v3 較高／幅度不足兩種結果的建議與 8× 位置的敘述。"""
    S = _f009()
    import f009b_write_md as W

    M = json.loads((S.DATA / f"{S.TAG}.json").read_text())

    def made(a: float, p2: float) -> dict:
        def s(p):
            succ = "".join("01"[i < round(200 * p)] for i in range(200))
            return {**M["val"]["v1"]["place_s2"][S.END], "succ": succ, "rate": p}

        v1 = {c: {**dict.fromkeys(S.POINTS, s(a)), S.P8X: s(p2), S.END: s(0.9)} for c in S.CHAINS}
        v3 = {c: {**dict.fromkeys(S.POINTS, s(0.85)), S.END: s(0.9)} for c in S.CHAINS}
        val = {"start": {c: {S.START: s(0.9)} for c in S.CHAINS}, "v1": v1, "v3": v3}
        C = S.compare(val)
        return {**M, "val": val, "compare": C, "decision": S.decide(C)}

    up = made(0.70, 0.70)
    assert "建議 T602 的 place 改用 v3" in W.advice(up)[0] and "需要 Dof 決定" in W.advice(up)[1]
    assert "與「v1 會低估 8×」的動機一致" in W.p2_text(up) and "都沒有重複" in W.p2_text(up)
    m = W.margin(up)  # 每鏈 5 × 0.15 → 平均 +0.15；段末併入 6 點平均為 +0.125
    assert (m["weak_eps"], m["mean_eps"]) == (150, 300) and np.isclose(m["six_mean"], 0.125)
    assert not W.is_thin(up) and np.isclose(W.p2_vs_start(up)["v1"]["diff"], -0.20)
    flat = made(0.84, 0.95)
    assert not flat["decision"]["W1"] and "W1 不成立" in W.advice(flat)[0] and "維持 v1" in W.advice(flat)[0]
    assert "兩條新鏈都重複這個方向" in W.p2_text(flat) and "動機相反" in W.p2_text(flat)


def test_f009b_report_data_consistent():
    """F009b JSON：三條鏈齊全；比較與判定可由逐情境成敗重算、門檻未改；與 F009a 重疊的資料相同；
    每條鏈的 v3 與 v1 起訖、續訓種子、套件版本相同，只差接回的轉移；報告可由 JSON 逐字重建。"""
    S = _f009()
    import f009b_write_md as W

    tag = "2026-12-28_F009b"
    M, M1 = (json.loads((S.DATA / f"{t}.json").read_text()) for t in (tag, S.TAG))
    C = S.compare(M["val"])
    assert C["chains_both"] == list(S.CHAINS)
    assert json.loads(json.dumps(C)) == M["compare"] and S.decide(C) == M["decision"]
    assert not M["decision"]["pending"]
    assert M["gate"] == M1["gate"] == S.GATE == {"W1_mean": 0.05, "W3_lo": -0.10}
    assert M["at"] == M1["at"] == S.AT
    for g, x in M["val"].items():
        for c, r in x.items():
            assert all(len(e["succ"]) == 200 and e["succ"].count("1") / 200 == e["rate"] for e in r.values())
            assert tuple(r) == ((S.START,) if g == "start" else (*S.POINTS, S.END))
            if c in M1["val"].get(g, {}):
                assert {p: e["succ"] for p, e in r.items()} == {p: M1["val"][g][c][p]["succ"] for p in r}
    for c in S.CHAINS:
        a, b = (M["train"][g][c]["session"] for g in ("v3", "v1"))
        assert all(a[k] == b[k] for k in ("k", "sigma", "t0", "t1", "numpy", "torch", "sb3"))
        assert (a["t0"], a["t1"]) == S.BOUNDS[c] and b["carry"] is b["protocol"] is None
        assert a["carry"]["transitions"] == B.TAIL_N
    md = (S.DATA.parent / f"{tag}.md").read_text()
    tests = md.split("全套：")[1].split("，`ruff check .`")[0]
    assert W.main(tag, tests) == md
    m = W.margin(M)  # 判定的餘裕（報告 §5.3）：place_s0 只差 1 次成功；去掉 place_s2 或併入段末即低於門檻
    assert (m["weak"], m["weak_eps"], m["mean_eps"]) == ("place_s0", 1, 26) and W.is_thin(M)
    assert m["loo"]["place_s2"] < 0.05 and m["six_mean"] < 0.05 and m["six"]["place_s0"] < 0
