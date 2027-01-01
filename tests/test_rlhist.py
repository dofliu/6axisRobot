"""T603：估測時效與動作歷史——觀測定義、權重擴充、起始權重。"""

import numpy as np
import pytest

from sixaxis import budget as B
from sixaxis import drivetrain as DT
from sixaxis import rlhist as H
from sixaxis.perception import PerceptRandPlaceEnv

SCRIPT = np.random.default_rng(3).uniform(-1, 1, (40, 5)) * [0.5, 0.5, 0.5, 0.5, 1.0]


def _roll(env, acts, seed=1003):
    obs = [env.reset(seed=seed)[0]]
    r = []
    for a in acts:
        o, rew, term, trunc, _ = env.step(a)
        obs.append(o)
        r.append(rew)
        if term or trunc:
            break
    return np.array(obs), np.array(r)


def test_base_part_is_unchanged():
    """前 42 維與獎勵跟 T302b 的環境逐位元相同；兩種觀測都關掉時，整個觀測相同。"""
    ref, full, off = PerceptRandPlaceEnv(**DT.TRAIN_KW), H.HistPerceptPlaceEnv(**DT.TRAIN_KW), \
        H.HistPerceptPlaceEnv(use_age=False, k_act=0, **DT.TRAIN_KW)
    try:
        (o0, r0), (o1, r1), (o2, r2) = (_roll(e, SCRIPT) for e in (ref, full, off))
        assert len(o0) > 10 and o1.shape[1] == H.n_obs() == 63 and full.observation_space.shape == (63,)
        assert np.array_equal(o0, o1[:, :42]) and np.array_equal(r0, r1)
        assert np.array_equal(o0, o2) and np.array_equal(r0, r2) and off.observation_space.shape == (42,)
        # 動作歷史：第 t 個觀測的第 j 組＝第 t−j 個動作，回合開始前為 0
        for t in range(len(o1)):
            for j in range(H.K_ACT):
                want = SCRIPT[t - 1 - j] if t - 1 - j >= 0 else np.zeros(5)
                assert np.allclose(o1[t, 43 + 5 * j:48 + 5 * j], want, atol=1e-6)
        o3, _ = _roll(full, SCRIPT)  # 同一個環境重新開始：歷史與時效已清空
        assert np.array_equal(o1, o3)
    finally:
        for e in (ref, full, off):
            e.close()


def test_age_definition():
    """無遮擋、未夾持：10 Hz 取像＋延遲 1 步 → 時效在 0.05 與 0.10 s 交替；直接取真值的條件為 0。
    從不採用任何影像時，由拍攝時刻起每步增加 0.05 s。"""
    still = np.zeros((12, 5)) - [0, 0, 0, 0, 1.0]
    for cond, want in (("noocc", [0.0] + [0.05, 0.10] * 6), ("clean", [0.0] * 13), ("gt", [0.0] * 13)):
        env = H.make_cond(cond, DT.TRAIN_KW)
        try:
            o, _ = _roll(env, still)
            assert np.allclose(env.ages, want)
            assert np.allclose(o[:, 42], np.array(want) / H.AGE_MAX, atol=1e-6)
        finally:
            env.close()
    env = H.make_cond("model0", DT.TRAIN_KW)
    try:
        cam = env.hook.cam
        cam.occluded = lambda *a: True  # 預拍之後全程被擋住
        _roll(env, np.repeat(still, 4, axis=0))
        assert np.allclose(env.ages, 0.05 * np.arange(len(env.ages))) and env.ages[-1] > H.AGE_MAX
        assert env.extra()[0] == 1.0  # 截在上限
        env.hook.est.k_seen = None
        assert env.age() == float("inf")
    finally:
        env.close()


def test_shadow_age():
    """clean_age：前 42 維與 clean 逐位元相同，時效與誤差模型相機（model0）相同；影子估測器不影響回合。"""
    out = {}
    for c in ("clean", "clean_age", "model0"):
        env = H.make_cond(c, DT.TRAIN_KW)
        try:
            o, r = [env.reset(seed=1003)[0]], []
            for _ in range(30):  # 移到物件上方 6 cm，手臂會擋住相機
                v = 10 * (env.last["po"] + [0, 0, 0.06] - env.last["p"])
                x = env.step([*np.clip(v, -1, 1), 0, -1])
                o.append(x[0])
                r.append(x[1])
            out[c] = (np.array(o), np.array(r), list(env.ages))
        finally:
            env.close()
    a, b, m = out["clean"], out["clean_age"], out["model0"]
    assert np.array_equal(a[0][:, :42], b[0][:, :42]) and np.array_equal(a[1], b[1])
    assert b[2] == m[2] and max(b[2]) > 0.3 and not any(a[2])
    with pytest.raises(ValueError):
        H.HistPerceptPlaceEnv(shadow_age=True)


def _ckpt(n=42):
    env = B.make_env("histplace", {"use_age": n > 42, "k_act": 4 if n > 42 else 0})
    model, _ = B._new_model("histplace", env, 0, {}, buffer_size=1)
    env.close()
    sd = {k: B._clone(getattr(model.policy, k).state_dict()) for k in ("actor", "critic")}
    return model, {**sd, "log_ent_coef": model.log_ent_coef.detach().clone()}


def test_expand_weights_keeps_the_function():
    """擴充後的 actor／critic 對任何新增觀測值都輸出與原網路相同；新輸入的權重為 0、但梯度不為 0。"""
    import torch

    old, ck = _ckpt(42)
    new, _ = _ckpt(63)
    B.load_weights(new, H.expand_weights(ck, 63))
    rng = np.random.default_rng(0)
    o, x = (torch.tensor(rng.normal(size=(64, n)), dtype=torch.float32) for n in (42, 21))
    a = torch.tensor(rng.uniform(-1, 1, (64, 5)), dtype=torch.float32)
    ox = torch.cat([o, 5 * x], dim=1)
    with torch.no_grad():
        p, q = old.policy, new.policy
        assert torch.allclose(p.actor(o, deterministic=True), q.actor(ox, deterministic=True), atol=1e-5)
        for f in ("critic", "critic_target"):
            for q0, q1 in zip(getattr(p, f)(o, a), getattr(q, f)(ox, a), strict=True):
                assert torch.allclose(q0, q1, atol=1e-5)
    W = new.policy.actor.latent_pi[0].weight
    new.policy.actor(ox, deterministic=True).sum().backward()
    assert torch.all(W[:, 42:] == 0) and torch.any(W.grad[:, 42:] != 0)
    with pytest.raises(ValueError):
        H.expand_weights(H.expand_weights(ck, 63), 70)  # 已經擴充過的權重不能當成 42 維再擴充


def test_hist_policy_blank():
    seen = []

    class P:
        def reset(self):
            pass

        def __call__(self, o):
            seen.append(o.copy())
            return o

    obs = np.arange(1, 64, dtype=np.float32)
    for n, blank in ((42, None), (63, None), (63, "age"), (63, "act"), (63, "both")):
        H.HistPolicy(P(), n, blank=blank)(obs)
    base, full, age, act, both = seen
    assert np.array_equal(base, obs[:42]) and np.array_equal(full, obs)
    assert np.isclose(age[42], 0.05 / H.AGE_MAX) and np.array_equal(np.delete(age, 42), np.delete(obs, 42))
    assert np.array_equal(act[:43], obs[:43]) and not act[43:].any()
    assert np.isclose(both[42], 0.05 / H.AGE_MAX) and not both[43:].any()
    assert obs[42] == 43  # 不改動輸入
    clock = H.HistPolicy(P(), 63, blank="clock")
    for _ in range(2):  # 重新開始後由 0 起算
        clock.reset()
        t = [clock(obs)[42] * H.AGE_MAX for _ in range(45)]
        assert np.allclose(t, np.minimum(0.05 * np.arange(45), H.AGE_MAX))


@pytest.mark.slow
def test_run_session_from_init(tmp_path):
    """第 0 段可由指定權重開始（T603）；學習率設 0 時，段末 actor 與起始權重完全相同。"""
    import torch

    _, ck = _ckpt(42)
    ck = H.expand_weights(ck, 63)
    cfg = dict(B1=300, R=300, mults=[1], eval_freq=200, eval_seeds=[5000], demo_episodes=1,
               hparams={"learning_rate": 0.0}, env_kwargs=DT.TRAIN_KW)
    r = B.run_session("histplace", 0, tmp_path, verbose=False, init=ck, **cfg)
    assert (r["t0"], r["t1"], r["name"]) == (0, 300, "hist_s0")
    end = torch.load(tmp_path / "hist_s0_ckpt.pt", weights_only=True)
    assert all(torch.equal(end["actor"][k], v) for k, v in ck["actor"].items())
    assert [c["timesteps"] for c in B.read_log(tmp_path, "hist_s0")["curve"]] == [200, 300]
