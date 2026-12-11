"""T302b 非對稱 actor-critic：權重完整複製、actor/critic 觀測切片、匯出、特權觀測排列、訓練與續訓。"""

import numpy as np
import pytest

pytest.importorskip("stable_baselines3")

import torch as th  # noqa: E402

from sixaxis import asym  # noqa: E402
from sixaxis.perception import PerceptRandPlaceEnv, true_obs  # noqa: E402
from sixaxis.rlrand import RandPlaceEnv  # noqa: E402
from sixaxis.rltrain import HPARAMS, MODELS, load, train  # noqa: E402

SRC = MODELS / "sac_rand_demo_s0_best.zip"


def test_privileged_obs_layout():
    """privileged：前 42 維與非特權環境逐位元相同（同種子、同動作），後 42 維 = 真值觀測；
    percept=None 時前 42 維即 T205 原觀測（含 DR 雜訊、亂數消耗不變）。"""
    acts = np.random.default_rng(3).uniform(-1, 1, (25, 5))

    def run(env):
        o, _ = env.reset(seed=1006)
        out = [o] + [env.step(a)[0] for a in acts]
        tr = true_obs(env, env.last)
        env.close()
        return np.array(out), tr

    a, _ = run(PerceptRandPlaceEnv(level=0.01))
    b, tr = run(PerceptRandPlaceEnv(level=0.01, privileged=True))
    assert b.shape == (26, 84) and np.array_equal(a, b[:, :42]) and np.array_equal(b[-1, 42:], tr)
    c, _ = run(RandPlaceEnv(dr=True))
    d, _ = run(PerceptRandPlaceEnv(percept=None, privileged=True))
    assert np.array_equal(c, d[:, :42])
    # 真值觀測的物件位置 = 模擬真值；DR 雜訊觀測與之相差 ~2 mm
    e = RandPlaceEnv(dr=True)
    e.reset(seed=1006)
    assert np.allclose(true_obs(e, e.last)[6:9], e.last["po"], atol=1e-6)
    e.close()


@pytest.mark.model
@pytest.mark.skipif(not SRC.exists(), reason="需要 T205 模型")
def test_from_standard_and_export(tmp_path):
    """由 T205 模型建立的非對稱 SAC：actor 只看前 42 維（後段改成 0 動作不變）、與原模型動作相同；
    critic 只看後 42 維、與原 critic 對真值觀測的輸出相同；匯出 42 維模型動作不變。"""
    env = PerceptRandPlaceEnv(level=0.01, privileged=True)
    o, _ = env.reset(seed=1000)
    hp = dict(HPARAMS["sac"], learning_rate=1e-4)
    m = asym.from_standard(SRC, env, seed=0, **hp)
    src = load(SRC)
    a0 = src.predict(o[:42], deterministic=True)[0]
    z = o.copy()
    z[42:] = 0.0
    assert np.array_equal(m.predict(o, deterministic=True)[0], a0)
    assert np.array_equal(m.predict(z, deterministic=True)[0], a0)
    with th.no_grad():
        act = th.as_tensor(a0[None])
        q = [x.item() for x in m.critic(th.as_tensor(o[None]), act)]
        q0 = [x.item() for x in src.critic(th.as_tensor(o[None, 42:]), act)]
    assert np.allclose(q, q0)
    assert m.lr_schedule(1.0) == pytest.approx(1e-4)
    assert m.log_ent_coef.item() == pytest.approx(src.log_ent_coef.item())
    asym.to_standard(m, tmp_path / "exp.zip")
    e2 = load(tmp_path / "exp.zip", "sac")
    assert e2.observation_space.shape == (42,)
    assert np.array_equal(e2.predict(o[:42], deterministic=True)[0], a0)
    env.close()


@pytest.mark.slow
def test_asym_train_from_scratch_and_resume(tmp_path):
    """asym=True 從頭訓練＋續訓（存檔含自訂 policy 類別、可讀回）。"""
    kw = dict(algo="sac", action_mode="randplace", task="perceptplace", eval_freq=10**6, eval_seeds=[5000],
              demo_episodes=1, asym=True, env_kwargs={"level": 0.01, "privileged": True}, models_dir=tmp_path,
              name="a", seed=0)
    log = train(total_timesteps=200, **kw)
    assert log["timesteps"] >= 200 and log["demo"]["episodes"] == 1
    m = load(tmp_path / "a_last.zip", "sac")
    assert isinstance(m.policy, asym.AsymSACPolicy) and m.observation_space.shape == (84,)
    assert m.actor.features_extractor.hi == 42 and m.critic.features_extractor.lo == 42
    log2 = train(total_timesteps=320, resume=True, **kw)
    assert log2["timesteps"] >= 320
