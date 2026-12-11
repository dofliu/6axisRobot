"""T202：SB3 PPO/SAC 訓練流程（短跑）、存檔/續訓、已訓練模型回歸。"""

import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("stable_baselines3")

from sixaxis.rlenv import ReachEnv, run_episode  # noqa: E402
from sixaxis.rltrain import MODELS, SB3Policy, evaluate, load, train  # noqa: E402


@pytest.mark.slow
@pytest.mark.parametrize("algo", ["ppo", "sac"])
def test_short_train_save_resume(tmp_path, algo):
    hp = {"n_steps": 64, "batch_size": 32, "n_epochs": 1} if algo == "ppo" else {"learning_starts": 50,
                                                                                    "buffer_size": 1000}
    log = train(algo, "ee", total_timesteps=128, eval_freq=64, eval_seeds=[5000, 5001], models_dir=tmp_path,
                hparams=hp)
    assert log["timesteps"] >= 128 and log["completed"]
    assert len(log["curve"]) >= 2 and log["curve"][0]["timesteps"] <= 1
    assert (tmp_path / f"{algo}_ee_best.zip").exists() and (tmp_path / f"{algo}_ee_last.zip").exists()
    saved = json.loads((tmp_path / f"{algo}_ee_log.json").read_text())
    assert saved["algo"] == algo and saved["hparams"]["gamma"] == 0.98
    # 續訓：步數累加、學習曲線附加
    log2 = train(algo, "ee", total_timesteps=256, eval_freq=64, eval_seeds=[5000], models_dir=tmp_path,
                 hparams=hp, resume=True)
    assert log2["timesteps"] >= 256
    assert len(log2["curve"]) > len(log["curve"])
    ts = [c["timesteps"] for c in log2["curve"]]
    assert ts == sorted(ts)


@pytest.mark.slow
def test_resume_without_best_zip_saves_new_best(tmp_path):
    """QA 2026-12-06：續訓時上一輪 _best.zip 不存在（T302b 只提交 _last.zip）且 log 的 best 不可能被超過，
    本輪仍須產生 _best.zip，且 log["best"] 對應本輪存檔、上一輪紀錄移到 best_prev_missing。"""
    hp = {"learning_starts": 50, "buffer_size": 1000}
    kw = dict(total_timesteps=128, eval_freq=64, eval_seeds=[5000], models_dir=tmp_path, hparams=hp)
    train("sac", "ee", **kw)
    best = tmp_path / "sac_ee_best.zip"
    best.unlink()
    lp = tmp_path / "sac_ee_log.json"
    saved = json.loads(lp.read_text())
    saved["best"] = {**saved["best"], "success_rate": 2.0}  # 無法超過的舊門檻
    lp.write_text(json.dumps(saved))
    log2 = train("sac", "ee", **{**kw, "total_timesteps": 256}, resume=True)
    assert best.exists()
    assert log2["best"]["success_rate"] <= 1.0 and log2["best"]["timesteps"] > 128
    assert log2["best_prev_missing"]["success_rate"] == 2.0
    # best 存檔仍在時沿用舊門檻（未超過就不覆寫）
    m0 = best.stat().st_mtime_ns
    saved = json.loads(lp.read_text())
    saved["best"] = {**saved["best"], "success_rate": 2.0}
    lp.write_text(json.dumps(saved))
    log3 = train("sac", "ee", **{**kw, "total_timesteps": 384}, resume=True)
    assert best.stat().st_mtime_ns == m0 and log3["best"]["success_rate"] == 2.0


@pytest.mark.slow
def test_wall_budget_stops_training(tmp_path):
    log = train("ppo", "ee", total_timesteps=10**7, wall_budget_s=3.0, eval_freq=10**6, eval_seeds=[5000],
                models_dir=tmp_path, hparams={"n_steps": 64, "batch_size": 32, "n_epochs": 1})
    assert not log["completed"] and log["timesteps"] < 10**6


def test_policy_adapter_deterministic(tmp_path):
    train("sac", "ee", total_timesteps=60, eval_freq=10**6, eval_seeds=[5000], models_dir=tmp_path,
          hparams={"learning_starts": 30, "buffer_size": 500})
    m = load(tmp_path / "sac_ee_last.zip")
    env = ReachEnv(action_mode="ee")
    r1 = run_episode(env, SB3Policy(m), 7)
    r2 = run_episode(env, SB3Policy(m), 7)
    env.close()
    assert r1["return"] == r2["return"] and r1["steps"] == r2["steps"]


BEST = sorted(Path(MODELS).glob("*_best.zip"))


@pytest.mark.model
@pytest.mark.skipif(not (Path(MODELS) / "sac_ee_best.zip").exists(), reason="尚未訓練")
def test_trained_sac_ee_reaches(record_property):
    """已存的 SAC（ee 動作）最佳模型：在與訓練/評估不同的目標上確定性執行應幾乎全成功且無碰撞。"""
    m = load(Path(MODELS) / "sac_ee_best.zip")
    env = ReachEnv(action_mode="ee")
    out = evaluate(m, env, range(1000, 1020))
    env.close()
    record_property("success_rate", out["success_rate"])
    record_property("threshold", 0.9)
    assert out["success_rate"] >= 0.9 and out["collision_rate"] == 0.0
    assert out["tau_ratio_max"] <= 1.0


@pytest.mark.model
@pytest.mark.parametrize("path", BEST, ids=[p.stem for p in BEST])
def test_saved_models_load_and_small(path):
    assert path.stat().st_size < 50e6
    m = load(path)
    if "_obst" in path.stem:  # T206b 有障礙物取放模型
        from sixaxis.rlobst import ObstPlaceEnv

        env = ObstPlaceEnv()
    elif "_percept" in path.stem:  # T302b 估測器誤差模型環境（asym：[估測 | 真值] 84 維觀測）
        from sixaxis.perception import PerceptRandPlaceEnv

        env = PerceptRandPlaceEnv(privileged="asym" in path.stem)
    elif "_rand" in path.stem:  # T205 隨機姿態＋DR 取放模型
        from sixaxis.rlrand import RandPlaceEnv

        env = RandPlaceEnv(dr="nodr" not in path.stem)
    elif "_place" in path.stem:  # T204 place 模型
        from sixaxis.rlplace import PlaceEnv

        env = PlaceEnv()
    elif "_pick" in path.stem:  # T203 pick 模型
        from sixaxis.rlpick import PickEnv

        env = PickEnv()
    else:
        env = ReachEnv(action_mode="ee" if "_ee" in path.stem else "joint")
    obs, _ = env.reset(seed=1)
    a = SB3Policy(m)(obs)
    env.close()
    assert a.shape == env.action_space.shape and np.all(np.abs(a) <= 1.0)


@pytest.mark.slow
def test_init_from_finetune(tmp_path):
    """init_from：由既有模型微調（T302b）：網路權重載入、num_timesteps 歸零、t = 0 評估為起點模型、
    感知訓練環境 task="perceptplace"。"""
    import torch

    base = train("sac", "randplace", task="randplace", total_timesteps=60, eval_freq=10**6, eval_seeds=[5000],
                 models_dir=tmp_path, name="base", seed=0)
    assert base["timesteps"] >= 60
    m0 = load(tmp_path / "base_last.zip", "sac")
    log = train("sac", "randplace", task="perceptplace", total_timesteps=80, eval_freq=10**6,
                eval_seeds=[5000], models_dir=tmp_path, name="ft", seed=1,
                init_from=tmp_path / "base_last.zip", demo_episodes=1)
    assert log["init_from"] == "base_last.zip" and log["curve"][0]["timesteps"] <= 1
    assert 80 <= log["timesteps"] < 100 and log["demo"]["episodes"] == 1
    m1 = load(tmp_path / "ft_last.zip", "sac")
    w0 = torch.cat([p.flatten() for p in m0.policy.actor.parameters()])
    w1 = torch.cat([p.flatten() for p in m1.policy.actor.parameters()])
    assert w0.shape == w1.shape and not torch.equal(w0, w1)  # 由起點繼續更新
    from stable_baselines3 import SAC

    from sixaxis.rlrand import RandPlaceEnv

    e = RandPlaceEnv()
    fresh = SAC("MlpPolicy", e, seed=1, policy_kwargs=dict(net_arch=[256, 256]))
    e.close()
    wf = torch.cat([p.flatten() for p in fresh.policy.actor.parameters()])
    # 只走了 80 步：離起點遠比離同種子的新初始化近（確實由起點微調，而非重新初始化）
    assert float((w1 - w0).norm()) < 0.5 * float((w1 - wf).norm())
