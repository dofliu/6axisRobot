"""T302b 非對稱 actor-critic（asymmetric actor-critic；Pinto, Andrychowicz, Welinder, Zaremba & Abbeel 2018,
"Asymmetric Actor Critic for Image-Based Robot Learning", RSS）。

感知在迴路中時，策略觀測（估測器輸出：被擋住時保持、10 Hz、50 ms 延遲）不再是馬可夫狀態：同一個觀測可能對應
物件已被推走或仍在原處。對稱 SAC 的 critic Q(o, a) 因此要從混疊（aliased）的觀測預測回報，TD 目標雜訊大；
T302b 試驗中直接在感知誤差模型環境微調，起點 70 % 的策略 1 萬步內降到 32–42 %。
非對稱作法：actor π(a | o_est) 只看部署時拿得到的估測觀測，critic Q(s_true, a) 在模擬中看特權真值狀態
（只在訓練時使用，部署不需要）。SAC 的 actor 更新 ∇_φ E[α log π(a|o) − Q(s, a)] 仍是對 actor 參數的梯度，
critic 用真值只改善 Q 的估計品質。

實作（Stable-Baselines3 SAC）：
* 環境觀測 = [策略觀測 42 維 | 特權真值觀測 42 維]（`perception.PerceptRandPlaceEnv` privileged=True）；
* `AsymSACPolicy` 的 actor 特徵抽取取前 42 維、critic 取後 42 維；兩者輸入維度都與 T205 模型相同（42），
  因此 T205 的 actor 與 critic 權重可原封不動複製（`from_standard`）；
* 訓練後 `to_standard` 匯出成一般 42 維 SAC 存檔（actor 不變；critic 權重的語意是「真值觀測」），
  供 `compare.make`/`perception.make` 評估。
"""

from __future__ import annotations

from pathlib import Path

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from stable_baselines3.sac.policies import SACPolicy

N_OBS = 42  # T205 RandPlaceEnv 觀測維度


class SliceExtractor(BaseFeaturesExtractor):
    """取觀測向量的 [lo, hi) 區段作為特徵（無參數）。"""

    def __init__(self, observation_space: spaces.Box, lo: int = 0, hi: int = N_OBS):
        super().__init__(observation_space, hi - lo)
        self.lo, self.hi = int(lo), int(hi)

    def forward(self, observations):
        return observations[:, self.lo:self.hi]


class AsymSACPolicy(SACPolicy):
    """actor 看前 N_OBS 維（估測觀測），critic／target critic 看後 N_OBS 維（特權真值）。"""

    def make_actor(self, features_extractor=None):
        return super().make_actor(SliceExtractor(self.observation_space, 0, N_OBS))

    def make_critic(self, features_extractor=None):
        return super().make_critic(SliceExtractor(self.observation_space, N_OBS, 2 * N_OBS))


def _copy(dst, src):
    """複製 policy（actor、critic、target）權重、最佳化器狀態與溫度 α（鍵名與形狀相同）。"""
    dst.policy.load_state_dict(src.policy.state_dict())
    dst.actor.optimizer.load_state_dict(src.actor.optimizer.state_dict())
    dst.critic.optimizer.load_state_dict(src.critic.optimizer.state_dict())
    if getattr(src, "log_ent_coef", None) is not None and getattr(dst, "log_ent_coef", None) is not None:
        dst.log_ent_coef.data.copy_(src.log_ent_coef.data)
        dst.ent_coef_optimizer.load_state_dict(src.ent_coef_optimizer.state_dict())


def from_standard(path, env, seed: int = 0, **hp):
    """由一般 42 維 SAC 存檔建立非對稱 SAC（env 觀測須為 2·N_OBS 維），權重、最佳化器狀態與 α 完全複製。
    hp 為 SAC 超參數（`rltrain.HPARAMS["sac"]`＋覆寫；policy_kwargs 須與存檔相同）。"""
    from stable_baselines3 import SAC

    src = SAC.load(Path(path), device="cpu")
    model = SAC(AsymSACPolicy, env, seed=seed, verbose=0, device="cpu", **hp)
    _copy(model, src)
    return model


class _SpaceEnv(gym.Env):
    def __init__(self, n_obs: int, n_act: int):
        self.observation_space = spaces.Box(-10.0, 10.0, (n_obs,), np.float32)
        self.action_space = spaces.Box(-1.0, 1.0, (n_act,), np.float32)

    def reset(self, *, seed=None, options=None):
        return np.zeros(self.observation_space.shape, np.float32), {}

    def step(self, action):
        return np.zeros(self.observation_space.shape, np.float32), 0.0, True, False, {}


def to_standard(model, out_path):
    """非對稱 SAC → 一般 42 維 SAC 存檔（actor 權重不變，可用 `rltrain.load`/`compare.make` 讀取）。"""
    from stable_baselines3 import SAC

    dst = SAC("MlpPolicy", _SpaceEnv(N_OBS, model.action_space.shape[0]), device="cpu", verbose=0,
              policy_kwargs=dict(net_arch=[256, 256]), learning_rate=model.learning_rate)
    _copy(dst, model)
    dst.num_timesteps = model.num_timesteps
    dst.save(Path(out_path))
    return dst


__all__ = ["N_OBS", "SliceExtractor", "AsymSACPolicy", "from_standard", "to_standard"]
