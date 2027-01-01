"""T603 感知閉環的估測時效與動作歷史：T302 的感知取放環境加上兩種觀測。

T302b 的結論之一：策略的觀測裡沒有「估測已經多久沒更新」，所以物件在看不到時被推走、估測凍結，策略分辨不出來。
本模組把觀測由 42 維擴充為 42 ＋ 1 ＋ 5k 維：

1. 估測時效 age ＝ 現在 − 最後一張被採用的「完整可見」影像的**拍攝時間**（`ObjectEstimator.k_seen`；
   不是影像送達時間，所以無遮擋時是 0.05–0.10 s）。除以 `AGE_MAX`（2 s）並截在 1；從未完整看見＝1。
   持握中不取像，age 繼續增加。觀測直接取自模擬真值的條件（clean、gt）age＝0。
2. 動作歷史 a_{t−1} … a_{t−k}（各 5 維，已截到 [−1, 1]；回合開始前補 0）。k 取 4（0.2 s）：取像週期 2 步
   ＋影像延遲 1 步＋1 步。部分可觀測時，最佳策略一般要看觀測與動作的歷史
   （Kaelbling, Littman & Cassandra 1998, "Planning and acting in partially observable stochastic domains"）；
   另外 `drivetrain.TRAIN_KW` 的指令加速度限制使「目前的關節速度指令」也是觀測以外的狀態，動作歷史可部分補上，
   這個好處與相機無關——所以比較時要同時看無感知誤差的條件（clean）。

續訓的起點是 42 維的既有策略。`expand_weights` 把 actor 與 critic 第一層在新輸入處補 0：
新網路 f'(o, x) ＝ W o ＋ 0·x ＋ b，對任何 x 都等於原網路 f(o)（浮點捨入以內）；0 起始的權重梯度是
∂L/∂W_x ＝ δ xᵀ ≠ 0，所以仍會學到是否使用 x。

`HistPolicy(policy, n_obs, blank=...)`：同一個環境評估兩種策略（42 維的只取前 42 維），也可以在評估時
把時效或歷史換成固定值，檢查策略實際上有沒有用到。
"""

from __future__ import annotations

from collections import deque

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .perception import ModelCamera, ObjectEstimator, PerceptionHook, PerceptRandPlaceEnv

N_BASE = 42  # T205／T302 的觀測維度
N_ACT = 5
AGE_MAX = 2.0  # [s]
K_ACT = 4


def n_obs(use_age: bool = True, k_act: int = K_ACT) -> int:
    return N_BASE + int(use_age) + N_ACT * int(k_act)


class HistPerceptPlaceEnv(PerceptRandPlaceEnv):
    """`PerceptRandPlaceEnv`＋估測時效與動作歷史。use_age=False、k_act=0 時與父類別逐位元相同。

    `ages`：每次產生觀測時記錄的 age [s]（含 reset 那一次），供分析用，不影響回合。
    shadow_age=True（觀測取自真值時用）：另放一個只讀的誤差模型相機與估測器，只取它的時效；物件位置仍是真值。
    這樣「位置沒有誤差」與「時效的數值範圍」可以分開（T603a：時效恆為 0 是訓練時沒有的輸入）。"""

    def __init__(self, use_age: bool = True, k_act: int = K_ACT, shadow_age: bool = False, **kw):
        self.use_age, self.k_act, self.shadow = bool(use_age), int(k_act), None
        self.a_hist: deque = deque(maxlen=max(self.k_act, 1))
        self.ages: list[float] = []
        super().__init__(**kw)
        if self.privileged:
            raise ValueError("HistPerceptPlaceEnv 不支援 privileged 觀測")
        if shadow_age:
            if self.hook is not None and self.hook.est is not None:
                raise ValueError("shadow_age 只用於觀測取自真值的條件")
            self.shadow = ObjectEstimator(ModelCamera(self, noise=False), prelook=True)
        base = self._obs  # 感知鉤子的 obs（實例屬性）或 RandPlaceEnv._obs

        def obs(m):
            o = base(m)
            if self.shadow is not None:
                self.shadow.update(self, m, first=not self.ages)
            self.ages.append(self.age())
            return np.concatenate([o, self.extra()]) if self.use_age or self.k_act else o

        self._obs = obs
        self.observation_space = spaces.Box(-10.0, 10.0, (n_obs(self.use_age, self.k_act),), np.float32)

    def age(self) -> float:
        """最後一張完整可見影像拍攝至今的時間 [s]；觀測不經相機時為 0、從未完整看見時為 ∞。"""
        est = self.shadow or (self.hook.est if self.hook is not None else None)
        if est is None:
            return 0.0
        return float("inf") if est.k_seen is None else (self.k - est.k_seen) * self.dt_c

    def extra(self) -> np.ndarray:
        x = [min(self.ages[-1], AGE_MAX) / AGE_MAX] if self.use_age else []
        h = list(self.a_hist)[: self.k_act]
        pad = [np.zeros(N_ACT)] * (self.k_act - len(h))
        return np.concatenate([x, *h, *pad]).astype(np.float32)

    def reset(self, *, seed=None, options=None):
        # 感知鉤子的 reset 最後會呼叫這裡（鉤子存的是本方法），所以清空一定在第一個觀測之前
        self.a_hist.clear()
        self.ages = []
        if self.shadow is not None:
            self.shadow.reset()
        return super().reset(seed=seed, options=options)

    def step(self, action):
        self.a_hist.appendleft(np.clip(np.asarray(action, float), -1.0, 1.0))
        return super().step(action)


gym.register(id="SixAxisHistPlace-v0", entry_point="sixaxis.rlhist:HistPerceptPlaceEnv",
             max_episode_steps=None)


def expand_weights(ckpt: dict, n_new: int, n_old: int = N_BASE) -> dict:
    """SAC checkpoint（`budget.run_session` 格式）的觀測由 n_old 擴充到 n_new 維：第一層在新輸入處補 0。

    actor 第一層輸入＝觀測；critic 第一層輸入＝[觀測 | 動作]，所以 0 要插在兩者之間。"""
    import torch

    if n_new < n_old:
        raise ValueError("n_new 須 ≥ n_old")

    def widen(W):
        zero = torch.zeros(W.shape[0], n_new - n_old, dtype=W.dtype)
        return torch.cat([W[:, :n_old], zero, W[:, n_old:]], dim=1)

    out = {**ckpt, "actor": dict(ckpt["actor"]), "critic": dict(ckpt["critic"])}
    for part, n_in in (("actor", n_old), ("critic", n_old + N_ACT)):
        keys = [k for k in out[part] if k.endswith((".0.weight",)) and out[part][k].shape[1] == n_in]
        if len(keys) != (1 if part == "actor" else 2):
            raise ValueError(f"{part}: 找不到 {n_in} 維輸入的第一層（{keys}）")
        for k in keys:
            out[part][k] = widen(out[part][k])
    return out


class HistPolicy:
    """把策略接到 `HistPerceptPlaceEnv` 的觀測：只取前 n 維；blank 指定評估時要換掉的新增觀測。

    blank："age"＝時效固定為 0.05 s（假裝影像總是剛更新）、"act"＝動作歷史全為 0、"both"＝兩者、
    "clock"＝時效換成回合開始至今的時間（檢查策略是否只把時效當時鐘用）。"""

    def __init__(self, policy, n: int, use_age: bool = True, blank: str | None = None):
        if blank not in (None, "age", "act", "both", "clock"):
            raise ValueError(blank)
        self.policy, self.n, self.use_age, self.blank = policy, int(n), use_age, blank
        self.k = 0

    def reset(self):
        self.k = 0
        self.policy.reset()

    def __call__(self, obs):
        o = np.asarray(obs)[: self.n]
        t, self.k = 0.05 * self.k, self.k + 1  # 控制週期 50 ms
        if self.blank:
            o = o.copy()
            i = N_BASE + int(self.use_age)
            if self.blank in ("age", "both") and self.use_age:
                o[N_BASE] = 0.05 / AGE_MAX
            if self.blank == "clock" and self.use_age:
                o[N_BASE] = min(t, AGE_MAX) / AGE_MAX
            if self.blank in ("act", "both"):
                o[i:] = 0.0
        return self.policy(o)


# 評估條件：T302a／T302b 的名稱；noocc＝與 model0 相同但不判遮擋（估測永遠是 10 Hz、50 ms 的新影像）
CONDS = {
    "gt": {"percept": None},
    "clean": {"percept": "clean", "level": 0.0},
    # T603a 看到結果後加入：位置為真值、時效同相機
    "clean_age": {"percept": "clean", "level": 0.0, "shadow_age": True},
    "cam": {"percept": "camera", "level": 0.0},
    "model0": {"percept": "model", "level": 0.0},
    "noocc": {"percept": "model", "level": 0.0, "hook_kw": {"occlusion": False}},
    "model10": {"percept": "model", "level": 0.01},  # 訓練環境：每回合標定偏差 0–10 mm
}


def make_cond(cond: str, env_kwargs: dict | None = None, **kw) -> HistPerceptPlaceEnv:
    """評估環境：T205 DR 測試環境＋觀測條件（預拍，同 T302b），記錄逐步估測誤差。"""
    c = dict(CONDS[cond])
    hk = {"log": True, **c.pop("hook_kw", {})}
    return HistPerceptPlaceEnv(hook_kw=hk, **c, **(env_kwargs or {}), **kw)


def run_hist_episode(env: HistPerceptPlaceEnv, policy, seed: int) -> dict:
    """單一回合：T207 統一指標＋T302 估測誤差統計＋第一次閉合時的估測時效。"""
    from .compare import run_compare_episode

    r = run_compare_episode("randplace", env, policy, seed)
    hook: PerceptionHook | None = env.hook
    if hook is not None:
        r.update(hook.episode_stats())
        kc = r.get("k_close")
        r["age_close"] = None if kc is None else float(min(env.ages[max(kc - 1, 0)], 99.0))
    return r


__all__ = ["HistPerceptPlaceEnv", "HistPolicy", "expand_weights", "n_obs", "make_cond", "run_hist_episode",
           "CONDS", "AGE_MAX", "K_ACT", "N_BASE", "N_ACT"]
