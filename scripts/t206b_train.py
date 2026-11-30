"""T206b 訓練：有障礙物取放（SixAxisObstPlace-v0），SAC＋避障示範預填，3 種子各用 1 核平行（wall-time 預算到時存檔停止）。

沿用 T204/T205 最佳做法：SAC＋100 個加噪示範（只取成功回合）預填回放緩衝（DDPGfD，Nair et al. 2018）。
示範策略為 `ViaPointPlacePolicy`（與 RL 同一 4 維 TCP 速度動作空間的可視圖避障 FSM，動作標籤與執行一致）。
學習曲線評估集：種子 5000–5049（與最終測試集 1000–1199 不重疊）。

PYTHONPATH=. python3 scripts/t206b_train.py                 # 從頭訓練 3 種子（預設每組 2100 s）
PYTHONPATH=. python3 scripts/t206b_train.py --resume        # 由 models/<name>_last.zip 接續
PYTHONPATH=. python3 scripts/t206b_train.py --budget 600 sac_obst_demo_s0
"""

from __future__ import annotations

import sys
from multiprocessing import Pool

COMMON = dict(total_timesteps=1_000_000, eval_freq=10_000, demo_episodes=100)
CONFIGS = {f"sac_obst_demo_s{s}": dict(algo="sac", seed=s, **COMMON) for s in range(3)}


def run(args):
    name, budget, resume = args
    from sixaxis.rltrain import train

    log = train(name=name, task="obstplace", action_mode="obstplace", wall_budget_s=budget, resume=resume,
                **CONFIGS[name])
    return name, log["timesteps"], log["wall_s"], log["best"]


if __name__ == "__main__":
    argv = sys.argv[1:]
    resume = "--resume" in argv
    budget = float(argv[argv.index("--budget") + 1]) if "--budget" in argv else 2100.0
    names = [a for a in argv if a in CONFIGS] or list(CONFIGS)
    with Pool(len(names)) as pool:
        for name, steps, wall, best in pool.imap_unordered(run, [(n, budget, resume) for n in names]):
            print(f"== {name}: {steps} steps, {wall:.0f} s, best succ {best['success_rate']:.2f} "
                  f"ret {best['return_mean']:.2f}", flush=True)
