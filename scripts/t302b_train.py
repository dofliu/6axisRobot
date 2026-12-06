"""T302b 感知誤差訓練補強：在估測器誤差模型環境中從頭訓練 SAC＋示範（T205 配方，只換觀測來源），4 組各 1 核平行。

背景（2026-12-06 試驗，見報告 §5.1）：由 T205 DR 最終模型微調時，感知環境的成功率在 1 萬步內明顯下降
（回放緩衝預熱、學習率 1e-4、非對稱 critic 都未消除；同設定在原環境微調則穩定），因此改為從頭訓練，
以 T205 DR 模型（同配方、同預算、同評估集）作為等預算對照。

組態（皆為 T205 配方：SAC、`rltrain.HPARAMS["sac"]`、100 個加噪腳本示範預填、評估集 5000–5049、總步數上限 80 萬）：
  sac_percept_s{0,1,2}：`PerceptRandPlaceEnv(level=0.01)`——觀測物件狀態來自估測器誤差模型（每回合標定偏差
                        |b| ~ U(0, 10 mm)、T302a 實測每張影像誤差、射線遮擋時保持、10 Hz／50 ms、持握中手上追蹤、預拍）；
                        DR 同 T205（尺寸/質量/摩擦/夾持力/伺服頻寬）。與 T205 DR s0–s2 只差觀測來源（單一因子）
  sac_percept_asym_s0：同環境＋非對稱 actor-critic（critic 看特權真值，`sixaxis/asym.py`；探索性、單種子）
T205 DR 模型共訓練 ≈ 70 分鐘（35 分鐘 × 2 輪，1 核/組）；本項同樣分兩輪：

PYTHONPATH=. python3 scripts/t302b_train.py                   # 第一輪（4 組、每組 2100 s）
PYTHONPATH=. python3 scripts/t302b_train.py --resume          # 第二輪：sac_percept_s0–s2 由 models/<name>_last.zip 接續
                                                              # （示範重新收集；非對稱組第一輪後不續訓，存檔未提交）
PYTHONPATH=. python3 scripts/t302b_train.py --budget 600 sac_percept_s0
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import sys  # noqa: E402
from multiprocessing import Pool  # noqa: E402

LEVEL = 0.01  # 標定偏差上限 10 mm（T302a：腳本在 ≤ 10 mm 不受影響、RL 每 mm 約掉 1 點）
COMMON = dict(algo="sac", task="perceptplace", total_timesteps=800_000, eval_freq=10_000, demo_episodes=100)
CONFIGS = {f"sac_percept_s{k}": dict(seed=k, env_kwargs={"level": LEVEL}, **COMMON) for k in range(3)}
CONFIGS["sac_percept_asym_s0"] = dict(seed=0, asym=True, env_kwargs={"level": LEVEL, "privileged": True}, **COMMON)
PERCEPT = [f"sac_percept_s{k}" for k in range(3)]


def run(args):
    name, budget, resume = args
    from sixaxis.rltrain import train

    log = train(name=name, action_mode="randplace", wall_budget_s=budget, resume=resume, **CONFIGS[name])
    return name, log["timesteps"], log["wall_s"], log["best"]


if __name__ == "__main__":
    argv = sys.argv[1:]
    resume = "--resume" in argv
    budget = float(argv[argv.index("--budget") + 1]) if "--budget" in argv else 2100.0
    names = [a for a in argv if a in CONFIGS] or (PERCEPT if resume else list(CONFIGS))
    with Pool(len(names)) as pool:
        for name, steps, wall, best in pool.imap_unordered(run, [(n, budget, resume) for n in names]):
            print(f"== {name}: {steps} steps, {wall:.0f} s, best succ {best['success_rate']:.2f} "
                  f"(t={best['timesteps']}) ret {best['return_mean']:.2f}", flush=True)
