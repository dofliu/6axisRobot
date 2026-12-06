"""T302b 微調試驗（負面結果的重現腳本）：由 T205 DR 最終模型微調到估測器誤差模型環境 vs 原環境。

各組 SAC、100 個加噪腳本示範預填（learning_starts = 0）、每 5000 步（第一次嘗試為 1 萬步）在 50 個固定情境確定性評估。
學習曲線（2026-12-06 實跑）存於 docs/test-reports/data/2026-12-06_T302b_finetune.json 與 _attempt1.log。

* attempt1_*：第一次嘗試（評估集 5000–5049＝T205 選 best 的評估集、無預熱、lr 3e-4）；當時 6 組平行、≈ 2 萬步時中止
* p1_*：pilot 1（評估集 5000–5049）。當時 hparams 覆寫在 load 時未生效（已修正）：p1_B 與 p1_A 逐位元相同、p1_C 實為 lr 3e-4，
  此處以實際生效的設定重現
* p2_*：pilot 2（評估集 7000–7049、回放緩衝預熱 2 萬轉移）
* p3_*：pilot 3（同 pilot 2＋非對稱 actor-critic，`sixaxis/asym.py`）

PYTHONPATH=. python3 scripts/t302b_finetune.py p2_a p2_b p2_c p2_d          # 指定組（4 行程平行）
PYTHONPATH=. python3 scripts/t302b_finetune.py --out /tmp/t302b_pilots p3_e  # 存檔位置（預設系統暫存目錄，不寫 models/）
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import json  # noqa: E402
import sys  # noqa: E402
import tempfile  # noqa: E402
from multiprocessing import Pool  # noqa: E402
from pathlib import Path  # noqa: E402

from sixaxis.rltrain import MODELS  # noqa: E402

PER = {"task": "perceptplace", "env_kwargs": {"level": 0.01}}
PER_ASYM = {"task": "perceptplace", "env_kwargs": {"level": 0.01, "privileged": True}, "asym": True}
CTL = {"task": "randplace"}
CTL_ASYM = {"task": "perceptplace", "env_kwargs": {"percept": None, "privileged": True}, "asym": True}
E5, E7 = list(range(5000, 5050)), list(range(7000, 7050))
LR1 = {"learning_rate": 1e-4}
CONFIGS = {}
for _k in range(3):
    CONFIGS[f"attempt1_percept_s{_k}"] = dict(PER, init=_k, eval_seeds=E5, steps=20_000, eval_freq=10_000)
    CONFIGS[f"attempt1_ctl_s{_k}"] = dict(CTL, init=_k, eval_seeds=E5, steps=20_000, eval_freq=10_000)
CONFIGS.update({
    "p1_A": dict(CTL, warmup_steps=20_000, eval_seeds=E5),
    "p1_C": dict(CTL, eval_seeds=E5),
    "p1_D": dict(PER, warmup_steps=20_000, eval_seeds=E5),
    "p2_a": dict(CTL, warmup_steps=20_000),
    "p2_b": dict(CTL, warmup_steps=20_000, hparams=LR1),
    "p2_c": dict(PER, warmup_steps=20_000, hparams=LR1),
    "p2_d": dict(PER, warmup_steps=20_000),
    "p3_e": dict(PER_ASYM, warmup_steps=20_000, hparams=LR1),
    "p3_f": dict(PER_ASYM, warmup_steps=20_000),
    "p3_g": dict(CTL_ASYM, warmup_steps=20_000, hparams=LR1),
    "p3_h": dict(PER_ASYM, warmup_steps=20_000, hparams=LR1, init=2),
})


def run(args):
    name, out = args
    from sixaxis.rltrain import train

    c = dict(CONFIGS[name])
    k = c.pop("init", 0)
    log = train(algo="sac", action_mode="randplace", name=name, total_timesteps=c.pop("steps", 10_000),
                eval_freq=c.pop("eval_freq", 5000), eval_seeds=c.pop("eval_seeds", E7), demo_episodes=100,
                init_from=MODELS / f"sac_rand_demo_s{k}_best.zip", seed=k, models_dir=out, wall_budget_s=3600, **c)
    return name, [(x["timesteps"], x["success_rate"]) for x in log["curve"]]


if __name__ == "__main__":
    argv = sys.argv[1:]
    out = Path(argv[argv.index("--out") + 1]) if "--out" in argv else Path(tempfile.gettempdir()) / "t302b_pilots"
    names = [a for a in argv if a in CONFIGS] or ["p2_a", "p2_b", "p2_c", "p2_d"]
    with Pool(min(4, len(names))) as pool:
        for name, curve in pool.imap_unordered(run, [(n, out) for n in names]):
            print(json.dumps({name: curve}), flush=True)
