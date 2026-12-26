"""T602 訓練：RL 運算預算縮放的分段訓練（協定見 sixaxis/budget.py）。

6 條鏈＝{randplace（T205 DR，SAC＋示範）, place（T204，SAC＋示範）} × 種子 {0, 1, 2}；每條鏈訓練到 8×B₁，
每次執行各推進 1 段（固定步數），存 models/t602/<鏈>_ckpt.pt（只含權重）、_best.pt、_b{1,2,4,8}_{last,best}.pt 與 _log.json；
checkpoint 步數與同種子 T207 舊模型訓練步數相差 ≤ 2 % 時另存等步數對照快照 _eqold_{last,best}.pt＋_eqold.json（第 5 輪起）。

PYTHONPATH=. python3 scripts/t602_train.py                 # 依排程（剩餘段數最多者優先）平行推進 4 條鏈各 1 段
PYTHONPATH=. python3 scripts/t602_train.py --status        # 各鏈進度、核·時、預估剩餘執行次數
PYTHONPATH=. python3 scripts/t602_train.py rand_s0 place_s1   # 指定鏈
PYTHONPATH=. python3 scripts/t602_train.py --slots 3       # 只用 3 核
PYTHONPATH=. python3 scripts/t602_train.py --save-tail 40000 --tail-task randplace
    # 段末另存最近 N 筆線上轉移到 models/t602/<鏈>_tail.xz（F008c 用；只讀緩衝，v1 的訓練結果逐位元不變）；
    # --tail-task 限定任務（第 6 輪只存 randplace：F008c 的起點；第 8 輪存 place：續訓前成功率高時 place 也有段邊界下降），省略＝全部鏈
PYTHONPATH=. python3 scripts/t602_train.py --snap-dir <目錄>   # 段內每次評估與段末的 actor 另存（不入庫；F008c2 的驗證集評估用）
"""

from __future__ import annotations

import os
import sys
import time
from functools import partial
from multiprocessing import get_context

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

from sixaxis.budget import CHAINS, T602_DIR, TASKS, Chain, plan_slots, project_runs, status  # noqa: E402


def run(job: tuple[str, int], snap_dir: str | None = None):
    from sixaxis.budget import run_session

    name, save_tail = job
    c = Chain.parse(name)
    return run_session(c.task, c.seed, T602_DIR, save_tail=save_tail, snap_dir=snap_dir)


def make_jobs(names: list[str], save_tail: int = 0, tail_task: str | None = None) -> list[tuple[str, int]]:
    """(鏈名, 段末存檔筆數)；tail_task 指定時只有該任務的鏈存檔。"""
    if tail_task is not None and tail_task not in TASKS:
        raise ValueError(f"--tail-task 須為 {list(TASKS)}：{tail_task}")
    return [(n, save_tail if tail_task in (None, Chain.parse(n).task) else 0) for n in names]


def print_status(n_slots: int) -> dict[str, int]:
    rem = {}
    for c in CHAINS:
        st = status(c)
        rem[c.name] = st["remaining"]
        print(f"{c.name:9s} 段 {st['sessions_done']:2d}/{st['sessions_total']:2d}  步數 {st['timesteps']:>9,d}  "
              f"核·時 {st['core_h']:5.2f}  已到預算點 {st['budgets_reached']}")
    print(f"剩餘段數 {sum(rem.values())}，以 {n_slots} 核每次執行預估還需 {project_runs(rem, n_slots)} 次；"
          f"本次排程：{plan_slots(rem, n_slots)}")
    return rem


if __name__ == "__main__":
    argv = sys.argv[1:]
    n_slots = int(argv[argv.index("--slots") + 1]) if "--slots" in argv else 4
    save_tail = int(argv[argv.index("--save-tail") + 1]) if "--save-tail" in argv else 0
    tail_task = argv[argv.index("--tail-task") + 1] if "--tail-task" in argv else None
    snap_dir = argv[argv.index("--snap-dir") + 1] if "--snap-dir" in argv else None
    rem = print_status(n_slots)
    if "--status" in argv:
        sys.exit(0)
    names = [a for a in argv if a in rem] or plan_slots(rem, n_slots)
    if not names:
        print("全部鏈已完成")
        sys.exit(0)
    t0 = time.perf_counter()
    with get_context("spawn").Pool(len(names)) as pool:
        for r in pool.imap_unordered(partial(run, snap_dir=snap_dir), make_jobs(names, save_tail, tail_task)):
            print(f"== {r}", flush=True)
    print(f"完成 {len(names)} 段，wall {time.perf_counter() - t0:.0f} s")
    from sixaxis.budget import save_eqold_chain

    for n in names:  # 等步數對照快照（checkpoint 步數 ≈ 同種子 T207 舊模型訓練步數時；下一段會覆寫 checkpoint）
        meta = save_eqold_chain(Chain.parse(n))
        if meta:
            print(f"{n}：等步數對照快照 t = {meta['timesteps']:,d}（舊 {meta['old_model']} {meta['old_train_steps']:,d} 步）")
    print_status(n_slots)
