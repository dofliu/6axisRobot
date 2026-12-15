"""範例 2：用一句高階指令讓工作站自己拆解並完成工作（T304 指令 → T208 主動判斷層）。

流程：
  1. 受控語言（中/英）或 JSON → `sixaxis.orders.parse` 正規形 {"stages": [[task…]]}；不在文法內的句子一律拒絕
  2. 工作站（T112 加工機＋料盤＋輸送帶＋取料區散置物件＋俯視相機）先拍照建立庫存 →
     `plan_program` 逐階段資源模擬：具體化「全部」、分配胚料來源、預期技能數；幾何預檢（被指令未提到的物件擋住 → BLOCKED）
  3. `OrderCell` 逐階段配額行為樹執行（T208a 優先序＋T208d 監控恢復＋F001–F006 修正），完工以相機盤點驗收
  4. 輸出技能時間軸、終態 vs 規劃預期、成敗判定

用法（在 repo 根目錄）：
  PYTHONPATH=. python3 examples/ex2_high_level_order.py
  PYTHONPATH=. python3 examples/ex2_high_level_order.py --order "Sort all objects while machining 2 parts" --seed 3
  PYTHONPATH=. python3 examples/ex2_high_level_order.py --parse-only --order "把紫色物件放到料箱 A"
  PYTHONPATH=. python3 examples/ex2_high_level_order.py --json out.json --video out.mp4

使用私有暫存 URDF，可與 pytest 同時執行。說明見 docs/MANUAL.md 第 6 章。
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

from sixaxis.guard import GuardConfig
from sixaxis.ordercell import OrderCell
from sixaxis.orders import OrderError, parse, task_text, to_text
from sixaxis.taskcell import CellConfig

DEFAULT_ORDER = "把紅色物件放到料箱 A，然後幫 CNC 上料 3 件"
REJECT_DEMO = ["把紫色物件放到料箱 A", "分類紅色物件", "幫 CNC 上料", "請幫我整理一下桌面"]
WHERE = {"bench": "取料區", "binA": "料箱 A", "binB": "料箱 B", "tray": "料盤", "belt": "輸送帶",
         "machine": "加工機", "gripper": "夾爪"}
CLS = {"red": "紅", "blue": "藍", "green": "綠", "red_raw": "紅胚料", "red_fin": "紅成品"}


def show_program(prog: dict) -> None:
    for k, st in enumerate(prog["stages"]):
        print(f"    階段 {k + 1}：" + "；".join(task_text(t) for t in st) + f"   {json.dumps(st, ensure_ascii=False)}")


def fmt_count(d: dict) -> str:
    out = []
    for key, n in d.items():
        c, w = key.split("@")
        out.append(f"{CLS.get(c, c)}×{n}@{WHERE.get(w, w)}")
    return "、".join(out)


def make_cell(order, seed: int, n_tray: int, T_m: float, t_limit: float) -> OrderCell:
    """與 `ordercell.run_order(order, seed)` 相同的組態（F001–F006 修正皆開）；render=True 只加地面供渲染。"""
    cfg = CellConfig(policy="bt", seed=seed, T_m=T_m, n_tray=n_tray, t_limit=t_limit)
    return OrderCell(ccfg=cfg, gcfg=GuardConfig(), program=order, render=True)


def attach_video(cell: OrderCell, every: float = 0.25, size=(560, 400)) -> list:
    """包住工作站每個物理子步前的 hook，每 every 秒（模擬時間）擷取一張畫面。"""
    s, frames, st = cell.s, [], {"last": -1.0}
    pre = s.wc.pre_step

    def hook():
        pre()
        if s.t - st["last"] >= every - 1e-9:
            st["last"] = s.t
            frames.append(s.sim.render(target=(0.20, 0.0, 0.15), eye=(1.15, 0.85, 1.05), size=size, fov=50, yaw=30))

    s.wc.pre_step = hook
    return frames


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--order", default=DEFAULT_ORDER, help="高階指令（中/英受控語言，或 JSON 字串）")
    ap.add_argument("--seed", type=int, default=1, help="場景種子（取料區物件擺放）")
    ap.add_argument("--n-tray", type=int, default=3, help="料盤初始胚料數（0–4）")
    ap.add_argument("--T-m", type=float, default=15.0, help="加工時間 [s]")
    ap.add_argument("--t-limit", type=float, default=600.0, help="每階段時間上限 [s]")
    ap.add_argument("--parse-only", action="store_true", help="只解析，不執行")
    ap.add_argument("--json", type=Path, help="結果寫成 JSON")
    ap.add_argument("--video", type=Path, help="輸出 MP4（每 0.25 s 一幀、20 fps＝5 倍速）")
    a = ap.parse_args(argv)

    print(f"[1] 解析指令：「{a.order}」")
    try:
        prog = parse(a.order)
    except OrderError as e:
        print(f"    拒絕 → {e}")
        out = {"order": a.order, "rejected": e.as_dict()}
        if a.json:
            a.json.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
        return 2
    show_program(prog)
    print(f"    正規說法（中）：{to_text(prog, 'zh')}")
    print(f"    正規說法（英）：{to_text(prog, 'en')}")
    out: dict = {"order": a.order, "prog": prog}
    if a.parse_only:
        print("    不在文法內的句子會被拒絕（不猜測）：")
        rej = []
        for txt in REJECT_DEMO:
            try:
                parse(txt)
                rej.append({"text": txt, "code": None})
                print(f"      「{txt}」→ 接受（非預期）")
            except OrderError as e:
                rej.append({"text": txt, "code": e.code})
                print(f"      「{txt}」→ {e.code}：{e.message}")
        out["reject_demo"] = rej
        if a.json:
            a.json.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
        return 0

    print(f"[2] 建立工作站（seed {a.seed}、料盤 {a.n_tray} 件、T_m {a.T_m:g} s）並執行")
    w0 = time.perf_counter()
    cell = make_cell(a.order, a.seed, a.n_tray, a.T_m, a.t_limit)
    frames = attach_video(cell) if a.video else None
    try:
        m = cell.run()
    finally:
        cell.close()
    wall = time.perf_counter() - w0
    inv = m["inv0"]
    print(f"    相機/感測器初始庫存：取料區 {inv['bench']}、料盤 {inv['tray']} 件")
    if m["outcome"] == "rejected":
        e = m["error"]
        print(f"    規劃拒絕 → {e['code']}：{e['message']}（手臂 0 動作）")
        out.update(outcome="rejected", error=e, wall_s=wall)
        rc = 2
    else:
        for k, sp in enumerate(m["plan"]["stages"]):
            print(f"    規劃 階段 {k + 1}：預期技能 {sp['skills']}")
        print("[3] 技能時間軸（模擬時間）")
        for r in m["skills"]:
            if r["action"] == "wait" and r["t1"] - r["t0"] < 0.05:
                continue
            extra = f" {CLS.get(r.get('cls'), r.get('cls'))}" if r.get("cls") else ""
            print(f"    {r['t0']:7.1f}–{r['t1']:7.1f} s  階段 {r.get('stage', -1) + 1}  {r['action']:<7s}{extra}"
                  f"  {'成功' if r['ok'] else '失敗'}")
        print(f"[4] 結果：{m['outcome']}（完工 {m['makespan']:.1f} s 模擬、牆鐘 {wall:.0f} s、加工循環 {m['n_cycles']}）")
        print(f"    終態：{fmt_count(m['final'])}")
        print(f"    預期：{fmt_count(m['expected'])}  → {'一致' if m['goal_ok'] else '不一致'}")
        print(f"    拆解＝規劃：{m['decomp_ok']}、階段順序正確：{m['order_ok']}、警報 {len(m['alarms'])}、人員呼叫 {len(m['operator'])}")
        keep = ("outcome", "success", "goal_ok", "decomp_ok", "order_ok", "makespan", "stage_time", "n_cycles",
                "final", "expected", "plan", "inv0", "alarms", "operator", "parse_ms", "plan_ms")
        out.update({k: m[k] for k in keep}, wall_s=wall,
                   skills=[{k: r[k] for k in ("action", "t0", "t1", "ok", "stage", "cls") if k in r} for r in m["skills"]])
        rc = 0 if m["success"] else 1
    if a.video and frames:
        import imageio.v2 as imageio

        a.video.parent.mkdir(parents=True, exist_ok=True)
        imageio.mimsave(a.video, [np.asarray(f) for f in frames], fps=20, macro_block_size=8)
        print(f"    動畫：{a.video}（{len(frames)} 幀）")
        out["video"] = str(a.video)
    if a.json:
        a.json.parent.mkdir(parents=True, exist_ok=True)
        a.json.write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
        print(f"    JSON：{a.json}")
    return rc


if __name__ == "__main__":
    sys.exit(main())
