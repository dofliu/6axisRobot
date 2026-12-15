"""範例 1：用 JSON / DSL 指令程式控制手臂取放（T007 指令介面）。

流程：
  1. 讀指令程式（.json 或 .dsl）→ `sixaxis.commands.parse` 驗證（格式/範圍錯誤即停，回報錯誤碼）
  2. 運動學 dry-run（不跑物理）：每道指令自動求時，得到預估週期
  3. 物理執行：T006 工作站＋T005 夾爪（PyBullet、計算力矩控制、1 kHz），逐指令回報終點誤差、
     速度/力矩使用率、夾持力，最後量測方塊放置誤差（相對 release 當下的 TCP 目標）
  4. 錯誤示範：examples/programs/errors.json 的每個案例應回報指定錯誤碼

用法（在 repo 根目錄）：
  PYTHONPATH=. python3 examples/ex1_json_commands.py
  PYTHONPATH=. python3 examples/ex1_json_commands.py --program examples/programs/bench_to_tray.dsl
  PYTHONPATH=. python3 examples/ex1_json_commands.py --json out.json --video out.mp4

使用私有暫存 URDF，可與 pytest 同時執行。說明見 docs/MANUAL.md 第 4 章。
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pybullet as pb

from sixaxis.commands import CommandError, Executor, parse
from sixaxis.graspsim import PED_TOP, Q_REF, GraspScene, tool_pose
from sixaxis.gripper import BLOCK, CUBE, CYLINDER
from sixaxis.robot import SixAxisRobot

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PROGRAM = ROOT / "examples/programs/bench_to_tray.json"
ERRORS = ROOT / "examples/programs/errors.json"
SPECS = {"cube": CUBE, "block": BLOCK, "cylinder": CYLINDER}


def load_program(path: Path):
    """回傳 (program, setup)。program 可直接交給 parse()/Executor.run()。"""
    text = path.read_text(encoding="utf-8")
    if path.suffix == ".json":
        data = json.loads(text)
        setup = data.get("setup", {}) if isinstance(data, dict) else {}
        return data, setup
    return text, {}  # DSL：方塊在預設取料點


def release_targets(cmds: list[dict]) -> list[list[float]]:
    """每個 release 指令當下的 TCP 目標（＝該指令之前最後一個運動指令的 tcp）。"""
    out, last = [], None
    for c in cmds:
        if c["cmd"].startswith("move_") and "tcp" in c:
            last = c["tcp"]
        if c["cmd"] == "release" and last is not None:
            out.append(list(last))
    return out


def start_q(setup: dict) -> np.ndarray:
    """物理場景的起始姿態：GraspScene 讓 TCP 停在取料點 (0.45, 0) 的抓取高度（夾爪張開），dry-run 也從這裡開始。"""
    spec = SPECS[setup.get("part", "cube")]
    return SixAxisRobot().ik(tool_pose([0.45, 0.0, PED_TOP + spec.height / 2]), Q_REF)[0]


def run_errors(path: Path = ERRORS) -> list[dict]:
    rows = []
    for case in json.loads(path.read_text(encoding="utf-8"))["cases"]:
        rep = Executor().run(case["program"])  # 解析＋運動學 dry-run
        code = rep.error.code if rep.error else None
        rows.append({"name": case["name"], "expect": case["expect"], "code": code,
                     "message": rep.error.message if rep.error else "", "ok": code == case["expect"]})
    return rows


class Recorder:
    """包住 GraspScene._arm_torque（每個 1 ms 子步呼叫一次），每 every 步記錄一次狀態；可選擇同時擷取畫面。"""

    def __init__(self, sc: GraspScene, every: int = 10, video_dt: float | None = None, size=(480, 360)):
        self.sc, self.every, self.k = sc, every, 0
        self.log = {k: [] for k in ("t", "q", "qd", "q_cmd", "tau")}
        self.video_dt, self.size, self.frames, self.t_last = video_dt, size, [], -1.0
        self._orig = sc._arm_torque
        sc._arm_torque = self

    def __call__(self):
        tau = self._orig()
        sc = self.sc
        if self.k % self.every == 0:
            q, qd = sc.sim.get_state()
            for key, v in zip(self.log, (sc.t, q, qd, sc._q_cmd, tau), strict=True):
                self.log[key].append(np.array(v, float).tolist() if key != "t" else float(v))
        if self.video_dt is not None and sc.t - self.t_last >= self.video_dt - 1e-9:
            self.t_last = sc.t
            views = [sc.sim.render(target=(0.44, -0.05, 0.14), distance=1.0, yaw=y, pitch=p, size=self.size, fov=42)
                     for y, p in ((40, -28), (180, -80))]
            self.frames.append(np.hstack(views))
        self.k += 1
        return tau


def run_physics(program, setup: dict, video: Path | None = None) -> dict:
    cmds = parse(program)
    spec = SPECS[setup.get("part", "cube")]
    xy = setup.get("xy", [0.45, 0.0])
    with tempfile.TemporaryDirectory() as td:
        sc = GraspScene(spec, workcell=True, render=True, urdf_path=Path(td) / "arm_gripper.urdf")
        try:
            pb.resetBasePositionAndOrientation(sc.obj, [xy[0], xy[1], sc.z_grasp + 1e-3], [0, 0, 0, 1],
                                               physicsClientId=sc.cid)
            sc.g.open()
            sc.wait(0.3)  # 方塊落定、夾爪張開
            rec = Recorder(sc, video_dt=0.04 if video else None)
            ex = Executor(sc)
            ex.t = sc.t  # 時鐘對齊模擬時間（扣掉落定的 0.3 s）
            t0, w0 = ex.t, time.perf_counter()
            rep = ex.run(cmds)
            wall = time.perf_counter() - w0
            sc.wait(0.3)
            pos, quat = pb.getBasePositionAndOrientation(sc.obj, physicsClientId=sc.cid)
            tilt = float(np.degrees(2 * np.arccos(min(1.0, abs(quat[3])))))
            clearance = float(sc.wc.min_clearance())
        finally:
            sc.close()
    out = {"ok": rep.ok, "error": rep.error.as_dict() if rep.error else None,
           "cycle_s": rep.t_total - t0, "sim_wall_s": wall, "results": rep.results,
           "obj_final": list(pos), "tilt_deg": tilt, "min_clearance_mm": clearance * 1e3, "log": rec.log}
    tg = release_targets(cmds)
    if tg:
        g = np.array(tg[-1])
        out["place_target"] = g.tolist()
        out["place_xy_err_mm"] = float(np.linalg.norm(np.array(pos[:2]) - g[:2]) * 1e3)
        out["place_z_err_mm"] = float((pos[2] - g[2]) * 1e3)
    if video:
        import imageio.v2 as imageio

        video.parent.mkdir(parents=True, exist_ok=True)
        imageio.mimsave(video, rec.frames, fps=25, macro_block_size=8)
        out["video"] = str(video)
        out["n_frames"] = len(rec.frames)
    return out


def fmt_result(r: dict) -> str:
    s = f"  #{r['index']:<2d} {r['cmd']:<8s} {r.get('id') or '':<12s}"
    if r["status"] != "ok":
        return s + f" 錯誤 {r['code']}：{r['message']}"
    if "duration" in r:
        s += (f" T={r['duration']:5.2f} s  終點誤差 {r.get('target_err_mm', 0):5.2f} mm"
              f"  速度/力矩使用率 {r.get('vel_ratio', 0):.2f}/{r.get('torque_ratio', 0):.2f}")
    elif r["cmd"] == "grip":
        s += f" 夾持力 L/R {r['fL_N']:.1f}/{r['fR_N']:.1f} N、指行程 {r['stroke_mm']:.1f} mm"
    return s


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--program", type=Path, default=DEFAULT_PROGRAM, help="指令程式（.json 或 .dsl）")
    ap.add_argument("--dry-run", action="store_true", help="只做解析與運動學 dry-run，不跑物理")
    ap.add_argument("--no-errors", action="store_true", help="略過錯誤示範")
    ap.add_argument("--json", type=Path, help="結果寫成 JSON（含 1 ms×10 取樣的關節角/速度/力矩紀錄）")
    ap.add_argument("--video", type=Path, help="輸出 MP4（雙視角，25 fps）")
    a = ap.parse_args(argv)

    program, setup = load_program(a.program)
    print(f"[1] 解析 {a.program.relative_to(ROOT) if a.program.is_relative_to(ROOT) else a.program}")
    try:
        cmds = parse(program)
    except CommandError as e:
        print(f"    解析失敗 → {e.code}：{e.message}")
        return 2
    print(f"    {len(cmds)} 道指令：" + "、".join(c["cmd"] for c in cmds))

    dex = Executor()
    dex.q = start_q(setup)  # 與物理場景相同的起始姿態
    dry = dex.run(cmds)
    print(f"[2] 運動學 dry-run：{'成功' if dry.ok else '失敗 ' + dry.error.code}，預估週期 {dry.t_total:.2f} s")
    out = {"program": str(a.program), "n_commands": len(cmds), "dry_run": {"ok": dry.ok, "t_total": dry.t_total,
           "error": dry.error.as_dict() if dry.error else None}}
    rc = 0 if dry.ok else 1

    if dry.ok and not a.dry_run:
        print("[3] 物理執行（PyBullet，1 kHz 計算力矩控制）")
        ph = run_physics(program, setup, a.video)
        for r in ph["results"]:
            print(fmt_result(r))
        print(f"    結果：{'成功' if ph['ok'] else '失敗'}，週期 {ph['cycle_s']:.2f} s（dry-run 預估 {dry.t_total:.2f} s），"
              f"模擬牆鐘 {ph['sim_wall_s']:.1f} s")
        if "place_xy_err_mm" in ph:
            print(f"    放置誤差：XY {ph['place_xy_err_mm']:.2f} mm、Z {ph['place_z_err_mm']:+.2f} mm、"
                  f"傾角 {ph['tilt_deg']:.2f}°；手臂與場景最小間隙 {ph['min_clearance_mm']:.1f} mm")
        if a.video:
            print(f"    動畫：{a.video}（{ph['n_frames']} 幀）")
        out["physics"] = ph
        rc = 0 if ph["ok"] else 1

    if not a.no_errors:
        print("[4] 錯誤示範（examples/programs/errors.json，dry-run）")
        rows = run_errors()
        for r in rows:
            print(f"    {'✓' if r['ok'] else '✗'} {r['name']:<14s} → {r['code']}（預期 {r['expect']}）")
        out["errors"] = rows
        if not all(r["ok"] for r in rows):
            rc = 1

    if a.json:
        a.json.parent.mkdir(parents=True, exist_ok=True)
        a.json.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"    JSON：{a.json}")
    return rc


if __name__ == "__main__":
    sys.exit(main())
