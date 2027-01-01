# 6axisRobot 使用手冊

本手冊帶你從安裝開始，依序做到：用 JSON 指令控制手臂、跑工廠製程任務、下一句高階指令讓工作站自己拆解工作、
訓練與評估強化學習策略，最後看懂每一份測試報告的數字從哪裡來。三個範例腳本都可以直接執行：

| 範例 | 內容 | 指令 | 時間（4 核容器） |
|---|---|---|---|
| [範例 1](#46-範例-1指令程式取放) | JSON／DSL 指令程式 → dry-run → 物理執行與量測 → 錯誤碼示範 | `PYTHONPATH=. python3 examples/ex1_json_commands.py` | 約 4 s |
| [範例 2](#64-範例-2一句話完成工作) | 高階指令「把紅色物件放到料箱 A，然後幫 CNC 上料 3 件」→ 規劃 → 行為樹執行 → 相機驗收 | `PYTHONPATH=. python3 examples/ex2_high_level_order.py` | 約 50 s |
| [範例 3](#75-範例-3評估與重現-rl-結果) | 已訓練 RL 取放模型 vs 腳本基準（Wilson 區間、McNemar）；可選訓練示範、逐回合對照報告 | `PYTHONPATH=. python3 examples/ex3_rl_train_eval.py` | 約 1 分鐘 |

手冊中附「輸出」的程式片段與範例輸出都是實際執行結果，`tests/test_manual.py` 與 `tests/test_examples.py`
會重新執行並逐行比對（numpy 2.4.6），也會檢查本手冊提到的每個檔案、腳本選項、Gymnasium 環境 ID 與錯誤碼確實存在。

**約定**：所有指令都在 repo 根目錄執行；直接執行 `scripts/`、`examples/` 下的腳本需 `PYTHONPATH=.`；單位為 SI（m、rad、s、N、N·m）；
座標為手臂基座座標（z 朝上，工作台在 +x 方向）。

## 目錄

1. [系統概觀](#1-系統概觀)
2. [安裝與驗證](#2-安裝與驗證)
3. [第一步：運動學與動力學](#3-第一步運動學與動力學)
4. [下達 JSON 指令](#4-下達-json-指令t007)
5. [跑工廠任務](#5-跑工廠任務phase-2)
6. [高階指令與主動判斷](#6-高階指令與主動判斷t208t304t306)
7. [強化學習：訓練與評估](#7-強化學習訓練與評估t201t207)
8. [產生動畫與圖](#8-產生動畫與圖)
9. [讀報告](#9-讀報告)
10. [測試](#10-測試)
11. [疑難排解](#11-疑難排解)
12. [附錄：模組速查與工作站座標](#12-附錄模組速查與工作站座標)

---

## 1. 系統概觀

整個系統由下往上分層，每一層只用下一層的介面：

| 層 | 內容 | 主要模組 | Roadmap |
|---|---|---|---|
| 模型 | DH 參數、正/逆運動學（封閉解最多 8 解）、幾何 Jacobian、遞迴牛頓–尤拉動力學 | `sixaxis/robot.py` | T001–T002 |
| 物理 | PyBullet 介面（URDF 由 DH 產生）、離屏渲染 | `sixaxis/urdf.py`、`sixaxis/pbsim.py` | T002 |
| 軌跡與控制 | 五次/梯形時間律、直線/圓弧路徑、時間縮放；PD＋重力補償、計算力矩、阻抗/導納 | `sixaxis/trajectory.py`、`sixaxis/control.py` | T003–T004 |
| 夾爪與場景 | 平行夾爪＋物件、工作站（工作台、輸送帶、料盤、治具、碰撞群組） | `sixaxis/gripper.py`、`sixaxis/graspsim.py`、`sixaxis/scene.py` | T005–T006 |
| 指令介面 | JSON/DSL 指令解析、驗證、執行（dry-run 或物理） | `sixaxis/commands.py` | T007 |
| 製程 | 搬運、取放、碼垛、輸送帶追蹤、銲接、噴塗、鎖螺絲、拋光、軸孔插入、避障規劃、分類揀選、機台上下料 | `sixaxis/tasks.py` 等 12 個模組（[第 5 章](#5-跑工廠任務phase-2)） | T101–T112 |
| 強化學習 | Gymnasium 環境（reach/pick/place/隨機姿態＋DR/障礙物/感知）、SB3 訓練、傳統 vs RL 比較 | `sixaxis/rlenv.py`、`sixaxis/rltrain.py`、`sixaxis/compare.py` 等 | T201–T207、T302–T303 |
| 主動判斷 | 行為樹任務層、失敗偵測、恢復、故障注入、高階指令、30 分鐘班次、人機協作安全 | `sixaxis/taskcell.py`、`sixaxis/guard.py`、`sixaxis/ordercell.py`、`sixaxis/shift.py`、`sixaxis/ssmshift.py` 等 | T208、T301–T306 |

資料流（以範例 2 為例）：

```text
「把紅色物件放到料箱 A，然後幫 CNC 上料 3 件」
   │ orders.parse（受控語言 → 正規形 {"stages": [[task…]]}）
   ▼
俯視相機＋料盤感測器 → Inventory ── orders.plan_program（逐階段資源模擬、預期技能數）
   │                                  └ OrderCell.check_blocking（幾何預檢）
   ▼
OrderCell 行為樹（每個 tick 依觀測選技能：下料 > 上料 > 分類/補料 > 等待）
   │ 技能 load / unload / sort / refill ── T110 避障規劃 ── 計算力矩控制 ── PyBullet 1 kHz
   │ 監控：指編碼器、驅動器出力、動量觀測器、預觸測距 → 恢復或升級
   ▼
完工相機盤點：終態 = 規劃預期 → success
```

目錄：`sixaxis/`（程式庫）、`robots/`（產生的 URDF 與網格）、`models/`（已訓練模型）、`scripts/`（各任務的報告/動畫腳本）、
`examples/`（本手冊的範例）、`tests/`、`docs/`（ROADMAP、PROGRESS、報告、動畫、文件網站）、`data/`（評估結果 JSON）。
各模組的詳細說明在 [CLAUDE.md](../CLAUDE.md)「程式結構」。

---

## 2. 安裝與驗證

### 2.1 需求

* Python 3.11 以上（開發容器為 3.13）、可編譯 C++ 的工具鏈（pybullet 3.2.7 沒有現成 wheel，需從原始碼編譯，約 3–5 分鐘）。
* 套件版本見 [requirements.txt](../requirements.txt)。RL 報告（T205/T207a/T302b 等）的逐回合重現需要其中的 numpy 2.4.6（[7.6 節](#76-決定性與-numpy-版本)）。
* 訓練只需要 CPU；4 核即可在 40 分鐘內完成一個訓練回合（預算到時存檔、下次接續）。

### 2.2 安裝步驟

一律用 `python3 -m pip`（系統的 `pip` 可能對應另一個 Python）：

```bash
python3 -m pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu   # CPU 版 torch
python3 -m pip install -r requirements.txt
python3 -m pip install "setuptools<70" wheel
python3 -m pip install --no-build-isolation pybullet==3.2.7
```

pybullet 的編譯需要舊版 setuptools（`--no-build-isolation` 讓它用目前環境的 setuptools）。
若安裝時出現 `AttributeError: install_layout` 或 `cannot import name '_safe_license_file'`，見 [第 11 章](#11-疑難排解)。

### 2.3 驗證安裝

```bash
python3 -c "import numpy, scipy, pybullet, torch, gymnasium, stable_baselines3; print(numpy.__version__)"
python3 -m pytest -m fast -q tests/test_kinematics.py tests/test_commands.py   # 幾秒
PYTHONPATH=. python3 examples/ex1_json_commands.py                           # 範例 1，約 4 s
```

範例 1 最後一行出現 6 個 ✓、放置誤差小於 1 mm，就表示運動學、動力學、PyBullet、夾爪與工作站都正常。
完整測試分三層（[第 10 章](#10-測試)）：日常用 `python3 -m pytest -m fast`（約 3.6 分鐘）。

---

## 3. 第一步：運動學與動力學

`SixAxisRobot`（`sixaxis/robot.py`）是 UR5 類手臂的數學模型，全部自寫（NumPy/SciPy）：

* `fk(q)`：法蘭位姿（4×4 齊次矩陣）；`link_frames(q)`：各連桿座標系。
* `ik(T, q_ref)`：Hawkins 封閉解，回傳限位內的所有解（最多 8 個），依離 `q_ref` 遠近排序；`ik_numeric` 為 LM 數值解。
* `jacobian(q)`：6×6 幾何 Jacobian（基座座標，線速度在上）；`singularities(q)`、`sigma_min(q)` 判斷奇異。
* `rne(q, qd, qdd)`：遞迴牛頓–尤拉逆動力學；`mass_matrix`、`gravity_torque`、`forward_dynamics`、`simulate`（RK4）。

TCP（Tool Center Point）是夾爪兩指的夾持中心，在法蘭 z 軸前方 95 mm（`gripper.T_TCP`）。`graspsim.tool_pose(p)` 給出
「TCP 在 p、工具朝下」時的法蘭位姿，是本系統最常用的目標姿態：

<!-- check -->
```python
import numpy as np

from sixaxis.graspsim import Q_REF, tool_pose
from sixaxis.robot import SixAxisRobot

r = SixAxisRobot()
T_goal = tool_pose([0.45, 0.10, 0.25])      # TCP（夾持中心）在 (0.45, 0.10, 0.25) m、工具朝下的法蘭位姿
sols = r.ik(T_goal, q_ref=Q_REF)            # 封閉解（限位內，依離 q_ref 遠近排序）
q = sols[0]
T = r.fk(q)                                 # 正向運動學：法蘭位姿 4×4
J = r.jacobian(q)                           # 6×6 幾何 Jacobian（基座座標）
tau_g = r.rne(q, np.zeros(6), np.zeros(6))  # 遞迴牛頓–尤拉：靜止時＝重力力矩
print("IK 解數:", len(sols), "  FK 往返誤差 < 1e-12:", np.abs(T - T_goal).max() < 1e-12)
print("關節角 [deg]:", np.round(np.degrees(q), 1) + 0.0)
print("最小奇異值:", round(float(np.linalg.svd(J, compute_uv=False)[-1]), 4))
print("重力力矩 [N·m]:", np.round(tau_g, 2) + 0.0)
```

輸出：

```text
IK 解數: 8   FK 往返誤差 < 1e-12: True
關節角 [deg]: [  26.2  -86.  -106.6  -77.4   90.   -63.8]
最小奇異值: 0.2488
重力力矩 [N·m]: [ 0.   12.24 14.87  0.74  0.    0.  ]
```

這些函式的正確性在 T002 對 PyBullet 驗證過（FK 位置誤差 4e-8 m、IK 1000/1000 往返、逆動力學誤差 1.3e-5 N·m，
見 [T002 報告](test-reports/2026-11-01_T002.md)）。公式來源寫在 `sixaxis/robot.py` 的註解。

**PyBullet**：`sixaxis.pbsim.PBRobot` 載入由 DH 產生的 URDF（`robots/ur5_like.urdf`；改了參數或外觀要
`python3 -m sixaxis.urdf` 重新產生）。做數值比對時用不含地面的實例；要渲染才加地面（`plane=True`）。
`PBRobot.render(target=..., distance=..., yaw=..., pitch=..., size=...)` 已含光影、陰影與反鋸齒。

---

## 4. 下達 JSON 指令（T007）

### 4.1 指令

| 指令 | 參數 | 說明 |
|---|---|---|
| `move_j` | `tcp`=[x,y,z]（工具朝下）或 `q`／`q_deg`（6 個關節角）；可選 `T`、`speed`、`profile` | 關節空間點到點（五次多項式或梯形） |
| `move_l` | `tcp`；可選 `T`、`speed`、`profile` | TCP 直線，姿態保持 |
| `move_c` | `via`、`tcp`；可選 `T`、`speed`、`profile` | 過 `via` 到 `tcp` 的圓弧，姿態保持 |
| `grip` | 可選 `force`（N，預設 40，上限 235） | 夾持；夾到底（沒有物件）回報 GRIP_EMPTY |
| `release` | — | 張開夾爪（0.4 s） |
| `wait` | `T` | 等待 T 秒 |
| `set_speed` | `speed` ∈ (0, 1] | 設定之後運動的速度比例 |

每道指令都可加 `id`（標籤，出現在回報裡）。`profile` 為 `quintic`（預設）或 `trapezoid`。

**時間規則**：沒給 `T` 時，執行器以 `trajectory.fit_duration` 求「速度與力矩使用率 ≤ 0.5 × speed」的最短時間（保留一半餘裕給負載與夾持穩定）；
給了 `T` 但超出速度/力矩/限位 → 回報 LIMIT，**不會默默改時間**。

### 4.2 格式

JSON：指令陣列，或 `{"commands": [...]}`（其他鍵會被忽略，所以可以附加說明或場景設定，例如範例 1 的 `setup`）。
[examples/programs/bench_to_tray.json](../examples/programs/bench_to_tray.json)：

```json
{
  "setup": {"part": "cube", "xy": [0.45, 0.0]},
  "commands": [
    {"cmd": "move_j", "tcp": [0.45, 0.0, 0.30], "id": "above_pick"},
    {"cmd": "move_l", "tcp": [0.45, 0.0, 0.125], "speed": 0.5, "id": "descend"},
    {"cmd": "grip", "force": 40, "id": "grip"},
    {"cmd": "move_l", "tcp": [0.45, 0.0, 0.25], "id": "lift"},
    {"cmd": "move_c", "via": [0.52, -0.0625, 0.25], "tcp": [0.495, -0.125, 0.25], "id": "arc_to_tray"},
    {"cmd": "move_l", "tcp": [0.495, -0.125, 0.129], "speed": 0.5, "id": "place_down"},
    {"cmd": "release", "id": "release"},
    {"cmd": "move_l", "tcp": [0.495, -0.125, 0.25], "id": "retreat"}
  ]
}
```

DSL：每行一個指令，`鍵=值`，值為 JSON 或逗號分隔數字，`#` 之後為註解
（[examples/programs/bench_to_tray.dsl](../examples/programs/bench_to_tray.dsl)）：

```text
move_j tcp=0.45,0,0.30
move_l tcp=0.45,0,0.125 speed=0.5
grip force=40
```

高度怎麼算：工作台頂面 z = 0.10 m，50 mm 方塊的中心（＝抓取 TCP 高度）是 0.125 m；料盤底板厚 4 mm，放進料盤格的 TCP 高度是 0.129 m。
座標速查見 [12.2 節](#122-工作站座標)。

### 4.3 錯誤碼

| 錯誤碼 | 何時發生 | 在哪一層檢查 |
|---|---|---|
| SYNTAX | 格式錯誤、未知指令、缺參數、型別錯誤 | 解析（`parse`） |
| RANGE | 參數超出範圍（夾持力、速度比例…）、圓弧三點共線 | 解析／規劃 |
| UNREACHABLE | IK 無解（限位內）、路徑上 IK 不收斂 | 運動學（dry-run 即可發現） |
| LIMIT | 關節限位、給定 `T` 下速度或力矩超限 | 運動學 |
| COLLISION | 執行中手臂與工作站靜態體接觸（每 50 ms 檢查） | 物理 |
| GRIP_EMPTY | 夾持落空（指行程到底或接觸力不足） | 物理 |

執行器遇到第一個錯誤就停止，回報指令序號與錯誤碼（`Report.error`）。

### 4.4 dry-run 與物理執行

`Executor(scene=None)` 只做運動學 dry-run：照樣自動求時、檢查 IK/限位/速度/力矩，但不跑物理，可在幾毫秒內驗證一個程式：

<!-- check -->
```python
from sixaxis.commands import Executor

prog = [
    {"cmd": "move_j", "tcp": [0.45, 0.0, 0.30], "id": "above"},
    {"cmd": "move_l", "tcp": [0.45, 0.0, 0.125], "speed": 0.5, "id": "descend"},
    {"cmd": "grip", "force": 40},
    {"cmd": "move_l", "tcp": [0.45, 0.0, 0.25], "id": "lift"},
]
rep = Executor().run(prog)                 # scene=None：運動學 dry-run（自動求時、檢查 IK/限位/速度/力矩）
for r in rep.results:
    print(f"{r['id']:<8s} {r.get('duration', 0.5):.2f} s  使用率 速度 {r.get('vel_ratio', 0):.2f} 力矩 {r.get('torque_ratio', 0):.2f}")
print("預估週期:", round(rep.t_total, 2), "s")
bad = Executor().run("move_j tcp=0.45,0,0.3\nmove_l tcp=0.45,0.3,0.3 T=0.1")
print("錯誤:", bad.error.index, bad.error.code)
```

輸出：

```text
above    0.16 s  使用率 速度 0.48 力矩 0.20
descend  2.33 s  使用率 速度 0.12 力矩 0.10
grip#2   0.50 s  使用率 速度 0.00 力矩 0.00
lift     0.83 s  使用率 速度 0.25 力矩 0.11
預估週期: 3.83 s
錯誤: 1 LIMIT
```

（沒給 `id` 的指令自動命名為 `指令#序號`。dry-run 的起點是 TCP 在 (0.45, 0, 0.25) 的姿態，所以第一道 `move_j` 只需 0.16 s。）

物理執行：把 `GraspScene`（T005 夾爪＋T006 工作站，PyBullet 1 kHz、計算力矩控制）交給執行器：

<!-- check-slow -->
```python
import tempfile
from pathlib import Path

from sixaxis.commands import Executor
from sixaxis.graspsim import GraspScene
from sixaxis.gripper import CUBE

with tempfile.TemporaryDirectory() as td:
    sc = GraspScene(CUBE, workcell=True, urdf_path=Path(td) / "arm.urdf")  # 私有 URDF：可與 pytest 並行
    rep = Executor(sc).run(open("examples/programs/bench_to_tray.dsl").read())
    print(rep.ok, round(rep.t_total, 2), "s", [round(r.get("target_err_mm", 0), 2) for r in rep.results])
    sc.close()
```

輸出（各指令的終點 TCP 誤差 [mm]；grip/release 為 0）：

```text
True 7.65 s [0.02, 0.0, 0, 0.47, 0.61, 0.3, 0, 0.01]
```

`urdf_path` 很重要：不給的話會重寫共用的 `robots/ur5_gripper.urdf`，與同時執行的 pytest 互相干擾。

### 4.5 指令回報

`rep.results` 每道指令一個 dict：`duration`（s）、`vel_ratio`/`torque_ratio`（規劃軌跡的峰值使用率）、`target_err_mm`（終點 TCP 誤差）、
`grip` 的 `fL_N`/`fR_N`（兩指接觸力）與 `stroke_mm`；失敗的指令有 `code`、`message`。

### 4.6 範例 1：指令程式取放

```bash
PYTHONPATH=. python3 examples/ex1_json_commands.py                                            # JSON 程式
PYTHONPATH=. python3 examples/ex1_json_commands.py --program examples/programs/bench_to_tray.dsl  # DSL 程式
PYTHONPATH=. python3 examples/ex1_json_commands.py --json out.json --video out.mp4             # 另存結果與動畫（動畫約 3 分鐘）
```

[examples/ex1_json_commands.py](../examples/ex1_json_commands.py) 依序做：解析驗證 → 運動學 dry-run（從與物理場景相同的起始姿態）→
物理執行並逐指令回報 → 量測方塊放置誤差（相對 `release` 當下的 TCP 目標）→ 執行
[examples/programs/errors.json](../examples/programs/errors.json) 的 6 個錯誤案例。`--json` 另存每 10 ms 一筆的關節角、速度、
命令角與力矩，可直接畫曲線。

<!-- output:ex1 -->
```text
[1] 解析 examples/programs/bench_to_tray.json
    8 道指令：move_j、move_l、grip、move_l、move_c、move_l、release、move_l
[2] 運動學 dry-run：成功，預估週期 8.22 s
[3] 物理執行（PyBullet，1 kHz 計算力矩控制）
  #0  move_j   above_pick   T= 0.58 s  終點誤差  0.02 mm  速度/力矩使用率 0.50/0.13
  #1  move_l   descend      T= 2.33 s  終點誤差  0.00 mm  速度/力矩使用率 0.12/0.10
  #2  grip     grip         夾持力 L/R 40.0/40.0 N、指行程 15.0 mm
  #3  move_l   lift         T= 0.83 s  終點誤差  0.47 mm  速度/力矩使用率 0.25/0.11
  #4  move_c   arc_to_tray  T= 1.15 s  終點誤差  0.50 mm  速度/力矩使用率 0.17/0.14
  #5  move_l   place_down   T= 1.61 s  終點誤差  0.42 mm  速度/力矩使用率 0.12/0.13
  #6  release  release     
  #7  move_l   retreat      T= 0.81 s  終點誤差  0.01 mm  速度/力矩使用率 0.24/0.14
    結果：成功，週期 8.21 s（dry-run 預估 8.22 s），模擬牆鐘 1.8 s
    放置誤差：XY 0.46 mm、Z -0.01 mm、傾角 0.99°；手臂與場景最小間隙 106.4 mm
[4] 錯誤示範（examples/programs/errors.json，dry-run）
    ✓ 未知指令           → SYNTAX（預期 SYNTAX）
    ✓ 缺少必要參數 tcp     → SYNTAX（預期 SYNTAX）
    ✓ 夾持力超出範圍        → RANGE（預期 RANGE）
    ✓ 目標在工作範圍外       → UNREACHABLE（預期 UNREACHABLE）
    ✓ 給定時間太短（超速）     → LIMIT（預期 LIMIT）
    ✓ 圓弧三點共線         → RANGE（預期 RANGE）
```

怎麼讀：

* 終點誤差 0.4–0.5 mm 出現在持物之後：計算力矩控制器的模型不含方塊質量（0.2 kg），重力造成小的穩態下垂；空手時 ≤ 0.02 mm。
* 物理週期與 dry-run 預估相差 0.01 s：兩者用同一套求時，差別只在模擬步長取整。
* 傾角 0.99° 是方塊落進料盤格（格寬 58 mm、單邊間隙 4 mm）時的微小傾斜；T007 報告同一程式為 XY 0.49 mm。
* 改程式後先用 `--dry-run` 檢查，通過後再跑物理。

---

## 5. 跑工廠任務（Phase 2）

每個製程都是一個模組，提供「建立場景 → 執行 → 量測」的函式；各任務的報告腳本示範完整用法，報告的「可重現指令」一節列出重跑方式。

| 任務 | 模組 | 入口 | 報告腳本（可重現） |
|---|---|---|---|
| T101 點到點搬運 | `sixaxis/tasks.py` | `transfer_program`、`run_transfer` | `scripts/t101_report.py` |
| T102 取放（含偏差與恢復） | `sixaxis/tasks.py` | `pick_place_program`、`run_pick_place(recover=True)` | `scripts/t102_report.py` |
| T103 疊棧/碼垛 | `sixaxis/stacking.py` | `run_stack`、`stack_margins`（靜力穩定判據） | `scripts/t103_report.py` |
| T104 輸送帶追蹤抓取 | `sixaxis/tracking.py` | `BeltEstimator`、`track_pick`、`run_flow` | `scripts/t104_report.py` |
| T105 銲接 | `sixaxis/welding.py` | `WeldCell`、`turtle_seam`、`run_job` | `scripts/t105_report.py` |
| T106 噴塗 | `sixaxis/spraying.py` | `SprayCell`、`SprayModel`、`raster_path` | `scripts/t106_report.py` |
| T107 鎖螺絲 | `sixaxis/screwing.py` | `ScrewCell`、`ThreadModel`、`bench_test` | `scripts/t107_report.py` |
| T108 去毛邊/拋光 | `sixaxis/finishing.py` | `FinishCell`、`PadModel`、`routh_kcrit` | `scripts/t108_report.py` |
| T109 軸孔插入 | `sixaxis/insertion.py` | `InsertCell`、`capture_radius`、`chamfer_forces` | `scripts/t109_report.py` |
| T110 避障規劃 | `sixaxis/planning.py`、`sixaxis/scenarios.py` | `CollisionChecker`、`RRTStar`、`shortcut`、`time_path` | `scripts/t110_report.py` |
| T111 多物件分類揀選 | `sixaxis/sorting.py` | `OverheadCamera`、`grasp_candidates`、`plan_sequence`、`SortCell` | `scripts/t111_report.py` |
| T112 機台上下料 | `sixaxis/tending.py` | `Machine`、`TendCell`、`cycle_model` | `scripts/t112_report.py` |

最小例子（T101 搬運：`transfer_program` 產生 8 道 T007 指令，`run_transfer` 執行並量測）：

<!-- check-slow -->
```python
import tempfile
from pathlib import Path

from sixaxis.commands import Executor
from sixaxis.graspsim import GraspScene
from sixaxis.gripper import CUBE
from sixaxis.tasks import run_transfer

with tempfile.TemporaryDirectory() as td:
    sc = GraspScene(CUBE, workcell=True, urdf_path=Path(td) / "arm.urdf")
    m = run_transfer(sc, Executor(sc), src=(0.40, 0.00), dst=(0.43, 0.01))
    print(m["success"], f"週期 {m['cycle_s']:.2f} s  放置誤差 XY {m['xy_err_mm']:.2f} mm  傾角 {m['tilt_deg']:.2f}°")
    print("速度/力矩使用率", round(m["vel_util"], 2), round(m["torque_util"], 2))
    sc.close()
```

輸出（[T101 報告](test-reports/2026-11-06_T101.md) 隨機 30 組：週期平均 5.02 s、XY 誤差平均 0.42 mm）：

```text
True 週期 4.98 s  放置誤差 XY 0.41 mm  傾角 0.08°
速度/力矩使用率 0.5 0.43
```

注意：

* 報告腳本會把結果寫到該任務**原日期**的 `docs/media/`、`docs/test-reports/data/` 檔名，重跑會覆寫已提交的檔案；只是要看數字時，
  跑完用 `git diff --stat` 檢查、用 `git checkout -- docs data` 還原，或改用模組函式自己寫小腳本。
* T104–T109 的報告腳本會重寫 `robots/` 下的工具 URDF（`ur5_gripper.urdf`、`ur5_torch.urdf` 等），**不可與 pytest 同時執行**；
  T110 規劃、T111/T112 與之後的模組都用私有暫存 URDF，可平行。
* 每個模組的模型依據（公式與文獻）寫在模組開頭的註解與報告的「模型與參數」一節。

---

## 6. 高階指令與主動判斷（T208、T304–T306）

### 6.1 受控語言與正規形

`sixaxis/orders.py` 把中文或英文的受控語言（或 JSON）轉成正規形 `{"stages": [[task, …], …]}`：

* 任務：`move`（類別 red/blue/green 的物件 n 件 → binA/binB/tray）、`tend`（CNC 完成 n 件加工循環）、`wait`（本階段至少 T 秒）。
  「分類」＝藍 → 料箱 A、綠 → 料箱 B；「補料」＝紅色胚料 → 料盤。
* 「然後／接著／then」開新階段（依序）；「同時／一邊／while」在同一階段（由行為樹交錯）。只有標點沒有連接詞 → 依序。
* 未給數量＝全部；物件可用顏色或形狀（方塊＝紅、長方柱＝藍、圓柱＝綠）。
* **不在文法內的句子一律拒絕（不猜測）**，寧可要求改寫，也不執行誤解的指令。

| 錯誤碼 | 層 | 例子 |
|---|---|---|
| SYNTAX | 語言 | 「請幫我整理一下桌面」 |
| UNKNOWN_OBJECT | 語言 | 「把紫色物件放到料箱 A」 |
| INVALID_DEST | 語言 | 「分類紅色物件」（紅色胚料沒有預設料箱） |
| RANGE | 語言 | 數量或時間超出範圍 |
| MISSING | 語言 | 「幫 CNC 上料」（缺件數） |
| AMBIGUOUS | 語言 | 一個數量搭配多個類別 |
| INSUFFICIENT | 規劃 | 物件或胚料不足 |
| CAPACITY | 規劃 | 料箱（2 格）或料盤空格不足 |
| CONFLICT | 規劃 | 同一階段兩個任務爭用同一批物件 |
| BLOCKED | 執行前幾何預檢 | 要取的物件被指令沒提到的物件擋住，夾爪放不下 |

文法細節見 `sixaxis/orders.py` 開頭與 [T304 報告](test-reports/2026-12-07_T304.md) §2.2；手寫語料在 `data/t304_corpus.json`。

### 6.2 規劃

`plan_program(prog, inventory)` 在觀測庫存上逐階段模擬資源：把「全部」具體化、分配胚料來源（料盤優先）、檢查可行性、
輸出每階段預期技能數（之後用來驗證執行的拆解是否正確）。不需要物理模擬：

<!-- check -->
```python
from sixaxis.orders import Inventory, OrderError, parse, plan_program

prog = parse("把紅色物件放到料箱 A，然後幫 CNC 上料 3 件")
print(prog)
plan = plan_program(prog, Inventory(bench={"red": 1, "blue": 2, "green": 2}, tray=3))
for k, sp in enumerate(plan.stages):
    print(f"階段 {k + 1}: 技能 {dict(sp.skills)}  胚料來源 料盤 {sp.from_tray}／取料區 {sp.from_bench}")
try:
    plan_program(parse("幫 CNC 上料 5 件"), Inventory(bench={"red": 1, "blue": 0, "green": 0}, tray=3))
except OrderError as e:
    print(e.code, e.message)
```

輸出：

```text
{'stages': [[{'task': 'move', 'cls': 'red', 'to': 'binA', 'count': None}], [{'task': 'tend', 'count': 3}]]}
階段 1: 技能 {'sort': 1}  胚料來源 料盤 0／取料區 0
階段 2: 技能 {'load': 3, 'unload': 3}  胚料來源 料盤 3／取料區 0
INSUFFICIENT 胚料只有 4 件（料盤 3＋取料區 1），需要 5
```

### 6.3 執行：OrderCell

`OrderCell`（`sixaxis/ordercell.py`）是整合工作站：T112 加工機（自動門、虎鉗、PLC 信號）、料盤、輸送帶、取料區散置物件、
俯視 RGB-D 相機、兩個料箱。執行時：

1. 拍照建立庫存 → 解析 → 規劃 → 幾何預檢（不可行就在手臂動作前拒絕）。
2. 每個階段建立配額行為樹：下料 > 上料 > 加工中「放得進剩餘時間」的分類/補料 > 等待；黑板只列配額內的物件，指令沒提到的物件不動。
3. 技能內監控（指編碼器、驅動器出力、預觸測距、相機重拍）→ 恢復（重閉、重抓、重規劃）或升級（安全停止、呼叫人員）。
4. 完工以相機盤點，終態＝規劃預期才算 success。

最簡單的呼叫是 `run_order`：

```python
from sixaxis.ordercell import run_order

m = run_order("Sort all objects while machining 2 parts", seed=3)
print(m["outcome"], m["makespan"], m["final"])   # 另有 skills（技能時間軸）、plan、alarms、operator…
```

`run_order` 與 `OrderCell` 預設開啟所有修正（F001–F006，[6.6 節](#66-修正旗標與舊報告的重現)）。

### 6.4 範例 2：一句話完成工作

```bash
PYTHONPATH=. python3 examples/ex2_high_level_order.py                                   # Roadmap 的範例指令
PYTHONPATH=. python3 examples/ex2_high_level_order.py --order "Sort all objects while machining 2 parts" --seed 3
PYTHONPATH=. python3 examples/ex2_high_level_order.py --parse-only --order "把紫色物件放到料箱 A"
PYTHONPATH=. python3 examples/ex2_high_level_order.py --json out.json --video out.mp4    # 動畫約多 1 分鐘
```

[examples/ex2_high_level_order.py](../examples/ex2_high_level_order.py) 的輸出（seed 1、料盤 3 件、加工 15 s）：

<!-- output:ex2 -->
```text
[1] 解析指令：「把紅色物件放到料箱 A，然後幫 CNC 上料 3 件」
    階段 1：把全部紅色方塊放到料箱 A   [{"task": "move", "cls": "red", "to": "binA", "count": null}]
    階段 2：幫 CNC 上料 3 件   [{"task": "tend", "count": 3}]
    正規說法（中）：把全部紅色方塊放到料箱 A，然後幫 CNC 上料 3 件
    正規說法（英）：put all the red cubes into bin A, then load 3 parts into the CNC
[2] 建立工作站（seed 1、料盤 3 件、T_m 15 s）並執行
    相機/感測器初始庫存：取料區 {'red': 1, 'blue': 2, 'green': 2}、料盤 3 件
    規劃 階段 1：預期技能 {'sort': 1}
    規劃 階段 2：預期技能 {'load': 3, 'unload': 3}
[3] 技能時間軸（模擬時間）
        0.6–    9.5 s  階段 1  sort    紅  成功
        9.5–   15.8 s  階段 2  load     成功
       15.8–   32.8 s  階段 2  wait     成功
       32.8–   44.6 s  階段 2  unload   成功
       44.6–   51.2 s  階段 2  load     成功
       51.2–   68.2 s  階段 2  wait     成功
       68.2–   80.0 s  階段 2  unload   成功
       80.0–   86.8 s  階段 2  load     成功
       86.8–  103.8 s  階段 2  wait     成功
      103.8–  115.6 s  階段 2  unload   成功
[4] 結果：success（完工 115.0 s 模擬、牆鐘 49 s、加工循環 3）
    終態：藍×2@取料區、綠×2@取料區、紅成品×3@輸送帶、紅胚料×1@料箱 A
    預期：藍×2@取料區、綠×2@取料區、紅成品×3@輸送帶、紅胚料×1@料箱 A  → 一致
    拆解＝規劃：True、階段順序正確：True、警報 0、人員呼叫 0
```

怎麼讀：

* 階段 2 的 `wait`：加工中手臂沒有配額內的側工作（藍/綠物件不在指令裡），所以在門外等；這正是指令要的行為。
  同一場景下 T208a 會趁加工時把藍/綠分類，因為它的目標寫死為全部。
* 時間軸與 [T304 報告](test-reports/2026-12-07_T304.md) §4 的示範回合完全相同（完工 114.98 s）。
* 換一句「同時」的指令（例如 `--order "Sort all objects while machining 2 parts" --seed 3`）可以看到分類技能插進加工的等待時間。

### 6.5 長時程班次與人機協作

| 情境 | 入口 | 報告腳本 |
|---|---|---|
| T208a 行為樹任務層（5 種策略比較） | `taskcell.run_cell(CellConfig(policy="bt", seed=1))` | `scripts/t208a_report.py --procs 4` |
| T208d 監控＋恢復＋故障注入 | `guard.run_guard_cell(seed, scenario)` | `scripts/t208d_report.py` |
| T305a 30 分鐘班次（輸送帶來料 → 分類 → 上下料 → 碼垛） | `shift.run_shift(ShiftConfig(seed=1, T_a=15.0))` | `scripts/t305a_report.py --procs 3` |
| T305b 隨機故障班次＋人員介入 | `shiftfault.run_fault_shift(ShiftConfig(...), FaultConfig(rate_h=20))` | `scripts/t305b_report.py --procs 3` |
| T306b 人員走入＋SSM 安全監控 | `ssmshift.run_cobot_shift(scfg, fcfg, CrewConfig(...))` | `scripts/t306b_report.py --procs 4` |
| T606 SSM 方向性位移（選項 `policy="dir"`，預設仍為 `ssm`） | 同上，`CrewConfig(policy="dir")` | `scripts/t606_report.py --cells` |
| T607 what-if 工具（改參數先看預測，再決定要不要跑物理模擬） | `whatif.fast_mean(Scenario(T_m=20.0), range(1, 21), Components.load())` | `scripts/t607_whatif.py` |

一個 30 分鐘班次約需 8–15 分鐘牆鐘（單行程）；報告腳本以多行程平行並把每個班次快取在 `data/t30x_runs/`。

想知道「改一個參數會怎樣」時，先問 T607 的快速模型（數秒），需要時再以物理模擬複核：

```bash
PYTHONPATH=. python3 scripts/t607_whatif.py --set "T_m=20" --base "rate_h=20,safety=ssm"   # 與基準比較
PYTHONPATH=. python3 scripts/t607_whatif.py --sweep "T_a=10:30:5"                          # 單參數掃描
PYTHONPATH=. python3 scripts/t607_whatif.py --tornado --base "rate_h=20,safety=ssm"        # 哪個參數影響最大
PYTHONPATH=. python3 scripts/t607_whatif.py --verify "T_m=20" --seeds 3                    # 物理複核，每班 15–20 分鐘
```

可改的參數見 `whatif.Scenario`：來料間隔 `T_a`、加工時間 `T_m`、料箱格數 `bin_cap`、換箱批量 `swap_batch`、站位外移 `stand_off`、
故障率 `rate_h`、人員回應時間 `t_response`、安全模式 `safety`（`timer`／`none`／`ssm`）。

### 6.6 修正旗標與舊報告的重現

T304 之後陸續加入的修正（F001 置中失敗低放、F002 預觸測距、F003 鬆爪接觸修正、F004 預觸排除、F005 注入器靜態間隙、
F006 相機分割、F007 班次死結升級）**預設全部開啟**。每個修正都保留旗標（`run_order(..., f001=False)`、`ShiftConfig(seg_fix=False)` 等），
關掉就逐位元回到修正前的行為；舊報告的腳本已固定使用報告當時的旗標，所以重跑仍得到報告的數字。各旗標的意義見 CLAUDE.md 對應段落與各 F 項報告。

---

### 6.7 用自由語句下指令（LLM，T608）

不在受控文法內的句子可以交給大型語言模型轉成同一種程式（`sixaxis/llmfront.py`）。模型只提出草案；草案還要通過格式驗證、
與原句的字面對照，並由操作員確認複誦內容，之後走與 6.3 節相同的檢查與執行。

下面用寫死的回應代替模型，說明接受與拒絕各是什麼樣子（不需要金鑰或模型檔）：

<!-- check -->
```python
import json
from sixaxis.llmfront import ScriptedBackend, translate

def reply(*stages):
    return json.dumps({"check": "", "decision": "program", "stages": [list(s) for s in stages]})

text = "麻煩把那兩顆綠的收到 B 箱"
good = translate(text, ScriptedBackend({text: reply(["move green binB 2"])}))
print(good.ok, good.needs_confirm, good.readback)
bad = translate(text, ScriptedBackend({text: reply(["move green binB all"])}))   # 模型漏掉「兩顆」
print(bad.ok, bad.code, bad.issues)
```

輸出：

```text
True True 把2 個綠色圓柱放到料箱 B
False EVIDENCE ['count_dropped', 'bind_count:green']
```

實際執行用 `run_llm_order(text, backend, seed, confirm=...)`；`confirm` 收到複誦結果，回傳 `True` 才會執行。
確認時請逐項對照：**順序有沒有顛倒、有沒有少做一件事**，這兩種錯誤固定規則不一定查得出來。後端有兩種：

| 後端 | 需要 | 說明 |
|---|---|---|
| `LlamaCppBackend(gguf)` | `pip install llama-cpp-python`＋GGUF 模型檔 | 本機 CPU 執行，不需要金鑰；用過的模型與 SHA-256 見 [T608 報告](test-reports/2026-12-31_T608a.md) |
| `AnthropicBackend(model)` | `pip install anthropic`＋憑證（`ANTHROPIC_API_KEY` 或 `ant auth login`） | 雲端 Claude；依用量計費 |

`python3 scripts/t608_report.py --analyse` 只讀回應快取 `data/t608_cache/`，不需要模型就能重算報告的全部數字。

## 7. 強化學習：訓練與評估（T201–T207）

### 7.1 環境

所有環境都是 Gymnasium 介面，策略 20 Hz（每步 50 ms）、PyBullet 2 ms 子步、內環為計算力矩控制；匯入對應模組即註冊：

| 環境 ID | 匯入 | 觀測 | 動作 | 步數 | 任務與成功條件 |
|---|---|---|---|---|---|
| `SixAxisReach-v0` | `sixaxis.rlenv` | 27 | 3（`action_mode="ee"`：TCP 速度）或 6（`"joint"`：關節速度） | 100 | 到達目標 d < 20 mm 且停住（T201） |
| `SixAxisPick-v0` | `sixaxis.rlpick` | 30 | 4（TCP 速度＋夾爪） | 100 | 抓起方塊並保持抬升（T203） |
| `SixAxisPlace-v0` | `sixaxis.rlplace` | 36 | 4 | 160 | 取放到目標（xy < 20 mm）且夾爪張開、指墊無接觸（T204） |
| `SixAxisRandPlace-v0` | `sixaxis.rlrand` | 42 | 5（＋繞 z 轉速） | 160 | 隨機 yaw、長方塊、domain randomization（T205） |
| `SixAxisObstPlace-v0` | `sixaxis.rlobst` | 64 | 4 | 200 | 走廊上 1–3 個立柱/矮牆，碰撞終止（T206） |
| `SixAxisPerceptPlace-v0` | `sixaxis.perception` | 42 | 5 | 160 | 物件狀態來自相機估測器誤差模型（T302b） |
| `SixAxisHistPlace-v0` | `sixaxis.rlhist` | 63 | 5 | 160 | 同上，另加估測時效與過去 4 步動作（T603） |

每個環境都有傳統基準：`rlenv.PlannerPolicy`（IK＋五次多項式）、`rlenv.ResolvedRatePolicy`、`rlpick.ScriptedPickPolicy`、
`rlplace.ScriptedPlacePolicy`、`rlrand.ScriptedRandPlacePolicy`、`rlobst.PlannedPlacePolicy`（T110 規劃）等。

### 7.2 基本迴圈

<!-- check -->
```python
import gymnasium as gym

import sixaxis.rlenv  # noqa: F401  匯入即註冊 SixAxisReach-v0
from sixaxis.rlenv import PlannerPolicy, run_episode

env = gym.make("SixAxisReach-v0", action_mode="joint").unwrapped
print("觀測/動作維度:", env.observation_space.shape, env.action_space.shape)
m = run_episode(env, PlannerPolicy(env), seed=1000)
print("成功:", m["success"], " 首次成功:", round(m["t_success"], 2), "s  終點距離:", round(1e3 * m["d_final"], 1), "mm")
env.close()
```

輸出：

```text
觀測/動作維度: (27,) (6,)
成功: True  首次成功: 1.05 s  終點距離: 0.7 mm
```

`run_episode`（reach）、`run_pick_episode`、`run_place_episode` 等以同一組指標回報一個回合（成功、碰撞、首次成功時間、最終誤差、最大力矩使用率…），
傳統基準與 RL 策略用同一個函式評估。自己寫迴圈時照 Gymnasium 慣例：`obs, info = env.reset(seed=s)`、`obs, r, terminated, truncated, info = env.step(a)`。

### 7.3 訓練

`sixaxis.rltrain.train` 包裝 Stable-Baselines3（PPO/SAC，以及 T204 的 SAC＋示範 `sacbc`）：

```python
from sixaxis.rltrain import train

log = train(algo="sac", task="place", total_timesteps=300_000, wall_budget_s=2100, seed=0,
            demo_episodes=100, name="sac_place_demo_s0")
```

* `task`：reach／pick／place／randplace／obstplace／perceptplace；`action_mode`（reach 的 ee/joint）。
* `wall_budget_s`：牆鐘預算，到時存 `models/<name>_last.zip` 後停止；`resume=True` 下次接續（步數累加、學習曲線附加）。
  CLAUDE.md 規定單次訓練約 40 分鐘以內。
* 每 `eval_freq` 步在固定評估集（種子 5000–5049）確定性評估，最佳者存 `models/<name>_best.zip`，學習曲線寫 `models/<name>_log.json`。
* `demo_episodes`：以加噪腳本示範預填回放緩衝（DDPGfD 式）；`curriculum`（obstplace 課程）、`init_from`（微調）、`asym`（非對稱 actor-critic）見函式說明。
* 各任務的正式訓練腳本以 4 組各 1 核平行：`scripts/t202_train.py`、`scripts/t203_train.py`、`scripts/t204_train.py`、
  `scripts/t205_train.py`、`scripts/t206b_train.py`、`scripts/t302b_train.py`，都支援 `--resume` 與 `--budget 秒數 組態名…`。
* repo 只保留 `_best.zip`（單檔 < 50 MB 的規定）；已完成任務的 `_last.zip` 已刪除，需要接續時從 git 歷史取回（例如 T302b 見 CLAUDE.md）。

### 7.4 評估

```python
from sixaxis.rlplace import PlaceEnv, ScriptedPlacePolicy, run_place_episode
from sixaxis.rltrain import MODELS, SB3Policy, load
from sixaxis.stats import wilson

env = PlaceEnv()
rl = SB3Policy(load(MODELS / "sac_place_demo_s1_best.zip"))       # 確定性策略（高斯/tanh 均值）
res = [run_place_episode(env, rl, s) for s in range(1000, 1200)]  # 測試集 1000–1199
k = sum(r["success"] for r in res)
print(k, wilson(k, len(res)))
```

* 種子慣例：測試集 1000–1199（200 個情境，與訓練/選模不重疊）、學習曲線評估集 5000–5049。
* 成功率一律附 Wilson 95 % 區間（`sixaxis.stats.wilson`）；多種子結論用 `seed_summary`（平均 ± 標準差與 t 區間）、`welch`；
  同情境配對比較用 McNemar（`compare.paired_stats`）。
* 最終模型與回歸門檻記在 `models/T20x_best.txt`（例如 `sac_place_demo_s1 0.7`），`tests/test_models.py` 以它們做回歸。
* 傳統 vs RL 的統一比較（能耗、週期、精度、力矩使用率、擾動穩健度、成本）在 `sixaxis/compare.py`、`sixaxis/robust.py`、`sixaxis/cost.py`，
  結論表見 [T207c 報告](test-reports/2026-12-03_T207c.md)。

### 7.5 範例 3：評估與重現 RL 結果

```bash
PYTHONPATH=. python3 examples/ex3_rl_train_eval.py                        # 50 個測試種子
PYTHONPATH=. python3 examples/ex3_rl_train_eval.py --n 200 --check-report   # 重現 T204 報告的 200 回合並逐回合比對
PYTHONPATH=. python3 examples/ex3_rl_train_eval.py --train-seconds 120 --n 20  # 先做 2 分鐘 reach SAC 訓練示範
```

[examples/ex3_rl_train_eval.py](../examples/ex3_rl_train_eval.py) 讀 `models/T204_best.txt` 指定的取放模型，與腳本有限狀態機在同一組測試種子逐回合比較；
`--check-report` 逐回合比對 T204 報告的資料 JSON；`--train-seconds` 示範 `train()` 的完整流程（輸出到暫存目錄，不動 `models/`）。

<!-- output:ex3 -->
```text
[2] 取放任務評估：sac_place_demo_s1（RL）vs 腳本有限狀態機，測試種子 1000–1049（numpy 2.4.6）
    RL sac_place_demo_s1       成功  41/50  =  82.0 %（Wilson 95 % [69.2, 90.2]）  成功者放置誤差 9.38 mm  首次成功 1.48 s  碰撞 4.0 %  力矩使用率 ≤ 1.00
    腳本 FSM                     成功  50/50  = 100.0 %（Wilson 95 % [92.9, 100.0]）  成功者放置誤差 0.26 mm  首次成功 4.04 s  碰撞 0.0 %  力矩使用率 ≤ 0.51
    配對：兩者皆成功 41、只有 RL 0、只有腳本 9、皆失敗 0（McNemar 精確 p = 0.00391）
    評估牆鐘：RL 25.8 s、腳本 26.1 s
```

怎麼讀：

* RL 比腳本快（首次成功約 1.5 s vs 4 s），但放置誤差大一個數量級（約 9 mm vs 0.3 mm）：獎勵只要求進入 20 mm 容許區，腳本則精確對準；
  RL 的最大力矩使用率達 1.00（驅動器飽和），腳本約 0.5。
* 配對欄位與 McNemar p 值告訴你差異是否超出抽樣誤差；50 個種子的區間很寬（RL 82.0 %，[69.2, 90.2] %），報告用 200 個。
* `--n 200 --check-report`（約 3.5 分鐘）得到 RL 175/200 = 87.5 %（Wilson [82.2, 91.4] %）、腳本 200/200，
  與 [T204 報告](test-reports/2026-11-26_T204.md) 逐回合比對成敗 200/200 相同、最終放置誤差差 0 mm（numpy 2.4.6，[7.6 節](#76-決定性與-numpy-版本)）。
* 訓練示範 2 分鐘只有數千步（實測 120 s、8753 步，20 個測試種子成功 7/20、成功者終點距離 19.5 mm，已提交模型 20/20、13.9 mm）；
  這只是展示 API；[T202 報告](test-reports/2026-11-23_T202.md) 的 SAC（ee）在 3 萬步（7.8 分鐘）達評估集 90 %、4 萬步首次 100 %（30 分鐘預算共 11 萬步）。

### 7.6 決定性與 numpy 版本

同一個種子、同一個 numpy 版本，模擬與評估逐位元可重現。但不同 numpy 版本的浮點運算順序不同：
容器預裝的 numpy 2.5.3 下，RL 取放回合有 13/400 成敗翻轉（9 個模型），工作站類模擬的完工時間差 ms–0.5 s（成敗與決策相同）。
因此新報告的 JSON 都記錄 `numpy.__version__`，重現時用報告所用的版本；`tests/test_models.py` 對兩個版本各存一份快照逐回合比對。
多行程評估請設 `OMP_NUM_THREADS=1`、`OPENBLAS_NUM_THREADS=1`，避免 BLAS 執行緒超額訂閱。

---

## 8. 產生動畫與圖

* **渲染**：`PBRobot.render(target, distance, yaw, pitch, size, fov)` 或 `render(target, eye=(x, y, z), ...)`（PyBullet TinyRenderer 離屏，
  含光影、陰影與 2× 超取樣反鋸齒）。在 `GraspScene`/`TaskCell` 中為 `sc.sim.render(...)`（`sc` 為場景實例）；RL 環境用 `render_mode="rgb_array"` 後 `env.render()`。
  渲染不改變物理；但在物理世界中**新增物體**（即使不碰撞）會改變接觸求解順序，所以範例 2 一律加地面（不論是否輸出動畫），結果才與有無 `--video` 無關。
* **擷取時機**：在每個物理子步前的 hook 擷取（範例 1 包住 `GraspScene._arm_torque`、範例 2 包住 `wc.pre_step`），以模擬時間間隔取幀。
* **輸出**：`imageio.mimsave(path, frames, fps=..., macro_block_size=8)` 寫 MP4（需 imageio-ffmpeg）；GIF 預覽用低幀率與縮圖（Routine 規定 ≤ 4 MB）。
* **曲線**：matplotlib（`matplotlib.use("Agg")`），中文字型 `WenQuanYi Zen Hei`；範例 1 的 `--json` 已含關節角/速度/命令/力矩序列。
* 各任務的 `scripts/t*_media.py` 是完整的多視角動畫與圖表範例（例如 `scripts/t304_media.py --anim`）。

---

## 9. 讀報告

### 9.1 報告在哪

* [docs/test-reports/INDEX.md](test-reports/INDEX.md)：所有報告依日期排列，每列有一段摘要、測試數與動畫/圖連結。
* 文件網站 [docs/index.html](index.html)（GitHub Pages：<https://dofliu.github.io/6axisRobot/>）：每個 Roadmap 項目一張卡片，
  一句話摘要＋2–4 個關鍵指標，每個指標都附報告原文出處（`tests/test_docsite.py` 逐字比對）。
* [docs/ROADMAP.md](ROADMAP.md)：每項的完成條件與完成摘要；[docs/PROGRESS.md](PROGRESS.md)：每次執行的紀錄（做了什麼、測試結果、下一步）。
* [docs/qa/](qa/)：每日驗證紀錄（全套測試、抽查重現、審查意見、修正）。
* [docs/FINAL_REPORT.md](FINAL_REPORT.md)：技術總報告（T404），整合各任務的模型、方法、量化結果與限制；本文的每個數字都連到出處報告，由 `tests/test_finalreport.py` 檢查。

### 9.2 報告結構

每份報告 `docs/test-reports/<日期>_<TaskID>.md` 都有相同的章節：

| 章節 | 看什麼 |
|---|---|
| 目的 | 這次要驗證什麼、完成條件 |
| 模型與參數 | 物理/數學模型與公式來源、參數值（假設值會註明） |
| 可重現指令 | 重跑的確切指令與預期耗時 |
| 指令序列 | 一個示範回合逐步發生了什麼 |
| 量化結果 | 數字表；樣本數、信賴區間、檢定 |
| 圖表與動畫 | `docs/media/<日期>_<TaskID>*` 的 MP4/GIF/PNG |
| 問題與限制 | 已知不足、假設、不能下的結論 |
| 結論 | 對完成條件的回答 |

QA 抽查後的補註以「> **QA …**」引言區塊附在原報告內，不改動原數字。

### 9.3 數字從哪來

報告的數字由腳本產生的 JSON 轉寫（`scripts/t*_report.py` → `docs/test-reports/data/` 或 `data/` → `scripts/t*_write_md.py` → 報告），
所以可以直接讀 JSON 核對：

<!-- check -->
```python
import json

d = json.load(open("docs/test-reports/data/2026-11-26_T204_metrics.json", encoding="utf-8"))
for name in ("sac_place_demo_s1", "scripted"):
    t = d["test"][name]
    print(f"{name:<18s} n={t['n']}  成功率 {t['success_rate']:.3f}  成功者放置誤差 {t['e_xy_succ_mean_mm']:.2f} mm")
```

輸出：

```text
sac_place_demo_s1  n=200  成功率 0.875  成功者放置誤差 9.19 mm
scripted           n=200  成功率 1.000  成功者放置誤差 0.27 mm
```

這就是 [T204 報告](test-reports/2026-11-26_T204.md) 表中的「87.5 %」與「9.2 mm vs 0.27 mm」，也是範例 3 重算的對象。
JSON 的 `per_episode` 有逐回合結果，可以找出失敗的種子再單獨重跑、渲染。

### 9.4 重現一份報告

1. 確認 numpy 版本與報告相同（報告或 JSON 有記錄；RL 類報告多為 2.4.6）。
2. 照「可重現指令」執行；注意它會覆寫原日期的媒體與資料檔（[第 5 章](#5-跑工廠任務phase-2)）。
3. 比對關鍵數字；QA 執行就是這樣做的（見 `docs/qa/` 與 `scripts/qa_*.py`）。

### 9.5 統計用語

| 用語 | 意義 |
|---|---|
| Wilson 95 % | 成功率 k/n 的信賴區間（小樣本、接近 0 或 1 時比常態近似可靠） |
| 平均 ± SD、t 區間 | 多種子結論：種子間平均、樣本標準差、Student t 信賴區間（至少 3 個種子） |
| McNemar | 同一組情境上兩種方法成敗的配對檢定，只看「一個成功一個失敗」的情境 |
| 逐位元相同 | 新舊程式在同一種子下所有數值完全一樣（用來證明修正沒有改變不相關的回合） |
| 標稱／擾動 | 無故障的基準條件／注入故障或參數誤差的條件 |
| 保留集 | 開發時沒看過的種子或語料，用來避免對開發集過擬合的結論 |

---

### 9.6 與實機比對（T609）
協定、設備與安全要求見 [realrobot/PROTOCOL.md](realrobot/PROTOCOL.md)。目前沒有實機資料；分析程式只用合成資料驗證過（[T609](test-reports/2027-01-01_T609.md)）。

```bash
PYTHONPATH=. python3 scripts/t609_session.py new sessions/my_run --robot ur5e --opening 85   # 產生並鎖定計畫
PYTHONPATH=. python3 scripts/t609_session.py check sessions/my_run --only E2                 # 每做完一組就檢查
PYTHONPATH=. python3 scripts/t609_session.py analyse sessions/my_run                         # 全部完成後判定
```

## 10. 測試

測試分三層（互斥，[T401 報告](test-reports/2026-12-11_T401.md)）：

| 指令 | 內容 | 參考時間 |
|---|---|---|
| `python3 -m pytest -m fast` | 單元測試與短模擬（未標記者自動歸入） | 約 3.6 分鐘 |
| `python3 -m pytest -m slow` | 單項 ≥ 3 s 的整合/班次/迴歸重播/範例 | 約 20 分鐘 |
| `python3 -m pytest -m model` | 已訓練模型門檻與同種子回歸（需要 `models/*.zip`） | 約 3.4 分鐘 |
| `python3 -m pytest` | 全部（推送前必跑，`ruff check .` 也須通過） | 約 28 分鐘 |

新測試預設在 fast 層；量到 ≥ 3 s 加 `@pytest.mark.slow`；讀 `models/*.zip` 的測試必須加 `@pytest.mark.model`（否則 teardown 報錯）。
本手冊的程式片段由 `tests/test_manual.py` 執行比對，三個範例由 `tests/test_examples.py` 執行並比對上面的輸出。

---

## 11. 疑難排解

| 症狀 | 原因與處理 |
|---|---|
| `ModuleNotFoundError: sixaxis` | 執行 `scripts/`、`examples/` 需 `PYTHONPATH=.`（部分分析腳本需 `PYTHONPATH=.:scripts`） |
| pybullet 編譯 `AttributeError: install_layout` | 系統（Debian）setuptools 太舊或被系統套件管理：`python3 -m pip install --ignore-installed "setuptools<70" wheel` 後再編譯 |
| pybullet 編譯 `cannot import name '_safe_license_file'` | 新舊 setuptools 檔案混在一起（例如先裝 torch 帶入 setuptools 78，再以 `--ignore-installed` 疊裝 69）：`python3 -m pip uninstall -y setuptools`（必要時刪除殘留的 `site-packages/setuptools*`），再 `python3 -m pip install "setuptools==69.5.1"` 後編譯 |
| 報告腳本與 pytest 同時跑結果異常 | T104–T109 會重寫 `robots/` 下的工具 URDF；依序執行，或改用有 `urdf_path` 參數的 API |
| 重跑報告後 git 出現大量修改 | 報告腳本覆寫原日期的媒體與資料；`git checkout -- docs data` 還原 |
| RL 回合數字與報告差幾個回合 | numpy 版本不同（[7.6 節](#76-決定性與-numpy-版本)）；`pip install numpy==2.4.6` |
| 評估很慢、CPU 滿載 | torch/BLAS 多執行緒：`torch.set_num_threads(1)`、`OMP_NUM_THREADS=1`，多個種子改用多行程 |
| 非 model 測試報「讀取模型檔」錯誤 | T401 稽核 hook：讀 `models/*.zip` 的測試要標 `@pytest.mark.model` |
| `docs/index.html` 測試失敗 | ROADMAP/報告/catalog 改了但網站沒重新產生：`PYTHONPATH=. python3 scripts/t402_site.py` |
| 找不到 `_last.zip` 無法續訓 | 已完成任務只保留 `_best.zip`；從 git 歷史取回（淺層 clone 需先 `git fetch --depth=…`） |

---

## 12. 附錄：模組速查與工作站座標

### 12.1 模組速查

| 想做的事 | 用這個 |
|---|---|
| 正/逆運動學、Jacobian、動力學 | `robot.SixAxisRobot`：`fk`、`ik`、`jacobian`、`rne`、`mass_matrix` |
| 軌跡（關節/直線/圓弧、時間縮放） | `trajectory`：`joint_ptp`、`LinePath`、`ArcPath`、`sample_cartesian`、`fit_duration` |
| 控制器 | `control`：PD＋g、計算力矩、阻抗、導納；`ctrlsim` 閉迴路 |
| 夾爪＋物件、工作站 | `graspsim.GraspScene(spec, workcell=True, urdf_path=...)`、`gripper.CUBE/BLOCK/CYLINDER`、`scene.Workcell` |
| 指令程式 | `commands.parse`、`commands.Executor` |
| 避障規劃 | `planning.CollisionChecker`、`planning.RRTStar`、`planning.shortcut`、`planning.time_path` |
| 相機與抓取規劃 | `sorting.OverheadCamera`、`sorting.grasp_candidates`、`segment`（合併分割） |
| 行為樹 | `bt`：`Sequence`、`Fallback`、`Condition`、`Action`、`Tracer` |
| 工作站任務層 | `taskcell.TaskCell`、`guard.GuardCell`、`ordercell.OrderCell`、`ordercell.run_order` |
| 故障注入 | `faults.FaultSpec`/`FaultInjector`（RL 環境）、`guard.CellFaultInjector`（工作站） |
| 班次 | `shift.run_shift`、`shiftfault.run_fault_shift`、`ssmshift.run_cobot_shift` |
| 人機協作安全 | `ssm.protective_distance`、`ssm.v_limit`、`ssm.SSMLayer`、`ssmdir.DirectedModel` |
| RL 環境、訓練、評估 | `rlenv`、`rlpick`、`rlplace`、`rlrand`、`rlobst`、`perception`；`rltrain.train`/`load`/`SB3Policy`；`compare.make` |
| 自由語句前端（LLM） | `llmfront.translate`、`llmfront.run_llm_order`、`llmfront.evidence` |
| 統計 | `stats.wilson`、`stats.seed_summary`、`stats.welch`、`compare.paired_stats` |
| 文件網站 | `docsite`、`scripts/t402_site.py` |

### 12.2 工作站座標

（基座座標，m；取自 `sixaxis/scene.py`、`sixaxis/gripper.py`）

| 項目 | 值 |
|---|---|
| 工作台頂面 z | 0.10 |
| 取料點（GraspScene 起始） | (0.45, 0.00) |
| 50 mm 方塊中心／抓取 TCP 高度 | z = 0.125 |
| 料盤中心、格距 | (0.45, −0.17)、0.09（格內淨寬 58 mm） |
| 料盤 4 格中心 | 格 0 (0.405, −0.215)、格 1 (0.405, −0.125)、格 2 (0.495, −0.215)、格 3 (0.495, −0.125) |
| 放入料盤格的 TCP 高度 | z = 0.129（底板 4 mm） |
| 輸送帶擋料位（方塊中心） | (0.495, 0.45) |
| 固定治具標稱零件中心 | (0.45, 0.14) |
| TCP 相對法蘭 | z 方向 0.095 |
| 夾爪 | 單指行程 40 mm、夾持力上限 235 N、預設 40 N |
| 關節限位／速度上限／力矩上限 | ±2π rad／π rad/s／150, 150, 150, 28, 28, 28 N·m |
