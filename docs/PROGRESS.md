# PROGRESS（每次執行追加，最新在最下）

## 2026-11-01｜Phase 0 建置 + T001 + T002
- 建立專案骨架：CLAUDE.md、docs/ROADMAP.md、requirements.txt、pyproject.toml（ruff/pytest）。
- T001：`sixaxis/robot.py`（DH、FK、Hawkins 封閉解 IK 最多 8 解、LM 數值 IK、幾何 Jacobian、奇異/限位偵測、RNE 逆動力學、質量矩陣、正動力學、RK4 模擬、能量）；`sixaxis/urdf.py` 產生 URDF；`sixaxis/pbsim.py` PyBullet 介面。
- T002：23 項 pytest 全數通過；`ruff check` 通過。關鍵指標：FK vs PyBullet 位置 max 4.0e-8 m；IK 1000/1000 往返、殘差 7e-12；Jacobian 誤差 2e-10；逆動力學 vs PyBullet max 1.3e-5 N·m；自由擺動能量相對漂移 3.3e-7。
- 報告：docs/test-reports/2026-11-01_T002.md；動畫：docs/media/2026-11-01_T002.gif/.mp4。
- 發現並修正：URDF 慣性值在 numpy 2 下被寫成 `np.float64(...)` 導致 PyBullet 慣性為 0；PyBullet 自由擺動需放寬關節限位且不可含地面。
- 下一步：T003 軌跡規劃函式庫。

## 2026-11-01｜T003 軌跡規劃函式庫
- 注意：本次 Routine 開始實作時，遠端 main 已有另一次 Routine 推送的 T001+T002（不同實作）；本次捨棄自己的重複版本
  （僅留在本地備份分支、未推送），改在遠端版本上接續做 T003。
- 新增 `sixaxis/trajectory.py`：五次/梯形時間律、`joint_ptp`（含依速度上限的最短時間）、`LinePath`+SLERP、
  `ArcPath`（三點圓弧）、`sample_cartesian`（IK+J⁺ 速度+RNE 力矩）、`concat`、`check_samples`、`fit_duration`（時間縮放）。
- 測試：`tests/test_trajectory.py` 12 項；全套 pytest 與 `ruff check` 通過（見報告）。
- 報告：docs/test-reports/2026-11-01_T003.md；動畫：docs/media/2026-11-01_T003.gif/.mp4。
  關鍵：直線度/圓弧半徑誤差 ≤1e-16 m 量級；笛卡兒終點誤差 1e-16；示範 823 點 IK 全數收斂；
  PyBullet FK 一致 2.9e-8 m；T=0.4 s 超速 2.98× → 自動縮放為 1.256 s 後速度使用率 0.95。
- 下一步：T004 控制器（PD+重力補償、計算力矩、阻抗/導納）。

## 2026-11-01｜T002a 手臂外觀擬真化（依 Dof 要求插入）
- 新增 `sixaxis/appearance.py`（UR 型外觀：依實機肩/肘偏置把上臂、前臂畫在平行關節軸方向的偏置平面，DH 不變；外露端判斷加藍色端蓋）與 `sixaxis/meshgen.py`（旋轉體 OBJ 網格，圓角、平滑法向、管件細分）；`urdf.py` 改為視覺用網格、碰撞用簡單圓柱。
- 渲染：光源、陰影、2× 超取樣反鋸齒、深度合成背景、工廠地坪貼圖（`robots/textures/floor.png`）。
- 測試 28 passed（新增 5 項外觀測試）；rebase 到 T003 之上後全套 40 passed；ruff 通過。標準姿態無自我碰撞（最小間隙 0.16 mm，底座↔肩外殼）；隨機關節角自我碰撞比例 47.7%。
- 媒體：docs/media/2026-11-01_T002a.gif（5.3 MB）/.mp4、before_after/hero/home/wrist_closeup PNG；報告 docs/test-reports/2026-11-01_T002a.md。
- 限制：慣性未隨外觀偏置移動（刻意保持 T002 結果），之後可另開項目更新。
- 註：另一次 Routine 已在本項之前推送 T003（其動畫為舊外觀，依規則保留不重做）；本項 rebase 於其上。
- 下一步：T004 控制器（之後的動畫將使用新外觀）。

## 2026-11-01｜T003 動畫以新外觀重新渲染（v2，依 Dof 要求）
- 背景：本日 Phase 0 為手動啟動，排程 Routine 隨即也啟動並完成 T003，其動畫為 T002a 之前的舊外觀。
- 新增 `scripts/t003_render_v2.py`：以相同程式碼重建示範軌跡（核對 823 點、8.216 s 與原 metrics 一致），用新外觀渲染；輸出 docs/media/2026-11-01_T003_v2.gif（1.65 MB）/.mp4 與關鍵畫面。原 T003 動畫與報告內容保留，報告末尾加附錄。
- 下一步：T004 控制器。

## 2026-11-02｜T004 控制器
- 新增 `sixaxis/control.py`（PD+重力補償、計算力矩、笛卡兒阻抗、平移導納 + 內環追蹤器）與 `sixaxis/ctrlsim.py`（PyBullet TORQUE_CONTROL 閉迴路，dt=1 ms）。
- 測試：`tests/test_control.py` 6 項；全套 46 passed、`ruff check` 通過。
- 關鍵數值：CT 軌跡追蹤 RMS 1.15e-5 rad（PD+g 1.12e-3；質量 +20% 誤差模型 1.05e-3）；PD+g 階躍整定 0.326 s／CT 0.149 s；阻抗位移與 F/K 相對誤差 <1e-3；導納穩態 −27.5 mm vs 期望 −25 mm（內環柔度）。
- 發現：腕軸等效慣量 ~1e-4 kg·m²，固定增益在 1 ms 離散控制下發散 → 增益須依 M_ii 縮放。
- 報告：docs/test-reports/2026-11-02_T004.md；動畫 docs/media/2026-11-02_T004.gif/.mp4。
- 下一步：T005 夾爪與物件模型。

## 2026-11-03｜T005 夾爪與物件模型
- 新增 `sixaxis/gripper.py`（平行夾爪 URDF 片段、GEAR 連動、物件規格 cube/block/cyl、F_min 解析式）與 `sixaxis/graspsim.py`（抓取場景、計算力矩手臂、取放/靜態滑移實驗）；產生 `robots/ur5_gripper.urdf`（原手臂 URDF 不變）。
- 測試：`tests/test_gripper.py` 9 項；全套 55 passed、`ruff check` 通過。
- 關鍵數值：40 N 夾持下三種物件抬升 15 cm 滑移 ≈1 µm、釋放漂移 <0.11 mm；靜態夾持力轉折 1.2→1.3 N（解析 1.226 N）；快速抬升 3.6 m/s² 轉折 1.5→2.0 N（解析 1.68 N）。
- 發現：對手指關節呼叫 changeDynamics(maxJointVelocity) 會破壞手臂動力學；兩指須用 GEAR 連動、frictionAnchor 抑制蠕滑；PyBullet 位置馬達/每步重置驅動手臂皆造成假滑移，改用 PyBullet 逆動力學之計算力矩。
- 報告：docs/test-reports/2026-11-03_T005.md；動畫 docs/media/2026-11-03_T005.gif/.mp4。
- 下一步：T006 場景（工作台、輸送帶、料盤、固定治具；碰撞群組）。

## 2026-11-04｜T006 工作站場景
- 新增 `sixaxis/scene.py`（`Workcell`：工作台、輸送帶＋擋料板/護欄、2×2 料盤、固定治具、碰撞群組 arm/static/belt/part、`arm_collisions`/`min_clearance` 查詢）；`GraspScene(workcell=True)` 可使用（預設行為不變）。
- 輸送帶以庫侖限幅速度追隨力建模（帶面摩擦 0）。測試：`tests/test_scene.py` 19 項；全套 74 passed、`ruff check` 通過。
- 關鍵數值：帶速誤差 0.00 %、擋料板定位 0.011 mm；料盤 4 格×4 偏移全收容；治具滑入基準 RMS 2.4 mm／max 5.6 mm（非精密，已於報告說明）；
  7 工位首選 IK 解皆無碰撞；示範兩個取放週期（輸送帶→格0、桌面→格3）放置誤差 <0.5 mm、最小間隙 5.0 mm、無碰撞。
- 發現：角柱料盤只擋斜向（改端板+側銷）；夾爪抱著工件做 PTP 不可橫掃（會掃走桌面零件／擦到治具）→ 需先垂直抬起與中繼點，T110 避障規劃處理。
- 報告：docs/test-reports/2026-11-04_T006.md；動畫 docs/media/2026-11-04_T006.gif/.mp4。
- 下一步：T007 指令介面（JSON/DSL：move_j、move_l、move_c、grip、release、wait）。

## 2026-11-05｜T007 指令介面
- 新增 `sixaxis/commands.py`：JSON/DSL 解析與驗證（SYNTAX/RANGE）、`Executor`（運動學 dry-run 或 GraspScene 物理）、指令 move_j/move_l/move_c/grip/release/wait/set_speed；
  未給 T 時以 fit_duration 自動求時（使用率 ≤0.5·speed），給 T 超限 → LIMIT；另有 UNREACHABLE、COLLISION、GRIP_EMPTY；遇錯即停並回報序號與錯誤碼。
- 測試：`tests/test_commands.py` 26 項；全套 100 passed、`ruff check` 通過。
- 關鍵數值：兩個示範程式（DSL 桌面→料盤、JSON 輸送帶→料盤）皆成功，放置 XY 誤差 0.49／0.53 mm、Z 誤差 −0.01 mm；指令終點 TCP 誤差最大 0.74 mm；速度/力矩使用率最大 0.50／0.30。
- 報告：docs/test-reports/2026-11-05_T007.md；動畫 docs/media/2026-11-05_T007.gif/.mp4。
- 限制：move_l/move_c 無姿態目標；力矩檢查未含夾爪/工件質量；碰撞僅手臂對靜態場景。
- 下一步：T101 點到點搬運（Phase 2）。

## 2026-11-06｜T101 點到點搬運
- 新增 `sixaxis/tasks.py`（`transfer_program` 產生 8 道 T007 指令、`random_pairs`、`run_transfer` 量測成功率/誤差/週期/使用率）；腳本 `scripts/t101_report.py`、`t101_write_md.py`。
- 測試：`tests/test_tasks.py` 6 項；全套 106 passed、`ruff check` 通過。
- 關鍵數值：隨機起訖 N=30 成功 30/30；放置 XY 誤差平均 0.42／最大 0.80 mm、傾角最大 1.53°、週期平均 5.02 s、速度使用率 ≤0.50、力矩使用率最大 0.43；夾持力 5–80 N、speed 0.4–1.0、五次/梯形曲線皆成功。
- 發現：取放區必須縮到 x 0.36–0.44、y −0.01–0.02 m：較大範圍會與治具後擋板碰撞或角落抓取落空（一指 ~670 N、另一指 0），原因未深入；更大範圍留給 T110 避障。
- 報告：docs/test-reports/2026-11-06_T101.md；動畫 docs/media/2026-11-06_T101.gif/.mp4。
- 下一步：T102 取放 pick & place（可沿用 tasks.py，加入工件位置/姿態偏差與失敗處理）。

## 2026-11-10｜T102 取放 pick & place
- `sixaxis/tasks.py` 新增 `pick_place_program`（放入料盤格高度）、`run_pick_place`（可選 `recover=True`：抬升後 `inhand_ok` 檢查 → 放回 → 鬆開退到安全高度 → 讀回方塊位置重新感測 → 重取，最多 3 次）、`inhand_ok`；`transfer_program` 加 `z_place`；腳本 `scripts/t102_report.py`、`t102_write_md.py`。
- 測試：`tests/test_pickplace.py` 5 項；全套 112 passed、`ruff check` 通過。
- 關鍵數值：標稱 N=24 輪流放入 4 格 24/24 成功，放置 XY 最大 0.62 mm、週期平均 5.33 s、力矩使用率 ≤0.21；
  取點偏差：y 向 ±14 mm 內由夾爪對中吸收，|y|≥16 mm 指墊壓倒方塊（UNRECOVERABLE）；x 向無恢復 ±4 mm 即失敗，有恢復 ±20 mm 皆成功（2 次取點）；
  隨機感測誤差 ±12 mm、N=30：無恢復 4/30 → 有恢復 30/30。
- 發現：傾角/偏航須分開（總旋轉角會把偏航算進去；T101 的「傾角」為總旋轉角）；x 向偏差不會被兩指修正，須在抬升後檢查。
- 報告：docs/test-reports/2026-11-10_T102.md；動畫 docs/media/2026-11-10_T102.gif/.mp4。
- 限制：「感測」為模擬器直接讀值（理想）；工具姿態固定，不處理 yaw 偏差。
- 下一步：T103 疊棧/碼垛（沿用 `run_pick_place`，z 逐層遞增）。

## 2026-11-11｜T103 疊棧/碼垛
- 新增 `sixaxis/stacking.py`：樣式 `tower_slots`／`pyramid_slots`／`column_slots`、`stack_program`（搬運高度隨層數升高）、`run_stack`（供料點逐塊補料、
  每塊放完檢查全堆是否在位、倒塌即停、量測各層誤差/擾動/週期）、靜力穩定判據 `stack_margins`／`stable_height`（介面上方合質心須落在接觸區內；等距錯位 d < a/n）；
  腳本 `scripts/t103_report.py`、`t103_write_md.py`。
- 測試：`tests/test_stacking.py` 11 項；全套 123 passed、`ruff check` 通過。
- 關鍵數值：垂直疊棧 10/10 層成功，XY 最大 0.90 mm、|Z| 最大 0.120 mm、傾角最大 0.029°、平均週期 6.55 s、力矩使用率 ≤0.43；
  金字塔 3-2-1 與柱式 2×3 皆 6/6（XY 最大 0.54／0.72 mm）；錯位塔 d=6–27 mm 倒塌層數與解析 d<a/n 一致 10/10；
  隨機放置誤差 ±5/10/15/20 mm（各 N=6）堆滿 6 層 6/6、6/6、4/6、0/6，判據預測層數一致 24/24。
- 發現：標稱高度釋放會把下層擠動 0.50 mm，抬高 1 mm 釋放降到 0.01 mm；有 4 案最終樣式判據穩定但中途前綴不穩而倒塌 → 須逐個中間狀態檢查。
- 報告：docs/test-reports/2026-11-11_T103.md；動畫 docs/media/2026-11-11_T103.gif/.mp4。
- 限制：供料為理想生成（未接輸送帶）；工具姿態固定，同層只能沿 x 排列，無法逐層旋轉交錯；判據不含動態衝擊。
- 下一步：T104 輸送帶追蹤抓取。

## 2026-11-12｜T104 輸送帶追蹤抓取
- 新增 `sixaxis/tracking.py`：`BeltEstimator`（open：光電＋標稱帶速；track：相機 50 Hz 的 α-β 濾波）、`Tracker`（CLIK 線上追蹤，接計算力矩控制）、
  `track_pick`（同步 0.3 s → 追蹤下降 0.3 s → 追蹤中夾持 → 抬升 0.5 s 並減速）、手內偏移補償放置 `place_held`、後備 `static_pick`、
  `run_track_cycle`、連續來料 `run_flow`、追蹤窗判據 `x_end_pred`／`v_max_window`；腳本 `scripts/t104_report.py`、`t104_write_md.py`。
- 測試：`tests/test_tracking.py` 10 項；全套 133 passed、`ruff check` 通過。
- 關鍵數值：帶速 0.05–0.25 m/s 追蹤夾取皆成功（追蹤 RMS ≤ 0.41 mm、手內 |dx| ≤ 0.54 mm、放置 XY ≤ 0.55 mm、週期 4.85–5.94 s、力矩使用率 ≤ 0.23）；
  0.28／0.30 m/s 依判據 v_max = 0.260 m/s 判為超窗（WINDOW），後備靜態抓取成功；帶速誤差 ±20 %：開迴路誤差符合 −ε·v·Δt（最大差 0.16 mm）、3/7 成功，
  閉迴路 7/7；隨機情境 N=30：閉迴路 30/30、開迴路 25/30；雜訊 σ 0–5 mm 共 25/25 成功（追蹤 RMS ≈ 0.46σ，與 α-β 理論一致）；
  連續來料 4 件：週期 8／7 s 全部追蹤，6 s 追蹤 3＋靜態 1，5 s 追蹤 1＋靜態 3，皆 4/4 放好。
- 發現：從抓取高度直接 PTP 到輸送帶會掃到治具側銷 → `goto_wait` 先垂直抬到 0.25 m；報告腳本與 pytest 不可同時跑（都會重寫 `robots/ur5_gripper.urdf`）；
  夾爪模型閉合只需 ~6 ms（無速度上限），加 0.1 s 力穩定判定。
- 報告：docs/test-reports/2026-11-12_T104.md；動畫 docs/media/2026-11-12_T104.gif/.mp4。
- 限制：相機為模擬器讀值＋高斯雜訊（無延遲/遮擋）；工具姿態固定不處理偏航，橫向僅 ±12 mm；追蹤段力矩使用率為事後記錄、未事前規劃；v_max 受帶長 0.40 m 限制。
- 下一步：T105 銲接路徑（直線＋圓弧焊道、固定姿態與速度）。

## 2026-11-13｜T105 銲接路徑
- 新增 `sixaxis/welding.py`：彎頸 MIG 銲槍（`robots/ur5_torch.urdf`，TCP = 銲絲尖端）、平面焊道 `Seam`／`turtle_seam`（直線＋圓弧、弧長參數化、切線連續檢查）、
  銲槍姿態 `tool_rotation`（AWS work／travel 角相對焊道座標固定）、等速時間律 `SpeedProfile`、接點航向平滑（移動平均）、`plan_seam`、
  `best_roll`／`weld_auto`（利用銲絲軸對稱自動選 roll）、`WeldCell`（計算力矩或 PD＋g、碰撞預檢、進刀→起弧→銲接→收弧→退刀、量測）、JSON 工作 `parse_job`／`run_job`；
  腳本 `scripts/t105_report.py`、`t105_write_md.py`。
- 測試：`tests/test_welding.py` 22 項；全套 155 passed、`ruff check` 通過。
- 關鍵數值：標稱 J 形焊道（直線 120 + R40 圓弧 + 直線 80 mm、10 mm/s、work 90°／travel +10°）路徑誤差最大 0.06 µm、追蹤延遲 ≈ 10 µm（1 個控制週期）、
  速度偏差最大 0.037 %、角度誤差 ≤ 0.003°、力矩使用率 0.17；速度掃描 5–110 mm/s 可行，預測上限 v_max = 115 mm/s（圓角腕部角速度），120／150 mm/s 回報 LIMIT；
  R5 圓角航向平滑 b = 2 mm：關節加速度需求 522 → 5.9 rad/s²、速度偏差 3.27 → 0.91 %，接點航向偏差 5.73°（理論 b/4R = 5.73°）；
  銲槍角度矩陣 9/9 成功；T 形填角、管–板整圓（腕 3 轉 360°）、30°／45° 斜板成功，60° 斜板四個 roll 皆被碰撞預檢擋下（COLLISION）；
  PD＋重力補償 10 mm/s 路徑誤差 95 µm、速度偏差 15.9 %（計算力矩 0.06 µm、0.037 %）。
- 發現：整圓焊道 roll 0° 會超出 J6 ±2π 限位，必須利用繞銲絲的 roll 自由度；無航向平滑時 100／110 mm/s 的接點暫態使實際關節速度超過額定（1.06／1.17）；
  最近點量測須沿切線做一階修正並用解析切線，否則圓弧上會出現 ~0.07° 的假角度誤差。
- 報告：docs/test-reports/2026-11-13_T105.md；動畫 docs/media/2026-11-13_T105.gif/.mp4。
- 限制：µm 級誤差為理想模型（無摩擦/撓性/雜訊）；不模擬電弧與熔池；焊道限單一平面、切線連續；圓角不自動降速；碰撞只預檢不繞開；roll 只有四個候選；填角焊噴嘴間隙僅 1.5 mm。
- 下一步：T106 噴塗表面覆蓋（沿用焊道座標、等速時間律與工具姿態定義）。

## 2026-11-14｜T106 噴塗表面覆蓋
- 新增 `sixaxis/spraying.py`：直式噴槍（`robots/ur5_spray.urdf`，TCP = 噴嘴口）、beta 分佈點源沉積模型 `SprayModel`（Balkan & Arikan 1999；Conner et al. 2005 一般曲面推廣：ḣ = F(θ)·cosγ/ρ²）、
  單道解析解 g(y)、多道 CV 與「連續合格區」最大道距 `max_spacing`、面板 `Panel`、光柵路徑 `raster_path`（180° 圓弧換道、切線連續）、固定姿態規劃 `plan_spray`、
  `SprayCell(WeldCell)`（扳機區、膜厚由實際噴嘴位姿積分、轉移效率、路徑/速度/噴軸量測）、JSON 工作 `parse_job`；`WeldCell` 工具 URDF/TCP 參數化（`tool_writer`、`t_tcp`，預設不變）；
  腳本 `scripts/t106_report.py`、`t106_write_md.py`。
- 測試：`tests/test_spraying.py` 10 項；全套 165 passed、`ruff check` 通過。
- 關鍵數值：單道數值 vs 解析最大相對誤差 1.4e-9；標稱（400×300 mm、v 0.3 m/s、Δ 50 mm、h 200 mm、7 道 15.0 s）平均 22.09 µm（理論 Q/vΔ = 22.22）、
  CV 1.58 %（面板−10 mm）、±10 % 面積 99.9 %、轉移效率 73.1 %、開槍段路徑偏差 ≤ 0.005 mm、速度偏差 ≤ 0.053 %、力矩使用率 0.34；
  道距掃描 30–90 mm 中央 CV 模擬 vs 解析最大差 0.29 pp，CV ≤ 2 % 最大道距 53.9 mm；速度 0.1–0.7 m/s 膜厚 ∝ 1/v（最大差 0.59 %），v_max 預測 0.84 m/s、0.9 m/s LIMIT；
  噴距 150–250 mm CV 與解析差 ≤ 0.01 pp；扳機 0→60 mm＋側邊外延 25 mm：全面板 CV 13.1 → 0.21 %、覆蓋率 84 → 100 %，轉移效率 80 → 57.5 %；
  斜板 30°／45°（噴槍垂直板面）膜厚與平板一致（CV 1.55 %）；PD＋g 於 0.6 m/s 速度偏差 27.6 %、CV 2.67 %（計算力矩 0.053 %、1.47 %）。
- 發現：CV(Δ/R) 非單調（beta 分佈銳利邊界），採「從小往上首次超標前」的保守道距；直式噴槍工作空間緊：面板中心 x = 0.50 m 時遠角 IK 無解（改 0.45 m），
  噴槍傾角 +10°/+15°/−30° 無解（−30° 腕部奇異）；roll 只轉 J6，無法如銲槍般迴避。
- 報告：docs/test-reports/2026-11-14_T106.md；動畫 docs/media/2026-11-14_T106.gif/.mp4。
- 限制：理想點源（無霧化/氣流/靜電/反彈/遮蔽），參數為代表值；僅平面面板；膜厚每 2 ms 積分。
- 下一步：T107 鎖螺絲（定位＋姿態＋旋轉）。

## 2026-11-15｜T107 鎖螺絲
- 新增 `sixaxis/screwing.py`：電動起子工具（`robots/ur5_driver.urdf`，TCP = 起子頭尖端）、`ScrewSpec`（M4×12 8.8）、`ThreadModel`
  （VDI 2230 T = F·(0.16P + 0.58μ_G·d2 + μ_K·D_Km/2)、柔度法接合剛性 c = 1.97e8 N/m、應力利用率 ν、自鎖、斜牙判據 φ_ct = atan(P/2d)）、
  `Nutrunner`（主軸 J·ω̇ = T_m − T_load、速度 PI、10 kHz 子步、二段式扭力/扭力–轉角策略、主動煞車、旋入圈數/扭力/轉角監控窗）、`bench_test`（接合模擬台）、
  `ScrewCell(WeldCell)`（取料、浮動起子頭彈簧、入孔捕捉 e_cap = 0.75 mm、阿基米德螺旋搜尋、依編碼器跟隨進給、反作用外力＋前饋、斜面）、JSON `parse_job`／`run_job`；
  腳本 `scripts/t107_report.py`、`t107_write_md.py`。
- 測試：`tests/test_screwing.py` 13 項；全套 178 passed、`ruff check` 通過。
- 關鍵數值：標稱平板 6 孔（含取料）6/6 OK，峰值扭力 2.5008 N·m（+0.034 %）、夾緊力 3511 N（ν = 0.779）、進給力 24.9–25.1 N、週期 6.3–6.9 s；
  單段 600 rpm 硬接合過衝 +38.4 %（TORQUE_NG），二段 60 rpm +0.03 %，能量法估計（實際切斷轉速）與模擬同量級；
  μ 0.08–0.16 夾緊力離散：扭力控制 ±29 %、扭力–轉角控制 ±6 %；孔位偏差 ≤ 0.7 mm 直接入孔，0.8–2.5 mm 無搜尋 NO_ENGAGE、螺旋搜尋 0.05–1.22 s 全部恢復；
  傾角 ≤ 4.9° 正常、≥ 5.1° 斜牙（旋入 0.73 圈 vs 12.86）全部偵測；手臂不跟隨（c0 = 5 mm）BIT_LIFT；20° 斜板與 JSON 工作皆 OK。
- 發現：計算力矩控制在 J6 等效剛性僅 M66·ωn² ≈ 2.6 N·m/rad，無反作用前饋時工具被 2.5 N·m 反轉 47°（靜態估計 56°）並吃掉轉角（夾緊力 3436 vs 3511 N）；
  座合斜坡負載使主軸速度迴路落後（60 rpm 指令、切斷時 18 rpm）；μ = 0.08 扭力控制 ν = 1.0007 已達降伏但轉角窗仍判 OK（監控盲點）。
- 報告：docs/test-reports/2026-11-15_T107.md；動畫 docs/media/2026-11-15_T107.gif/.mp4。
- 限制：螺紋為解析模型（非接觸模擬），不含自攻/嵌入鬆弛/降伏塑性；斜牙判據與 k_ct 為簡化假設；入孔只看徑向誤差；參數為代表值。
- 下一步：T108 去毛邊/拋光（力控、接觸力維持）。

## 2026-11-16｜T108 去毛邊/拋光
- 新增 `sixaxis/finishing.py`：研磨主軸工具（`robots/ur5_polisher.urdf`，F/T 感測器＋主軸＋R 12.5 mm 研磨墊，TCP = 墊面中心）、工件高度場 `Surface`
  （偏移/斜率/起伏形狀誤差、毛邊窄稜、殘留毛邊量測）、`PadModel`（Winkler 彈性基礎 p = k_w·d、逐格 Coulomb 摩擦、Preston ∂H/∂t = −K_p·p·|v|）、
  `FinishCell(WeldCell)`（法向力導納 M z̈ + D ż = F_d − F_m (+K_i∫) 外環＋計算力矩內環、感測雜訊/低通、力前饋、位置控制基準、觸地判定、
  NO_CONTACT／OVERFORCE）、理論 `loop_model`／`predict_touchdown`（伺服柔度 Λ_n）／`routh_kcrit`／`pass_depth`（單道解析剖面）、`raster_on`／`line_on`；
  `plan_spray` 增加 `t_tool_inv` 參數（預設不變）；腳本 `scripts/t108_report.py`、`t108_write_md.py`。
- 測試：`tests/test_finishing.py` 10 項；全套 188 passed、`ruff check` 通過。
- 關鍵數值：光柵拋光（6 道 × 100 mm、道距 10 mm、20 N、25 mm/s）導納力控在名目/±0.6 mm 偏移/0.5° 傾斜/0.3 mm 起伏下 F RMS 誤差 0.08–0.29 N，
  移除平均 12.56 µm（解析 12.56）、名目 CV 12.4 %（解析 12.7 %）；位置控制：+0.6 mm → 49.4 N、−0.6 mm → 完全脫離、傾斜/起伏 RMS 誤差 7.2／6.3 N；
  觸地超越量（k_e 1e4–1e6 N/m）模擬 vs 伺服柔度模型最大差 6.6 pp，k_e = 2e6 N/m 兩種阻尼皆 NO_CONTACT；
  斜面 0.5–3° 穩態誤差 0.123–0.779 N（預測 D·v·tanα 0.131–0.786），K_i = 20 /s 後 |殘留| ≤ 0.017 N；
  單道中心深度 vs Preston 解析差 ≤ 0.14 %（10/25/50 mm/s）；去毛邊（0.37 mm 毛邊、容許 50 µm）硬墊 5e5 N/m 於 10／20／40 N 皆 6 道達成，
  逐道衰減比 0.689–0.699（解析 ρ = 0.6986），母材過切 35／75／156 µm；軟墊 5e4 N/m 每道僅 −3.6 %（解析 ρ = 0.9648）。
- 發現：硬墊去毛邊速率與設定力無關（毛邊壓力 ≈ k_w·h_b），過切 ∝ 力 → 應用最小可維持接觸的力；起伏面即使力控移除 CV 仍 40 %（足印內壓力集中在波峰）；
  剛性內環的 Routh 判據不適用（計算力矩伺服剛性僅 Λ_n·ω_n² ≈ 17.7 kN/m，低於多數 k_e）；無力前饋時墊摩擦使橫向路徑偏差 0.010 → 1.08 mm；
  表面抬升時力為「超出」F_d（測試原先符號寫反，已修正）。
- 報告：docs/test-reports/2026-11-16_T108.md；動畫 docs/media/2026-11-16_T108.gif/.mp4。
- 限制：接觸為 2.5D Winkler 高度場解析模型（非剛體接觸）；K_p、μ、k_e 為代表值；毛邊為頂面窄稜近似；導納參數不隨 k_e 自動調整；穩定邊界附近集中參數模型不可靠。
- 下一步：T109 軸孔插入 peg-in-hole（力控柔順；沿用導納外環與 F/T 感測）。

## 2026-11-18｜T109 軸孔插入 peg-in-hole
- 新增 `sixaxis/insertion.py`：力感測器＋RCC 工具（`robots/ur5_peg.urdf`，TCP = 名目銷端）、`Hole`（45° 倒角孔有號距離：頂面/倒角/孔壁/孔底＋孔口兩條稜線）、
  `PegBody`（銷＋夾爪＋RCC 下板 6 自由度剛體、RCC 柔順中心 L_c 的平移/轉動彈簧–阻尼、罰函數法向力＋Cundall–Strack 錨點切向摩擦（可黏著）、20 kHz 子步）、
  `InsertCell(WeldCell)`（每步封閉解 IK、計算力矩＋力前饋、position／軸向導納＋側向力歸零、阿基米德螺旋搜孔、MISS／JAM／OVERFORCE 判定、剖視工件網格）、
  理論 `capture_radius`／`chamfer_ratio`／`chamfer_forces`／`tilt_depth_limit`／`wedge_angle`／`two_point_statics`／`jam_free_tilt`／`jam_depth`；
  腳本 `scripts/t109_report.py`（4 行程平行掃描、`--anim` 只重做動畫）、`t109_write_md.py`。
- 測試：`tests/test_insertion.py` 11 項；全套 199 passed、`ruff check` 通過。
- 關鍵數值（Ø12 銷／Ø12.16 孔、徑向間隙 80 µm、倒角 1 mm、目標深度 20 mm）：倒角台滑動段 F_ax/F_lat 與 (1+μ)/(1−μ) 差 ≤ 0.5 %（μ 0–0.5）、
  側向力峰值與 K_lat(e − c) 差 +2〜+5 %（e ≥ 0.4 mm）；孔位誤差掃描：RCC＋位置／RCC＋導納在 e ≤ 1.05 mm 成功、≥ 1.2 mm 失敗，與捕捉半徑 w_c + c = 1.08 mm 完全一致，
  剛性腕僅 e ≤ 0.3 mm（側向力 42 N），加螺旋搜孔 8/8 成功（e = 2.5 mm 搜 3.27 s、週期 7.3 s）；成功插入週期 3.8 s、關節力矩使用率 ≤ 0.18；
  傾斜銷兩點接觸起始深度與幾何極限一致（2°：5.57 vs 5.58 mm）；RCC（K_rot 15）1° 成功、2–4° 卡死。
- 發現：推導不卡死傾角 θ_max = 2√(F_z c/(μ K_rot))（兩點接觸靜力 + θ(l) ≈ 2c/l + RCC 回復力矩），以改變 F_d／K_rot／μ 的 13 組模擬驗證成敗 13/13 一致，
  卡死深度預測比模擬淺 0.2–1.1 mm；柔順中心離開銷端（L_c = 100 mm）在 μ = 0.1、3° 仍卡死而 L_c = 0 成功；e = 2.5 mm 搜孔時銷緣勾入倒角未達落孔門檻，螺旋拖曳 RCC 側向力 15.6 N。
- 報告：docs/test-reports/2026-11-18_T109.md；動畫 docs/media/2026-11-18_T109.gif/.mp4。
- 限制：罰函數接觸穿透數十 µm（停止深度偏深）；剛性腕剛性受 1 kHz 顯式耦合穩定性限制（2e5 N/m）；未模擬取料、孔軸誤差、黏滑；不卡死判據為平面小角度 L_c = 0 近似。
- 下一步：T110 避障路徑規劃（RRT*／碰撞檢查）。

## 2026-11-19｜T110 避障路徑規劃
- 新增 `sixaxis/planning.py`：`CollisionChecker`（規劃專用 DIRECT client、私有暫存 URDF 可多行程平行；障礙物 16 個一組複合剛體——PyBullet 3.2.7
  `createCollisionShapeArray` 實測只保留 16 個子形狀；地板；32 對自碰撞；間隙 f = d − 餘裕 10/5 mm）、保證式邊檢查 `edge_free`
  （Schwarzer–Saha–Latombe 2005：D = Σ R_i|Δq_i|，f_a + f_b > D 即證明無碰撞，否則二分至 1 mrad）、`RRTStar`（star=False 即 RRT；k-nearest
  k = ⌈e(1+1/d) log n⌉、Informed 長橢球取樣、多目標 IK 解、rewire 成本傳遞）、`gamma_star`、`shortcut`、`time_path`（逐段 rest-to-rest 五次多項式）；
  `sixaxis/scenarios.py`（T006 工作站方塊＋牆場景、隨機立柱場景拒絕取樣、`add_to_sim`）；腳本 `scripts/t110_report.py`（4 行程平行）、`t110_write_md.py`。
- 測試：`tests/test_planning.py` 7 項；全套 206 passed、`ruff check` 通過。
- 關鍵數值：300 條隨機邊保證式判可行 289 條，以 2 mrad 密集複驗漏判 0、保守誤判 6；平均查詢 104 vs 279 次／邊；Lipschitz 比值最大 0.31（需 ≤ 1）；
  單次距離查詢 0.49 ms。牆場景（隔板 x 0.36–0.90、高 0.5 m）關節直線穿入隔板 94 mm；RRT* 第一解 6/6（5–45 次迭代）、RRT（η 0.5）2/6；
  1500 次迭代 Informed RRT* 成本 1.87 rad vs 均勻 3.03 rad；執行（2 段、週期 1.99 s、力矩使用率 0.27）最小間隙 18.8 mm、無接觸、追蹤誤差 ≤ 1.4 mrad。
  16 個必須規劃的隨機立柱場景：RRT* 13/16、RRT 9/16；13 條路徑物理執行全部無接觸，最小間隙 10.4–20.4 mm。
- 發現：6 維中半徑版 RRT* 的 r_n 被 η 截斷、鄰居太少，改 k-nearest；基本 RRT 在窄目標區陷入 bug trap；均勻 RRT* 找到第一解後幾乎不再進步，Informed 取樣有效；
  R_i 上界約保守 3 倍（Lipschitz 實測 0.31）。
- 報告：docs/test-reports/2026-11-19_T110.md；動畫 docs/media/2026-11-19_T110.gif/.mp4。
- 限制：方塊靜態障礙物；夾持工件未納入手臂幾何；路徑點停頓（未做平滑後重檢）；3 個窄通道隨機場景兩種規劃器皆未在預算內找到解（未確認是否有解）。
- 下一步：T111 多物件分類揀選（沿用規劃器並把夾持工件納入碰撞幾何）。

## 2026-11-20｜T111 多物件分類揀選
- 新增 `sixaxis/sorting.py`：俯視相機 `OverheadCamera`（深度緩衝反投影 (PV)⁻¹、背景高度圖相減、8-連通、頂面點質心、旋轉卡尺最小外接矩形、
  圓形度判圓、色度分類＋形狀/高度一致性、手臂自我遮罩→退到觀測姿態重拍）、`grasp_candidates`（指墊/掌體俯視矩形 vs 鄰物與靜態體 2.5D 干涉、
  夾取高度＝指墊上緣高出頂面 3 mm）、`plan_sequence`（Held–Karp DP／貪婪／掃描，含可抓相依、死結時取最長部分序列）、
  `SortCell`（滾動時域：拍照→排序→接近→夾取→在手檢查/重抓→搬運→放料盤格或料箱底）；料箱（130×180 mm）、相機支架、光柵立柱場景。
- `planning.CollisionChecker` 擴充：`Box.yaw`（有向方塊）、`set_movable`（可替換的其餘物件障礙）、`attach/detach`（夾持工件附在 TCP，
  含工件–障礙物/地板/手臂連桿距離與 Lipschitz 上界 ρ_6 放大）；`GraspScene`/`make_arm_with_gripper` 可指定私有 URDF 路徑（可平行執行）。
- 腳本 `scripts/t111_report.py`（4 行程平行、84 個物理場景，`--anim` 只重做動畫/圖）、`t111_write_md.py`。
- 測試：`tests/test_sorting.py` 8 項；全套 214 passed、`ruff check` 通過。
- 關鍵數值：感知 240/240 偵測與分類正確、位置誤差平均 0.45 mm（最大 0.72）、yaw 最大 0.19°；序列（30 場景估計）DP 比掃描少 12.9 %、比貪婪少 4.0 %，
  物理實際週期 DP 39.1 s／貪婪 41.0 s／掃描 43.5 s；完整系統 54 場景 324 件全部正確（標準 36、立柱 8、4 mm 密集 10），料盤 108/108 入座（格心 0.94 mm），
  力矩使用率 ≤ 0.49；消融：固定 ψ = 0 僅 29/72、立柱不規劃 0/8 場景（15 次碰撞）、密集不檢查鄰物 47/60（推動鄰物最大 48 mm）。
- 發現/修正：夾在中心時掌體下緣恰與 70 mm 方柱頂齊 → 死結；指墊上緣與頂面共面時 PyBullet 接觸法向翻轉、鬆爪黏住；
  懸空鬆爪時圓柱偶發黏在指墊上被帶走 → 改放到箱底；move_l 升降不經規劃器 → 加升降行程取樣間隙檢查選格。
- 報告：docs/test-reports/2026-11-20_T111.md；動畫 docs/media/2026-11-20_T111.gif/.mp4。
- 限制：理想相機（無雜訊、外參已知、已知背景）；物件直立不堆疊；升降段為取樣檢查；序列成本未計 RRT* 繞行；DP 為 Python（n = 6 約 4–11 s）。
- 下一步：T112 機台上下料。

## 2026-11-21｜T112 機台上下料
- 新增 `sixaxis/tending.py`：`Machine`（CNC 加工機：運動學自動門梯形速度曲線、門洞光幕停止、稜柱關節虎鉗（力上限＝夾緊力 200 N、固定鉗口基準、
  鉗口位置窗 ±0.5 mm＋座面檢知 0.3 mm）、主軸循環＋側向切削力 F = k_c a_p h = 35 N、加工結束胚料換成品（口袋移除 21.6 g、質心重算）、
  PLC 信號紀錄與互鎖：手臂在機台區拒絕關門、未關門/未夾緊/監控 NG 拒絕啟動、循環中拒絕開門、預約啟動）；
  `TendCell`（料盤胚料 → 門外等待點 → 教導直線進門 → 虎鉗上/下料 → 輸送帶出料；S1 依序／S2 緩衝交換；切屑 NOT_SEATED → 吹氣重放、
  料盤空格跳格；大範圍移動用 T110 保證式檢查/RRT*）；`cycle_model`、`period_terms`、`vise_capture_test`、`clamp_hold_test`。
  `PBRobot.render` 新增 `eye` 參數。腳本 `scripts/t112_report.py`（4 行程平行）、`t112_write_md.py`。
- 測試：`tests/test_tending.py` 9 項；全套 223 passed、`ruff check` 通過。
- 關鍵數值：10 組策略實驗（T_m = 4/10/15/25/40 s × S1/S2、各 4 件）全部成功、手臂–機台接觸 0、力矩使用率 ≤ 0.25；
  S1 每件交換 T_ex = 15.97 s、S2 = 11.67 s（＋加工期間側工作 10.94 s），S2 週期縮短 9.7–14.7 %（T_m 10–25 s），T_m = 4 s 時手臂瓶頸反慢 4.3 %
  （交叉點 T_m* = 5.00 s）；週期模型 T_c = T_open + T_ex + max(T_close + T_m, T_side) 以 T_m = 15 s 分量預測其他 24 個週期，最大誤差 0.078 s。
  上料 40 次：x 誤差 ≤ 0.016 mm（固定鉗口推移約 5.6 mm）、y 0.53 mm（不定位）、座面間隙 ≤ 0；虎鉗捕捉 dx ∈ [−6, +6] mm（= 開口間隙）；
  Coulomb 夾持門檻 2μ_jF_c + μ_f mg vs 模擬滑移起點誤差 −7.2～+3.5 %（6 組 F_c）；開門實測 1.634 s vs 模型 1.633 s；互鎖/光幕 7 項全部按預期；
  切屑 2/2 偵測恢復、不恢復時 PLC 拒絕啟動；門洞教導路徑最小間隙 49.2 mm。
- 發現/修正：`ik_near(sym=True)` 選到 ψ+π 解時工具在搬運中自轉 180°，夾持力升到 80–120 N 且鬆爪卡住（改固定 ψ 迴避，根因待查 T005 夾爪模型）；
  成品複合碰撞形狀使指墊接觸異常 → 改外形方塊；切屑時鉗口位置仍在窗內（只靠鉗口位置會漏判，座面檢知必要）。
- 報告：docs/test-reports/2026-11-21_T112.md；動畫 docs/media/2026-11-21_T112.gif/.mp4。
- 限制：加工以定時循環＋定值切削力表示；門/光幕無反應時間；鉗口無倒角、y 不定位；單夾爪（未模擬雙夾爪換料）；確定性模擬。
- 下一步：Phase 2 全部完成，進入 Phase 3：T201 Gymnasium 環境 reach（觀測/動作/獎勵、與規劃控制基準比較）。

## 2026-11-22｜T201 Gymnasium 環境：reach
- 新增 `sixaxis/rlenv.py`：`ReachEnv`（註冊 `SixAxisReach-v0`）：PyBullet 手臂＋地面、2 ms 物理子步、20 Hz 策略、100 步截斷；
  動作 joint（關節速度 ±1 rad/s）或 ee（末端線速度 ±0.3 m/s，姿態保持＋阻尼最小平方）→ q_ref 積分（防飽和窗 0.3 rad）→
  計算力矩內環 τ = ID(q, q̇, K_p e + K_d ė)（ω_n = 25、臨界阻尼、τ_max 飽和）；觀測 27 維；dense（−d − 0.01‖a‖² + 5·成功 − 10·碰撞）/sparse 獎勵；
  成功 = d < 2 cm 且 ‖ṗ‖ < 0.1 m/s；碰撞（link2–6 撞地、非相鄰連桿自碰）終止；目標於前方方塊取樣並要求工具朝下 IK 可達。
  基準 `PlannerPolicy`（IK＋關節五次多項式）、`ResolvedRatePolicy`（笛卡兒 P＋DLS）、`RandomPolicy`；`run_episode` 共同指標；`throughput`。
- 腳本 `scripts/t201_report.py`（4 行程，約 53 s）、`t201_write_md.py`；requirements 加入 gymnasium==1.4.0。
- 測試：`tests/test_rlenv.py` 13 項（check_env、gym.make、觀測/FK、決定性、零動作保持、速度追蹤、成功/截斷/撞地終止、基準成功、隨機失敗）；
  全套 236 passed、`ruff check` 通過。
- 關鍵數值（N = 200 相同目標）：規劃 100 % 成功、平均 1.19 s（P95 1.75 s）；解析率 joint/ee 皆 100 %、1.31 s；隨機 0 %（joint 1 % 撞地）；
  力矩使用率 ≤ 0.37；規劃成功時間為解析率 91.0 %。靜態 5 s 末誤差 < 0.01 µm。速度步階：六軸誤差相同、與離散理論（半隱式 Euler）逐點差 7e-16 rad，
  峰值 6.42 mrad（連續理論 7.36）；吞吐量 joint 876／ee 773 步/s（單核）。
- 發現：link1 外殼與地面 1 mm 接觸 → 初版每回合第一步判碰撞（改排除 base/link1）；dense −d 獎勵的回報排序（解析率 1.27 > 規劃 0.42）與成功時間排序相反。
- 報告：docs/test-reports/2026-11-22_T201.md；動畫 docs/media/2026-11-22_T201.gif/.mp4。
- 限制：僅位置目標、無感測雜訊/延遲/動力學隨機化、內環為理想模型。
- 下一步：T202 PPO/SAC 訓練 reach 與學習曲線（加入 stable-baselines3；checkpoint 存 models/）。

## 2026-11-23｜T202 PPO/SAC 訓練 reach 與學習曲線
- 新增 `sixaxis/rltrain.py`：`train`（SB3 PPO/SAC、Monitor 記錄訓練成功率、固定 50 目標（種子 5000–5049）確定性評估的學習曲線、
  以（成功率, 回報）存 `models/<組態>_best.zip`、結束存 `_last.zip`＋`_log.json`、wall-time 預算回呼、`resume=True` 續訓）、`SB3Policy`（接 T201 `run_episode`）、`evaluate`、`load`。
  腳本 `scripts/t202_train.py`（sac/ppo × ee/joint 四組各 1 核平行、各 1800 s）、`t202_report.py`、`t202_write_md.py`；requirements 加入 stable-baselines3==2.9.2、torch==2.15.0（CPU）。
- 測試：`tests/test_rltrain.py` 9 項（PPO/SAC 短跑＋存檔＋續訓步數累加、時間預算中止、確定性、已存 SAC-ee 模型 20 目標 ≥ 90 % 成功、模型檔 < 50MB 可載入）；
  全套 245 passed、`ruff check` 通過。
- 訓練（30 分鐘/組、1 核）：SAC-ee 110,289 步（61 步/s）30,000 步達 90 %；PPO-ee 700,422 步、120,000 步；
  SAC-joint 114,820 步、80,000 步；PPO-joint 814,036 步、80,000 步（3.1 分鐘）。四組評估集皆 100 %。
- 關鍵數值（T201 同 200 目標）：四組 100 % 成功、0 碰撞；平均成功時間 SAC-ee 0.85 s、PPO-ee 0.89、SAC-joint 0.57、PPO-joint 0.59
  vs 規劃 1.19、解析率 1.31（同目標時間比 0.48–0.75）；相對速度上限參考時間比 0.89–1.01
  （規劃 1.85，理論 1.875/0.9 = 2.08）；末距離 10–14 mm（規劃 3.0）；最大力矩使用率 joint 策略 0.81–0.84（規劃 0.29）。
  起點擾動 ±0.3 rad：四組仍 100 %。決策 0.3–0.4 ms/步。
- 發現：成功即終止使「到達後」行為未受訓練——不終止跑滿 5 s 時 PPO-joint 只有 2 % 回合停在容差內（SAC-joint 96 %、ee 兩組 100 %）；
  dense −d 獎勵＋終止使策略剛跨過 2 cm 門檻即停，並以接近 bang-bang 的關節速度換時間。
- 報告：docs/test-reports/2026-11-23_T202.md；動畫 docs/media/2026-11-23_T202.gif/.mp4；模型 models/（8 個 zip，每檔 ≤ 3.3 MB）。
- 限制：單一種子/超參數；無雜訊/延遲/隨機化；SAC 在此 CPU 僅約 60 步/s。
- 下一步：T203 pick（夾爪抓取環境；改不終止＋停留/抓穩獎勵）。

## 2026-11-24｜T203 pick
- 新增 `sixaxis/rlpick.py`：`PickEnv`（註冊 `SixAxisPick-v0`）：手臂＋T005 平行夾爪（私有暫存 URDF）＋工作台（頂面 0.10 m）＋50 mm/0.2 kg 方塊（x∈[0.35,0.60]、y∈[−0.2,0.2] 隨機）；
  4 維動作（TCP 線速度 ±0.3 m/s、工具朝下姿態保持＋DLS → q_ref → 8 自由度計算力矩內環；a₄>0 夾爪 40 N 閉合）；觀測 30 維；
  分段 dense 獎勵（robosuite Lift 式：1−tanh10d ＋ 0.5 grasped ＋ 2 grasped·min(h/0.1,1) ＋ 2 success − 碰撞/掉落 10）；成功（夾住且 h ≥ 10 cm）不終止、跑滿 5 s；
  每回合重建物件以清除接觸快取（相同種子逐位元重現）。`ScriptedPickPolicy`（APPROACH→DESCEND→CLOSE→LIFT FSM 基準）、`run_pick_episode`。
  `rltrain.train(task="pick")`、`evaluate` 支援 pick 指標；腳本 `scripts/t203_train.py`（SAC/PPO × 種子 0/1，各 1 核 35 分鐘）、`t203_report.py`、`t203_write_md.py`。
- 測試：`tests/test_rlpick.py` 12 項（check_env、FK、決定性、姿態保持衰減 θ₀(1−k_RΔt)ⁿ、速度追蹤、腳本成功、夾持力 ≈ 40 N 且不滑、F < F_min 抬不起、掉落終止、隨機失敗、訓練短跑、已存模型 ≥ 80 %）；
  `test_rltrain` 模型載入測試改依名稱選環境；全套 261 passed、`ruff check` 通過。
- 訓練：SAC s0 115 k 步（54 步/s）90 k 步達 ≥ 90 %、最佳 98 %；PPO s0 513 k 步、最佳 94 %；PPO s1 493 k 步、250 k 步達 90 %、最佳 98 %；
  **SAC s1 失敗**：夾住率 85 % 但不抬（局部最優），成功 0 %。
- 關鍵數值（200 個測試位置）：SAC s0 94.0 %、PPO s0 96.0 %、PPO s1 93.0 %、腳本 100 %、隨機 0 %；成功三組無碰撞（SAC s1 2 %）、掉落 1.0–4.5 %；
  首次成功 1.18–1.34 s vs 腳本 2.25 s（同位置時間比 0.52–0.59）；最大力矩使用率 RL 0.97–1.00 vs 腳本 0.52；
  泛化：1 kg 方塊 97–99 %、40×60×80 長方塊 SAC 97 %/PPO 72–79 %、起點擾動 ±0.3 rad 79–93 %；10 s 回合 5–10 s 持續保持 94–98 %。
  夾持力掃描：F/F_min ≤ 0.9 抬不起、1.5 → 80 %、≥ 2 → 100 %，與含抬升慣性極限 1 + a/g = 1.85（量得 a = 8.29 m/s²）一致。
- 發現：獎勵不懲罰過度抬升/成功後移動 → RL 抬到 212–395 mm 且持續漂移（5–10 s 高度標準差 10–44 mm）；PPO 學習曲線非單調（s0 最後評估 62 %）。
- 報告：docs/test-reports/2026-11-24_T203.md；動畫 docs/media/2026-11-24_T203.gif/.mp4；模型 models/*_pick_*（每檔 ≤ 3.3 MB）、models/T203_best.txt。
- 限制：物件姿態固定、真值感知、二元夾爪、每組單次 35 分鐘/2 種子。
- 下一步：T204 place / 完整 pick-and-place（放置目標位姿、成功後停住獎勵；可由 T203 最佳模型或腳本示範起步）。

## 2026-11-25｜T204 place／完整 pick-and-place（進行中 [~]，第一輪）
- 新增 `sixaxis/rlplace.py`：`PlaceEnv(PickEnv)`（註冊 `SixAxisPlace-v0`）：目標於台面均勻取樣且距物件 ≥ 12 cm（視覺標記）、觀測 36 維、
  分階段取 max 獎勵（robosuite PickPlace 式：reach ≤ 1、搬運 [1.5, 4]、到目標鬆爪中 4.5、成功 6）、success = 到目標（xy < 20 mm、靜置、傾角 < 10°）∧ 張開 ∧ 無指墊接觸，不終止、160 步；
  `ScriptedPlacePolicy`（8 段 FSM）、`run_place_episode`、`collect_demos`。新增 `sixaxis/sacbc.py`（SAC＋示範專屬緩衝＋Q-filter BC，λ = 2.5/mean|Q|；Nair 2018、TD3+BC）；
  `rltrain` 加 `task="place"`、`algo="sacbc"`、`demo_episodes`（SAC 預填緩衝／SACBC 專屬緩衝）。腳本 `scripts/t204_train.py`、`t204_report.py`（`--interim`）、`t204_write_md.py`。
- 測試：`tests/test_rlplace.py` 11 項（1 項待最終模型啟用）；`test_rltrain` 模型載入涵蓋 place；全套 277 passed、1 skipped、`ruff check` 通過。
- 結果：腳本基準 200 組 100 % 成功、首次成功 4.06 s、放置誤差 0.27 mm（P95 0.42）、力矩使用率 ≤ 0.52；15 s 回合/起點擾動/長方塊皆 100 %；隨機 0 %。
  鬆爪落下 2–80 mm：量得著地前速度與 √(v₀² + 2gh₀) 差 ≤ 0.0123 m/s（< gΔt 取樣界），放置誤差 0.26 → 1.91 mm、無傾倒。
- 第一輪訓練（約 30–35 分鐘/組，6 行程共用 4 核）：SACBC s0 評估集最佳 26 %（到目標 86 %）、SACBC s1 4 %、SAC＋示範預填 s1 16 %／s0 2 %、SAC 無示範 0 %、PPO 2 %（38.6 萬步）。
  無示範方法會夾住（≈ 60–74 %）但幾乎不搬到目標；示範（特別是 BC 損失）是關鍵。瓶頸：到目標後不鬆爪（最佳模型 74 % 到目標、26 % 完成）。
- 報告（階段）：docs/test-reports/2026-11-25_T204.md；動畫 docs/media/2026-11-25_T204.gif/.mp4；checkpoint models/*_place_*（每檔 ≤ 3.4 MB）。
- 下一步：T204 續訓（`PYTHONPATH=. python3 scripts/t204_train.py --resume sacbc_place_s0 sacbc_place_s1 sac_place_demo_s1`，各 ≈ 35 分鐘）；
  若鬆爪仍停滯，調整放置階段獎勵差後重訓；收斂後跑 `t204_report.py`（無參數）做 200 組比較、泛化與最終報告，標 [x]。


## 2026-11-26｜T204 place／完整 pick-and-place（完成 [x]，第二輪續訓＋最終報告）
- 續訓：`scripts/t204_train.py --resume --budget 2100 sacbc_place_s0 sacbc_place_s1 sac_place_demo_s1`（3 行程共用 4 核，各 ≈ 35 分鐘，回放緩衝重新收集示範）。
  SAC＋示範預填 s1：9.0 → 22.5 萬步，評估集最佳 16 % → **90 %**（19 萬步首達 90 %，最後 4 次 86–90 % 穩定）；SACBC s1 最佳 78 %、s0 60 %（評估間擺盪大）。
- 最終評估（`t204_report.py`，200 組測試種子 1000–1199）：SAC＋示範預填 s1 **87.5 %**（曾到目標 89 %、碰撞 1.5 %、掉落 1 %）、首次成功 1.49 s vs 腳本 4.06 s（同任務時間比 0.37、100 % 較快），
  成功者放置誤差 9.2 mm（P95 15.8）vs 腳本 0.27 mm，最大力矩使用率 1.00 vs 0.52；SACBC s1 64.5 %（到目標 94.5 %，放置誤差 4.5 mm，鬆爪仍是瓶頸）、SACBC s0 46 %；
  無示範 SAC/PPO 0 %、預填 s0 1 %；腳本 100 %、隨機 0 %。泛化（最佳模型）：起點擾動 ±0.3 rad 73 %、40×60×80 長方塊 58 %、15 s 回合 82 %（腳本皆 100 %）。
  落下自由落體驗證重跑一致。`models/T204_best.txt` = `sac_place_demo_s1 0.7`，`test_trained_place_model` 啟用。
- 測試：全套 278 passed、`ruff check` 通過。
- 報告：docs/test-reports/2026-11-26_T204.md（第一輪階段報告 2026-11-25_T204.md 保留）；動畫 docs/media/2026-11-26_T204.gif/.mp4；新增 `scripts/t204_write_final_md.py`，`t204_report.py` 最終模式改用新日期標籤。
- 限制：物件姿態固定、真值感知、二元夾爪、每組 ≤ 2 種子、續訓量不等；RL 精度與力矩使用率不如腳本。
- 下一步：T205 隨機化物件位置與姿態＋domain randomization（可由 T204 最佳模型／示範起步）。

## 2026-11-27｜T205 隨機化物件位置與姿態＋domain randomization（進行中 [~]，第一輪）
- 新增 `sixaxis/rlrand.py`：`RandPlaceEnv(PlaceEnv)`（註冊 `SixAxisRandPlace-v0`）：長方塊（L × w × h，長邊可 > 夾爪開口 80 mm）初始 yaw ~ U[−90°, 90°)；
  5 維動作（TCP 速度＋繞 z 轉速 ψ̇，R_d = R_z(ψ)R_DOWN、ω = k_R log(R_d Rᵀ) + ψ̇ẑ＋夾爪）；42 維觀測（＋cos/sin 2Δ、尺寸、ψ_ref）；接近獎勵乘 0.6 + 0.4cos²Δ；
  DR（Tobin 2017／Peng 2018）：w 35–55、L ≤ 100、h 45–60 mm、m 0.1–0.4 kg、μ 0.5–1.0、F_grip 30–50 N、ω_n 20–30 rad/s，物件位置 σ 2 mm／yaw σ 2° 觀測雜訊（`dr=False` 只隨機位姿）。
  `ScriptedRandPlacePolicy`（方位對齊 FSM，讀含雜訊估測）；夾持幾何 `effective_width`（全寬夾爪）、`strip_extent`/`clear_misalignment`（20 mm 窄指墊帶狀區 LP 角點解）、`pads_hit_box`（實際位姿 SAT）。
  `PickEnv.reset` 支援 `obj_yaw`、`PlaceEnv._reach_scale` 掛鉤、`collect_demos` 用 `env.demo_policy`、`rltrain.train(task="randplace")`；腳本 `scripts/t205_train.py`、`t205_report.py`、`t205_write_md.py`。
- 測試：`tests/test_rlrand.py` 12 項（1 項待最終模型）＋ `test_rltrain` 模型載入涵蓋 rand；全套 293 passed、1 skipped、`ruff check` 通過。
- 結果（200 組 DR 測試）：腳本含方位對齊 100 %（放置誤差 1.6 mm）、不轉夾爪 69.5 %（|Δ₀| 45–90° 僅 42–57 %）、隨機 0 %。
  夾持幾何（不轉夾爪 114 組）：理想位姿帶狀區理論預測閉合前碰物件 102/114、實際位姿 SAT 106/114（不一致者每側餘隙 ≤ 4.2 mm）；中等 Δ₀ 閉合自我對正（如 35°→2.7°）。
- 第一輪訓練（4 組各 1 核 ≈ 35 分鐘，12.4–14.4 萬步）：DR 測試成功率 SAC＋示範 s1 40 %（到目標 63 %）、s0 34 %、SACBC 34.5 %（到目標 79.5 %）、無 DR 訓練 63.5 %（標稱環境 60.5 %）。
  同預算下無 DR 學得較快，DR 價值待收斂後判斷。
- 報告（階段）：docs/test-reports/2026-11-27_T205.md；動畫 docs/media/2026-11-27_T205.gif/.mp4；checkpoint models/*_rand_*（每檔 ≤ 3.4 MB）。
- 下一步：T205 續訓（`PYTHONPATH=. python3 scripts/t205_train.py --resume`，4 組各 ≈ 35 分鐘）；收斂後跑 `t205_report.py`（無參數，寫 models/T205_best.txt）出最終報告與 DR 效果分析，標 [x]。

## 2026-11-28（台北 18:37 排程，當日無開發紀錄故改為開發執行）｜T205 隨機化物件位置與姿態＋domain randomization（進行中 [~]，第二輪）
- ROADMAP 擴充（一次性）：T205 完成條件（DR vs 無 DR 交叉評估＋≥ 3 種子平均 ± 標準差／95 % 區間）；T206 拆 T206a/b、T207 細化、T208 拆 T208a–d；新增 Phase 4（T301–T306）與 Phase 5（T401–T404）。
- 新增 `sixaxis/stats.py`（Wilson score 區間、種子間平均 ± 標準差與 Student t 區間、Welch t 檢定）與 `tests/test_stats.py` 4 項（已知值、對稱、Monte Carlo 涵蓋率 ≈ 0.95、t 區間）。
- 訓練：新訓 `sac_rand_demo_s2`、`sac_rand_nodr_demo_s1`、`sac_rand_nodr_demo_s2`（3 組各 1 核 2100 s，12.96–13.09 萬步；評估集最佳 48 %／42 %／70 %）；`t205_train.py` 加入這 3 組（不指定名稱時仍只跑第一輪四組）。
- 交叉評估（`scripts/t205_seeds.py`，200 組測試種子 1000–1199 × DR／標稱環境，等預算 ≈ 35 分鐘）：
  DR 訓練 3 種子 36.8 ± 3.0 %（DR 環境）／33.0 ± 2.5 %（標稱）；無 DR 訓練 61.8 ± 17.1 %／59.7 ± 12.8 %；腳本 100 %／100 %。
  Welch：DR − 無 DR = −25.0 pp（p = 0.12）／−26.7 pp（p = 0.06），未達顯著；DR 模型對方位差不敏感（各組 32–44 %），無 DR 模型隨 |Δ₀| 由 ≈ 72 % 降至 43 %。
  掉落率 DR 1.7 % vs 無 DR 0.3 %；成功者放置誤差 ≈ 12 mm（腳本 1.6 mm）；力矩使用率皆 1.00。
- 測試：全套 300 passed、1 skipped（364 s）、`ruff check` 通過。
- 報告（第二輪階段）：docs/test-reports/2026-11-28_T205.md；動畫 docs/media/2026-11-28_T205.gif/.mp4（DR 最佳 vs 無 DR 最佳，同一 DR 任務）；資料 docs/test-reports/data/2026-11-28_T205_seeds.json；
  新增媒體約 4.7 MB；3 組模型 best/last 各 3.4 MB 共 21 MB（續訓需要 last，T205 完成後只保留 best）。
- 限制：學習曲線仍上升、未收斂；3 種子 t 區間寬；SACBC 未納入多種子比較。
- 下一步：6 組續訓（`PYTHONPATH=. python3 scripts/t205_train.py --resume sac_rand_demo_s0 sac_rand_demo_s1 sac_rand_demo_s2`，下次再跑無 DR 三組），
  各組等量後跑 `t205_seeds.py` 與 `t205_report.py`（最終，寫 models/T205_best.txt，`t205_write_md.py` 需加入新模型名）標 [x]。

## 2026-11-29（台北 02:37 排程，開發執行）｜T205 隨機化物件位置與姿態＋domain randomization（進行中 [~]，第三輪）
- 續訓 DR 三組 `sac_rand_demo_s0/1/2`（`t205_train.py --resume`，3 組各 1 核 2100 s；累計 ≈ 70.5 分鐘、27.1–28.2 萬步；評估集最佳 76 %／82 %／86 %）。
- 新增 `scripts/t205_round3.py`：DR 三模型 × DR／標稱環境 × 200 組測試（種子 1000–1199），與第二輪逐種子配對比較、學習曲線、分組成功率、動畫。
- 結果：DR 測試成功 72.0／76.5／80.5 %（Wilson 區間約 ± 6 pp），3 種子 **76.3 ± 4.3 %**（t 區間 [65.8, 86.9]），標稱環境 77.5 ± 5.6 %；
  配對進步 +39.5 ± 4.0 pp（DR）／+44.5 ± 6.1 pp（標稱）；泛化落差 +1.2 ± 2.9 pp；掉落 0.5 %；成功者放置誤差 10.9 mm、首次成功 1.95 s（腳本 100 %、1.6 mm、4.23 s）。
  分組：|Δ₀| 0–60° 79–88 %、60–75° 68 %、75–90° 52 %；長度／質量／摩擦各組 73–79 %（不敏感）。無 DR 組仍為 35 分鐘預算，與其比較（+14.5 pp, p = 0.28）不作結論。
- 測試：全套 300 passed、1 skipped（339 s）、`ruff check` 通過。
- 報告：docs/test-reports/2026-11-29_T205.md；動畫 docs/media/2026-11-29_T205.gif/.mp4（DR s2，|Δ₀| = 89.8° 任務）；資料 data/2026-11-29_T205_round3.json；新增媒體約 2.3 MB；模型 best/last 覆寫（大小不變）。
- 下一步：續訓無 DR 三組（`PYTHONPATH=. python3 scripts/t205_train.py --resume sac_rand_nodr_demo_s0 sac_rand_nodr_demo_s1 sac_rand_nodr_demo_s2`）到 ≈ 70 分鐘，
  再以 `t205_seeds.py`（更新 TAG）做等預算交叉評估、`t205_report.py` 最終報告（寫 models/T205_best.txt）標 [x]；若學習曲線仍明顯上升可考慮兩組再各續訓一輪。

## 2026-11-29（台北 10:37 排程，開發執行）｜T205 隨機化物件位置與姿態＋domain randomization（完成 [x]，最終）
- 續訓無 DR 三組 `sac_rand_nodr_demo_s0/1/2`（`t205_train.py --resume`，3 組各 1 核 2100 s；累計 ≈ 70.6 分鐘、26.4–28.4 萬步；評估集最佳 90 %／84 %／94 %），與 DR 三組同預算。
- 新增 `scripts/t205_final.py`（沿用 `t205_seeds.py` 管線＋輪次配對比較、2×2 交互作用、與第三輪逐回合重現檢查、寫 `models/T205_best.txt`）與 `scripts/t205_final_md.py`。
- 結果（200 組測試種子 1000–1199 × DR／標稱環境）：DR 訓練 **76.3 ± 4.3 %**（t 區間 [65.8, 86.9]）／77.5 ± 5.6 %；無 DR 訓練 **82.7 ± 1.8 %**（[78.3, 87.0]）／82.3 ± 4.2 %；腳本 100 %／100 %。
  Welch（DR − 無 DR）−6.3 pp（p = 0.11）／−4.8 pp（p = 0.30）；交互作用 −1.5 ± 3.6 pp；兩組泛化落差皆 ≈ 0 → 本 DR 範圍內 DR 無可量測穩健度增益，也未顯著降低效能。
  無 DR 組相對第二輪配對進步 +20.8 ± 15.3 pp（DR 環境）；DR 三模型重新評估與第三輪 200/200 回合一致（確定性）。
  其他：成功者放置誤差 10.9／9.4 mm（腳本 1.6）、掉落 0.5／1.2 %、|Δ₀| 75–90° 成功 52／62 %。
- 最終模型 `models/T205_best.txt` = `sac_rand_demo_s2 0.6`（DR 組最佳 80.5 %；無 DR s2 84.5 % 數值較高但依既定規則選 DR 組），`test_trained_randplace_model` 啟用並通過。
- 測試：全套 301 passed（359 s）、`ruff check` 通過。
- 報告：docs/test-reports/2026-11-29_T205_final.md；動畫 docs/media/2026-11-29_T205_final.gif/.mp4；資料 data/2026-11-29_T205_final.json。
- Repo：T205 已完成，移除 7 個 `*_rand_*_last.zip`（只保留 best）；新增二進位：3 個無 DR best 模型 ≈ 10.5 MB＋媒體 ≈ 4.5 MB。
- 下一步：T206a 有障礙環境（工作台隨機 1–3 立柱／牆、觀測含障礙物資訊、碰撞終止、T110 規劃器腳本基準）。

## 2026-11-29（台北 18:37 排程，驗證與整備執行）｜QA
- 全套測試：`ruff check` 通過；pytest **301 passed**（369.9 s，含已訓練模型門檻）；最慢 test_insertion::test_miss_then_spiral_search 34.9 s。
- 抽查重現（已抽查：2026-11-29_T205_final）：新增 `scripts/qa_t205_repro.py`，重跑 4 組 × 200 回合（最終模型 DR 80.5 %、無 DR s0 82.5 %／79.0 %、腳本 100 %），
  與報告 JSON 逐回合 800/800 一致；Welch p = 0.108／0.303 與 Wilson 區間經 scipy 驗算一致。
- 審查：T205 數值、統計與結論用語皆有據；補充 3 種子檢定力僅足以偵測 ≳ 10 pp 差異、RL 力矩使用率 1.00 應於 T207 報飽和時間比例。無新增 Fxxx。
- 整備：移除已完成 T202–T204 的 14 個 `*_last.zip`（≈ 38.8 MB；可由 `git show 3067670:models/<name>_last.zip` 取回），RL 測試 61 passed。
- Repo：.git 286 MB、models 100 → ≈ 65 MB、docs/media 159 MB；今日開發新增二進位 ≈ 23.7 MB（02:37）／15.4 MB（10:37），超過 15 MB 目標，主因模型 last 檔。
- 報告：docs/qa/2026-11-29.md。
- 下一步：T206a 有障礙環境。

## 2026-11-30（台北 02:37 排程，開發執行）｜T206a 有障礙物取放環境（完成 [x]）
- 新增 `sixaxis/rlobst.py`：`SixAxisObstPlace-v0`（`ObstPlaceEnv(PlaceEnv)`）——物件→目標走廊上隨機 1–3 個立柱／矮牆（拒絕取樣：離物件/目標足印 ≥ 85 mm、在台面內、起始手臂間隙 ≥ 5 cm）、
  64 維觀測（T204 36＋3 槽 × 8 障礙物幾何＋最近間隙與方向）、手臂/夾爪/物件碰障礙物即終止、3 cm 排斥塑形、`set_joint_target` 關節目標模式；
  傳統基準 `PlannedPlacePolicy`（T110 保證式邊檢查＋Informed RRT*（迭代數上限，可重現）＋捷徑＋五次多項式，接 T204 FSM；目標 IK 解下降段篩選、越牆安全搬運高度）。
- 新增 `scripts/t206a_report.py`、`tests/test_rlobst.py`（10 項：check_env、矩形距離解析值、取樣約束、觀測槽、決定性、間隙幾何、碰撞終止、塑形公式、關節目標、規劃 vs 不避障）。
- 結果（測試種子 1000–1199）：規劃＋FSM **99.0 %**（[96.4, 99.7]）、碰撞 1 %、最小間隙 p5 15.2 mm、首次成功 4.47 s；不避障 T204 FSM 19.0 %（81 % 撞障礙物）；隨機 0 %；
  同情境移除障礙物 100 %、3.84 s → 避障代價 +0.63 ± 1.06 s；需 RRT* 的 30 % 回合規劃 CPU 平均 7.0 s（最大 24 s）。2 次失敗為執行段（未嚴格檢查的笛卡兒下降/退離）碰立柱。
- 測試：全套 311 passed（377 s）、`ruff check` 通過。
- 報告：docs/test-reports/2026-11-30_T206a.md；動畫 docs/media/2026-11-30_T206a.gif/.mp4；資料 data/2026-11-30_T206a.json；新增媒體 ≈ 2.7 MB、無模型檔。
- 下一步：T206b 有障礙環境訓練與評估（rltrain 加 task="obstplace"、SAC＋規劃基準示範、3 種子、與規劃＋執行週期時間比較；情境分布偏矮牆需分組報告）。

## 2026-11-30（台北 10:37 排程，開發執行）｜T206b 有障礙物取放 RL 訓練與評估（進行中 [~]，第一輪）
- 發現 T206a 的 `demo_policy = PlannedPlacePolicy` 以關節目標執行、記錄的動作為 [0,0,0,grip]，不能當 off-policy 示範；新增 `ViaPointPlacePolicy`
  （RL 同一 4 維動作空間：越矮牆安全高度＋2D 可視圖最短路徑繞立柱 `visibility_path`，起訖點靠近障礙物時縮小外擴而非豁免）並設為示範策略。
- `rltrain.train(task="obstplace")`、`scripts/t206b_train.py`（3 種子、`--resume`）、`scripts/t206b_report.py`；`tests/test_rlobst.py` 新增 5 項（可視圖幾何、via 策略避障、示範動作一致性、訓練煙霧、已訓練模型門檻（待選定，skip））、
  `tests/test_rltrain.py` 加 obst 模型載入分支。
- 訓練：SAC＋100 示範預填，3 種子各 1 核 2100 s（≈ 13.0–13.1 萬步）；評估集最佳 4 %／4 %／4 %，回報與抓取率（40–56 %）仍上升。
- 測試集 200 組（種子 1000–1199）：RL **3.8 ± 2.5 %**（6.5／3.5／1.5 %）、碰撞 18.0 ± 9.6 %、最小間隙 p5 7.5 mm；via-point 示範策略 91.5 %（含立柱 73 %，手臂掃到立柱）；
  T110 規劃＋FSM 99.0 %（T206a）。RL 成功回合比規劃基準快 ≈ 1 s 但僅限簡單情境（選擇偏差）；RL 推論 0.33 ms/步 vs 規劃 CPU 平均 2.2 s/回合。
- 測試：全套 318 passed、1 skipped（387 s）、`ruff check` 通過。
- 報告：docs/test-reports/2026-11-30_T206b.md；動畫 docs/media/2026-11-30_T206b.gif/.mp4（RL s0 vs 規劃基準，seed 1014）；資料 data/2026-11-30_T206b.json。
- Repo：新增 3 組 best＋last 模型 ≈ 22.5 MB（續訓需要 last）＋媒體 ≈ 3.2 MB，超過 15 MB 目標；T206b 完成後移除 last。
- 下一步：續訓 `PYTHONPATH=. python3 scripts/t206b_train.py --resume`（3 種子到 ≈ 70 分鐘）→ `t206b_report.py`（TAG 改日期）；若仍 < 30 % 改 SACBC／課程（先 1 個障礙物）。

## 2026-11-30（台北 18:37 排程，驗證與整備執行）｜QA
- 全套測試：`ruff check` 通過；pytest **318 passed、1 skipped**（398.2 s；skip 為 T206 最終模型門檻）；最慢 test_insertion::test_miss_then_spiral_search 35.4 s。
- 抽查重現（已抽查：2026-11-29_T205_final、2026-11-30_T206a）：新增 `scripts/qa_t206a_repro.py`，重跑規劃基準＋不避障 FSM 各 200 回合，
  與報告 JSON 逐位元一致 400/400（情境幾何、成敗、時間、間隙、路徑長；僅規劃 CPU 時間 2.16 vs 2.20 s）。
- 審查：T206a/T206b 數值與統計經獨立驗算一致、引用齊全、T206b 階段結論用語適當。發現 `test_demos_are_action_consistent` 無法攔下
  T206a 的錯誤示範（只測形狀/範圍）→ 新增 `test_demo_actions_replay_transitions`（同種子重播動作須重現軌跡與成敗；`PlannedPlacePolicy` 為負對照，重播發散）。無新增 Fxxx。
- Repo：.git 309 MB、models 83 MB、docs/media 163 MB；今日新增二進位 ≈ 3.5 MB（02:37）／25.4 MB（10:37，best＋last 模型 22.5 MB，超過 15 MB 目標）。
- 報告：docs/qa/2026-11-30.md。
- 下一步：T206b 續訓（`PYTHONPATH=. python3 scripts/t206b_train.py --resume`）→ 評估；續訓輪注意模型檔增量。

## 2026-12-01（台北 02:37 排程，開發執行）｜T206b 有障礙物取放 RL 訓練與評估（進行中 [~]，第二輪）
- SAC＋示範 3 種子由第一輪 checkpoint 續訓（`t206b_train.py --resume`，各再 2100 s）→ 累計 ≈ 70.8 分鐘、≈ 26 萬步；評估集最佳 4／4／8 %，回報與成功率已停滯。
- 測試集 200 組：RL **5.5 ± 2.3 %**（3.5／5.0／8.0 %；合併 Wilson [3.9, 7.6] %）、碰撞 16.2 ± 5.2 %、最小間隙 p5 5.1 mm；與第一輪配對 +1.7 ± 4.8 pp（無顯著進步）；
  兩輪成功情境幾乎不重疊；抓取 ≈ 53 %、提起 ≈ 42 %、放置 7–13.5 % → 瓶頸在帶物越障放置段。規劃基準 99.0 %、示範策略 91.5 %。
- `t206b_report.py` 加 `T206B_TAG` 新標籤（不覆寫第一輪資料）；`t206b_train.py` 加 `--group sacbc`（SACBC＋200 示範，已煙霧測試 obstplace×sacbc）。
- 測試：全套 319 passed、1 skipped（381 s）、`ruff check` 通過。
- 報告：docs/test-reports/2026-12-01_T206b.md；動畫 docs/media/2026-12-01_T206b.gif/.mp4（RL s2 vs 規劃基準，seed 1014）；資料 data/2026-12-01_T206b.json。
- Repo：更新 3 個 best 模型 11.2 MB＋媒體 2.7 MB ≈ 13.9 MB（≤ 15 MB）；SAC 組不再續訓，移除 3 個 `_last.zip`。
- 下一步：第三輪 `PYTHONPATH=. python3 scripts/t206b_train.py --group sacbc`（3 種子 × 35 分鐘）→ 評估（`T206B_ALGO=sacbc T206B_TAG=<日期>_T206b` 跑報告）；仍無進步則改課程（先 1 個障礙物）。

## 2026-12-01（台北 10:37 排程，開發執行）｜T206b 有障礙物取放 RL 訓練與評估（進行中 [~]，第三輪）
- SACBC（示範專屬緩衝＋Q-filter BC、TD3+BC 尺度）＋200 加噪 via-point 示範，3 種子各 1 核 2100 s（`t206b_train.py --group sacbc`）→ ≈ 10.6 萬步（同預算比 SAC 少 ≈ 19 %）；評估集最佳 2／0／2 %。
- 測試集 200 組：RL **0.3 ± 0.6 %**（0／0／1.0 %；合併 Wilson [0.1, 1.2] %）、碰撞 18.5 ± 6.1 %、未碰撞最小間隙 p5 10.7 ± 4.0 mm；兩個成功情境皆只有矮牆，含立柱 0/189。
- 新增 `scripts/t206b_compare.py`（兩輪 3 種子各階段率＋Welch＋成功情境重疊）與 `tests/test_t206b_compare.py`：對同預算第一輪 SAC 成功 −3.5 pp（p = 0.13）、抓取 −15.8 pp（p = 0.11）；
  對第二輪 −5.2 pp（p = 0.052）→ SACBC 沒有突破帶物越障放置瓶頸（s0 放置率 19 % 但成功 0：收尾段未學會）。
- 測試：全套 323 passed、1 skipped（385 s）、`ruff check` 通過。
- 報告：docs/test-reports/2026-12-01_T206b_r3.md；動畫 docs/media/2026-12-01_T206b_r3.gif/.mp4（RL s2 vs 規劃基準，seed 1158）；資料 data/2026-12-01_T206b_r3*.json。
- Repo：新增 3 個 SACBC best 模型 11.2 MB＋媒體 2.3 MB ≈ 13.5 MB（≤ 15 MB）；SACBC 不再續訓，`_last.zip` 未提交。
- 下一步：第四輪課程學習（`ObstPlaceEnv` 加課程參數：1 道矮牆 → 1 個任意障礙物 → 1–3 個，依評估成功率升級；SAC＋示範 3 種子；同 200 組測試集）；仍 < 30 % 即寫 T206b 最終報告收尾並標 [x]。

## 2026-12-01（台北 18:37 排程，驗證與整備執行）｜QA
- 全套測試：`ruff check` 通過；pytest **323 passed、1 skipped**（396.3 s；skip 為 T206 最終模型門檻）；修正後 **324 passed、1 skipped**（402.6 s）。最慢 test_insertion::test_miss_then_spiral_search 35.8 s。
- 抽查重現（已抽查：2026-11-29_T205_final、2026-11-30_T206a、2026-12-01_T206b_r3）：新增 `scripts/qa_t206b_r3_repro.py`，以提交的 SACBC 3 個 best 模型重跑 3 × 200 回合，
  與報告 JSON 逐位元一致 600/600（成敗、各階段時間、間隙、能耗、回報）；彙總 0.3 ± 0.6 %、2/600 Wilson [0.1, 1.2] %、失敗型態 86/25/20/467 全同。
- 審查：T206b 第二/三輪統計經 scipy 獨立驗算一致（Wilson、Welch p = 0.131／0.052／0.079、成功情境 1158/1191 皆 2 道矮牆、訓練 log 示範數與步數），結論用語適當。
  發現 `sixaxis.stats.welch` 兩組皆零變異時回傳 t = ±∞、p = 0（如 [1 %]×3 vs [0 %]×3 會被讀成極顯著）→ 改回傳 NaN＋`degenerate=True`，新增回歸測試；
  既有 5 份含 Welch 的資料 JSON 皆非退化情形，報告數值不受影響。無新增 Fxxx。
- Repo：.git 332 MB、models 84 MB、docs/media 168 MB；今日新增二進位 14.6 MB（02:37）／14.2 MB（10:37），皆 ≤ 15 MB；每輪 RL 仍 +11 MB 模型歷史（約 15 天到 800 MB 門檻）。
- 報告：docs/qa/2026-12-01.md。
- 下一步：T206b 第四輪課程學習（1 道矮牆 → 1 個任意 → 1–3 個）；收尾時啟用 `test_trained_obstplace_model` 並整理 models/（僅保留報告引用的 best）。

## 2026-12-02（台北 02:37 排程，開發執行）｜T206b 有障礙物取放 RL 訓練與評估（完成 [x]，第四輪課程學習＋最終報告）
- 課程學習：`rlobst.CURRICULUM`（1 道矮牆 → 1 個任意 → 1–3 個）、`ObstPlaceEnv.set_stage`；`rltrain.train(curriculum={})`：階段評估集（種子 6000–6029）成功 ≥ 50 % 升級，
  否則 30 %／60 % 預算強制升級，續訓保留階段；`t206b_train.py --group cur`；`t206b_report.py` 加 `T206B_PREFIX` 與課程階段分佈評估；`t206b_compare.py` 排除階段結果。
- 訓練：SAC＋100 示範＋課程，3 種子各 2100 s（11.5–11.9 萬步）；三種子階段 0 皆未學會（0 %），兩次升級皆為強制；標準評估集成功全程 0 %。
- 測試集 200 組：RL **0.0 ± 0.0 %**（0/600，Wilson [0, 0.6] %）、碰撞 25.5 ± 5.7 %；單一矮牆分佈 0.3 ± 0.3 %、1 個任意 0 %（via-point 100 %／96 %）。
  對同預算第一輪：放置率 −6.5 pp（p = 0.039），課程反而減少了標準分佈的訓練量。
- T206b 最終結論：四輪最佳為第二輪 SAC＋示範 5.5 ± 2.3 %（Wilson [3.9, 7.6] %），vs T110 規劃＋FSM 99.0 %；最終模型 `models/T206_best.txt` = sac_obst_demo_s2（門檻 0.05，回歸測試已啟用）。
- 測試：新增 `test_curriculum_stages_change_obstacle_distribution`、`test_train_curriculum_switch_and_resume`，擴充 compare 測試；全套 330 passed（402 s）、`ruff check` 通過。
- 報告：docs/test-reports/2026-12-02_T206b.md（四輪總結）；動畫 docs/media/2026-12-02_T206b_r4.gif/.mp4（RL 課程 s2 vs 規劃基準，seed 1000，RL 失敗）；資料 docs/test-reports/data/2026-12-02_T206b_r4*.json。
- Repo：新增 3 個課程 best 模型 11.2 MB＋媒體 2.6 MB ≈ 13.8 MB（≤ 15 MB）；`_last.zip` 未提交。
- 下一步：T207 傳統 vs RL 比較報告（同一組 200 測試情境；T206b 結論已備）。

## 2026-12-02（台北 10:37 排程，開發執行）｜T207a 傳統規劃控制 vs RL：標稱條件統一指標比較（T207 拆為 a/b/c，T207a 完成 [x]）
- 新增 `sixaxis/compare.py`：五任務（reach/pick/place/randplace(DR)/obstplace）× 傳統基準與已訓練 RL 的統一回合量測——成功、碰撞、週期、精度、最大力矩使用率、
  逐 2 ms 子步能耗 ∫|τ·q̇|dt（`EnergyMeter`，另記 Σ|τ_i q̇_i| 與有號功）、每決策步運算時間；`paired_stats`（精確 McNemar、配對 t／Wilcoxon）。
  能耗以功–能定理驗證：W = 3.647 J vs ΔU+ΔT = 3.659 J（0.3 %）。
- 評估（`scripts/t207a_report.py`，19 組 × 200 情境＝3800 回合，4 行程 8.5 分鐘）：傳統成功率 100/100/100/100/99.0 %；RL 最佳 100/94.0/87.5/80.5/7.5 %，
  McNemar n01 全為 0（RL 沒有解出任何傳統失敗的情境）。兩者皆成功時 RL 週期為傳統的 0.37–0.75 倍；精度傳統 0.3–3 mm vs RL 9–14 mm；
  RL 力矩使用率高 1.2–3.1 倍（pick 以後每個 RL 模型整回合都觸及飽和 1.00，傳統 ≤ 0.63）；能耗 RL/傳統 0.83–1.25 無一致贏家；
  運算 RL ≈ 0.45 ms/步、FSM 0.02 ms/步、T110 規劃平均 13 ms/步但最壞單步 25 s。
- 重現：3799/3800 回合與原報告逐回合成敗一致（obstplace sac_obst_demo_s2 1 回合翻轉，8.0 → 7.5 %，推測執行環境浮點差）；
  T206a 能耗近似（每控制週期最後子步）平均低估 ≈ 9 %（p5 低估 34 %），之後一律用逐子步積分。
- 測試：新增 `tests/test_compare.py` 6 項；全套 336 passed（469 s）、`ruff check` 通過。
- 報告：docs/test-reports/2026-12-02_T207a.md；圖 docs/media/2026-12-02_T207a_{success,metrics,paired,curves}.png；動畫 docs/media/2026-12-02_T207a.mp4/.gif（3 任務 × 傳統/RL）；資料 data/2026-12-02_T207a.json。
- 環境備註：`pip install -r requirements.txt` 會從 PyPI 下載 CUDA 版 torch（數 GB、極慢），本次改為先排除 torch/pybullet 再以 CPU index 安裝 torch。
- 下一步：T207b 擾動與參數誤差穩健度（物件中途位移、觀測雜訊、負載質量、摩擦、伺服頻寬、控制延遲；同 200 情境，傳統 vs RL 成功率曲線）。

## 2026-12-02（台北 18:37 排程，驗證與整備執行）｜QA
- 全套測試：`ruff check` 通過；pytest **336 passed、0 skipped**（479.8 s，後半與重現腳本並行；T206 模型門檻首次啟用）。最慢 test_insertion::test_miss_then_spiral_search 38.1 s。
- 抽查重現（已抽查：2026-11-29_T205_final、2026-11-30_T206a、2026-12-01_T206b_r3、2026-12-02_T207a）：新增 `scripts/qa_t207a_repro.py`，
  重跑 T207a 的 pick／place／randplace × 傳統＋RL 10 組 × 200 回合，**2000/2000 回合成敗、週期、精度、力矩使用率、能耗逐位元一致**（3 行程 343 s）。
- 審查：T206b 第四輪 14 項 Welch p 值經 scipy 獨立驗算一致；T207a 能耗索引與 t_success 對齊已核對。
  修正 `compare.paired_stats`：配對差全相同且非零時 Wilcoxon 也回傳 NaN → 改為有非零差即計算（t 檢定照舊），擴充回歸測試；T207a 既有數值不受影響。
  T207a 報告「每個 RL 模型整回合最大值達 1.00」補註飽和回合比例僅 0.5–16 %（1–32／200）、平均 0.39–0.59。
  注意事項（不列 F 項）：T207a McNemar n01 = 0 在傳統 100 % 的四任務為必然，T207c 結論表引用時需說明；T206b 第四輪 p = 0.039 未做多重比較校正。
- Repo：.git 348 MB、models 94 MB、docs/media 174 MB；今日新增二進位 13.9 MB（02:37）／3.0 MB（10:37），皆 ≤ 15 MB。
- 報告：docs/qa/2026-12-02.md。
- 下一步：T207b 擾動與參數誤差穩健度（物件中途位移、觀測雜訊、負載質量、摩擦、伺服頻寬、控制延遲；同 200 情境，傳統 vs RL 成功率曲線）。

## 2026-12-03（台北 02:37 排程，開發執行）｜T207b 擾動與參數誤差穩健度（完成 [x]；T207 仍 [~]，剩 T207c）
- 新增 `sixaxis/robust.py`：`Perturbation`（push 物件中途瞬移／obs_noise 物件位置觀測雜訊（`_NoisyView` 讓腳本 FSM 與 RL 看到同一份雜訊）／mass／friction／wn／delay），
  標稱不安裝 hook、擾動亂數 `default_rng([seed, 207])` 不動 env.np_random；`PickEnv.cmd_delay`（關節設定點 FIFO 延遲，預設 0 逐位元不變）；`mu_min`、`velocity_step_error`。
- 評估 `scripts/t207b_report.py`：place（腳本 vs T204 最佳 s1）＋randplace 標稱（腳本 vs DR s0–s2、無 DR s0–s2）× 19 條件 × 200 情境＝34 200 回合（4 行程 5 684 s）。
  標稱與 T207a 逐回合 200/200 一致、randplace 標稱與 T205 最終無 DR 測試逐模型相同。
- 結果：傳統在位移 8 cm／ω_n 5 rad/s／延遲 100 ms 下 98.5–100 %；RL 延遲 100 ms 保留 43–60 %、ω_n 5 保留 67–69 %、μ 0.04 保留 38–59 %、4 kg 保留 38–61 %。
  摩擦 50 % 邊界：腳本 μ ≈ 0.030（Coulomb μ_min = 0.0245）、RL 0.044–0.072；未建模 4 kg 負載使腳本卡在 LOWER，腕關節偏差 e_q = M̂⁻¹τ_ext/ω_n² 預測 0.239／0.196 vs 實測 0.245／0.195 rad。
  唯一 RL 勝出：place σ = 20 mm 雜訊 33.5 % vs 未濾波 FSM 5.0 %（McNemar p = 4e-13）；有低通的 T205 FSM 62.5 % 仍勝 RL。DR vs 無 DR 19 條件 Welch 皆 p ≥ 0.06。
- 測試：新增 `tests/test_robust.py` 7 項（標稱逐位元、延遲 FIFO、位移只一次且情境不變、雜訊兩策略一致且可重現、參數套用、摩擦門檻、步階誤差公式）；全套 **343 passed**（575 s）、`ruff check` 通過。
- 報告：docs/test-reports/2026-12-03_T207b.md；圖 docs/media/2026-12-03_T207b_{curves,metrics,joint_curves}.png；動畫 2026-12-03_T207b.mp4/.gif；資料 data/2026-12-03_T207b.json（緊湊 JSON 5.3 MB）。
- Repo：新增媒體 ≈ 2.5 MB＋JSON 5.3 MB（皆 ≤ 15 MB）。注意：評估 95 分鐘超出單次建議預算，之後類似掃描應降方法數或拆子項。
- 下一步：T207c 成本與結論（開發/訓練成本、運算成本、Phase 2 製程無 RL 對應說明、「何時用哪一種」結論表與 T207 總報告）。

## 2026-12-03（台北 10:37 排程，開發執行）｜T207c 傳統 vs RL：開發成本、運算成本與結論（完成 [x]；T207 完成 [x]）
- 新增 `sixaxis/cost.py`：方法專屬邏輯行數（tokenize＋ast，排除註解與 docstring）、`training_ledger`（30 個 `models/*_log.json` 的步數、單核牆鐘＋示範收集、首次達 50/90 %）、
  `dev_sessions`（PROGRESS 開發筆數）、`policy_footprint`（SB3 zip 參數量／乘加數）、`effective_throughput`、`break_even_success`（p* = R·T_f/(1 − R·t + R·T_f)）、`hybrid_throughput`。
- 結果：RL 合計 24.5 核·時（採用模型 12.1）、740 萬步、14 次開發執行；傳統 0 算力、T101–T112 每項 1 次。方法專屬 SLOC 傳統 17–63（obstplace 含 T110 588）vs RL 353–523，
  有示範的 RL 本身需要腳本策略。運算重測 20 情境：RL 0.41–0.45 ms/步、FSM 0.015–0.022 ms、T110 規劃平均 8.5 ms 但最壞 12.1 s（佔回合牆鐘 75 %），成敗與 T207a 20/20 一致。
  有效產能（失敗計整回合）：最佳 RL 為傳統的 2.10/1.53/1.62/1.13/0.04 倍；損益平衡成功率 76–86 %；RL 主＋傳統退路 1.09–1.49 倍（逾時偵測）到 1.65–2.09 倍（理想偵測），需 T208b/c 的偵測與恢復。
  Phase 2 T103–T112 無 RL 對應說明表；T207a/b/c「何時用哪一種」結論表：傳統為主幹、RL 為可選快速路徑＋失敗偵測退路。
- 測試：新增 `tests/test_cost.py` 9 項（SLOC 定義、成本帳彙總、PROGRESS 解析不把 T206a 當 T206、產能與損益平衡解析一致、混合策略、actor 參數量對 torch 計數）；全套 352 passed、`ruff check` 通過。
- 報告：docs/test-reports/2026-12-03_T207c.md；圖 docs/media/2026-12-03_T207c_{cost,throughput,curves}.png；動畫（學習曲線隨訓練時間展開）2026-12-03_T207c.mp4/.gif；資料 data/2026-12-03_T207c.json。
- Repo：新增媒體與資料 ≈ 0.8 MB（≤ 15 MB），無新模型。
- 下一步：T208a 任務層狀態機／行為樹（由場景觀測決定任務順序，調用既有技能 pick/place/sort/tend）。

## 2026-12-03（台北 18:37 排程，驗證與整備執行）｜QA
- 全套測試：`ruff check` 通過；pytest **352 passed、0 skipped**（598.6 s，中後段與重現腳本並行）。最慢 test_insertion::test_miss_then_spiral_search 54.3 s。
- 抽查重現（已抽查：2026-11-29_T205_final、2026-11-30_T206a、2026-12-01_T206b_r3、2026-12-02_T207a、2026-12-03_T207b、2026-12-03_T207c）：
  新增 `scripts/qa_t207b_repro.py`，重跑 T207b 5 方法 × 6 因子最極端水準 × 200 情境＝6000 回合（4 行程 904 s），**成敗／碰撞／位移／週期全部一致**，
  精度／力矩使用率／能耗在報告 JSON 的 5 位有效數字下全部一致（最大相對差 4.9e-5）。T207c 完整重跑：非計時欄位逐位元一致，計時因並行負載約慢 2 倍（只有平均可比，屬預期）。
- 審查：損益平衡公式、μ_min、e_peak 推導核對無誤；測試為性質測試。修正 2 項措辭（數值不變）：
  「低通 T205 FSM 62.5 % 仍勝 RL」實為高於群組平均，與 DR s1／s2（63.5／63.0 %）配對 McNemar p = 0.92／1.0 打平 → T207b 摘要／§5.3／結論 3 與 T207c 結論表補註；
  T207c 結論表「McNemar n01 = 0」補註傳統 100 % 時為必然。不新增 Fxxx。
- Repo：.git 352 MB、models 94 MB、docs/media 177 MB；今日新增 7.8 MB（02:37，含 5.3 MB JSON）／0.8 MB（10:37），皆 ≤ 15 MB。
- 報告：docs/qa/2026-12-03.md。
- 下一步：T208a 任務層狀態機／行為樹（由場景觀測決定任務順序，調用既有技能 pick/place/sort/tend）。全套 pytest 已近 10 分鐘，可考慮在 RL 空檔插入 T401 測試分層。

## 2026-12-04（台北 02:37 排程，開發執行）｜T208a 任務層狀態機／行為樹（完成 [x]）
- 新增 `sixaxis/bt.py`：反應式（無記憶）行為樹 Sequence/Fallback/Condition/Action/Inverter（Colledanchise & Ögren 2018），`Action(progress=True)` 技能成功回 RUNNING
  （動作完成 ≠ 任務完成）、`run_tree`、`Tracer` 決策軌跡。
- 新增 `sixaxis/taskcell.py`：`TaskCell(TendCell)` 整合工作站＝T112 加工機/料盤/輸送帶＋T111 取料區散置物件與俯視相機＋移位料箱 `BINS`（原位置與機殼重疊）；
  觀測＝PLC 信號（EMPTY/STARTING/BUSY/DONE＋剩餘時間 t_rem）＋料盤垂直光束存在感測器＋相機；技能 load（料盤優先，否則取料區紅方塊）/unload→輸送帶/sort→料箱/refill→料盤空格/wait；
  派工判據 T̂ = Σ PTP 最短時間＋C_kind（指數平滑線上校正）≤ t_rem，`bt` 另加前瞻 W > K（剩餘側工作 > 剩餘加工窗時照做）；基準 `bt_strict`/`greedy`/`tend_first`/`sort_first`。
- 評估 `scripts/t208a_report.py`：5 策略 × T_m 15/30 s × seed 1–10＝100 回合（4 行程 1586 s；seed 0 只做時間先驗校正）。
  行為樹 20/20 完成 7 件混合工作；完工時間 bt 111.9 ± 1.8／150.5 ± 0.2 s vs 固定順序 144.7／189.6 s（−32.8／−39.2 s，10/10 情境較快）；
  距下界 max(手臂工作, 機台鏈) 7.0／0.6 %；bt 比 greedy 快 2.9／2.6 s、T_m 15 比 bt_strict 快 4.0 s（T_m 30 前瞻未觸發，兩者逐回合相同）。
  分類時間估計誤差中位 0.14 s（p95 0.28 s）；補料先驗誤取平滑值而一致高估 1.76 s（從未處於判據邊界，不影響決策，已記於報告）。
- 修正：固定腳本最初選第一個偵測物件，seed 9 被擋住物件抓取失敗 → 改為與 T111 相同只挑可抓者，重跑受影響 4 回合（JSON 記 rerun_note）。
- 測試：新增 `tests/test_taskcell.py` 18 項（BT 語意、反應式搶先、12 例決策表（替身工作站，含 W/K 前瞻邊界）、時間模型 EMA、料箱幾何不重疊、物理實跑：加工中分類重疊且機台等待 < 1 s）；全套 **370 passed**（431 s）、`ruff check` 通過。
- 報告：docs/test-reports/2026-12-04_T208a.md；圖 docs/media/2026-12-04_T208a_{metrics,gantt,estimate,joint_curves,key_*}.png；動畫 2026-12-04_T208a.mp4/.gif；資料 data/2026-12-04_T208a{,_summary,_demo}.json。
- 下一步：T208b 失敗偵測（抓取失敗、物件滑落、位置偏移、碰撞、力矩飽和偵測器，量測誤報率／漏報率）。

## 2026-12-04（台北 10:37 排程，開發執行）｜T208b 失敗偵測（完成 [x]）
- 新增 `sixaxis/detect.py`：只讀感測器的線上偵測器 `FailureMonitor`（包住 `apply_torques` 逐子步）——grasp（閉合 0.25 s 後指開口 < 45 mm）、
  slip（開口再縮 3 mm，或負載消失：觀測器末端力 vs 負載動態模型 −m(g + a_z) 失配 > ½ m g 持續 50 ms）、collision（廣義動量觀測器 ṙ = K_O(τ_ext − r)，
  De Luca & Mattone 2003，扣除已知負載，門檻由校正種子 0–99 取 1.5·max + 0.3 N·m）、offset（回合末俯視深度相機量頂面中心）、saturation（電流限制旗標去彈跳 20 ms）；
  感測雜訊模型、`GroundTruth` 模擬真值、`Fault` 故障注入（perception 偏差／夾持力下降／碰移／未建模障礙物／力矩降額，亂數 [seed, 208] 不動 env.np_random）。
- 評估 `scripts/t208b_report.py`＋`t208b_analyse.py`：T204 取放 × 腳本 FSM／RL SAC＋示範 × 6 條件 × 種子 1000–1199＝2400 回合（4 行程 1027 s）。
  grasp 漏報 0.9 %／誤報 0.8 %、collision 1.0／2.6 %（延遲中位 2 ms）、offset 1.3／2.6 %、saturation 8.8／5.4 %、slip 42.8／3.4 %（腳本致失敗滑落 122/125 偵測；RL 只 32/80，且 117 次漏報中 69 次為良性指間位移）。
  任務失敗判據（grasp/slip/offset＋回合末仍閉爪）漏報 1.3 %、誤報 4.7 %（標稱成功回合誤報 腳本 0/200、RL 1/175）；「五類任一」對 RL 標稱 100 % 誤報——RL 閉合時把物件壓向台面（校正 98/100 回合 > 10 N），屬真實外力。
  理論：觀測器越過一半延遲 28.0 ms vs ln2/K_O = 27.7 ms；夾持力下降滑落 335/370 與 Coulomb F_min = 1.23 N 一致（例外對應抬升加速度 ≤ 2.3 m/s²）；視覺 σ_v = 1.30 mm 的 Rice 模型，誤判全在容差 ±2 mm 內。
- 過程修正：真值「壓台面」需持續 10 ms（指墊撞上物件瞬間有單一子步 30–40 N 接觸尖峰）；負載法原為碰撞報警後整回合停用，使 RL 全程失效 → 改為殘差過門檻後 0.2 s 內停用並全部重跑；
  滑落以改摩擦注入無效（PyBullet 既有接觸點保留建立時摩擦係數）→ 改為夾持力下降；評估行程內 torque 設單執行緒（4 行程超額訂閱使第一次跑慢 1.8 倍）。
- 測試：新增 `tests/test_detect.py` 11 項（延遲公式、Rice 機率對 Monte Carlo、門檻校正、觀測器階躍收斂與延遲、標稱無報警＋相機 < 3 mm、故障不改情境且可重現、
  Coulomb 滑落邊界兩側、感知偏差夾空、障礙物碰撞延遲）；全套 **381 passed**（407 s）、`ruff check` 通過。
- 報告：docs/test-reports/2026-12-04_T208b.md；圖 docs/media/2026-12-04_T208b_{rates,roc,theory,delay,joint_curves,start,mid,end}.png；動畫 2026-12-04_T208b.mp4/.gif；資料 data/2026-12-04_T208b{,_summary}.json（新增 ≈ 7.3 MB）。
- 下一步：依相依，T208c 需 T301 → 先做 T301 故障注入測試平台（把 `detect.Fault` 與 T207b `Perturbation` 擴充為共用平台：中途移動、夾持滑脫、雜訊突增、20–60 ms 延遲、力矩上限 −30 %、夾爪故障）。

## 2026-12-04（台北 18:37 排程，驗證與整備執行）｜QA
- 全套測試：`ruff check` 通過；pytest **381 passed、0 skipped**（572.0 s，前段與重現並行）。最慢 test_insertion::test_miss_then_spiral_search 42.4 s。
- 抽查重現（已抽查：2026-11-29_T205_final、2026-11-30_T206a、2026-12-01_T206b_r3、2026-12-02_T207a、2026-12-03_T207b、2026-12-03_T207c、2026-12-04_T208a、2026-12-04_T208b）：
  新增 `scripts/qa_t208_repro.py`：T208b 2 策略 × 6 條件 × 種子 1000–1024＝300 回合，真值/報警/成功 300/300 一致、連續量逐位元相同；
  T208a bt/greedy/tend_first × T_m 15 × seed 1–2：完工時間與決策序列逐位元相同（3 行程 377 s）。
- 審查：T208b offset 誤報 48 次中 38 次（真誤差 45–435 mm、回合皆失敗）是 `GroundTruth.final` 把「張爪但物件貼指」算成在手中的真值定義缺口，
  純視覺誤報 ≈ 0.5 %；「視覺誤判全在 ±2 mm 帶內」只對排除相機誤差 ≥ 20 mm 的子集成立 → 報告 §5.5/§5.6/§5.7/結論 1 補註，ROADMAP T208c 註記真值修正。量測值不變，不新增 Fxxx。
- 環境：系統 setuptools（Debian 68.1.2）編譯 pybullet 失敗，需 `pip install --ignore-installed "setuptools<70" wheel`。
- Repo：.git 361 MB、models 94 MB、docs/media 185 MB；今日新增 5.6 MB（02:37）／7.8 MB（10:37），皆 ≤ 15 MB。
- 報告：docs/qa/2026-12-04.md。
- 下一步：T301 故障注入測試平台（T208c 相依）。

## 2026-12-05（台北 02:37 排程，開發執行）｜T301 故障注入測試平台（完成 [x]）
- 新增 `sixaxis/faults.py`：`FaultSpec(kind, level, trigger, t_on, duration, mode)`＋`FaultInjector(env, specs)`（實例屬性 hook、`close()` 還原、無故障不安裝），
  六類可組合故障 move（最後下降段物件位移）/slip（夾持力降為 F_low）/noise（物件位置雜訊突增窗，`wrap_policy`）/delay（`cmd_delay` 20–60 ms）/torque（τ_max 降額）/
  gripper（no_close/no_open/drop）；觸發 reset/time/approach/lifted/close_cmd/open_cmd/released；第 i 個故障亂數 [seed, 301, i] 不動 env.np_random；`catalogue()` 9 命名情境；
  理論 `slip_force_min`、`ramp_lag`、`derate_margin`。
- 評估 `scripts/t301_report.py`＋`t301_analyse.py`：9 情境 × 腳本 FSM／RL（sac_place_demo_s1）× 種子 1000–1199＝3600 回合（367 s）。
  腳本：標稱/move/delay/torque/no_open 100 %、noise 91.5 %、slip/no_close/drop **0 %**（無抓取確認與重抓）；RL：標稱 87.5 %、move 83.5、noise 88.5、delay 84.5、torque 87.0、
  no_open 78.5、no_close **34.0 %**（會重試）、slip 5.5、drop 4.5 %。重現性 180/180 逐位元相同、情境 180/180 不變。
  理論：滑脫轉折 1.2–1.3 N vs Coulomb F_min = 1.226 N；延遲斜坡落後 4.46/9.49/14.56 mrad，扣無延遲基準後與 q̇_d T_d 差 < 0.2 %；降額 30 % 在輕負載下裕度 18.9 N·m（不構成有效故障）。
- 發現：no_open 腳本 200/200 「成功」實為夾著物件退離到 ≈ 85 mm 才鬆開落下（PlaceEnv 判據不罰落下）→ 隱性失敗，交 T208c 偵測處理。
- 修正（開發中）：approach 觸發原沿用 T207b（< 10 cm），home 姿態第一步即成立 → 收窄為最後下降段（< 3 cm、頂面上 1–5 cm）。
- 測試：新增 `tests/test_faults.py` 19 項（規格驗證、理論函式、無故障/還原逐位元、8 情境重現且情境不變、層級抽樣對應亂數流、move 位移量、Coulomb 滑脫邊界兩側、
  雜訊窗統計、延遲斜坡落後 vs q̇_d T_d、降額時窗與還原、夾爪三模式、組合故障）；全套 **400 passed**（486 s）、`ruff check` 通過。
- 報告：docs/test-reports/2026-12-05_T301.md；圖 docs/media/2026-12-05_T301_{matrix,theory,joint_curves,slip_views,start,mid,end}.png；動畫 2026-12-05_T301.mp4/.gif；資料 data/2026-12-05_T301{,_summary}.json（新增 ≈ 6.1 MB）。
- 環境：sb3 會從 PyPI 拉 CUDA 版 torch（數 GB），須先 `pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu` 再裝其他套件。
- 下一步：T208c 恢復策略（以 T301 注入 slip/no_close/drop/move 等，T208b 偵測 → 重抓／重新規劃／腳本退路，量化恢復率；並修正 `GroundTruth.final` 在手中定義）。

## 2026-12-05（台北 10:37 排程，開發執行）｜T208c 恢復策略（完成 [x]）
- 新增 `sixaxis/recovery.py`：
  - `RecoveryPlacePolicy`：T204 腳本 FSM 超集，`recover=False` 與標稱時與 `ScriptedPlacePolicy` 關節軌跡逐位元相同。
    偵測：指開口 grasp_miss/no_close/slip/drop/no_open、手–物視覺一致性、追蹤誤差碰撞 e_col = 0.05 rad（標稱峰值 Δq̇/(e ω_n) ≈ 26.8 mrad）＋4 s 看門狗、退離後放置驗證。
    恢復：重抓、停止（q_ref 重設）→ 退離 4 cm → 搬運/接近高度 +6 cm 的 via-point 重新規劃、等待張開（≤ 4 s）、重放。
    超過上限則升級（安全停止；持握中原地保持夾持，否則張爪上升）。
  - `FallbackPolicy`：RL 主策略＋同一組偵測＋逾時 T_rl = 7 s → 腳本 FSM 無擾接手（續搬／原地等張開／重抓）。
  - `run_recovery_episode`（T301 注入、320 步 = 16 s）、`scenarios()`。
  - 理論函式：`close_fails`（no_close 窗模型）、`raises_needed`（k* = ⌈(h + c − z_b0)/Δh⌉）、`impact_speed`。
- T301 `faults.py` 新增 kind `obstacle`（起點–目標中點未建模方塊，reset/close 時移除）；`detect.GroundTruth.final` 在手中改以夾爪指令為準（QA 2026-12-04 建議）。
- 評估 `scripts/t208c_report.py`＋`t208c_analyse.py`：10 情境 × 4 方法（腳本/腳本＋恢復/RL/RL＋退路）× 種子 1000–1199 = 8000 回合（4 行程 1327 s）＋D/h 掃描。
  - 腳本：暫態 7 情境 45.9 % → **97.9 %**（1370/1400）；永久 slip/drop **400/400 升級**；靜默失敗 1158 → 7。
  - RL：暫態 60.6 % → **91.4 %**、標稱 87.5 → 95.0 %（McNemar 皆顯著）；永久 375/400 升級。
  - 障礙物：腳本＋恢復 88.5 % vs 86.0 %（n.s.），但 0 靜默失敗（23 升級）vs 28。
  - 時間代價中位：重抓 1.3–2.5 s、重放 3.6 s、重新規劃 1.0 s。
  - 理論：no_close 閉合成敗 937/937 與窗模型一致（T_chk 0.25 s、t_cl 6 ms 實測）；D ≤ 3.5 s 全部恢復（失敗閉合 1/2/3 次與模型一致）；
    抬高次數 k*（c = 5 mm）7/7 高度與眾數相符；F_low 0.5 < F_min 1.226 N 預測不可恢復 → 200/200 升級；腳本 no_open 鬆放 71.6 mm（1.19 m/s）→ 恢復版 0 次。
- 過程修正（已重跑）：
  - 接手/碰撞反應時重設 q_ref（RL 壓台面使 q_ref 偏離 0.77 rad 造成連串誤碰撞）；
  - 升級時持握中不放掉物件；
  - RL no_open 接手改為原地等待（第一輪 148 回合把物件帶起才落下，最高 0.51 m）→ `--rerun rl_fb` 重跑 2000 回合；
  - e_col 0.03 → 0.05 rad。
- 限制：slip_tr 腳本＋恢復 7 次靜默失敗（D = 1.22–1.30 s，重抓與故障結束重疊，偏移量測錯 → lower 段反覆判碰撞）；
  位置誤差法碰撞接觸力 62 N 中位（高障礙物 240–270 N），實機需動量觀測器；物件緊鄰障礙物需夾爪轉向，只能升級。
- 測試：新增 `tests/test_recovery.py` 11 項（理論、障礙物故障清理且情境不變、標稱逐位元同 T204、no_close 窗模型、永久滑落升級、no_open 等待、
  抬高次數、碰移重放、逾時退路、升級保持夾持、退路 no_open 原地等待）；全套 **411 passed**、`ruff check` 通過。
- 報告：docs/test-reports/2026-12-05_T208c.md；圖 docs/media/2026-12-05_T208c_{rates,outcomes,theory,overhead,joint_curves,collision_views,start,mid,end}.png；
  動畫 2026-12-05_T208c.mp4/.gif；資料 data/2026-12-05_T208c{,_summary}.json（新增 ≈ 9.6 MB）。
- 下一步：T208d 主動判斷整合示範與報告（T208a 行為樹＋T208b 偵測＋T208c 恢復＋T301 故障）。

## 2026-12-05（台北 18:37 排程，驗證與整備執行）｜QA
- 全套測試：`ruff check` 通過；pytest **411 passed、0 skipped**（655.4 s，與重現並行）。最慢 test_insertion::test_miss_then_spiral_search 50.5 s。
- 抽查重現（已抽查：2026-11-29_T205_final、2026-11-30_T206a、2026-12-01_T206b_r3、2026-12-02_T207a、2026-12-03_T207b、2026-12-03_T207c、2026-12-04_T208a、2026-12-04_T208b、2026-12-05_T301、2026-12-05_T208c）：
  新增 `scripts/qa_t3_repro.py`：T301 2 策略 × 9 情境 × 種子 1000–1019＝360 回合、T208c 4 方法 × 10 情境 × 種子 1000–1019＝800 回合，離散結果與事件序列全部一致、連續量逐位元相同（3 行程 871 s）。
  保留種子 2000–2049（報告未用）× 7 暫態情境：腳本＋恢復 98.6 %（345/350、0 靜默）、RL＋退路 92.9 %，區間與報告重疊 → 恢復率非對測試種子調參。
- 審查：T208c 40 格成功率／升級／靜默與合計由 JSON 重算一致；補註「成功與升級不互斥」（RL＋退路 5 回合）與保留種子結果於報告 §5.1。不新增 Fxxx。
  建議之後門檻在校正種子決定；T208d 若引用 T208b 誤報率需以新 GroundTruth 重算。
- Repo：.git 369 MB、models 94 MB、docs/media 192 MB；今日新增二進位 4.5 MB（02:37）／2.7 MB（10:37），皆 ≤ 15 MB。
- 報告：docs/qa/2026-12-05.md。
- 下一步：T208d 主動判斷整合示範與報告。

## 2026-12-06（台北 02:37 排程，開發執行）｜T208d 主動判斷整合示範與報告（完成 [x]；T208 完成）
- 新增 `sixaxis/guard.py`：`GuardCell(TaskCell)`。`guard=False` 時即 T208a 原樣，標稱與 T208a 逐位元相同。
  - 偵測（技能內、只讀感測器）：
    - 指編碼器＋驅動器出力：區分驅動器 no_close（出力 ≈ 1e-6 N）與機構被擋（電流飽和 40 N）；
    - 持握中每 5 ms 失手偵測（|s − s_hold| > 4 mm）；
    - 張開確認。
  - 恢復：
    - 重閉（≤ 6 次）；
    - 原地等張開（≤ 4 s）；
    - 失手後依夾取來源再定位：取料區＝相機計數、料盤＝存在感測器、機台＝再夾緊＋T112 鉗口窗/座面檢知 → 恢復「待下料」。
  - 升級分支：
    - `gripper_ok` 夾爪故障安全停止；
    - 完工前相機盤點；
    - `do_escalate` 無可行動作安全網；
    - 物件／機台 BLOCKED 升級，其餘工作照做。
  - `CellFaultInjector`：工作站版 T301 故障 no_close 暫態/永久、抬升掉落、no_open、取料前推移。
    觸發序號分層 nth = (seed − 1) mod N + 1，亂數 [seed, 301, i]。
  - 理論函式 `reclose_needed`、`open_wait`。
- 評估 `scripts/t208d_report.py`＋`t208d_analyse.py`＋`t208d_media.py`：6 情境 × {T208a, 整合} × seed 1–11＝132 回合（4 行程 1995 s；整合重跑 961 s）。
  - 暫態 4 情境 44 回合：成功 50.0 % → **88.6 %**（McNemar 17/0，p = 1.5e-5）；靜默失敗 16 → **0**；無診斷停機 6 → 0；正確物件 88.0 → 98.1 %。
  - 永久 no_close：T208a 11/11 停機無診斷（9 回合空轉到 300 s 上限）；整合 11/11 於故障後 4.2 s 帶診斷停止。
  - 偵測 55/55，掉落延遲 3–7 ms，誤報 0（標稱 121 閉合/121 張開）。
  - 理論相符：no_close 重試 11/11、no_open 等待 11/11。
  - 恢復代價中位 +0.3–2.7 s（標稱 111.6 s）。
  - T208a 原樣的靜默失敗來源：
    - 下料掉回虎鉗卻空爪「放到輸送帶」；
    - 放不開時帶走物件；
    - 被推倒物件被視為「已完成」。
  - 示範（同回合 4 故障）：整合 7/7、113.3 s；T208a 3/7 靜默。
- 開發中發現與修正：
  - **T112 `Machine._door_move` 門已全開再開門會清掉 door_open**，導致進門互鎖等待 30 s，已修正並加回歸測試；T208a 標稱 10/10 逐位元重現。
  - `GuardCell.faults` 與 `TendCell.faults` 撞名，改為 `inject`。
  - 第一輪掃描後新增三項，皆為通用規則，全部 66 個整合回合重跑：完工前盤點、無可行動作安全網、被擋 vs 驅動器故障。
  - no_close 模型 t_cl 50 → 6 ms：取 T208c 實測值；50 ms 時 10/11 相符，6–20 ms 時 11/11。
- 限制：
  - 開發與評估同用 seed 1–11（建議 QA 用 12–22 驗證）；
  - 每格 n = 11；
  - 倒下物件只能升級；
  - 再夾緊成功 3/4，失敗例為零件彈出虎鉗。
- 測試：新增 `tests/test_guard.py` 14 項。內容：
  - 規格與分層序號、理論函式；
  - T112 開門回歸；
  - 標稱逐位元同 T208a；
  - no_close 重試次數＝模型、永久升級且只停一次；
  - 料盤掉落 15 ms 內偵測並重抓；
  - 機台掉落再夾緊/重新下料，以及失敗時 BLOCKED 升級；
  - no_open 等待＝模型；
  - 推移重現；
  - 完工前盤點抓到倒下物件；
  - 閉合失敗三分類。
  全套 **425 passed**（578 s）、`ruff check` 通過。
- 報告：docs/test-reports/2026-12-06_T208d.md（含 T208 a–d 總結表）。
- 媒體：docs/media/2026-12-06_T208d.mp4/.gif，及 `_{outcomes,overhead,theory,joint_curves,final_compare,key_*}.png`。
- 資料：data/2026-12-06_T208d{,_summary,_demo}.json。新增檔案合計 ≈ 7.2 MB。
- 下一步：Phase 4。T302 感知閉環（相依 T205）為第一個相依皆完成的 `[ ]` 項；T304 高階任務指令現已解鎖。

## 2026-12-06（台北 08:38 排程，開發執行）｜T302a 感知閉環：相機估測取代觀測真值（T302 拆為 a/b；T302a 完成 [x]）
- 新增 `sixaxis/perception.py`：
  - `TableCamera`：RL 工作台 RGB-D 相機，192 px，overhead（T111 式）與 oblique（遠端斜視 36°）兩種架設。
    - 深度雜訊：Kinect 類軸向 σ_z(r) = 0.0012 + 0.0019 (r − 0.4)²（Nguyen 2012）。
    - 偵測：機器人自我遮罩（分割緩衝等效渲染 URDF）、頂面最小外接矩形＋百分位延伸、partial 遮擋旗標。
  - `ObjectEstimator`：
    - 10 Hz 取像、延遲 50 ms；
    - look-then-move，`prelook` 在工件到位時預拍（暫移基座，逐位元不影響模擬）；
    - 被擋時保持估測；
    - 持握中以指編碼器判定，改用 TCP 運動學手上追蹤（齒輪連動中線、指墊貼平 yaw）。
  - `VirtualCamera`：不渲染的理想相機＋每回合標定偏差，走同一估測器。
  - `PerceptionHook`：重建 T205 42 維觀測，模式 camera/clean/bias/yawbias；clean 與 `obs_noise=False` 逐位元相同。
  - 理論函式：`sigma_z`、`quantization_model`（中心 σ ≤ s/√24）、`capture_halfwidth` (80 − w)/2、`bias_place_error`（放置誤差 = 指墊寬度方向偏差分量）。
- 新發現：TinyRenderer 像素 (u, v) 取樣於 NDC (2u/n − 1, 1 − 2(v+1)/n)。
  用像素中心反投影有半像素系統偏差：本項 256 px 時 ≈ (1.0, −1.0) mm。T111 `OverheadCamera` 也用中心慣例，偏差約 0.3–0.5 mm/軸，未改動 T111，已記入報告與 CLAUDE.md。
- 評估 `scripts/t302_report.py`：200 情境（種子 1000–1199，T205 DR 環境）× 10 條件 × 腳本／DR s0–s2／無 DR s0–s2＝9200 回合＋靜態精度 6 組 × 200（4 行程 2395 s）。
  - 首次執行時 4 行程 × BLAS 多執行緒超額訂閱，慢約 3 倍；已在腳本內設 `OMP_NUM_THREADS=1`。
  - 腳本 FSM：
    - 相機預拍、斜視皆 200/200；
    - 手臂在 home 擋住第一眼 87.5 %（25 敗全部來自第一眼 partial/看不到）；
    - 固定偏差 5/10/20/30 mm → 100/100/88/18 %；
    - 放置誤差模型殘差中位 −0.42 mm；抓取容差模型偏保守，屬第一次下降的充分條件。
  - RL：
    - DR 76.3 ± 4.3 → 66.3 ± 6.3 %；無 DR 82.7 ± 1.8 → 68.8 ± 4.3 %；各模型 McNemar p ≤ 0.048。
    - 下降分解（DR）：
      - 拿掉訓練雜訊（clean）−4.3 點，合併 p = 0.017；
      - 估測器時序／手上追蹤（ideal）0；
      - 影像估測＋遮擋保持（cam）−5.7 點，合併 p = 0.004；
      - 第一眼被擋（cam_live）再 −12.3 點；
      - 斜視不預拍 64.7 %。
    - RL 每 1 mm 固定偏差約掉 1 點（0–10 mm）。
    - 相機實際靜態誤差每軸 σ ≈ 0.2 mm，但 RL 損失等效於約 5 mm 偏差：瓶頸是對觀測分布改變敏感，不是感知精度。
    - T205 的 i.i.d. 2 mm/2° 雜訊訓練未換到相機穩健度：DR vs 無 DR 在相機下 p = 0.60，下降幅度 p = 0.42。
  - 一致性：gt 條件與 T207a 逐回合 200/200 × 4 一致。
- 測試：新增 `tests/test_perception.py` 13 項（含參數化）：
  - 理論函式；
  - 兩種架設靜態精度＋無偏（防半像素回歸）；
  - project/deproject 互逆；
  - 深度雜訊；
  - 預拍逐位元；
  - 遮擋保持；
  - 延遲時序（瞬移後第 5 步才更新）；
  - clean 逐位元＋close 還原；
  - bias 固定偏差且情境不變；
  - 偏差下放置誤差 = 模型；
  - 相機＋腳本成功且手上追蹤 < 5 mm；
  - 腳本讀估測 z0。
  全套 **438 passed**（525 s，最慢 test_insertion::test_miss_then_spiral_search 33.7 s）、`ruff check` 通過。
- 報告：docs/test-reports/2026-12-06_T302a.md。
- 媒體：docs/media/2026-12-06_T302.mp4/.gif，及 `_{success,bias,bins,errors,camera_views,joint_curves,key1-3}.png`。
- 資料：data/2026-12-06_T302{,_summary,_media}.json。新增檔案合計 ≈ 11 MB（逐回合 JSON 7.3 MB，已壓縮至 6 位有效數字）。
- 下一步：T302b 感知誤差訓練補強。以估測器在迴路中的誤差模型（隨機偏差 0–10 mm＋遮擋保持＋10 Hz/50 ms）訓練 SAC 3 種子，以 T302a 的 cam 條件評估。

## 2026-12-06（台北 14:38 排程，開發執行）｜T302b 感知誤差訓練補強（第一輪；T302b 標 [~]）
- 依時段規則（00–15 時）為開發執行；今天第三次開發執行。
- 新增不渲染的估測器誤差模型 `ModelCamera`（`sixaxis/perception.py`），走 T302a 同一個 `ObjectEstimator`：
  - 每回合標定偏差 |b| ~ U(0, level)；
  - 每張影像隨機誤差 `CAM_ERR`，取 T302a 實測：位置 σ 0.25 mm、yaw σ 0.31°、L/w/h 偏差；
  - 射線遮擋：相機光心 → 物件頂面外擴 8 mm 的網格點，`rayTestBatch` 先打到機器人即 partial（`occlusion_grid`）。
- 其他新增：
  - `PerceptionHook(mode="model")`：無種子 reset 時沿用亂數串流，每回合重抽偏差。
  - 訓練環境 `PerceptRandPlaceEnv`（`gym.make("SixAxisPerceptPlace-v0")`），privileged=True 時觀測 = [估測 42 | 真值 42]（`true_obs`）。
  - `sixaxis/asym.py`：非對稱 actor-critic（Pinto 2018），actor 看估測、critic 看真值；`from_standard` 由 T205 模型完整複製權重，`to_standard` 匯出。
  - `rltrain.train` 新增：
    - `init_from`：微調、num_timesteps 歸零；
    - `warmup_steps`：起點策略預熱回放緩衝；
    - `asym`；
    - task `perceptplace`。
  - 修正：hparams 覆寫在 `SAC.load` 之後不生效，改為 load 時傳入。
  - `cost.training_ledger` 也列出 FINAL 以外的任務，否則新 log 未歸類，`test_cost` 失敗。
- 誤差模型保真度（`scripts/t302b_report.py --fidelity`，270 s）：
  - 遮擋判定與渲染偵測器一致 99.5 %（9530 張，漏判 46、誤判 0）。
  - T205 DR s0–s2 在 model0 下 65.8 ± 6.3 %，渲染相機 66.3 ± 6.3 %：合併 McNemar 57:54，p = 0.85；各模型 p = 0.64–0.69。腳本 200/200。
  - 新發現：俯視相機第一張之後 98 % 影像看不到完整物件，估測幾乎全靠預拍＋手上追蹤。RL 推到物件時估測凍結，例 seed 1003 誤差 65 mm 不恢復。
  - 重現：150 個 cam 回合與 T302a 逐回合一致。
- 微調路線（負面結果，`scripts/t302b_finetune.py`、data/2026-12-06_T302b_finetune.json）：
  - 第一次嘗試（無預熱、lr 3e-4）：原環境對照組也由 76–86 % 崩到 22–54 %，問題在程序；已中止，log 見 `_attempt1.log`。
  - 預熱 2 萬轉移後，原環境 1 萬步 56 % vs 未預熱 22 %。
  - 改用未參與選模的評估集 7000–7049（T205 best 在 5000–5049 有 +4–6 點贏家詛咒）。
  - lr 1e-4：原環境穩定（66 → 70 %），感知環境仍降（70 → 42 %）；非對稱 critic 70 → 54 %、起點 s2 66 → 48 %。
  - 1 萬步時 70/100 vs 72/150，Fisher p = 7e-4（指示性）。
- 改為從頭訓練（`scripts/t302b_train.py`，T205 配方只換觀測來源，等預算對照＝T205 DR s0–s2）第一輪：4 組各 2100 s。
  - 約 10.1–10.4 萬步（47.5 步/s，誤差模型每步 +31 %）；最佳 6／18／8 %、非對稱 8 %。
  - T205 同步數為 14／22／22 %，同牆鐘為 30／46／48 %。
  - 第一輪不做 200 情境評估。
- 本次訓練運算：
  - 第一次嘗試 ≈ 15 分鐘 × 6 組；
  - pilot 3 次各 ≈ 7 分鐘（4 組）；
  - 正式第一輪 35 分鐘。
  正式訓練在 40 分鐘上限內，但含試驗後總訓練牆鐘 ≈ 64 分鐘，超過「約 40 分鐘」，記錄於此。
- 測試：
  - 新增 `tests/test_asym.py` 3 項；
  - `tests/test_perception.py` 新增 7 項：網格、無誤差 = 理想相機逐位元、遮擋 vs 渲染、雜訊統計、偏差抽樣、擋住時保持、gym.make；
  - `tests/test_rltrain.py` 新增 init_from 微調 1 項，saved-model 測試加 `_percept` 分支。
  - 全套 **449 passed**（700 s，最慢 test_insertion::test_miss_then_spiral_search 46.9 s）、`ruff check` 通過。
    第一次全套為 452 passed＋1 failed（test_cost），修正後通過；之後刪除第一輪 best 存檔，saved-model 參數化少 4 項。
- 報告：docs/test-reports/2026-12-06_T302b.md（第一輪）。
- 媒體：docs/media/2026-12-06_T302b.mp4/.gif，及 `_{finetune,fidelity,curves,joint_curves,key1-3}.png`。
- 模型：只提交 sac_percept_s0–s2 的 `_last.zip`（續訓用，10.5 MB）＋全部 `_log.json`；第一輪 best 與非對稱組存檔未提交。新增二進位 ≈ 12 MB。
- 下一步：T302b 第二輪。
  1. `PYTHONPATH=. python3 scripts/t302b_train.py --resume`（3 組 35 分鐘）；
  2. `scripts/t302b_report.py` 做 200 情境 gt／cam／model0／bias10 評估與 Welch／McNemar／落差檢定（old 組取自 T302a 與 fidelity JSON）；
  3. 完成 T302b 報告。

## 2026-12-06（台北 20:38 排程，驗證與整備執行）｜QA
- 全套測試：`ruff check` 通過；pytest **449 passed、0 failed**（756.8 s，與 3 行程重現並行）。最慢 test_insertion::test_miss_then_spiral_search 49.9 s。
  修正後受影響檔案 50 passed（含新增迴歸測試）→ 全套 450 項。
- 抽查重現：已抽查清單見 docs/qa/2026-12-06.md，本次新增 2026-12-06_T208d、2026-12-06_T302a。新增 `scripts/qa_t4_repro.py`（3 行程 3326 s）。
  - T208d 整合版 seed 1–3 × 6 情境 18 回合：與報告 JSON 逐位元相同。
  - T208d **保留 seed 12–22** × 6 情境 × 2 方法＝132 回合：
    - 暫態合計整合 **88.6 %**（39/44，與報告相同），T208a 56.8 %；
    - 靜默 13 → 0、停機 6 → 0；McNemar 14/0，p = 1.2e-4；
    - 永久 no_close 11/11 於 4.2 s 升級；重試／等待模型 11/11；
    - 推移的 4 次升級只由事後加入的完工前盤點抓到。
    → 三項事後修正可外推，不是對評估 seed 調參。
  - T302a 5 組 × 種子 1000–1024＝125 回合：成敗與取像數 125/125 一致，連續量差 ≤ 4.8e-6（JSON 6 位有效數字捨入）。
- 審查：T208d 主表、T302a 全表與檢定、T302b 保真度與訓練表皆由 JSON／log 重算一致。
  - **修正**：`rltrain.train(resume=True)` 在 `_best.zip` 不存在時沿用舊 best 門檻。T302b 第一輪未提交 best，若第二輪評估未超過門檻就不會產生 best 存檔。
    改為本輪重新追蹤，舊紀錄移到 `best_prev_missing`，並新增迴歸測試（修正前失敗）。
  - 補註：
    - T302b 遮擋一致率的基準率 98.4 %，κ = 0.87、特異度 155/155；
    - T302a clean→ideal 平均相同但 22 % 回合翻轉；
    - T208d 保留 seed 結果。
  - 不新增 Fxxx。
- Repo：.git 390 MB、models 104 MB、docs/media 204 MB。今日新增二進位 6.5／3.8／12.5 MB，皆 ≤ 15 MB。
  下次 T302b 收尾建議刪除 `_last.zip`、只提交 best，否則會超過 15 MB。
- 報告：docs/qa/2026-12-06.md。
- 下一步：T302b 第二輪。
  1. `PYTHONPATH=. python3 scripts/t302b_train.py --resume`（35 分鐘）；
  2. `scripts/t302b_report.py` 完整評估。

## 2026-12-07（台北 02:37 排程，開發執行）｜T302b 感知誤差訓練補強（最終）→ T302 完成
- 環境：新容器重新安裝依賴。pybullet 3.2.7 編譯兩次失敗：
  1. Debian wheel 0.42 搭配 dist-packages 的 setuptools；
  2. wheel 0.48 需較新的 setuptools。
  清理 /usr/local 混雜的 setuptools／wheel 後，以 setuptools 69.5.1＋wheel 0.45.1 成功（`pip wheel` 先建 wheel 再安裝）。torch 2.15 要求 setuptools ≥ 77，只是警告，不影響。
- 第二輪續訓 `scripts/t302b_train.py --resume`（3 組各 2100 s）：
  - 最佳 30／20／26 %（約 19.1–19.6 萬步）；第一輪 6／18／8 %，依 QA 修正改為重新追蹤 best。
  - 第二輪 41–43 步/秒（第一輪 47.5）：第 4 核同時跑 pytest，另有約 12 % CPU steal，報告已註明。
- 最終評估 `scripts/t302b_report.py`：200 情境 × gt/cam/model0/bias10 × percept s0–s2＝2400 回合，734 s。T205 DR 對照取自 T302a 與保真度 JSON。
  - 相機條件 percept **16.2 ± 6.3 %** vs T205 DR 66.3 ± 6.3 %（Welch p = 6e-4、McNemar 326:25）；gt 20.2 vs 76.3 %。
  - 「gt − cam」絕對落差 10.0 → 4.0 點（情境層級 Δ −6.0 [−11.3, −0.7]、Wilcoxon p = 0.028；bias10 −10.2、p = 4e-4）。
  - 新增尺度分析：比值 cam/gt 0.80 vs 0.87（p = 0.57），落差縮小是基準率效應；logit 尺度 cam 不顯著、bias10 顯著，結論隨尺度改變。
    條件保留率 P(cam 成 | gt 成) 35 vs 77 %：percept 成敗大多隨機。
  - 失敗分類（閉合前估測誤差 > 5 mm）：
    - percept 75.5 % 為估測正常、策略失敗；
    - 估測凍結 6.7 % vs 7.8 %，未下降。
    - 最初用全程最大誤差分類是錯的（成功回合也有 84–89 % > 5 mm，多在閉合或放開後），已改正並記錄。
  - 新策略狀態下遮擋一致率 94.2 %（T205 回合 99.5 %）；政策層級 cam vs model0 43:52，p = 0.41。
  - **判定無法改善**，原因：
    - 學習較慢：同牆鐘只有 70 % 步數，同步數 T205 best 32–56 % vs 20–30 %；
    - 觀測沒有「估測已過時」的資訊。
  - T302 總結與改進方向寫於報告 §8。
- 程式：
  - `scripts/t302b_report.py`：TAG2 輸出 2026-12-07、`_relative` 尺度分析、`_failure` 分類、cam vs model0 檢定；非對稱組不評估。
  - 新增 `scripts/t302b_final_media.py`。
- 測試：
  - 全套 **453 passed**：除 `test_rltrain` 413 passed（726 s，最慢 test_insertion::test_miss_then_spiral_search 50.1 s）＋`test_rltrain` 40 passed；
  - 刪除 `_last.zip` 後受影響的 4 個檔案重跑 72 passed；
  - `ruff check` 通過。新增的 3 項為本項 best 模型的 saved-model 參數化測試。
- 報告：docs/test-reports/2026-12-07_T302b.md（第一輪報告開頭加更新註記）。
- 媒體：docs/media/2026-12-07_T302b.mp4/.gif（percept s0 種子 1013 成功＋1003 失敗），以及 `_{results,failure,curves,joint_curves,key1-3}.png`。
- 模型：提交 sac_percept_s0–s2 `_best.zip`（10.5 MB）；刪除 `_last.zip`（歷史 2e418b2 可取回）。新增二進位 ≈ 14 MB（模型 10.5＋媒體 3.3），另有 JSON 2 MB。
- 下一步：T303 動力學失配穩健度（sim-to-sim）——連桿質量／慣性 ±20 %、摩擦 0.3–1.2、伺服頻寬、延遲掃描；腳本 vs RL（有／無 DR）成功率曲線與失效邊界（可重用 `sixaxis/robust.py`）。

## 2026-12-07（台北 08:38 排程，開發執行）｜T303 動力學失配穩健度（sim-to-sim）（完成 [x]）
- 依時段規則（00–15 時）為開發執行。新容器重新安裝依賴：pybullet 以 setuptools 69.5.1＋wheel 0.45.1 `pip wheel` 編譯，torch CPU 版。
- 新增 `sixaxis/mismatch.py`：
  - `PickEnv` 新增 `id_body/id_cid`。預設指向受控體本身，與先前逐位元相同。
  - `DynMismatch` 開另一個 DIRECT client 載入同一份 URDF 當控制器的標稱模型，受控體以 `changeDynamics` 改參數：
    - link_scale：全連桿質量＋主慣量 × s；
    - link_rand：逐連桿 U(1 ± a)，亂數 [seed, 303]。
  - `Condition` 組合 T207b 的 friction/wn/delay，`close()` 完整還原。
  - `run_mismatch_episode` 另記 q_ref 夾限步比例。
  - 理論函式：`gravity_sag`、`inner_params`、`clip_boundary`、外迴路取樣資料代理 `outer_loop_matrix`/`spectral_radius`/`boundary`、`ramp_response`。
- 評估 `scripts/t303_report.py`：
  - 規模：randplace 標稱 200 情境 × 7 模型（腳本、DR s0–s2、無 DR s0–s2）× 18 個新水準，加 s × ω_n 格點 8 個（前 100 情境），共 31 500 回合，4 行程 68.3 分鐘。
  - 引用 T207b 的 ω_n／延遲／低摩擦水準。前 50 情境重跑標稱與延遲 100 ms，700/700 逐回合一致。
  - 結果：
    - ±20 %（均勻與逐連桿）、±40 %：三類皆無影響。
    - s ≤ 3：腳本 100 %、RL 不變。
    - s = 5：腳本 75 %、RL 40.0 ± 5.3 ／43.0 ± 7.6 %，主因力矩飽和。腳本失敗集中於低 s_τ 情境：中位 5.28 vs 6.89，p = 3e-23。
    - 頻寬：腳本在 5 → 4 rad/s 斷崖（98.5 → 10.5 %），失敗 100 % 伴隨夾限。新推導的未建模負載下垂夾限預測 ω_n,clip = 5.12–5.17，實測 b50 4.45、b90 4.90。RL 平緩退化，ω_n ≤ 4 時勝過腳本（41 vs 10.5 %）。
    - 延遲：b50 腳本 166 ms vs RL 94–95 ms。取樣代理 ρ = 1 上界 359 ms（連續時間 368 ms）；實際邊界由收斂時間與夾限決定，報告如實註明 ρ 判據不能預測 b50。
    - 摩擦 μ 0.3–1.2：腳本 100 %；RL 在 μ = 1.2 降 7–10 點（6 模型 p ≤ 0.03），且超出 DR 範圍時 DR 也沒有幫助。
    - 結構性邊界 s*(ω_n)：ω_n = 12 時預測 2.03–2.15，實測在 2 與 2.5 之間；ω_n = 8 時預測 1.46–1.51，實測在 1.5 與 2 之間（偏保守一格）。
    - DR vs 無 DR：35 條件無一顯著（Bonferroni）。延遲 ≥ 100 ms 時 DR 5/5 略好（符號檢定單尾 p = 0.031）。
- 理論驗證：
  - 重力下垂 (s − 1)M̂⁻¹ĝ/ω_n² 與 PyBullet 在 8 組 (s, ω_n) 下最大差 1.24 µrad（下垂 12–272 mrad）。
  - 關節 1 斜坡響應與 s q̈ = K_p e + K_d ė 模型差 ≤ 37 µrad，超越量 25.54 vs 25.48 %（s = 3）。
- 測試：
  - 新增 `tests/test_mismatch.py` 9 項：標稱不安裝／close 還原、換 client 的 s = 1 等價、下垂閉式解 ×3、斜坡響應、link_rand 可重現與不動情境、夾限計數與結構性邊界、外迴路代理理論。
  - 全套 **462 passed**（635 s，與評估同時執行；最慢 test_insertion::test_miss_then_spiral_search 40.0 s）。
  - `ruff check` 通過。
- 報告：docs/test-reports/2026-12-07_T303.md；資料：data/2026-12-07_T303.json（6.1 MB 文字，gzip 0.77 MB）。
- 媒體：docs/media/2026-12-07_T303.mp4/.gif，以及 `_{curves,grid,theory,metrics,joint_curves,key1-3}.png`，新增二進位 ≈ 5 MB。
- 下一步：T304 高階任務指令。以 T007 JSON/DSL 擴充高階指令，由 T208 主動判斷層拆解為技能序列，測試解析正確率與執行成功率。

## 2026-12-07（台北 14:38 排程，開發執行）｜T304 高階任務指令（中間提交，T304 標 [~]）
- 容器中途重啟一次，評估中斷；為避免遺失，先提交已通過測試的程式與語言層資料，執行/故障評估、動畫與報告完成後再提交最終版。
- 新增 `sixaxis/orders.py`（受控語言中/英＋JSON → 正規形、錯誤碼、`plan_program` 資源規劃、語料產生器）、`sixaxis/ordercell.py`（`OrderCell(GuardCell)` 逐階段配額行為樹、幾何可取性 BLOCKED 預檢、完工盤點）、`TaskCell.dest_of` hook。
- 語言層（data/2026-12-07_T304_lang.json）：手寫 50/50 正例、36/36 負例；生成 10000/10000、書寫擾動 4000/4000、負例 8000/8000（碼與子句皆正確，0 誤接受）。
- 測試：全套 503 passed（BLOCKED 檢查加入前）；加入後 T304＋taskcell＋guard 75 passed，`ruff check` 通過。

## 2026-12-07（台北 14:38 排程，開發執行）｜T304 高階任務指令（完成 [x]）
- 接續同次執行的中間提交 125a921。依時段規則（14 時）為開發執行；新容器重新安裝依賴（pybullet 以 setuptools 69.5.1＋wheel 0.45.1 `pip wheel` 編譯）。執行中容器重啟一次，第一次評估未寫出，整份重跑。
- 語言層 `sixaxis/orders.py`：
  - 受控語言（中/英）與 JSON → 正規形 `{"stages": [[move/tend/wait…]]}`。「然後」分階段，「同時」同階段；只有標點＝依序；未給數量＝全部；不在文法內一律拒絕，不猜測。
  - 錯誤碼：語言層 SYNTAX/UNKNOWN_OBJECT/INVALID_DEST/RANGE/MISSING/AMBIGUOUS；規劃層 INSUFFICIENT/CAPACITY/CONFLICT；幾何 BLOCKED。
  - `plan_program`：觀測庫存逐階段資源模擬，具體化「全部」、分配胚料來源（料盤優先、from_bench）、輸出預期技能數與終態。
  - 語料產生器 `sample_program`/`realize`/`negative_utterance`/`perturb`；手寫語料 `data/t304_corpus.json`（開發集）。
- 執行層 `sixaxis/ordercell.py`：
  - `OrderCell(GuardCell)` 逐階段配額行為樹（T208a 優先序＋T208d 監控/恢復/升級），黑板只列配額內物件。
  - `check_blocking`：T111 夾取 2.5D 檢查的單調貪婪閉包（單調性有測試）。
  - 完工相機盤點、`run_order`。`TaskCell` 新增 `dest_of` hook，預設不變。
- 評估 `scripts/t304_report.py`：
  - 語言層：手寫 50/50、負例 36/36；生成 10000/10000；書寫擾動 4000/4000；正規說法往返與 JSON 各 2000/2000；插入錯誤子句 8000/8000（碼與子句皆對、誤接受 0）。
  - 標稱：9 程式 × 種子 1–12，執行 106/106 成功（終態/拆解/階段順序全對、誤碰 0、盤點 0 不符）。P3/P4 seed 9 執行前 BLOCKED；6 個不可行指令 × 12 = 72/72 以正確碼拒絕、手臂 0 動作。1064 s／4 行程。
  - 「同時」vs「然後」：P4−P3 18.0 ± 0.7 s、P9−P7 38.7 ± 1.0 s（配對 t p ≤ 2e-15）。週期模型預測＝依序的側工作階段時間 17.8／38.5 s（比 1.009／1.006），並行完工 ≈ 只加工階段（差 < 0.3 s）。
  - 故障：P1/P7 × T208d 4 種 × 觸發序號全掃 = 63 回合，59 成功、4 升級、0 靜默、0 停機。夾爪類 57/57 恢復（+1–6 s）；推移 2/6 成功、4 升級，與 T208d 推移 7/11 一致。898 s。
- 開發中發現並修正：
  - 「零件」被讀成 0 件（隨機往返 57/3000 失敗）；
  - 「整理」過度接受（30/4000 負例被接受，移除同義詞）；
  - 英文 and 切分（26/4000 錯誤定位）；
  - 部分指令的阻擋：第一次評估 P3/P4 seed 9 執行中升級 → 加入 BLOCKED 預檢。
- 已知弱點（未改，T208a/T208d 共用）：置中檢查失敗時在搬運高度張爪，圓柱可能掉落滾走（推移升級原因之一）。建議之後先下降再張爪。
- 測試：全套 **505 passed**（588 s，最慢 test_ordercell::test_roadmap_example_executes 32.9 s）；新增 `tests/test_orders.py` 36 項、`tests/test_ordercell.py` 7 項；`ruff check` 通過。
- 報告：docs/test-reports/2026-12-07_T304.md；資料：data/2026-12-07_T304_{lang,exec,faults,demo}.json（共 1.1 MB 文字）。
- 媒體：docs/media/2026-12-07_T304.mp4/.gif，以及 `_{key_bin,key_load,key_unload,key_end,joint_curves,lang,exec,gantt,faults}.png`，新增二進位 ≈ 4.0 MB。
- Dof 在本次執行中詢問能否開發操作／觀察 demo 的介面：已回覆可行做法（PyBullet GUI、網頁操作台接 T304 指令層、T402 靜態展示站）。尚未加入 ROADMAP，待 Dof 決定是否插入新項目與排序。
- 下一步：T305 長時程工作站示範（30 分鐘班次：輸送帶來料 → 分類 → 上下料 → 碼垛，隨機故障；可用 T304 指令層下達班次工作、重用 T208d 故障注入）。

## 2026-12-07（台北 20:38 排程，驗證與整備執行）｜QA
- 全套測試：`ruff check` 通過；pytest **505 passed、0 failed**（746.9 s，與 3 行程重現並行；最慢 test_insertion::test_miss_then_spiral_search 46.9 s）。
  修正與新增測試後全套 **529 passed**（634.4 s，單獨執行）。
- 抽查重現（本次 2026-12-07_T303、2026-12-07_T304；新增 `scripts/qa_t5_repro.py`，4 行程 1229 s）：
  - T303 4 條件 × 腳本/DR s0 × 種子 1000–1049＝400 回合：成敗 400/400 一致，腳本週期逐位元相同。
  - T303 邊界直接量測：腳本頻寬 b50 實測 **4.67 rad/s**（報告內插 4.45）、延遲 162 ms（166）、RL DR 延遲 96 ms（93.5）；新水準腳本失敗 668/668 伴隨夾限。
  - T304 15 回合：成敗與技能序列 15/15；完工時間在 numpy 2.4.6 下差 1 ms–0.46 s，以容器預裝 numpy 2.5.3 重跑 **15/15 逐位元相同**——T304 報告用的是 2.5.3，requirements 釘 2.4.6。
  - T304 保留種子 13–20：執行 **59/59 成功**、誤碰 0；13/72 回合執行前 BLOCKED。
  - T304 獨立保留語料（先寫預期答案再執行）：新說法 44/45、對抗句 60 句 58 拒絕＋1 可接受＋1 經複核為聯集讀法（「或/or」），**0 默默誤解**。
- 審查：T302b／T303／T304 主表與檢定由 JSON 獨立重算一致；T303 下垂、ζ' = 1/√s、s*、延遲 π/(2K) 推導重推一致。
  - **修正**：`OrderCell.check_blocking` 以 `rem.remove(d)` 移除含 numpy 陣列的 Detection，同類別物件排在前面時拋 ValueError（種子 18/21/32/34 共 13 組崩潰，種子 1–12 未遇到）→ 改以 identity 移除＋迴歸測試（修正前失敗）。
  - 補註：T303 符號檢定 p = 0.031 不成立（事後子集＋條件相關；以模型為單位 Welch p = 0.40）、表 3 頻寬 b50；
    T304 BLOCKED 比例（種子 1–100 部分指令 11–14 %）、「實測/預測」為循環驗證、「或/or」＝聯集、numpy 版本。
  - 新增 23 項語言層迴歸測試；CLAUDE.md 加 numpy 版本說明。
  - **新增 F001**（排在 T305 前）：抓取置中檢查失敗時在搬運高度張爪（T304/T208d 推移升級原因）。
- Repo：.git 411 MB、models 104 MB、docs/media 215 MB。今日新增二進位 13.7／4.8／4.1 MB，皆 ≤ 15 MB。
- 報告：docs/qa/2026-12-07.md。
- 需要 Dof 決定：T304 執行中詢問的 demo 操作介面是否排入 ROADMAP 與順序。
- 下一步：F001 修正（置中失敗先下降再張爪、重跑 T304/T208d 推移情境），之後 T305 長時程工作站示範。

## 2026-12-08（台北 02:37 排程，開發執行）｜F001 修正：抓取置中檢查失敗時在搬運高度張爪（完成 [x]）
- 依時段規則（02 時）為開發執行；依優先序選 Fxxx 修正項 F001。新容器重新安裝依賴：
  - pybullet 3.2.7：系統 setuptools 68.1.2 編譯失敗（`install_layout`），改用 setuptools 69.5.1＋wheel 0.45.1 `pip wheel`；
  - numpy 保持容器預裝 2.5.3（與 T304 報告相同）；另裝 numpy 2.4.6 到旁路目錄，供 T208d 重現。
- 實作：
  - `sixaxis/taskcell.py`：`CellConfig.low_release`（預設 True）。置中檢查失敗且物件在指間（閉合有接觸力）時，
    沿原鉛直線下降，使物件最低點離台面 3 mm 才張爪（`lowest_offset` 凸體支撐函數；下降後重量，最多 3 段補降；
    指墊下緣 ≥ 台面 + 2 mm），再退回 Z_CLEAR。閉合落空則原地張爪。`pick_release` 紀錄每次失敗（兩種行為都記，只讀）。
  - `sixaxis/guard.py`：`GuardConfig.recount`（預設 True）。取料失敗後下一次觀測（已重拍）清點該類別；
    缺件時呼叫人員 `part_lost`；失敗當下 TCP 下方 60 mm 內無一致偵測才把失敗物件標記遺失，否則只升級、不放棄。
  - `run_guard_cell`/`run_order(f001=…)` 同時切換兩者；`OrderCell` 指標加 `pick_release`。
  - `t208d_report.py`/`t304_report.py` 固定 `F001 = False`；兩個 media 腳本固定舊行為。T208d、T304 報告加 F001 補註，
    T304 表格更正 P7 nth 1 的歸因。
- 評估 `scripts/f001_report.py`（76 回合，4 行程 1676 s，結果逐筆快取可續跑）：
  - T208d 推移整合版 seed 1–22 配對：舊 success 12／escalated 9／**silent 1** → 新 11／11／**0**；
    - seed 4：靜默 → 升級；seed 14：舊行為在 109 mm 放掉傾斜 61° 的圓柱，落台後翻回直立而成功 → 新行為放低後倒下滾落、`part_lost` 升級；
    - 軌跡逐位元相同 18/22。
  - T304 move（P1 nth 1、P7 nth 1–5，報告＋保留種子 seed + 12）12 對：結果全部相同（4 成功），軌跡相同 8/12；
    誤碰 6 → 5（P7 seed 3 新行為多分類一件）。
  - 張爪高度：舊 84–137 mm → 新 −0.3–5.6 mm（8 次放回）。
  - 機制分解：舊行為 32 次取料失敗中 23 次閉合落空（含 T304 報告歸因錯誤的 P7 nth 1），
    6 次夾住時已傾斜/倒下（9–141°）、3 次直立。**QA 的因果假設大部分不成立**；主因是最後下降段物件已被推離或被指尖壓倒。
  - 標稱 T208d seed 1–4：新/舊逐位元相同 4/4。
  - 重現：T304 舊行為 vs 報告 JSON 6/6 逐位元相同；`--repro`（numpy 2.4.6）T208d 推移舊行為 11/11、標稱新行為 11/11 逐位元相同。
  - numpy 2.5.3 下 T208d 推移 seed 4 的結果與報告不同（success → silent），推移情境的「成敗」對 numpy 版本敏感。
- 開發中發現：
  - 第一次完整評估因 `OrderCell` 指標缺欄位中斷，改為逐筆快取；
  - 只放回時 seed 14 由成功變靜默 → 加補降與清點；
  - 清點第一版誤把已放回的藍柱標記遺失（seed 16）→ 改為以抓取點附近一致偵測指認。
  - 三項都在看過評估種子後加入，已在報告 §8 註明，並建議 QA 以新種子重跑。
- 測試：
  - 新增 `tests/test_f001.py` 6 項：支撐函數 vs 頂點/圓周取樣、旗標預設、傾斜 25° 夾持放回（舊行為對照 > 100 mm）、閉合落空不下降、清點升級/不升級/舊行為靜默、清點指認另一件；
  - 全套 **535 passed**（1218 s，與評估同時執行；最慢 test_insertion::test_miss_then_spiral_search 65.6 s）；
  - `ruff check` 通過。
- 報告：docs/test-reports/2026-12-08_F001.md；資料：data/2026-12-08_F001{,_repro,_demo}.json（共 0.15 MB）。
- 媒體：docs/media/2026-12-08_F001.mp4/.gif，以及 `_{results,joint_curves,key_ctrl_pair,key_ctrl_old,key_ctrl_new,key_case_pair,key_case_old,key_case_new}.png`，新增二進位 2.7 MB。
- ROADMAP：F001 [x]；插入 **F002**（推移後最後下降段的閉合落空／指尖壓倒：下降前相機重確認、接觸中止或料箱接受傾斜夾持），排在 T305 之前。
- 下一步：F002 修正（依開發順序 Fxxx 優先）。若 Dof 希望先做 T305，可調整 ROADMAP 順序。

## 2026-12-08（台北 08:37 排程，開發執行）｜F002 修正：推移後最後下降段的閉合落空／指尖壓倒（完成 [x]）
- 依時段規則（08 時）為開發執行，依優先序選 F002。新容器重新安裝依賴：
  - pybullet 3.2.7：setuptools 69.5.1＋wheel 0.45.1 `pip wheel`，系統 wheel 需 `--ignore-installed`；
  - numpy 保持容器預裝 2.5.3，與 F001／T304 報告相同。
  - 環境重現檢查：HEAD 97f96a7 工作樹重跑 F001 的 T208d 推移 seed 2、4，與 data/2026-12-08_F001.json 逐位元相同。
- 實作 `sixaxis/pretouch.py`＋`CellConfig.pretouch`（預設 True；`run_guard_cell`/`run_order(f002=False)` 為 F001 行為）：
  - 下降段指尖預觸：每指墊下緣 5×3 道朝下測距光束，200 Hz、σ 1 mm、亂數 [seed, 2002]，取樣在子步 hook 內、不推進模擬。
    預測指墊下緣－表面間隙 < 5 mm（連續 2 次）即停止：設定點前移 q̇/ω_n，臨界阻尼趨近、無超越，行程 v/ω_n。
    停止後上升、重拍，重規劃時避開被中止的 ψ。
  - 閉合前指間檢查 `jaw_verdict`：同型光束朝內，取最後 1 mm 下降的 4 次平均。條件為中線命中、閉合方向偏心 ≤ 8 mm、
    曲面切點 |x_t| ≤ 8 mm（二次擬合）。其中偏心的依據是推力高度 h > r/μ 時物件先倒而非滑動。
  - 中止計 `aborts`、不計 fails（超過 2 次才轉為失敗）；GuardCell 記 `pretouch` 警報。
  - t208a/t208d/t304/f001 的報告與 media 腳本固定 `pretouch=False`，既有報告維持可重現。
- 評估 `scripts/f002_report.py`（配對、逐筆快取）：
  - T208d 推移 seed 1–22（開發）＋23–44（保留，門檻定案後才第一次執行）：
    - 成功 21/44 → **43/44**（McNemar 22/0，p = 4.8e-7；保留 10/22 → 22/22）；
    - 正確物件 281 → 308/308、取料失敗事件 39 → 0、呼叫人員 41 → 1、靜默 0 → 0；
    - 兩臂皆成功者完工時間中位 −0.7 s。
  - T304 move（P1 nth 1、P7 nth 1–5 × seed n、n+12、n+24）：
    - 5/18 → **12/18**（8/1，p = 0.039）、誤碰 11 → 5 件；
    - 退步 1 例：P1 seed 13，停止後無可行抓取角 → 帶診斷升級。
  - 不受影響：T208d 標稱 8/8、其他故障 6/6 兩臂逐位元相同；T304 標稱 6/6 與報告 JSON 逐位元相同；
    f002=False 臂匯入驗證 4/4 逐位元相同。
  - 標稱 93 次下降 0 誤停：最小預測間隙 9.2 mm（門檻 5）、閉合偏心 ≤ 1.0 mm（門檻 8）。
  - 受控推移 `push_trial`（`--control`，156 次）：
    - 停止距離 s = v·t_lat + v/ω_n 對 27/27 次正確預測接觸與否，邊界 9.8–14.7 mm（注入器實際約 50 mm）；
    - 停止行程實測/離散預測 0.99–1.00，停止峰值力矩 ≤ 59 % 額定；
    - 指間檢查：推倒 3/3、落空 5/5 在閉合前拒絕；可成功夾持 11 組中拒絕 5 組（偏心 10–15 mm，保守）。
- 開發中發現：
  - (1) seed 4 的圓柱不在指墊下、而在指間偏心，被閉合推倒 → 加入指間檢查；
  - (2) 邊欄判據在置中圓柱上有雜訊誤報風險 → 改二次擬合；
  - (3) seed 6 的合理停止：相機 2.5D 放行，但指墊範圍內有鄰物邊緣；
  - (4) **推移注入器 62 次中 6 次落點與鄰物重疊 5.6–10.2 mm**，物件被接觸求解推倒：
    - 更正 F001 對 T304 P7 nth 1 的歸因（F001 報告已加補註）；
    - 注入器不改（保留既有報告可比性），ROADMAP T305 加註；
    - 第一版重疊量測誤把紅胚料自身算入，已修正並以 `--probe` 補算；
  - (5) **第一版停止律（設定點＝目前姿態）在 0.5 m/s 時 J2 峰值力矩 103 % 額定** → 改為前移 q̇/ω_n。
    F002 臂 62 回合與受控試驗全部重跑：成敗與中止序列 62/62 相同。
- 測試：
  - 新增 `tests/test_f002.py` 11 項；
  - `tests/test_f001.py::test_grip_miss_opens_in_place` 改為 `pretouch=False`，單獨檢驗 F001 分支
    （F002 在閉合前即拒絕，同情境另以 `test_jaw_check_rejects_object_out_of_jaw` 檢驗）；
  - 全套 **546 passed**（824 s，最終程式）；`ruff check` 通過。
- 報告：docs/test-reports/2026-12-08_F002.md；資料：data/2026-12-08_F002{,_control,_demo}.json。
- 媒體：docs/media/2026-12-08_F002.mp4/.gif，以及 `_{results,joint_curves,key_stop_pair,key_stop_end,key_jaw_end,key_case_pair,key_case_old,key_case_new}.png`。
- 下一步：T305 長時程工作站示範。使用推移故障時，請以新旗標排除注入器重疊落點，並保留舊行為供既有報告重現。

## 2026-12-08（台北 14:37 排程，開發執行）｜T305a 長時程工作站示範——班次工作站與標稱班次（T305 拆為 a/b，T305 標 [~]、T305a [x]）
- 依時段規則（14 時）為開發執行；ROADMAP 無 `[~]`、無未完成 Fxxx，選第一個相依完成的 T305。T305 太大，拆成 T305a（班次工作站＋標稱班次）與 T305b（故障班次＋人員介入＋可用率），本次做 T305a。
- 新容器重新安裝依賴：pybullet 3.2.7 以 setuptools 69.5.1＋wheel 0.45.1 `pip wheel` 編譯；numpy 保持容器預裝 2.5.3（與 T304/F001/F002 報告相同）。
- 實作 `sixaxis/shift.py` `ShiftCell(GuardCell)`：
  - 輸送帶改為入料：到達間隔 T_a·U(0.5, 1.5)、紅/藍/綠 0.4/0.3/0.3、帶上 ±8 mm/±10°，亂數 [seed, 305]（不同 T_a 共用類別序列）；入口佔用即延後、每 PLC 掃描最多放入一件。
  - 零壓力累積：前方俯視 AABB 間隙 < 20 mm 該件停止驅動（`Workcell.belt_target` hook，預設不變）；機器人區域互鎖（TCP 在帶上方且 < 0.25 m 全線停）。
  - 末端相機（T111 `OverheadCamera`，ROI 為累積區）：可抓＝累積鏈＋未被 ROI 截斷＋兩張影像位置差 ≤ 2 mm。
  - 碼垛：取料區改為棧板 2×2×2、ψ = 90°、+1 mm 鬆爪、滿板換板 20 s；料箱滿 2 格換箱 10 s；行為樹無事可做＝等待。
  - KPI `shift_metrics`（產出、流程時間、Little 有限時窗恆等式、機台週期/稼動、手臂、阻塞、換箱/換板、碼垛精度）與瓶頸模型 `throughput_model`（含 FIFO 入料耦合 λ_in = min(1/T_a, X_r/p_r)）。
  - 中性重構：`TaskCell._grasp_others`、`GuardCell._n_expect`、`Workcell.belt_target`；T208d 標稱 seed 1 完工 111.681 s 與重構前、推移 seed 3 與 F002 JSON 逐位元相同。
- 評估 `scripts/t305a_report.py`（30 分鐘 × 均衡 T_a 24 s／飽和 15 s × 種子 1–3，3 行程 1765 s；保留種子 4–6 另存 `_heldout.json`）：
  - 12 班（模擬 6 小時）0 警報、0 人員呼叫、0 技能失敗、0 運動錯誤、0 預觸停止；碼垛 xy ≤ 0.65 mm、傾斜 ≤ 0.004°；力矩使用率 ≤ 0.27。
  - 飽和（機台受限）：成品 37/37/37、完工間隔 47.87 ± 0.30 s vs 元件模型 T_c = T_m + T_close + t_unload + t_load = 47.48 s；穩態產出 量測/模型 0.992 ± 0.018（保留 0.961 ± 0.037）；入料耦合預測 3.16 vs 量測 3.09 件/min；班末上游積壓 15–25 件。
  - 均衡（到達受限）：成品 37/30/30；期望到達率下量測高 11 %（實際抽到的紅色件較多），以實際到達序列 0.999 ± 0.070（保留 1.015 ± 0.066）。
  - 確定性瓶頸模型是上界：保留種子 5 實際紅色到達率只比機台上限高 14 %，有限緩衝下機台斷料，0.918。
  - Little：有限時窗恆等式兩算法差 ≤ 7e-12；λ̂Ŵ/L̄ 均衡 0.93–1.00、飽和 0.67–0.74（班末在製品邊界項）。
- 開發中發現並修正（皆在種子 1–3 的評估班次中發現，最終數字為修正後全部重跑；另加保留種子 4–6）：
  - ZPA 間隙 4 mm 時相機透視使相鄰件連成一塊（4 件只偵測到 3 件）→ 20 mm；
  - **積壓到達同一掃描重疊生成**：飽和 seed 1 第一版零件被彈出世界、15 警報、6 次人員呼叫、卡死約 800 s、成品 19（修正後 37）→ 每掃描一件＋入口以所有零件 AABB 判定，迴歸測試（舊程式一次生成 27 件、零件被彈到 z = −169 m）；
  - 移動中零件被判可抓：balanced seed 3 補料抓偏 12 mm（F001 放回後重抓成功）→ 兩張影像判靜止。
- 測試：新增 `tests/test_shift.py` 7 項（到達過程與共同亂數、棧板幾何與指墊餘裕、瓶頸模型三種狀態、ZPA 停止間隙理論 vs 實測 < 1 mm 與零接觸、移動中不可抓、區域互鎖、積壓逐件入料、短班次件數守恆與 Little 恆等式）；全套 **553 passed**（875 s，最慢 test_shift 短班次 63.9 s）；`ruff check` 通過。修正 throughput_model 後 test_shift/test_taskcell/test_guard 39 passed。
- 報告：docs/test-reports/2026-12-08_T305a.md；資料：data/2026-12-08_T305a{,_heldout,_demo}.json（逐班快取 data/t305a_runs/ 不入庫）。
- 媒體：docs/media/2026-12-08_T305a.mp4/.gif（飽和 seed 1、6 分鐘），以及 `_{key_belt_pick,key_pallet,key_load,key_end,joint_curves,gantt,output,series,flow,model}.png`，新增二進位 ≈ 6.3 MB。
- 已知：追蹤誤差峰值 20–60 mrad 出現在料箱觸底（T111 放到底再鬆爪的既有設計），p99 8.8 mrad；一個班次牆鐘 9–15 分鐘。
- 下一步：T305b 隨機故障班次（時間觸發故障、人員介入 MTTR、可用率/自動恢復率/介入次數，與 T305a 同種子配對）。推移注入器需改為輸送帶界內並排除重疊落點。


## 2026-12-08（台北 20:38 排程，驗證與整備執行）｜QA
- 全套測試：`ruff check` 通過；pytest **553 passed、0 failed**（910.5 s，與 3–4 個重現行程並行；最慢 test_shift 短班次 62.4 s）。環境 numpy 2.5.3（與今日三份報告相同）。
- 抽查重現（本次 2026-12-08_T305a、2026-12-08_F002；新增 `scripts/qa_t6_repro.py`，49 個工作 4 行程 ≈ 21 分鐘＋`--band` 24 次受控推移）：
  - T305a 飽和 seed 1、均衡 seed 2：完工時刻（37／30 個）、分類、入料/積壓、碼垛、L̄ 全部**逐位元相同**。
  - T305a 加壓探測 T_a = 10 s（機台上限 1.9 倍）seed 7：0 警報／0 人員呼叫／0 技能失敗，積壓最多 78 件，穩態產出＝機台上限的 0.981。
  - F002 seed 23、T304 P7 seed 25 逐位元相同；**新保留種子 45–66**：舊 13/22 → 新 20/22（McNemar 7/0，p = 0.016），靜默 0；保留合計 42/44（報告的 22/22 不應讀成 100 %）。
  - F002 停止距離帶內細掃（報告網格在帶內無試驗）：預測間隙對真值皆保守 +0.15–0.33 mm，二元一致 18/24（不一致者都在邊界 0.15 mm 內）。
  - F001 行為新種子 23–66 共 44 回合靜默 0。
- 審查：F002 主表、T305a KPI/產能模型/Little 由 JSON 獨立重算一致；停止律、延遲界、傾倒 vs 滑動、ZPA 停止間隙、瓶頸模型重推一致。
  - **新增 F003**（排在 T305b 前，T305b 相依 F003）：seed 51 藍柱以 60 mm 面夾持後在料箱鬆爪時指墊–方塊接觸鎖死（同一指墊 ±x 相反法向、淨力 ≈ 張開力 50 N；235 N／摩擦 0 不動，關碰撞即開）
    → T208d 判 `no_open` → `gripper_fault`（誤診，夾爪正常）；T208a 同種子把卡住的藍柱帶進加工機（靜默失敗）。既有評估資料中未曾出現。
  - 補註：T305a 產能模型以同批技能時間為輸入，機台受限部分主要是會計恆等式 → 跨種子預測保留種子 +0.6 %／+0.3 %（seed 5 斷料 +10.2 %）；
    均衡比值 > 1 的兩班恰為窗內紅色在製品減少 2 件；F002 §5.1 表欄（v_push）與內文比值（v_stop）基準不同；F001 §8.3 新種子結果。
  - 小問題記錄未改：`throughput_model(lam_r=…)` 的 λ_s 仍用期望值；T305a 預觸最小間隙 7.5 mm（建議 T305b 記錄分布）。
- Repo：.git 422 MB、models 104 MB、docs/media 227 MB。今日新增二進位 2.66／2.81／6.20 MB，皆 ≤ 15 MB。
- 報告：docs/qa/2026-12-08.md；資料 docs/qa/data/2026-12-08_{T6_repro,F002_band}.json。
- 需要 Dof 決定：F003 排在 T305b 前是否同意；T304 時詢問的 demo 操作介面是否排入 ROADMAP。
- 下一步：F003 修正（受控試驗找出鎖死條件 → 接觸模型或夾持規劃修正＋`no_open` 判別「被物件卡住」vs「驅動器無回應」，旗標保留舊行為），之後 T305b。

## 2026-12-09（台北 02:37 排程，開發執行）｜F003 修正：鬆爪時指墊–方塊接觸鎖死與 no_open 誤診（完成 [x]）
- 依時段規則（02 時）為開發執行。ROADMAP 的 `[~]` T305 下一子項 T305b 相依 F003，所以先做 F003。
- 新容器重新安裝依賴：pybullet 3.2.7 以 setuptools 69.5.1＋wheel 0.45.1 `pip wheel` 編譯；numpy 保持容器預裝 2.5.3（與 F002/T304/T305a 報告相同）。
- QA 重現指令先重現成功：seed 51 → `gripper_fault`（no_open），鬆爪時行程停在 10.0 mm。
- **根因**（逐 10 ms 追蹤＋讀 pybullet 3.2.7 原始碼）：Bullet 持久接觸流形每點存世界座標法向，`refreshContactPoints` 只更新位置與沿舊法向的距離。
  - box–box 偵測只回報穿透側 2 點，另一側 2 點不被取代；夾持中 p_A ≈ p_B，所以舊點永不過期。
  - 持物淨轉角 |Δψ| > 90° 後，舊點法向「拉回」指墊。seed 51 取料 ψ ≈ −90° → 料箱 +90°，兩指各 2 點夾角 178.7°。
  - 張開時求解器把舊點當穿透，加大張開力無效。兩指皆有＝鎖死，只有一指或夾角近 90°＝物件被拖走。
- 實作：
  - `sixaxis/contactfix.py`＋`CellConfig.release_fix`（預設開）：`Gripper.open` 前若指墊內面接觸 cos θ ≤ −0.02，以原群組/遮罩 `setCollisionFilterGroupMask` 指連桿 → 重建寬相代理、清除流形、下一步重新偵測。只在有反向點時動作。
  - `GuardConfig.jam_detect`（預設開）：未張開時以有號驅動器出力（< −25 N）＋兩指墊力（> 10 N）判 jammed → 重夾＋235 N 張開 ×2 → `part_jammed` 升級；其餘為驅動器無回應，走原 no_open 路徑。恢復動作不經注入器計數 hook。
  - `run_guard_cell/run_order(f003=)`、`ShiftConfig(release_fix, jam_detect)`。
  - t208a/t208d/t304/f001/f002/t305a 的 report 與 media 腳本、`qa_t6_repro.py` 固定 F003 前行為。
  - `release_trial` 受控試驗（私有 URDF）、`scripts/f003_report.py`（bench/cell/summary）、`scripts/f003_shift_check.py`、`scripts/f003_media.py`。
- 受控 1056 次（4 物件 × 11 Δψ × 4 偏角 × 3 鬆爪高度 × 開/關）：
  - 反向點 350/350 在 |Δψ| > 90°，夾角 ≤ |Δψ|；
  - 鎖死 85 次全部兩指皆有、最小夾角 130.3°；兩指皆有時 90–120° 0/64、170–180° 48/54；
  - 與寬度（block60/cube/block40 30/28/27）、下壓/放到底/懸空（27/29/29）無關；圓柱 0 鎖死但拖走最大 50.8 mm；偏角 0° 幾乎不鎖死；+135° 與 −135° 不對稱（0 vs 27）。
  - 修正後：鎖死 0、清除 ⇔ 有反向點（350/350）、拖走最大 0.39 mm（中位 0.052）、無反向點 178/178 逐位元相同、清除不產生額外追蹤暫態。
- 工作站 120 回合（3 行程，5725 s 累計）：
  - seed 51 guard：誤診 → 藍柱正常入箱 5/7。剩餘失敗是推移後紅方塊與綠圓柱零間隙接觸、相機合併，以 `unverified_remaining` 帶診斷升級；T208a 4/7 → 5/7（仍靜默，無盤點）。
  - 舊接觸＋新判別：1.4 s 後 `part_jammed`（原等 4 s 後 gripper_fault）。
  - 新保留種子 45–66：guard 20/2 與 QA 的 F002 臂 22/22 結果相同（10 種子有清除；以 F003 關閉重跑，除 51 外結果相同）。
  - 無清除回合與 F002 JSON 16/16 逐位元相同。
  - 注入 no_open_tr 1–11：11/11 仍判 no_open、0 jammed、全成功。
  - 普查 823 次張開：|Δψ| > 90° 142 次，其中 44 次有反向點（全部 |Δψ| > 90°），兩指皆有 10 次，只有 179° 一例鎖死。
- T305a 飽和 seed 1 班次（30 分鐘）新預設：165 次張開檢查、6 次清除（91–100°）、成品 37 = 37、分類 50 vs 49、碼垛 xy 0.639 vs 0.652 mm、0 警報；非逐位元（預期，T305a 腳本已固定舊行為）。
- 限制：
  - 只在鬆爪時清除。持物期間舊點使指墊力讀數重複計入（seed 51 轉動時 40 → ~100 N，淨力不變）；
  - jammed 恢復解不開模擬舊點；
  - 清除會改變約一半工作站回合的後續軌跡。
- 測試：新增 `tests/test_f003.py` 6 項（機制、清除、拖走、seed 51 三臂、注入 no_open 判別與逐位元）；全套 **559 passed**（860 s，與評估並行）；`ruff check` 通過。
- 報告：docs/test-reports/2026-12-09_F003.md；資料：data/2026-12-09_F003{,_demo}.json、data/f003_runs/（bench.json、cell.jsonl、t305a_saturated_s1.json）。
- 媒體：docs/media/2026-12-09_F003.mp4/.gif，以及 `_{key_bench_lock,key_bench_drag,key_seed51_release,key_seed51_end,seed51_curves,bench}.png`，新增二進位 ≈ 3.0 MB。
- ROADMAP：F003 [x]；T305b 相依已滿足，並加註推移旗標應要求相機可分辨的最小間隙。
- 下一步：T305b 隨機故障班次與 KPI（時間觸發故障、人員介入 MTTR、可用率/自動恢復率/介入次數，與 T305a 同種子配對）。

## 2026-12-09（台北 08:37 排程，開發執行）｜T305b 隨機故障班次與 KPI（完成 [x]；T305 [x]；新增 F004）
- 依時段規則（08 時）為開發執行；ROADMAP 的 `[~]` T305 下一子項 T305b（相依 F003 已完成）。
- 新容器重新安裝依賴：pybullet 3.2.7 以 setuptools 69.5.1＋wheel 0.45.1 `pip wheel` 編譯（torch 安裝會把 setuptools 升到 78，需在其後重裝）；numpy 保持容器預裝 2.5.3。
- 實作 `sixaxis/shiftfault.py`：
  - `fault_schedule`：Poisson λ_f 次/h、種類 no_close_tr 0.25／no_close_perm 0.10／no_open_tr 0.25／drop 0.20／move 0.20，亂數 [seed, 3051]，共同亂數（λ_f = 20 為 λ_f = 10 序列時間壓縮）；第 i 個故障參數沿用 [seed, 301, i]。
  - `ShiftFaultInjector`：時間觸發（到達後下一個適用事件發作；no_open 只在指實際閉合時）；輸送帶推移改為帶寬內且與其他零件俯視 AABB 間隙 ≥ 12 mm（找不到即延後），T208d 舊推移保留。
  - `ShiftFaultCell(ShiftCell)`：最高優先分支 `do_intervene`（保護停止 D = 60 s＋原因別修復，假設值 → 重置夾爪、以真值移除異常件（報廢）、解除機台封鎖 → 退到門外）；換箱/換板料箱內容稽核、班末稽核；`loss_model`。
  - 中性 hook：`CellFaultInjector._due`、`GuardCell.injector_cls`、`GuardCell._owners`（T208d/T304 行為不變）。
  - 開發中發現並修正：PyBullet 重用已移除物體的 body id，長班次以「清單第一個相符者」找物件會找到舊物件（第一版料箱稽核誤報）→ 存活物件登錄表；no_open 第一版在 no_close 恢復的重新張開上發作（無物理效果）→ 改看指編碼器。
- 評估 `scripts/t305b_report.py`（飽和 T_a 15 s × {標稱, λ_f 10, 20 次/h} × 種子 1–3，30 分鐘班次，3 行程；每班牆鐘 770–1018 s）：
  - 55 個故障發作、偵測 55/55、靜默失敗 0（料箱/棧板/班末稽核 0 異常、無未歸因人員呼叫）。
  - 自動恢復 48/55（87.3 %，Wilson [76.0, 93.7] %）；不含永久 no_close 48/51；暫態 no_close 12/12、no_open 17/17、推移 14/15、掉落 5/7。
  - T208d 恢復時間模型在班次中逐次成立：失敗閉合次數 = reclose_needed(D) 12/12、等待張開 = open_wait(D) 17/17。
  - 人員介入 7 次（永久 no_close 4、下料掉落掉出虎鉗→機台封鎖 2、F002 ψ 排除記憶造成取料失敗升級 1）；停機合計 1081 s。
  - 可用率 λ_f = 10：0.912 ± 0.153、20：0.888 ± 0.152（種子間差異由永久故障是否出現決定；seed 1、3 的 λ_f = 10 成品 = 標稱）。
  - 成品損失：量測 25 件 vs 瓶頸損失模型 Σmax(0, D_i − r_i)/T_c 22.35（＋上下料恢復耗時 23.46）；逐班 11/10.14、2/1.62、12/11.15。
  - 標稱（F003 預設）成品 37/37/37、完工間隔 47.87 ± 0.29 s（= T305a）；預觸最小預測間隙 8.69–8.83 mm、0 次停止。
- 發現（未修 → ROADMAP 插入 F004）：λ_f = 20 seed 1 的藍色件只有一個抓取 ψ，預觸停止後被記入 `bad_psi`；行為樹 `first_fit` 不套用此排除而選中它、`_pick_bench` 套用後無候選 → 0 s 立即失敗計入 fails ×2 → `pick_failed` → 人員報廢一件可抓的件。以加裝紀錄的重播（警報時刻逐筆相同）確認。
- 測試：新增 `tests/test_shiftfault.py` 6 項（Poisson/共同亂數、MTTR 與損失模型、λ_f = 0 與 ShiftCell 逐位元相同、推移落點、body id 重用登錄表、永久 no_close → 介入 → 續跑）；全套 **565 passed**（925 s，與評估並行）；`ruff check` 通過。
- 報告：docs/test-reports/2026-12-09_T305b.md；資料：data/2026-12-09_T305b{,_demo}.json（逐班快取 data/t305b_runs/ 不入庫）。
- 媒體：docs/media/2026-12-09_T305b.mp4/.gif（60 次/h 示範兩段：推移/no_open/掉落；永久 no_close → 人員介入 → 續跑），以及 `_{key_push,key_drop,key_intervention,key_resume,cumulative,kpi,timeline,loss,recovery,joint_curves,gantt}.png`，新增二進位 ≈ 4.3 MB。
- Repo：.git 425 MB、models 104 MB、docs/media 234 MB（提交前）。
- 下一步：F004（ψ 排除記憶失效與選件一致性），之後 T306 人機協作安全。

## 2026-12-09（台北 14:37 排程，開發執行）｜F004 修正：預觸中止後的抓取角排除——失效條件、選件一致與升級診斷（完成 [x]）
- 依時段規則（14 時）為開發執行；ROADMAP 無 `[~]`，第一個待辦為 F004（T306 相依 F004）。
- 新容器重新安裝依賴：torch 2.15.0+cpu 先裝（避免 SB3 拉 CUDA 版）、pybullet 3.2.7 以 setuptools 69.5.1＋wheel 0.45.1 `pip wheel` 編譯（容器 setuptools 78 與 debian wheel 混裝需先移除）；numpy 保持 2.5.3。
- **先查證 T305b §7.1 的判讀**（`scripts/f004_report.py --cf`，真值只用於量測）：
  - 重播 λ_f = 20 seed 1：警報時刻與 T305b JSON 逐筆相同。紅#75 補料時被推移 5.2 cm 後中止；同一 tick 以推移前的影像分類藍#68（唯一 ψ）→ 預觸停止。
  - 輸送帶把走道外的紅#75 帶到擋料板前，停在藍#68 旁（側面 ≈ 1.4 mm）；相機把兩件合併成一個藍色偵測（4909 → 9712 px），紅#75 從偵測清單消失。補料取走的是紅#76，不是障礙。
  - 反事實（只對那次下降關閉預觸停止與指間檢查）：指尖 302 N 壓在紅#75 上把它壓倒 90°、藍#68 夾斜 7.1° → 之後仍 pick_failed，人員報廢 2 件。→ 停止必要、排除正確、藍#68 當時不可抓。
  - 結論：T305b §7.1 兩個前提不成立（已在 T305b 報告加註更正）；ROADMAP 原定「鄰域改變即失效」在此案會錯誤解除排除。
- 實作（`CellConfig.ban_fix`，預設開；`run_guard_cell/run_order(f004=)`、`ShiftConfig(ban_fix=)`）：
  - `PsiBan`（前 3 欄同舊三元組）另存中止時刻與預觸命中點（c < δ 的光束命中點，最多 6 點）；有效＝偵測位置不變且新深度影像中命中點 4 mm 內仍有高度 ≥ z − 10 mm 的表面，表面移走即 `expire`（相機 `detect(out=)` 另回傳反投影點與手臂遮罩）。
  - 選件一致：`_grasp_psi`（first_fit）、`loadable`/`raw_available`（上料，三棵樹）、`side_capacity`、`_pick_bench` 共用 `_grasp_cands`；全部被排除＝暫不可抓（`skip` 不計中止/失敗）。
  - 中止/skip 後技能回 RUNNING 結束本次 tick（下一次 tick 先重拍）。
  - GuardCell：只因排除而無候選 > 60 s → `pretouch_blocked`（附命中點）；ShiftFaultCell 人員移除命中點上的其他零件（找不到才移除目標）。
  - 舊行為固定：f002/f003/t305a/t305b 的 report/media 腳本、f003_shift_check、qa_t6（經 f002_report）。
- 評估（`scripts/f004_report.py`，3 行程 ≈ 60 分鐘＋T304 重跑 8 分鐘）：
  - 迴歸案例（30 分鐘班次）：取料失敗警報 2 → 0；升級 163.2 s pick_failed → 218.1 s pretouch_blocked；人員移除紅#75（非藍#68）；308.5 s 排除因表面移走失效、藍#68 正常分類；成品 35/分類 47/報廢 1/停機 90 s 兩臂相同（障礙為真）。
  - 6 個故障班次：16 次預觸中止；排除新增 16／升級 1／失效 1、skip 0；自動恢復 λ_f = 10：18/21 → 18/21、λ_f = 20：30/34 → 31/34；成品差異（r20 s2 25 → 29、r10 s3 分類 56 → 53）經查為故障發作事件改變的軌跡分歧，非 F004 直接效果。稽核 0 異常。
  - T208d/T304 推移 62 對（F003 關，對 F002 JSON）：成功 55 → 59（0/4，McNemar p = 0.125）；T208d 43 → 43（結果全同），T304 12 → 16（P1 s1/s13、P7 s16＝中止後同一 tick 無可行動作 → 現在先重拍；P7 s25＝0 s 無候選失敗 → 選件一致）；取料失敗警報 3 → 1；排除新增 65、失效/升級 0。
  - 驗證：`f004=False` 重跑 T208d s2、s6、T304 P7 s25 與 F002 JSON 逐位元相同 3/3；無中止回合 F004 開/關相同。
- 測試：新增 `tests/test_f004.py` 10 項（旗標、命中表面失效、選件與取料一致/skip、上料與側工作量、60 s 升級、中止簿記、相機深度查詢、無中止逐位元、seed 51 在 F004 下不鎖死、迴歸案例 170 s）；`test_f003.py` seed 51 改固定 `f004=False`（F003 情境在 F002 行為下發現）、`test_taskcell.py` 替身加入新介面；全套 **575 passed**；`ruff check` 通過。
- 報告：docs/test-reports/2026-12-09_F004.md；資料：data/2026-12-09_F004{,_cf,_demo}.json（逐回合快取 data/f004_runs/ 不入庫）。
- 媒體：docs/media/2026-12-09_F004.mp4/.gif（迴歸案例兩臂），以及 `_{key_stop,key_intervention,key_resume,key_old_intervention,camera_merge,timeline,joint_curves,shift_kpi,cells}.png`，新增二進位 ≈ 2.7 MB。
- Repo：.git 430 MB、models 104 MB、docs/media 236 MB（提交前）。
- 未解決（報告 §7）：相機合併偵測（被藏住的零件只能靠預觸發現、靠人員移除）；移動中零件在下降期間進入指墊範圍。
- 下一步：T306 人機協作安全（相依 T110、T305、F004 皆已完成）；建議同時考慮感知分層（合併偵測）。

## 2026-12-09（台北 20:38 排程，驗證與整備執行）｜QA
- 全套測試：`ruff check` 通過；pytest `d2d1a8f` **575 passed**（997.8 s，與重現並行），修正後 **576 passed**（1051.2 s）；最慢 test_f004 迴歸重播 73–78 s（最慢 4 項皆今日新增的班次測試）。環境 numpy 2.5.3（與今日三份報告相同）。
- 抽查重現（本次 2026-12-09_T305b、F004、F003；新增 `scripts/qa_t7_repro.py`，82 個工作）：
  - T305b λ_f = 20 seed 3：逐班紀錄 77 欄中 75 欄**逐位元相同**（另 2 欄為 F004 新增的空 `bans` 與牆鐘 `cam_ms`）。
  - F004 班次 λ_f = 20 seed 1（迴歸案例）、seed 2、λ_f = 10 seed 2：成品/分類/人員呼叫/停機/排除事件時刻與 JSON 逐項相同。
  - F003 受控試驗子集 32/32 逐位元相同（鎖死 6 → 0、拖走 ≤ 0.18 mm）。
  - **F004 新保留種子**：T208d 推移 45–66 20 → 20/22（0/0）、T304 新種子 10 → 11/12（0/1）；合計報告＋QA 96 對 0/5 無變差；證據式失效在新種子中仍未被觸發。
- 審查：T305b 恢復時間模型以獨立程式重算 12/12、17/17；Wilson 區間、期望可用率分解、損失模型、F004 配對統計由 JSON 重算一致；F003 機制對照 Bullet refreshContactPoints 成立。
  - **新增 F005**（T306 之前）：QA 新種子僅有的兩個失敗（seed 51、61，F002/F003/F004 三版共同）根因是 T208d 推移注入器把紅方塊瞬移進靜態治具後擋板（穿透 6.4／17.8 mm），
    接觸求解以 0.5／約 1.5 m/s 彈出、撞上綠柱 → 相機合併 → `unverified_remaining`。`scripts/qa_t7_fixture.py` 重建 95 個推移回合：只有這兩例重疊、86 個成功 0 例；既有報告數字不受影響。
    更正 F003 §5.3（seed 51）與 QA 12-08 對 seed 61 的歸因（F002、F003 報告加註）。
  - **修正**：T305b `fault_metrics`／`loss_model` 把跨班末的介入截在絕對時間 T 而非 t0 + T（t0 = 0.6 s）→ `window_downtime`、`loss_model(..., t0=)`＋回歸測試；
    只影響 λ_f = 10 seed 2：停機 477.9 → 478.5 s、A 0.735 → 0.734（條件平均 0.912 → 0.911）、損失模型合計 23.46 → 23.47 件（T305b/F004 報告加註，JSON 保留原始輸出）。
  - 小問題記錄：T305b §5.4 D 欄（設定值）與損失欄（實際停機含退回）基準不同（已加註）；`_check_banned` 升級時只取最後一筆排除的命中點。
- Repo：.git 432 MB、models 104 MB、docs/media 236 MB。今日新增二進位 3.05／4.40／2.75 MB，皆 ≤ 15 MB。
- 報告：docs/qa/2026-12-09.md；資料 docs/qa/data/2026-12-09_{T7_repro,fixture_overlap}.json。
- 需要 Dof 決定：F005 排在 T306 前是否同意；相機合併相鄰件是否另立修正項（F005 完成條件 (4) 會先統計實際頻率）；T304 時詢問的 demo 操作介面是否排入 ROADMAP。
- 下一步：F005（推移注入器靜態體間隙檢查＋旗標、重跑新種子），之後 T306 人機協作安全。

## 2026-12-10（台北 02:37 排程，開發執行）｜F005 修正：T208d 推移注入器落點的靜態體間隙檢查（完成 [x]；新增 F006）
- 依時段規則（02 時）為開發執行；ROADMAP 無 `[~]`，第一個待辦為 F005（QA 2026-12-09 插入，排在 T306 前）。
- 新容器重新安裝依賴：torch 2.15.0+cpu 先裝、其餘 requirements（numpy 保持容器預裝 2.5.3，與 F002–F004 報告相同）、pybullet 3.2.7 以 setuptools 69.5.1 `--no-build-isolation` 編譯。
- 實作：
  - `sixaxis/injectgeom.py`：物件頂點（長方體 8 角、圓柱外切 64 邊形）→ 鉛直範圍＋俯視凸包；兩凸多邊形 SAT 有號距離；`static_clearance` 對軸對齊靜態方塊（工作台以名稱排除、鉛直重疊 ≤ 1 mm 的支撐接觸不計）。純幾何，不推進模擬、不建形狀。
  - `CellFaultInjector._displace`：舊規則抽成 `_legacy_target`（與舊迴圈等價）；`static_check`（`GuardCell.inject_static`、`run_guard_cell/run_order(f005=)`）開時舊落點不重疊即原樣採用，重疊才改選 accept → best_clear → shrink（0.5 mm 步長縮短推移距離）→ blocked；兩種模式都記錄 `legacy_*`、`static_clear_mm`、`items_clear_mm`、`rule`。
  - 開發中修正：第一版替代落點可落在取料區外（T208d seed 76 被放到 y = 0.138 m，相機 ROI 截斷 → 置中失敗兩次升級；seed 51 也在區外），改為替代落點須留在 ZONE 內縮內並以 shrink 取代「只看靜態」的後備；受影響的 6 回合以改版重跑。
  - 舊注入器固定：t208d_report/media、t304_report、f001_report/media、f002_report/media、f003_report/media、f004_report、qa_t7_repro；`test_f003.py` seed 51 三回合、`test_f004.py::test_seed51_f004_no_lock`。
- 評估 `scripts/f005_report.py`（95 回合＋幾何驗證，4 行程 ≈ 47 分鐘，與 pytest 並行；替代規則改版後重跑 6 回合 2.5 分鐘）：
  - 幾何：QA 的 95 個舊落點重疊分類與 PyBullet getClosestPoints 95/95 一致（只有 seed 51 −6.54、61 −18.21 mm）；PyBullet − 解析 0.022–0.769 mm 全 ≥ 0，受控 10/10 符合 1 mm 碰撞邊界圓角律 m(|cos ψ|+|sin ψ|−1)。
  - 逐位元：F002 JSON T208d s2、T304 P7 s25、F001 JSON s3、F003 cell s45 皆 4/4 相同；QA 種子 45–66 不重疊者 20/20 相同；新種子 67、68 開/關 2/2 相同；T305b λ_f = 20 seed 1–3 班次 3/3（12 欄）與 F004 JSON 相同；動畫回合 4/4 與評估相同。
  - 79 次推移中舊規則落點與 `fix_back` 重疊 6 次（7.6 %）；F005 落點重疊 0、最小間隙 0.32 mm；規則 legacy 73、accept 1、best_clear 2、shrink 3。
  - 成功率：T208d 45–66 22/22（QA 舊注入器 20/22）、67–100 32/34（失敗 77、92 皆為保留的「與鄰物重疊」舊落點）、合計 54/56（Wilson [87.9, 99.0] %；排除鄰物重疊假象 53/53）；T304 22/24（P1 s37 執行前正確拒絕、P7 s61 escalated）。
  - 重疊 6 回合配對：舊 2/6 → 新 5/6（b/c 1/4，p = 0.375）；T304 P7 s61 變差——shrink 把藍柱推到抵住擋板（0.32 mm）、離綠柱 2.09 mm → 相機合併 → 預觸兩次停止 → `pretouch_blocked` 正確升級；舊臂的成功依賴穿透 2.18 mm 的彈出把兩件分開。
  - 彈出速度（100 Hz）：seed 61 1.18 m/s、seed 51 0.48 m/s（QA 約 1.5／0.51）；F005 0。
  - 相機合併普查（只讀，分割影像真值）：舊規則自由空間落點 0/69 回合；排除注入假象 2/75 回合、11/635 張（間隙 3.07、2.09 mm）；鄰物重疊假象 3/4；T305b 故障班次 1/3（seed 1，2.43 mm）；舊注入器重疊臂 5/6。合併只在間隙 ≲ 3 mm 時出現，被藏住的零件必須被抓時需人員 → ROADMAP 新增 F006（感知分層），排在 T306 前。
- 測試：新增 `tests/test_f005.py` 11 項（SAT 距離 vs 暴力取樣、解析 vs PyBullet 與圓角律、鉛直重疊規則、舊規則等價、擋板重疊才改選、無重疊原樣、shrink/blocked、seed 61 落點、seed 1 開/關逐位元）；全套 **587 passed**（1374.8 s；第一版替代規則時 586 passed，1474 s 與評估並行）；`ruff check` 通過。
- 報告：docs/test-reports/2026-12-10_F005.md；資料：data/2026-12-10_F005{,_demo}.json（逐回合快取 data/f005_runs/ 不入庫）。
- 媒體：docs/media/2026-12-10_F005.mp4/.gif（seed 61、51 舊/新注入器上下並排），以及 `_{key_s61_eject,key_s61_after,key_s51_eject,key_s51_after,key_s61_old_end,key_s61_new_end,key_s51_old_end,key_s51_new_end,eject,geom,clearance,camera,joint_curves}.png`，新增二進位 ≈ 4.8 MB。
- Repo：.git 432 MB、models 104 MB、docs/media 241 MB（提交前）。
- 下一步：F006（相機合併偵測的感知分層），之後 T306 人機協作安全。

## 2026-12-10（台北 08:37 排程，開發執行）｜F006 修正：俯視相機把相鄰零件合併成一個偵測（感知分層）（完成 [x]；新增 F007）
- 依時段規則（08 時）為開發執行；ROADMAP 無 `[~]`，第一個待辦為 F006（F005 插入，排在 T306 前）。
- 新容器重新安裝依賴：torch 2.15.0+cpu、其餘 requirements（numpy 保持容器預裝 2.5.3，與 F002–F005 報告相同）、pybullet 3.2.7 `--no-build-isolation` 編譯；基準 pytest 587 passed（1117 s）。
- 實作：
  - `sixaxis/segment.py`：水平頂面核心（3×3 高度極差 ≤ 0.5 mm、≥ 400 px、σ ≤ 1.5 mm）＋合併判別 cores（≥ 2 核心或唯一核心低於頂面帶：凸體朝上的水平面必在最高處）／oversize（頂面高度合類別且凸包面積 > 1.5 × 類別頂面；單件上限 1.17）／residual（一致偵測輪廓∪與頂面帶平滑相連表面的凸包之外 ≥ 150 px、最遠 ≥ 25 mm）→ 核心長回頂面成零件偵測（split）、同類貼合 2-means 二分須合類別尺寸 ±4 mm（split2）、像素依俯視輪廓半平面距離歸屬（色度/像素數）、未解釋區域 → `source="unknown"`、consistent=False 障礙；手臂遮擋 > 50 px 的影像不分割、經手臂像素相連的同高核心合併。
  - `OverheadCamera(segment=)`、`detect` = `capture` + `detect_image(..., segment=)`、`Detection.source`；`CellConfig.seg_fix`/`ShiftConfig.seg_fix`（預設開）、`run_guard_cell/run_order(f006=)`；`OrderCell.check_blocking` 不把未知障礙當取物目標。
  - 受控試驗台 `segment.PairBench`（工作站＋兩相機、零件以精確俯視間隙擺放不推進模擬、`pair_offset`）。
  - 舊偵測固定：25 個既有報告/媒體腳本 48 處（t208a/t208d/t304/t305a/t305b/f001–f005/qa_t6/qa_t7/qa_t304）、`test_f003` seed 51、`test_f004` seed 51 與 170 s 迴歸重播。
  - 開發中依受控試驗修正三次判別（皆在回合重跑之前定案，之前的部分重跑作廢）：oversize 的「邊長 +8 mm」把側躺藍柱誤判 → 只留面積判據；residual 10 mm 門檻在傾斜 5–10° 單件誤觸發 12/48 → 25 mm＋平滑相連表面；傾斜鄰件比直立件高時直立件被藏（2/28）→ 「唯一核心低於頂面帶」。回合重跑第一版發現手臂橫過頂面切出兩核心（T304 P1/P7 s73，影像本會被丟棄）→ 遮擋影像不分割。
- 評估 `scripts/f006_report.py`（受控 1068 組 41 s／4 行程；回合 80＋班次 3＋驗證 2 ≈ 45 分鐘／4 行程，與 pytest 並行）：
  - 受控：成對 720 組合併 384；合併影像中零件找到 舊 178/768（23.2 %）→ F006 762/768（99.2 %，Wilson [98.3, 99.6] %），覆蓋 768/768，誤差中位 0.49、最大 0.78 mm；未合併 336/336 逐位元相同；單件 180 張（直立/傾斜 5–20°/側躺）觸發 0；側躺鄰件 45/45、傾斜鄰件 20/28 找到（其餘覆蓋）、三件成團 178/180。合併率 1 mm 內 ≈ 100 %、3 mm ≈ 36 %、6 mm 2–9 %。
  - F005 回合集：T208d 54/56 → 55/56、T304 22/24 → 23/24（P1 s37 照舊正確拒絕）；變化 4 回合：T304 P7 s61 escalated → success（F006 先分類綠柱）、T208d 92 escalated → success、T208d 76 與 T304 P7 s38 維持成功；無合併 75/75 與 F005 JSON 逐位元相同；b/c 0/2；`f006=False` 重跑 P7 s61、T208d 76 與 F005 JSON 2/2 逐位元相同。唯一失敗 T208d 77（注入假象造成兩藍柱貼合 → 未知障礙 → unverified_remaining，兩臂相同）。
  - 普查 1255 張（遮擋 89 張不分割）：真值合併連通區 178、判別觸發 178/178、零件找到 舊 173/357（48.5 %）→ 351/357（98.3 %）、覆蓋 357/357、誤分割 0、有變化的影像＝觸發的 178 張。
  - T305b λ_f = 20：seed 2/3 與 F004/F005 相同；**seed 1**：0 人員呼叫（舊 `pretouch_blocked`）、停機 0（舊 90.4 s）、報廢 0（舊 1）、成品 37（舊 35）——但藍#68 與紅#75（間隙 2.43 mm，紅件另一側護欄、前方擋料板）互相擋住所有抓取角，兩件「幾何上無候選」，ShiftCell「無事可做＝等待」不升級 → 靜默滯留（全長重播驗證：154.8 s 起 170 張影像 168 張含此對、最後 1774.4 s，班末 1805.7 s 兩件仍在原位未完成）→ **新增 F007**（ROADMAP，排在 T306 前；T306 相依加 F007）。
- 測試：新增 `tests/test_f006.py` 17 項（核心/手臂合併、半平面距離、oversize、二分、渲染受控 4 組 × 8 方向、同類貼合、單件與傾斜不觸發、側躺/傾斜鄰件、旗標、T304 P7 s61 場景）；全套 **604 passed**（1313 s，與評估並行）；`ruff check` 通過。
- 報告：docs/test-reports/2026-12-10_F006.md；資料：data/2026-12-10_F006{,_demo,_gallery}.json（逐回合快取 data/f006_runs/ 不入庫）。
- 媒體：docs/media/2026-12-10_F006.mp4/.gif（P7 s61、T305b seed 1 × 新舊，含相機偵測輪廓），`_{key_p7_camera,key_p7_end,key_shift_camera,key_shift_end,gallery,control,census,joint_curves}.png`，新增二進位 ≈ 3.5 MB。
- Repo：.git 437 MB、models 104 MB、docs/media 241 MB（提交前）。
- 下一步：F007（班次中抓取幾何互相阻擋的偵測與升級），之後 T306 人機協作安全。

## 2026-12-10（台北 14:37 排程，開發執行）｜F007 修正：抓取幾何互相阻擋（死結）在班次中不升級（完成 [x]）
- 依時段規則（14 時）為開發執行；ROADMAP 無 `[~]`，第一個待辦為 F007（F006 插入，排在 T306 前）。
- 新容器重新安裝依賴：torch 2.15.0+cpu、其餘 requirements（numpy 保持容器預裝 2.5.3，與 F002–F006 報告相同）、pybullet 3.2.7 `--no-build-isolation` 編譯（基準 pytest 中途停止以釋出 CPU；F006 紀錄 604 passed）。
- 先重播 T305b λ_f = 20 seed 1 到 246 s：藍#68 無候選（單獨時 1 個 ψ）、紅#75 連「只有護欄＋擋料板」都無候選（離擋料板 20 mm、離護欄 18 mm）→ 不是對稱的互相阻擋，而是紅件被治具卡住、藍件被紅件擋住。
- 實作：
  - `sixaxis/deadlock.py`：`closure`（貪婪閉包，不動點 R 與順序無關：單調性＋證明寫在模組說明）、`analyse`（ok/temporary/static/mutual/obstacle）、`suggest_removal`（釋放最多 → 單獨候選最少 → 最靠擋料板）、`point_poly_dist`；`DL_ESC` 60 s（與 F004 `BAN_ESC` 同）、`T_STALE` 60 s。
  - `ShiftConfig.deadlock_fix`（預設開）：`ShiftCell._check_deadlock`（每張影像分析一次並快取；R 成員計時只在被評估時更新）→ `grasp_deadlock` 人員呼叫；`ShiftCell.loadable` 只列有候選的胚料；`_track_dwell`（只讀靜止起點）；`shift_metrics["deadlocks"]`。
  - `ShiftFaultCell._clear_deadlock`（人員移走建議件；不一致偵測以真值輪廓 ± 3 mm 找件）、`final_audit` 新增 `_stuck`（deadlock/hidden）、受控試驗台 `belt_cell`。
  - 只在班次啟用（T208d/T304 不變）；舊行為固定：t305a/t305b/f003_shift_check/f004/f005/f006/qa_t6 報告與 media 腳本 13 處、`test_f004` 170 s 迴歸重播。
- 評估 `scripts/f007_report.py`（相機 486 組 255 s／1 行程；試驗台 8 組 ≈ 11 分鐘；班次 7 班 ≈ 58 分鐘／4 行程，與 pytest/動畫並行）＋`scripts/f007_shadow.py`（影子模式 2 班）：
  - 相機 vs 真值幾何：並排 306 組決策 298/306、每件 602/612（第一版橫向 ±20 mm 掃描 306/306、607/612）；角落 119/120；標稱排隊 60/60 無 R。不一致 8 組全在幾何邊界 ±1 mm 內（相機誤差 ≤ 0.70 mm）。邊界：並排 < 24–29 mm 互相阻擋（ZPA 停止間隙 19–20 mm 使靠板零件只能跨帶閉合）、紅/綠離護欄 ≤ 28 mm static、藍不會 static（夾持時指墊在 20 mm 護欄之上）。
  - 試驗台：A（seed 1 位姿）/B（並排 5 mm）/D（角落單件）F007 開 6.3 s 進 R、66.8 s 升級、156.8 s 人員移走建議件、剩餘件隨即分類/補料；關＝靜默；C（暫時阻擋）開/關逐位元相同、不升級。
  - T305b λ_f = 20：seed 1 218.2 s `grasp_deadlock`（藍 mutual、紅 static，建議紅）→ 人員移走紅#75 → 藍#68 分類；成品 35／分類 47／停機 90.4 s／報廢 1／可用率 0.9498＝F004 相同 KPI、診斷正確（F006：37／47 但 2 件靜默滯留）。seed 2/3 與 F006 JSON 相同；seed 4 開/關逐位元相同；seed 5 兩次推移故障把紅件推進角落 → 兩次真死結升級＋分歧後一次 part_lost，成品 24 vs 關 31、分類 48 vs 65；影子模式確認關閉臂紅#76/#82 從 704 s 靜默卡到班末。5 個 F007 班次：升級 3 次全為真死結、0 誤升級；暫態 R 1 段（seed 3 綠#72 static 49.4 s：ZPA 停止中橫向蠕移 3.2 mm 越過 28 mm 邊界，疑為接觸求解蠕移；距 60 s 門檻餘裕 10.6 s）；上料過濾觸發 0 次、班末稽核新增 0 件。
- 測試：新增 `tests/test_f007.py` 14 項（旗標、點–多邊形距離、單調性＋全排列不動點相同、並排互相阻擋 × 4 序對、暫時阻擋、角落 static 與 seed 1 幾何建議、排隊無死結、試驗台升級與清除/關閉臂靜默、人員未到時班末稽核 deadlock/hidden、暫時阻擋試驗台、無死結班次片段開/關逐位元相同）；全套 **618 passed**（1687.7 s，與班次評估並行）；`ruff check` 通過。
- 報告：docs/test-reports/2026-12-10_F007.md；資料：data/2026-12-10_F007{,_demo}.json（逐組快取 data/f007_runs/ 不入庫）。
- 媒體：docs/media/2026-12-10_F007.mp4/.gif（seed 1 150–330 s，上 F006／下 F007，相機輪廓依閉包狀態著色），`_{key_camera,key_end,control,bench,shift,joint_curves}.png`，新增二進位 ≈ 2.2 MB。
- Repo：.git 440 MB、models 104 MB、docs/media 246 MB（提交前）。
- 限制：每次升級為 90 s 保護停止（假設值），seed 5 KPI 因此低於舊行為（舊行為的產出來自靜默留件）；人員處置＝報廢；持續門檻 60 s 與唯一暫態段 49.4 s 餘裕不大。降低升級代價（人員不全線停止進入取件）屬 T306。
- 下一步：T306 人機協作安全（SSM 分區降速／停止；相依 T110、T305、F004、F007 皆完成）。

## 2026-12-10（台北 20:37 排程，驗證與整備執行）｜QA
- 全套測試：`ruff check` 通過；pytest `770cec4` **618 passed**（2061.1 s，與重現並行、4 核滿載），修正後 **619 passed**（1878.6 s）；最慢 test_f007 試驗台 145 s、test_f004 迴歸重播 116 s。環境 numpy 2.5.3（與今日三份報告相同）。
- 抽查重現（本次 2026-12-10_F007、F006、F005（經 F006 同一路徑）、2026-11-01_T002；新增 `scripts/qa_t8_repro.py`，40 個工作 ≈ 55 分鐘／3 行程）：
  - F007：相機 vs 真值 486 組 control 區段、試驗台 A/C 開關＋D 開 5/5、班次 seed 1（F007 開）整份紀錄**逐位元相同**。
  - F006：受控 1068 組 control 區段、回合 T208d 61/76/77/92＋T304 P7 s61 5/5 **逐位元相同**。
  - T002：FK/IK/Jacobian/逆動力學/能量守恆數值與 JSON 逐位元相同（只差計時、媒體大小、1e-17 級 σ_min）。
  - 新保留種子：T208d 推移 101–112 × F006 開/關 12/12 成功、兩臂逐位元相同（0 合併；舊規則落點重疊治具 1/12 → best_clear）；
    T305b λ_f = 20 seed 6（開/關）、7（開）各 1 次 `grasp_deadlock`，皆為推移故障把紅/綠件推到護欄角落（離護欄 15.7／23.2 mm）的真死結；seed 6 開/關在升級前逐位元相同，班末前 79 s 升級使成品 34 → 32。合計 7 班升級 5 次全為真死結。
- 審查：F007 單調性/不動點證明對照 `grasp_candidates` 成立、邊界幾何與控制掃描一致；F006 門檻推導（斜率 21°、側面 ≥ 3.1 mm/px、面積比 1.17）與 F005 SAT/圓角律成立；數字抽驗一致。
  - **修正（F007 缺口）**：升級時 R 全部成員標為已升級、旗標只在離開 R 時重設，人員一次只移走建議件 → 移走後仍在 R 的件永不再升級（只在班末稽核標 deadlock）。
    `scripts/qa_t8_rearm.py`（兩紅方塊各被一側護欄卡住、互不阻擋）：修正前另一件 6.9 → 400 s 留在 R 未再升級；修正後 `dl_rearm` 自介入結束重新計時，217.2 s 再升級、307.2 s 移走、稽核 0 異常。
    既有報告的升級都在一次移走後解除，修正後試驗台 A/B/D 與 F007 JSON 3/3 逐位元相同；回歸測試 `test_rearm_after_intervention`（修正前失敗、修正後通過）。
  - 觀察：班末前升級的產能代價（seed 6）、F007 關閉臂的班末稽核不檢查死結（比較時用影子模式）。
- Repo：.git 442 MB、models 104 MB、docs/media 246 MB。今日新增二進位 4.69／3.55／2.15 MB，皆 ≤ 15 MB；本次 QA 無二進位。
- 報告：docs/qa/2026-12-10.md；資料 docs/qa/data/2026-12-10_{T8_repro,F007_rearm,T002_repro}.json；F005/F006/F007 報告加 QA 補註，CLAUDE.md F007 段加 `dl_rearm`。
- 需要 Dof 決定：班末前形成的死結是否延到交班處理（建議 T306 一併決定）；T401 測試分層是否提前；demo 介面是否排入 ROADMAP。
- 下一步：T306 人機協作安全（SSM 分區降速／停止）。

## 2026-12-11（台北 02:37 排程，開發執行）｜T306a 人機協作安全——速度與分離監控（SSM）安全層與受控試驗（完成 [x]；T306 拆為 T306a/T306b，T306 [~]）
- 依時段規則（02 時）為開發執行；ROADMAP 無 `[~]` 與 Fxxx 待辦，第一個相依皆完成的 `[ ]` 為 T306（相依 T110、T305、F004、F007）。工作量大 → 拆成 T306a（安全層＋受控試驗，本次）與 T306b（班次整合）。
- 新容器重新安裝依賴：torch 2.15.0+cpu、其餘 requirements（numpy 保持容器預裝 2.5.3）、pybullet 3.2.7 `--no-build-isolation` 編譯。
- 實作：
  - `sixaxis/ssm.py`：ISO/TS 15066 保護分離距離 S_p（定速人員、等減速停止）與速度上限 v_lim(S)（二次式正根）、固定保護區 R_stop/R_warn/R_prot；機器人任一幾何點速度上界（連桿群剛體 |v_o| + |ω|ρ，ρ 由 PyBullet 碰撞 AABB 角點剛性附著）、`SpeedProfile` 前瞻窗；人員膠囊（運動學、碰撞遮罩 0）＋折線路徑、`Tracker`（掃描 40 ms、延遲 50 ms、截斷高斯 σ 15 mm，亂數 [seed, 306]）；`SSMLayer`（包 `wc.pre_step`、控制週期 10 ms、策略 none/stop/zone/ssm/trigger、真值只讀量測與停止事件）；試驗台 `SSMBench`（T006＋側台、T007 指令來回搬運）、`run_bench`、`stop_test`、情境。
  - `commands.Executor.override` → `_play_scaled`：路徑參數時間縮放 τ̇ = α（q̇ = q'α、q̈ = q''α² + q'α̇），路徑不變；`override=None` 走原播放（既有行為逐位元不變）。
  - 開發中修正：停止律原用即時前瞻窗 v̄_W(τ)，停止中窗前移納入停止路徑外的高速段 → a_s = 2 時 3 次停止超出 v/a_s 0.008–0.024 s（+7 %）；改為減速開始時凍結（min(即時, 凍結)）並寫出界限論證後全部符合。搬運段 `move_j tcp=` 回程換 IK 分支掃到工作台 → 固定上方關節解。人員視覺改圓柱（TinyRenderer 膠囊斑點）。
- 評估 `scripts/t306a_report.py`（calib＋stop 161 回合；intrude 256＋visits 65 回合 1609 s／4 行程，與動畫、pytest 並行）：
  - 校正：標稱 8 次搬運 45.30 s；速度上界最大 0.905 → v_max 0.95 m/s；上界 vs 包絡角點實際速度 3810 樣本 0 次低估（比值 ≥ 1.034、平均 1.17）。R_stop = 1.519、R_prot = 0.679、S₀ = 0.438 m。
  - 停止試驗（a_s 1/2/3/4 × 40 觸發，運動中各 30 次）：停止時間 120/120 ≤ v/a_s + T_cyc（a_s ≤ 3 全部 ≤ v/a_s；a_s = 4 一次 +3.0 ms）、角點位移 120/120 ≤ v²/2a_s、力矩使用率 ≤ 0.205、追蹤誤差 ≤ 4.1 mrad；160/160 解除後完成搬運。
  - 最壞闖入（8 方位 × 4 速度 × 2 相位 × 4 策略）：none 62/64 運動中接觸（最小 −0.293 m）；stop/zone/ssm 192 回合 0 接觸、運動中最小分離距離全部 ≥ C = 0.208 m（v_h ≤ 1.6：0.731 / 0.378 / 0.300 m；2.0 m/s 超出假設：0.462 / 0.286 / 0.234 m）。
  - 產能損失（8 次搬運，4 相位）：相鄰工位 stop 13.45 ± 0.27、zone 9.82 ± 2.27、ssm 6.39 ± 0.67 s；路過 2.94 / 2.06 / 0.93 s；共用工作點 A/B 11.8–14.3 s（人員佔用手臂必經點，三者皆須等待）。
  - 相圖：ssm 控制器樣本 6157 個，穩態超出 v_lim 0 個，超出者 233/233 都在減速中（最大 0.104 m/s，新掃描降低上限後的減速過程）。
- 測試：新增 `tests/test_t306a.py` 12 項（公式反函數/單調、twist 數值微分、包絡角點包住 PyBullet AABB 且速度上界 ≥ 角點速度 ≥ 連桿質心速度、人員路徑與感測延遲/雜訊截斷、α ≡ 1 覆寫重現原軌跡、停止試驗符合模型、ssm/zone 闖入 ≥ C、不監控會接觸、zone 降速遵守 v_red、detach 還原、前瞻窗涵蓋停止）；全套 **631 passed**（1775.3 s，與評估/動畫並行；最慢 test_f007 試驗台 146 s）；`ruff check` 通過。
- 報告：docs/test-reports/2026-12-11_T306a.md；資料：data/2026-12-11_T306a{,_demo}.json（逐回合快取與完整時間序列 data/t306a_runs/ 不入庫）。
- 媒體：docs/media/2026-12-11_T306a.mp4/.gif（2×2 策略並排：1.6 m/s 闖入＋相鄰工位作業），`_{key_intrude,key_near,series,phase,stop,intrude,productivity,joint_curves}.png`，新增二進位 ≈ 5.2 MB。
- Repo：.git 442 MB、models 104 MB、docs/media 252 MB（提交前）。
- 限制：參數為假設值；人員為單一膠囊、無遮擋/漏偵測；速度上界不分方向（保守）；只有 SSM（靜止接觸屬 PFL，不涵蓋）；班次中直接設定點的停止段尚未經覆寫。
- 下一步：T306b 班次整合（T305 換棧板/換箱/人員介入改為人員走入工作站、安全層取代全線保護停止，量測班次 KPI）。

## 2026-12-11（台北 08:37 排程，開發執行）｜T306b 人機協作安全——班次整合：人員實際走入工作站＋SSM 安全層（完成 [x]；T306 完成 → Phase 4 全部完成）
- 依時段規則（08 時）為開發執行；ROADMAP 唯一 `[~]` 為 T306（T306a 完成），接續 T306b。
- 新容器重新安裝依賴：torch 2.15.0+cpu、其餘 requirements（numpy 保持容器預裝 2.5.3，與 T305b/F007/T306a 報告相同）、pybullet 3.2.7 `--no-build-isolation` 編譯。
- 實作：
  - `sixaxis/ssmshift.py`：`CobotShiftCell(ShiftFaultCell)`——換箱/換棧板＝料箱滿即派遣人員、T_swap 內走入＋更換（完成時刻與 T305a 相同）後走出；人員介入保留 T305b 的 D（t_call + t_response 抵達站位、停留 Σt_fix、t_call + D 後第一個 tick 套用 T305b 處置），
    **不全線保護停止**（行為樹照常；夾爪故障/卡件才 `do_await` 原地等待，重置後同 T305b 退到門外）；人員出發前的新呼叫併入、出發後另派一人。
    站位 `ACCESS`（棧板/輸送帶末端/料箱 A/料箱 B/機台操作側）：膠囊離家具 ≥ 50 mm（路線全程）、在輸送帶相機視錐外（渲染驗證 > 40 點）、待命點離基座 4 m（> R_stop）。
  - `CrewLayer(SSMLayer)`：人員池（不足時動態增加、停放於地面下 10 m 外）；**安全監控的世界模型在另一個 DIRECT client**（手臂關節由編碼器鏡像、持握件代理體、人員/影子膠囊）——
    實測在物理世界新增 8 個碰撞遮罩 0 的膠囊就改變接觸求解順序（技能結束時刻差 0.05 s），改為分離世界後 none（只觀測）與 T305b 逐位元相同。損失時間 ∫(1−α)dt 逐人員作業歸因。
  - `ShiftFaultCell.sk_intervene` 拆出 `_operator_fix`/`_operator_retreat`/`_after_intervention`（行為不變，既有測試全過）、`belt_cell(cell_cls=, cell_kw=)`；`SSMLayer._move_humans` hook 與 `part_half`（預設不變）。
  - 開發中修正：待命點 3 → 4 m（班次速度上界 1.563 m/s → v_max 1.6、R_stop 2.52 m）；評估中發現重疊介入重複計入狀態原因（機台封鎖已由未處置介入涵蓋時新呼叫又加 60 s、站位被拉到機台側）→ 修正＋回歸測試，重跑受影響的 stop seed 2（其餘 14 班次檢查無重疊）。
- 評估 `scripts/t306b_report.py`（--calib seed 0 600 s；legacy/none/stop/zone/ssm × seed 1–3、30 分鐘、T_a 15 s、λ_f 20 次/h；4 行程 ≈ 2 小時，與動畫、pytest 並行；`--events` 重跑 ssm s1/s2 存停止事件明細，與評估逐位元相同）：
  - 重現：legacy 3 班次＝F007 報告（35/47、29/45、37/55）；none seed 3（無介入、37 次人員走入）與 legacy 整個班次逐位元相同。
  - 安全：none 運動中最小分離距離 10 / 62 / −28 mm（seed 3 料箱 A 換箱時穿過人員 28 mm、235 次接觸取樣）；stop/zone/ssm 0 接觸，最小 1.73 / 0.437 / 0.330 m（≥ C 0.208 m）。
    停止事件 stop 37、zone 93、ssm 205：stop/zone 全部在模型內；ssm 重跑 141 次中 1 次非 Executor 的夾持接觸瞬態（0.103 m/s、15 ms > T_cyc、0.21 mm）、1 次位移超出 1.1 µm。
  - 產能（相對 none，同種子）：ssm 成品 −3.7 ± 0.6、分類 −3.3 ± 1.5（總產出 −8.0 %）；zone −5.0 / −6.7（−12 %）；stop −6.0 / −6.7（−13 %）；損失時間 193 ± 23 / 226 ± 41 / 255 ± 76 s（每次走入 7.1 / 8.6 / 9.7 s）。
    棧板換板每次 19–21 s（三策略相同：站位在取料路徑旁 < S₀）；門外等待姿態的肘部（L3）離料箱 B 站位 0.243 m < S₀ → B 換箱時手臂不能啟動（133 次中 84 次）。
  - 介入不停線（none − legacy）：死結 seed 1 +2 成品/+2 分類、夾爪故障 seed 2 0/−1、seed 3 無介入；legacy → ssm 成品 −3.0 ± 1.7、總產出 −6.9 %（T305 的計時器換箱低估人員進場代價）。
  - 處置套用延遲（tick 邊界）平均 3–5 s、最大 11.2 s；死結升級 none 1 / ssm 2 / zone 4 / stop 5（手臂越慢帶上積壓越多，種子少不做因果結論）；15 班次班末稽核/換箱稽核 0 異常。
- 測試：新增 `tests/test_t306b.py` 9 項（站位/路線淨空與待命點 > R_stop、圓–矩形間隙幾何、作業時間軸、相機視錐（渲染）、動態人員池派遣/增加/停放與 S_est < S₀ 禁止啟動、
  死結介入人員走入（不停線、移走紅件、藍件被分類、≥ C）、夾爪故障等待與重置後恢復、none 與 T305b 逐位元相同（80 s 含一次走入）、重疊介入不重複計入狀態原因）；
  全套 **640 passed**（1747.5 s；最慢 test_f007 試驗台 122 s、test_t306b none 逐位元相同 79 s）；`ruff check` 通過。
- 報告：docs/test-reports/2026-12-11_T306b.md；資料：data/2026-12-11_T306b{,_demo}.json（逐班次快取 data/t306b_runs/ 不入庫，已加入 .gitignore）。
- 媒體：docs/media/2026-12-11_T306b.mp4/.gif（seed 1 0–330 s，左 stop、右 ssm，高處俯視）、`_{key_swap,key_operator,kpi,lost,separation,cumulative,series,joint_curves}.png`，新增二進位 ≈ 4.0 MB。
- Repo：.git 448 MB、models 104 MB、docs/media 255 MB（提交前）。
- 限制：參數/人員時間/站位為假設值；人員為定速膠囊、無遮擋；速度上界不分方向；非指令運動（預觸停止、夾持瞬態）不受縮放；處置在 tick 邊界套用；料箱 2 格使走入頻繁（損失約與走入次數成比例）；3 種子。
- 下一步：Phase 4 完成，接 Phase 5 T401 測試分層（pytest 標記 fast/slow/model）。本項的改進方向（避開人員站位的等待姿態、方向性速度上界、依人員位置排程）可另立 F 項。

## 2026-12-11（台北 14:37 排程，開發執行）｜T401 測試分層：pytest 標記 fast／slow／model（完成 [x]）
- 依時段規則（14 時）為開發執行；ROADMAP 無 `[~]` 與 Fxxx 待辦，Phase 4 已完成，第一個相依皆完成的 `[ ]` 為 T401（無相依）。
- 新容器重新安裝依賴：torch 2.15.0+cpu、其餘 requirements（numpy 保持容器預裝 2.5.3）、pybullet 3.2.7 `--no-build-isolation` 編譯；numpy 2.4.6 另以 `pip install --target` 裝在 scratch 目錄供版本比較。
- 實作：
  - `tests/conftest.py`：互斥三層 `tier_of`（model > slow > fast，fast 與 slow/model 同標報錯）；`pytest_collection_modifyitems(tryfirst=True)` 在 `-m` 選取前替未標記者加 `fast`（新測試預設 fast）；
    `sys.addaudithook` 監看 `open`：非 model 層測試開啟 `models/*.zip` → teardown 報錯（`-m "not model"` 不依賴模型檔）；終端「T401 測試分層」摘要（fast 單項 ≥ 5 s 提示、合計 > 300 s 警告）；`SIXAXIS_TIER_DUMP` 分層傾印。
    `pyproject.toml` 註冊標記＋`--strict-markers`。
  - 分界：未分層基準（6d11abd，640 passed、1470 s）逐項耗時以函式為單位掃描——10 s 分界 fast 合計 514 s、5 s 325 s 皆超過上限 → 3 s（fast 198 s）；88 個函式標 `@pytest.mark.slow`（`test_shiftfault.py` 補 import）。
  - model 層：7 個讀模型檔的既有測試標 `@pytest.mark.model`（門檻測試加 `record_property` 記錄成功率）；新增 `tests/test_models.py`：20 個已提交模型（T207a 14＋T205 無 DR 3＋T302b 感知 3）種子 1000–1019 重跑，對報告 JSON 同種子成功旗標。
  - `tests/test_tiers.py`（fast）：分層規則、strict 標記、稽核 hook 只記 models/*.zip、子行程收集驗證 `-m fast` 選取＝fast 層且讀模型的測試都在 model 層。另以臨時探針確認 guard 攔截（探針未入庫）。
  - `scripts/t401_tiers.py`（--baseline/--propose/--run/--regress/--plots）、`scripts/t401_write_md.py`（JSON → 報告＋README 分層表）；新增 `README.md`（安裝、三層指令、新測試規則、目錄）；CLAUDE.md 加分層與 numpy 說明。
- 發現：同種子回歸在 numpy 2.5.3 下 13/400 回合（9 個模型）與報告翻轉；以 numpy 2.4.6 重跑 **400/400 逐回合相同** → 翻轉全部來自 numpy 版本，推定 T205/T207a/T302b 報告為 2.4.6 產生；2.5.3 的翻轉在 pytest 內與獨立執行 20/20 相同。
  → model 層改為「有快照的 numpy 版本逐回合精確比對」（2.4.6＝報告、2.5.3＝T401 記錄的翻轉），未知版本用容許值（≥ 參考 − 2、翻轉 ≤ 4，依唯一跨版本資料的兩倍）。
- 測試結果（單行程、依序、無其他負載）：fast **514 passed 3.6 分（215 s）**（最終程式再跑 204 s）、slow **92 passed 20.2 分**、model **59 passed 3.3 分**（numpy 2.4.6 下亦 59 passed、3.2 分）＝全部 665 passed；`ruff check` 通過。
  既有門檻：T206 obstplace 在 2.5.3 下 0.05＝門檻 0.05（最接近失敗；2.4.6 下 0.10）。
- 報告：docs/test-reports/2026-12-11_T401.md；資料：docs/test-reports/data/2026-12-11_T401.json（基準與三層逐項耗時、model 屬性、兩版本 regress 快照）。
- 媒體：docs/media/2026-12-11_T401.mp4/.gif（分層執行重播，實測逐項耗時）、`_{durations,tiers,modules,model_regression}.png`，新增二進位 ≈ 0.7 MB。
- Repo：.git 451 MB、models 104 MB、docs/media 256 MB（提交前）。
- 限制：分界依參考機器量測；參數化測試以函式為單位分層（2 個函式共 4.4 s 的 < 3 s 參數項歸 slow）；guard 不涵蓋子行程讀檔；未知 numpy 版本的容許值只由一次跨版本資料推估。
- 下一步：T402 文件網站（GitHub Pages 首頁彙整各任務摘要、指標、動畫與報告連結）。

## 2026-12-15（台北 20:37 排程，開發執行）｜T402 文件網站：GitHub Pages 首頁（完成 [x]）
- 時段為 20 時（驗證與整備時段），但 PROGRESS 沒有 12-15 的開發紀錄（12-12～12-14 無任何紀錄）→ 依例外規則改為開發執行。ROADMAP 無 `[~]` 與 Fxxx 待辦，第一個相依皆完成的 `[ ]` 為 T402（相依 T401）。
- 新容器重新安裝依賴：系統 Debian setuptools 68 編譯 pybullet 在 install 階段失敗（`AttributeError: install_layout`）→ `pip install --ignore-installed "setuptools<70" wheel` 後 `--no-build-isolation` 重新編譯成功；torch 2.15.0+cpu、requirements（numpy 2.4.6）。
- 實作：
  - `sixaxis/docsite.py`（＋`docsite.css`/`docsite.js`）：`parse_roadmap`（階段/狀態/子項/續行）、`parse_index`（報告、`../media/` 連結、max N passed）、`verify_catalog`（條目完整、摘要 ≤ 90 字、2–4 個指標、quote 正規化後 ≥ 6 字且逐字在該任務報告、value ⊂ quote、報告檔存在）、
    `perturbation_control`（數字 +1 負對照）、WCAG `contrast`/`theme_tokens`、`collect`/`render_html`/`build`（決定性、無產生時刻）、`make_thumbs`（主要 MP4 40 % 時刻 → 寬 480 JPEG）。
  - `docs/site/catalog.json`：53 個已完成葉項目的一句話摘要＋164 個關鍵指標（T001 指定 T002 報告）；第一版由 ROADMAP 轉寫的 quote 被擋下 33 個（32 個措辭與報告不同、1 個太短），全部改為報告原句。
  - `docs/index.html`（單檔 101 KB、內嵌 CSS/JS、無外部資源）：統計磚、測試數成長圖（INDEX N passed）、5 階段 54 張卡片（摘要、指標、縮圖、報告/MP4/GIF/圖連結、階段報告摺疊）、F 修正項分組、搜尋、`<dialog>` 播放、深淺色主題、QA 報告清單；`docs/.nojekyll`；縮圖 `docs/site/thumbs/` 51 個 0.62 MB。
  - `scripts/t402_site.py`（產生/`--check`/`--draft`/`--stats`）、`scripts/t402_media.py`＋`scripts/t402_capture.js`（本機 HTTP 伺服器＋Node 版 Playwright 量測、截圖、導覽影格 → MP4/GIF、總覽圖）。
  - `tests/test_docsite.py`（fast 20 項 < 1 s）：可溯源、頁面最新且決定性、連結全部存在、59 份報告與 12 份 QA 全部被連結、每項卡片與指標上頁、縮圖規格、HTML 結構/alt/lazy/無外部資源、文字對比 ≥ 4.5、合成資料解析與 7 種錯誤偵測、負對照 ≥ 95 %、成長圖。
  - README 加網站連結與維護方式；CLAUDE.md 程式結構加 docsite 與「每次完成任務或 QA 後重新產生」規則。
- 量化：164/164 指標原文出處逐字存在；數字竄改負對照 162/162 抓到；419 個連結（相對 343＋blob 76）0 失效；桌面首屏 20 請求 279 KB、捲到底 52 請求 742 KB；手機無水平捲動（390 = 390）；JS 錯誤 0；13 組文字對比最低 4.68（淺色「進行中」）。
- 未完成：GitHub Pages 尚未啟用（repo `has_pages: false`，Pages 設定 API 經本環境代理回 403）→ 需 Dof 在 Settings → Pages 設定 Deploy from a branch：main /docs，網址 https://dofliu.github.io/6axisRobot/。
- 報告：docs/test-reports/2026-12-15_T402.md；資料：docs/test-reports/data/2026-12-15_T402.json（網站統計、負對照、對比）、`_capture.json`（瀏覽器量測）。
- 媒體：docs/media/2026-12-15_T402.mp4（27.5 s）/.gif（3.99 MB）、`_desktop/_phone/_dark/_overview.png`；新增二進位 ≈ 9.2 MB（含縮圖）。
- 測試：既有全套 665 passed（1714.6 s，numpy 2.4.6；fast 514／slow 92／model 59）＋新增 test_docsite 20 passed＝685 passed；`ruff check .` 通過。最慢：test_f007 seed1 103.0 s。Repo（提交前）：.git 438 MB、models 104 MB、docs/media 264 MB。
- 下一步：T403 使用手冊與範例（安裝、JSON 指令、跑任務、訓練/評估 RL、讀報告＋3 個可執行範例腳本）。

## 2026-12-16（台北 02:37 排程，開發執行）｜T403 使用手冊與範例（完成 [x]）
- 依時段規則（02 時）為開發執行；ROADMAP 無 `[~]` 與 Fxxx 待辦，第一個相依皆完成的 `[ ]` 為 T403（相依 T402）。
- 新容器重新安裝依賴：torch 2.15.0+cpu 帶入 setuptools 78，再以 `--ignore-installed "setuptools<70"` 疊裝造成新舊檔案混雜，pybullet 編譯 `cannot import name '_safe_license_file'` → 完整移除 setuptools、裝 69.5.1 後 `--no-build-isolation` 編譯成功（寫入手冊疑難排解）；numpy 2.4.6（requirements）。
- 實作：
  - `docs/MANUAL.md`（812 行，12 章＋目錄）：系統概觀（8 層架構、資料流）、安裝與驗證、運動學與動力學、JSON 指令（7 指令、JSON/DSL、求時規則、6 錯誤碼、dry-run/物理）、製程任務（T101–T112 入口與報告腳本、重跑報告覆寫原日期檔案的警告）、高階指令與主動判斷（文法、10 錯誤碼、規劃、OrderCell、班次/SSM、F 修正旗標）、RL（6 環境表、迴圈、train、評估慣例、numpy 版本）、動畫、讀報告（章節、JSON → 報告、重現、統計用語）、測試、疑難排解（10 項）、附錄（模組速查、工作站座標）。
  - `examples/`：`ex1_json_commands.py`（JSON/DSL → 解析 → 同起點 dry-run → 物理執行逐指令回報 → 放置誤差 → `programs/errors.json` 6 個錯誤案例；`--json` 含 10 ms 曲線、`--video`）、`ex2_high_level_order.py`（指令 → 正規形/正規說法 → 相機庫存 → 規劃 → OrderCell → 技能時間軸 → 終態 vs 預期；`--parse-only` 拒絕示範）、`ex3_rl_train_eval.py`（T204 最佳模型 vs 腳本 FSM：Wilson、McNemar；`--check-report` 逐回合對照 T204 JSON；`--train-seconds` reach SAC 訓練示範到暫存目錄）；三者私有暫存 URDF，`--video` 與否逐位元相同（實測）。
  - `tests/test_manual.py`（14 項）：`<!-- check -->`（5 個，fast）／`<!-- check-slow -->`（2 個物理）片段在子行程執行並逐行比對輸出（numpy 2.4.6）；反引號 repo 路徑存在、相對連結與 GitHub slug 錨點、`python3 scripts|examples/…` 的腳本與 `--選項`、環境 ID 註冊、錯誤碼表＝程式字串、`模組.名稱` 存在、第 5 章入口函式、附錄座標＝`scene.py`、README 連結。
  - `tests/test_examples.py`（9 項：fast 3、slow 4、model 2）：範例實際輸出依序包含手冊 `<!-- output:exN -->` 每一行（牆鐘遮蔽），另檢查放置誤差/夾持力/力矩上限、技能序列與 T304 完工 114.98 ± 1 s、規劃拒絕 INSUFFICIENT、與 T204 報告 50/50 逐回合相同、訓練示範產生 `_best.zip`/`_log.json` 且不動 `models/`。
  - `scripts/t403_report.py`（9 次範例執行 → JSON；`--manual-only`）、`scripts/t403_media.py`（`--videos`/`--plots`）；README 加手冊與範例、CLAUDE.md 程式結構加手冊維護規則；`pyproject.toml` `examples/*.py` 同 scripts 豁免 E501；`.gitignore` 加 `data/t403_runs/`。
- 量化（`scripts/t403_report.py`，numpy 2.4.6）：範例 1 JSON 程式週期 8.21 s（dry-run 預估 8.22 s）、放置 XY 0.46 mm、傾角 0.99°、錯誤案例 6/6；DSL 程式 7.65/7.65 s、0.34 mm；範例 2 P1 seed 1 success、完工 115.0 s、技能時間軸與 T304 §4 逐段相同；「同時」版 seed 3 74.2 s、0 段等待；「上料 9 件」規劃拒絕 INSUFFICIENT；範例 3 200 種子 RL 175/200 = 87.5 %（Wilson [82.2, 91.4]）、腳本 200/200，與 T204 報告逐回合成敗 200/200 相同、放置誤差差 0 mm；訓練示範 120 s 8753 步、測試 7/20。
- 開發中修正：範例 1 週期多算 0.3 s 落定時間、dry-run 起點與物理不同；範例 3 torch 預設多執行緒（200 回合 8.4 CPU 分）→ 單執行緒；測試抓到手冊 `scene.sim.render` 名稱與 `Inventory` 片段 KeyError；手冊/範例對 T202 收斂步數的錯誤描述（「數十萬步」→ 3 萬步達 90 %、4 萬步首次 100 %）。
- 測試：708 passed（2315.5 s，單行程，numpy 2.4.6；fast 550 項 277 s／slow 97 項 1703 s／model 61 項 332 s；最慢 test_f007 seed1 133.5 s）＝T402 的 685＋本項 23；`ruff check .` 通過。
- 報告：docs/test-reports/2026-12-16_T403.md；資料：docs/test-reports/data/2026-12-16_T403.json（範例 stdout 與結果；完整曲線在 data/t403_runs/ 不入庫）。
- 媒體：docs/media/2026-12-16_T403.mp4（53.1 s、2.16 MB）/.gif（3.38 MB）、`_key_ex{1,2,3}/_ex1_curves/_ex2_timeline/_ex3_results/_manual.png`、縮圖；新增二進位 ≈ 6.4 MB。docs/index.html 重新產生（T403 卡片＋3 個指標）。
- Repo（提交前）：.git 446 MB、models 104 MB、docs/media 271 MB。
- 下一步：T404 技術總報告（docs/FINAL_REPORT.md：全專案模型、方法、量化結果與限制、圖表索引、參考文獻）——Roadmap 最後一項。

## 2026-12-16（台北 14:37 排程，開發執行）｜T404 技術總報告（完成 [x]；ROADMAP 全部完成）
- 依時段規則（14 時）為開發執行；ROADMAP 無 `[~]` 與 Fxxx 待辦，唯一未完成項為 T404（相依 Phase 4，已完成）。
- 新容器重新安裝依賴：torch 2.15.0+cpu、requirements（numpy 2.4.6），依手冊疑難排解完整移除 setuptools 後裝 69.5.1，pybullet 3.2.7 `--no-build-isolation` 編譯成功。
- 實作：
  - `docs/FINAL_REPORT.md`（834 行）：摘要、9 章（緒論、系統架構、物理與數學模型、方法、量化結果 Phase 1–5＋F 修正、傳統 vs RL 綜合比較、驗證方法學與可重現性、限制、結論與未來工作）、
    附錄 A 圖表索引、附錄 B 61 份報告的動畫與 445 張圖檔索引、附錄 C 重現指令、43 筆參考文獻（每筆附本專案引用處）；圖 11（新繪 3：架構、Phase 2 拼貼、傳統 vs RL）、表 14（含「模型預測 vs 模擬量測」20 列、「何時用哪一種」）。
  - `sixaxis/finalreport.py`：數值溯源檢查（句/表格列的數值記號須以完整記號出現在該句連結的報告/程式中；無出處即錯；豁免標題/程式碼/數學式/日期/章節與圖表編號/文獻編號/nocheck）、
    負對照（最後一位 +1）、同行共現統計、連結與跨檔錨點、已完成葉項目涵蓋、圖表編號、文獻（第一作者須在所附專案檔案中）、自動段落（表 1 專案規模、附錄 A/B）。
  - `scripts/t404_final.py`（產生自動段落＋檢查＋JSON；`--check`）、`scripts/t404_media.py`（圖＋彙整動畫）、`scripts/t404_write_md.py`（JSON → 報告）；`tests/test_finalreport.py` 16 項（fast，< 1 s）。
  - catalog 加 T404 條目、網站重新產生（54 張卡片）；README、MANUAL 9.1、CLAUDE.md 加總報告與維護規則。
- 量化：645 個數值記號（significant 380、small 265）、143 個句/列全部可溯源到 59 個 repo 檔案；負對照 significant 272/380（71.6 %）、small 71/265；同行共現 331/380、該規則負對照 286/331；
  相對連結 947 個 0 失效、外部連結 0；54 個已完成項目全部涵蓋；文獻 43/43 被引用；檢查錯誤 0。
- 開發中修正：第一次檢查抓到 4 個溯源錯誤（T404 報告未產生 2、圖 3／表 8 說明的數字無出處 2）與 1 個表說判定；單元測試抓到記號回溯缺陷（`2.5D`→「2」、版本字串 2.4.6 拆出「2.4」，5 個假記號）；
  逐張目視檢查引用圖後改寫 6 處圖說；語意複核改正表 5 的 reach 動作維度與 percept 觀測描述（最終 T302b 模型未用非對稱 critic）、F 項來源的描述。
- 測試：**724 passed**（1675.7 s，單行程，numpy 2.4.6；fast 566 項 199.8 s／slow 97 項 1233.8 s／model 61 項 240.0 s；最慢 test_f007 seed1 96.5 s）＝T403 的 708＋本項 16；`ruff check .` 通過；`t404_final.py --check`、`t402_site.py --check` 通過。
- 媒體：docs/media/2026-12-16_T404.mp4（49.0 s、1.29 MB，既有任務動畫各 3 s＋可溯源指標字幕＋溯源統計片尾）/.gif（2.19 MB）、`_architecture/_phase2/_trad_vs_rl/_audit/_key_{T111,T305b,T306b}.png`、縮圖；新增二進位 ≈ 4.9 MB。
- Repo（提交前）：.git 453 MB、models 104 MB、docs/media 275 MB。
- 限制：溯源檢查是必要非充分條件（不保證語意對應；small 記號偵測力低）；文獻書目細節未線上核對；總報告不重新執行實驗，數字繼承各報告的條件（numpy 版本、種子數、假設參數）。
- 下一步：ROADMAP 全部完成。建議 Dof 關閉或調降此排程；若要繼續，可另立新階段（例如實機/高保真接觸驗證、RL 觀測加入估測時效、SSM 方向性速度上界），並在 GitHub 設定啟用 Pages。

## 2026-12-18（台北 01:30，互動 session，依 Dof 要求）｜ROADMAP 第二期擴充（Phase 6–9）
- 背景：12-17 14:37 排程確認 Phase 1–5 全部完成並停止；Dof 在同一 session 詢問延伸研究、學術價值，要求 30 頁成果簡報與 3 分鐘成果影片（皆已交付，未入庫），並要求把規劃寫入新 ROADMAP、繼續排程。
- ROADMAP 新增 4 個階段、28 個葉項目（執行順序＝檔案由上而下）：
  - Phase 6 文獻檢索與研究定位：T501 傳統 vs RL／sim-to-real／DR／示範學習、T502 任務層決策／失敗偵測恢復／SSM、T503 模擬器接觸模型／可重現性／AI 代理自動開發、T504 新穎性缺口與投稿規劃（3 篇論文 P1–P3）。
  - Phase 7 研究延伸實驗：T601a/b MuJoCo 跨引擎驗證、T602 RL 預算縮放（2×／4×／8×）、T603 感知估測時效＋動作歷史、T604 延遲／頻寬 DR、T605 學習式失敗偵測器、T606 SSM 方向性速度上界、T607 數位分身 what-if 工具、T608 LLM 高階指令前端（無 API 金鑰則 `[!]`）、T609 實機驗證協定與資料管線（實機執行需 Dof 設備）。
  - Phase 8 機器學習課程教材：T701 課程架構 → T702–T710 九個單元（迴歸、分類與門檻、非監督與異常偵測、神經網路學 IK／動力學、RL 基礎、模仿學習、泛化與穩健性、實驗設計與統計、ML 系統整合與安全），每單元講義＋可列印學習單＋notebook＋解答＋評分規準＋自動測試 → T711 期末專題、題庫、教師手冊。
  - Phase 9 論文撰寫：T801 P1 主動判斷層＋故障班次、T802 P2 傳統 vs RL（含 T601–T604 補強）、T803 P3 AI 代理自動開發實證研究。
- CLAUDE.md：目標加第二期說明；新增「Phase 6–9 規則」（文獻逐筆查核不得捏造、課程教材格式與測試、論文溯源與 AI 揭露、外部資源項目標 `[!]` 不阻擋、完成後更新 catalog 與 FINAL_REPORT 第 10 章）。
- 連動：`docs/index.html` 重新產生（82 張卡片）、FINAL_REPORT 表 1 自動段落更新（階段 9、已完成 54/82）。
- 下一步：排程下次開發執行從 T501 開始。

## 2026-12-18（台北 10:23 排程（手動觸發），開發執行）｜T501 文獻檢索 A：傳統規劃控制 vs 強化學習（完成 [x]）
- 依時段規則（10 時）為開發執行；ROADMAP 無 `[~]` 與 Fxxx，第一個相依皆完成的 `[ ]` 為 T501（相依：無）。新容器依手冊重裝依賴（torch 2.15.0+cpu、numpy 2.4.6、setuptools 69.5.1 → pybullet 3.2.7 編譯成功）。
- 實作（Phase 6 共用工具，T502/T503 沿用）：
  - `sixaxis/literature.py`：DOI → Crossref REST API、arXiv → arXiv API、無 DOI 的 PMLR/JMLR/NeurIPS → 出版頁 `citation_*` meta；逐識別碼比對標題（正規化 SequenceMatcher ≥ 0.93）、第一作者姓氏（相等）、年份；
    至少一個權威紀錄符合才通過，不符的識別碼剔除並記錄；BibTeX 只由權威紀錄產生（note＝查核日期＋來源 URL）；離線驗證（證據原句逐字在 arXiv 摘要、數據/貢獻句數字在原句/摘要、關係句數字在所連報告、md 引用在 bib、`src_hash` 防止查核後改候選）；BibTeX 解析與格式檢查；md 自動段落。
  - `scripts/lit_verify.py`（連網查核，快取 `data/lit_cache/` 不入庫，`--offline`）、`scripts/lit_write.py`（refs.bib＋md 自動段落，`--check`）、`scripts/t501_report.py`、`scripts/t501_media.py`。
  - `docs/literature/T501_trad_vs_rl.md`（查核方法、統計、5 類分類表：每篇一句話貢獻／與本專案的關係／可比較數據、T207/T303 結論 12 項一致與矛盾對照、對 Phase 7 與 P2 的啟示、剔除紀錄、證據原句與內容依據附錄）、`docs/literature/refs.bib`（68 筆）、`docs/literature/data/T501_{sources,verify}.json`。
  - `tests/test_literature.py` 12 項（fast、離線）；FINAL_REPORT 新增第 10 章「第二期延伸工作」（10.1 文獻）；catalog 加 T501、網站與總報告自動段落重新產生；CLAUDE.md 程式結構加文獻工具。
- 量化：69 筆候選、123 次識別碼查詢（DOI 44／arXiv 61／出版頁 18；最終連網 123 次請求 220.1 s），符合 118／不符 5／查無 0 → **68 篇通過**、1 篇剔除（OpenAI 魔術方塊論文：arXiv 第一作者為 OpenAI 非 Akkaya）、4 個次要 arXiv 識別碼剔除（預印本標題不同或為另一篇）；
  類別 A 12／B 6／C 13／D 22／E 15，2015–2026 年 63/68；可比較數據原句 70/70 逐字見於 arXiv 摘要；數字溯源 36／58／38 個記號 0 錯誤；負對照數據欄 22/22、貢獻句 14/17（整段摘要作參考時偵測力較低）。
  與本專案結論 12 項對照：一致 7、一致但算力條件不同 1、部分一致有反例 1、部分矛盾 2（Q-filter BC、非對稱 critic，皆條件不同的負面結果）、表面矛盾可解釋 1（DR：失效因子在 DR 範圍外 → 改寫為「範圍外的 DR 不提供穩健度」）。
- 開發中修正：第一作者原接受子字串（改為相等）；NeurIPS/AAAI 改 `@inproceedings`、PMLR 卷號取自出版頁 URL；3 個鍵改成與權威年份一致；NeurIPS 2017 HER 出版頁 meta 作者錯置（「Pieter Abbeel, OpenAI」）→ 出版頁為主紀錄且 arXiv 作者數相同時用 arXiv 作者；
  離線驗證抓到關係句的文獻年份被當數字、關係句有數字無連結、行內程式碼 `[@key]` 被當引用；Dulac-Arnold 2021 與 Jakobi 1995 原本只依標題撰寫，改取 Springer 出版頁摘要後改寫貢獻句（移除摘要未提及的挑戰清單）。
- 注意：`scripts/t404_final.py` 會覆寫 `docs/test-reports/data/2026-12-16_T404.json`（T404 報告的數字來源），本次執行後以 git 還原，只保留 FINAL_REPORT 自動段落的更新。
- 測試：**736 passed**（2094.7 s，單行程，numpy 2.4.6；fast 578 項 250.1 s／slow 97 項 1533.6 s／model 61 項 308.2 s；最慢 test_f007 seed1 122.6 s）＝T404 的 724＋本項 12；`ruff check .`、`lit_write.py T501 --check`、`t404_final.py --check`、`t402_site.py --check` 通過。
- Repo（提交前）：.git 424 MB、models 104 MB、docs/media 276 MB；新增二進位僅 1 張 PNG 153 kB（文獻資料 JSON/bib/md 共約 0.4 MB）。
- 報告：docs/test-reports/2026-12-18_T501.md；資料：docs/test-reports/data/2026-12-18_T501.json；圖：docs/media/2026-12-18_T501_overview.png（153 kB，文獻項目免動畫）。
- 下一步：T502 文獻檢索 B（任務層決策、失敗偵測與恢復、人機協作安全；≥ 30 篇）。

## 2026-12-18（台北 14:37 排程，開發執行）｜T502 文獻檢索 B：工廠任務層決策、失敗偵測與恢復、人機協作安全（完成 [x]）
- 依時段規則（14 時）為開發執行；ROADMAP 無 `[~]` 與 Fxxx，第一個相依皆完成的 `[ ]` 為 T502（相依：無）。新容器依手冊重裝依賴（torch 2.15.0+cpu、numpy 2.4.6、setuptools 69.5.1 → pybullet 3.2.7 編譯成功）。
- 實作：
  - `docs/literature/T502_judgement_safety.md`（查核方法補充、統計、5 類分類表：A 任務層 13／B 失敗偵測 18／C 監控恢復升級 10／D 故障注入與長時程評估 11／E SSM 18、
    第 4 節 T208a–d／T301／T305a/b／T306a/b／F 修正 10 列定位表、第 5 節對 T605／T606／T607／P1 的啟示、剔除紀錄、證據原句與內容依據附錄）、
    `docs/literature/data/T502_{sources,verify}.json`、refs.bib 併入（共 138 筆＝T501 68＋T502 70，T501 條目逐字不變）。
  - `sixaxis/literature.py`：Crossref 紀錄完全無日期時年份取自同一紀錄論文集/會議名稱中唯一的四位數年份（`year_source`）、Crossref 專書 → `@book`、
    無縮寫後綴的會議全名與 4 個期刊的簡寫（只影響出處欄顯示，T501 md 不變）。
  - `scripts/lit_report.py`（報告資料 JSON，含三種數字溯源的負對照與定位表判定統計）、`scripts/lit_media.py`（總覽圖，`--first-year`）——T502 起共用；
    `tests/test_literature.py` 新增 4 項（T502 完成條件、跨任務鍵唯一與 T501 條目不變、年份規則、@book 與出處簡寫）＋T502 參數化 2 項。
  - catalog 加 T502、網站重新產生（82 張卡片）；FINAL_REPORT 10.1 加 T502 段落、自動段落重新產生（`t404_final.py` 覆寫的 T404 JSON 以 git 還原）；CLAUDE.md 文獻工具說明更新。
- 量化：70 筆候選、92 次識別碼查詢（DOI 61／arXiv 28／PMLR 出版頁 3；最終連網 92 次請求 113.1 s），符合 91／不符 1／查無 0 → **70 篇通過**、0 篇整筆剔除、1 個次要識別碼剔除（行為樹專書的 arXiv 標題多「: An Introduction」）；
  年份 1961–2025、2015–2026 年 51/70、2024 年以後 5 篇；可比較數據原句 31/31 逐字見於 arXiv 摘要；數字溯源 24／23／38 個記號 0 錯誤，負對照數據 14/14、貢獻 11/11、關係句 6/19（所連報告篇幅大，偵測力低）；
  定位表：沿用 3（行為樹語意、廣義動量觀測器、SSM 保護距離公式）、同類 8、延伸 4（配對故障注入量化靜默失敗、故障班次 KPI＋解析損失模型、班次中的 SSM）。
- 開發中修正：第一次連網查核（65 筆、87 次查詢）63 通過、2 剔除——De Luca & Mattone 2003／2005 的 Crossref 紀錄沒有任何日期欄位 → 新增年份規則（名稱有兩個年份時不猜，單元測試）；
  PMLR 205 出版年 2023 → 鍵 `huang2023inner`；3 個鍵改成權威年份（`khalastchi2019fault`、`eysenbach2017leave`、`saunders2017trial`）；年份分布缺 2024– → 補 5 篇 2024–2025 執行期失敗監控與 SSM 研究；
  ScienceDirect 對自動請求回 403 → Elsevier 4 篇以 WebSearch 出版紀錄摘要為依據（附錄 B 註明）；識別碼一律先以 Crossref 書目搜尋/arXiv 標題搜尋取得（記憶中的 De Luca 2003 DOI 末碼錯誤、Svarny 2019 arXiv 編號不同）。
- 測試：**742 passed**（1687.7 s，單行程，numpy 2.4.6；fast 584 項 202.2 s／slow 97 項 1227.3 s／model 61 項 255.9 s；最慢 test_f007 seed1 95.0 s；全套跑完後只修改了一句文獻關係句的措辭（Kumar 2019：本專案人員感測不模擬遮擋），重跑相關的文獻／網站／總報告測試 54 passed）＝T501 的 736＋本項 6；`ruff check .`、`lit_write.py T501/T502 --check`、`t404_final.py --check`、`t402_site.py --check` 通過。
- Repo（提交前）：.git 425 MB、models 104 MB、docs/media 276 MB；新增二進位僅 1 張 PNG 160 kB（文獻資料 JSON/bib/md 約 0.6 MB）。
- 報告：docs/test-reports/2026-12-18_T502.md；資料：docs/test-reports/data/2026-12-18_T502.json；圖：docs/media/2026-12-18_T502_overview.png（文獻項目免動畫）。
- 下一步：T503 文獻檢索 C（模擬器接觸模型與跨引擎比較、可重現性與統計報告、LLM 程式代理／自動化科研；≥ 25 篇，並說明 F003/F005 類模擬器假象是否已被報告）。

## 2026-12-19（台北 02:37 排程，開發執行）｜T503 文獻檢索 C：模擬器接觸模型、可重現性與 AI 代理自動開發（完成 [x]）
- 依時段規則（02 時）為開發執行；ROADMAP 無 `[~]` 與 Fxxx，第一個相依皆完成的 `[ ]` 為 T503（相依：無）。新容器依手冊重裝依賴（torch 2.15.0+cpu、numpy 2.4.6、setuptools<70 → pybullet 3.2.7 編譯成功）。
- 實作：
  - `docs/literature/T503_sim_repro_agents.md`（查核方法補充、統計、5 類分類表：A 物理模擬器與接觸模型 14／B 跨引擎比較與保真度 14／C 模擬器假象與規格漏洞 5／D 可重現性與統計 20／E LLM 程式代理與自動化科研 22、
    第 4 節定位表 16 列（4.1 F003/F005 類模擬器假象 4 列、4.2 可重現性與統計 7 列、4.3 AI 代理開發 5 列）、第 5 節對 T601/T602/T604/T609/T709/P2/P3 的啟示、剔除紀錄、附錄 A 證據原句／B 內容依據）、
    `docs/literature/data/T503_{sources,verify}.json`、refs.bib 併入（共 213 筆＝T501 68＋T502 70＋T503 75，T501/T502 條目逐字不變）。
  - `sixaxis/literature.py`：arXiv/出版頁只有全名時多字姓氏（Le Lidec）以全名最後 n 字比對；Springer 非 LNCS 叢書簡寫 `SERIES_ABBR`、論文集縮寫修正 `ACRONYM_FIX`（SP → IEEE S&P）、全大寫姓氏顯示、7 個期刊簡寫（T501/T502 的 md 與 bib 不變，`lit_write.py --check` 通過）。
  - `scripts/lit_report.py`：第 4 節含 `### 4.x` 子節、儲存格內跳脫的 `\|`、判定關鍵詞由候選清單 `verdict_words` 指定（T502 報告資料重算逐項相同）。
  - `tests/test_literature.py` 新增 3 項（T503 完成條件、多字姓氏規則、出處／姓氏顯示）＋T503 參數化 2 項；catalog 加 T503、網站重新產生；FINAL_REPORT 10.1 加 T503 段落、自動段落重新產生（`t404_final.py` 覆寫的 T404 JSON 以 git 還原）；CLAUDE.md 文獻工具說明更新。
- 量化：85 筆初選 → 送查核前排除 9 筆（編輯導言 1、主題關聯弱 1、主題重疊 7）→ 76 筆第一次連網查核全部通過 → 移除 1 筆（Baker 2019：摘要未支持要引用的物理漏洞利用）→ 最終 75 筆、98 次識別碼查詢（DOI 45／arXiv 49／出版頁 4；最終連網 98 次請求 164.4 s），
  符合 98／不符 0／查無 0 → **75 篇通過**、0 剔除；年份 1927–2025、2015–2026 年 61/75、2024 年以後 15 篇；可比較數據原句 58/58 逐字見於 arXiv 摘要；數字溯源 70／57／29 個記號 0 錯誤，負對照數據 34/35、貢獻 29/31、關係句 6/18。
- 回答 ROADMAP 問題（第 4.1 節）：**F003 的機制**（PyBullet 持久接觸流形法向不隨持物轉動更新）在本次檢索的文獻中**未見報告**——文獻報告的是更一般的接觸數值近似偏差（Le Lidec 2024、Horak & Trinkle 2019、Kolbert 2017）與學習代理利用碰撞假象（Kadian 2020 SRCC 0.18）；
  **F005 的原理**（大穿透的位置修正注入速度）屬約束穩定化的已知性質（Baumgarte 1972、Cline & Pai 2003、Anitescu & Hart 2004），但「故障注入器本身製造物理假象」未見於故障注入文獻。定位表：沿用 4、同類 9、延伸 3、未見報告 2。
- 開發中修正：識別碼一律先以 Crossref 書目搜尋＋arXiv 標題片語搜尋取得（多字 AND 搜尋多數無結果）；Le Lidec 的 arXiv 姓氏解析為「Lidec」→ 多字姓氏規則；Kolbert（ISER 2016，Springer Proceedings in Advanced Robotics）被誤標「（LNCS）」、IEEE S&P 顯示為「SP」、Crossref 全大寫姓氏 → 顯示規則；
  離線驗證抓到 1 處關係句數字（求解器迭代數）無對應報告連結 → 刪除；Anitescu & Potra 1997、Baumgarte 1972 無任何開放摘要 → 只寫方法要旨並在附錄 B 註明；識別碼搜尋的暫存快取曾寫到 repo 內的 data/，提交前已刪除（CLAUDE.md 註明）。
- 測試：全套 747 項（2100.8 s，單行程，numpy 2.4.6；最慢 test_f007 seed1 121.6 s、test_f004 170 s 重播 89.2 s、test_t306b 78.5 s）＝T502 的 742＋本項 5。第一次全套 746 passed、1 failed（`test_auto_sections_up_to_date`：
  產生總報告自動段落後又為 ruff 改了測試檔行數 → 表中行數過期）；重新產生後重跑 `test_finalreport.py`、`test_docsite.py`、`test_literature.py` 全過；`ruff check .`、`lit_write.py T501/T502/T503 --check`、`t404_final.py --check`、`t402_site.py --check` 通過。
- Repo（提交前）：.git 425 MB、models 104 MB、docs/media 276 MB；新增二進位僅 1 張 PNG 146 kB（文獻資料 JSON/bib/md 約 0.4 MB）。
- 報告：docs/test-reports/2026-12-19_T503.md；資料：docs/test-reports/data/2026-12-19_T503.json；圖：docs/media/2026-12-19_T503_overview.png（文獻項目免動畫）。
- 下一步：T504 研究定位與投稿規劃（依 T501–T503 做新穎性缺口分析、3 篇論文的題目／貢獻／所需實驗／目標期刊與 AI 揭露規定查證；`docs/papers/PLAN.md`＋各論文 1 頁大綱）。

## 2026-12-19（台北 14:37 排程，開發執行）｜T504 研究定位與投稿規劃（完成 [x]）
- 依時段規則（14 時）為開發執行；ROADMAP 無 `[~]` 與 Fxxx，第一個相依皆完成的 `[ ]` 為 T504（相依 T501–T503 已完成）。新容器依手冊重裝依賴（torch 2.15.0+cpu、numpy 2.4.6、pybullet 3.2.7 編譯成功）。
- **請 Dof 決定（未自行調整 ROADMAP）**：
  1. **Phase 7 順序**：建議把 T605 → T607 → T801（P1 撰寫）移到 T601a 之前。P1 是唯一有固定截稿日的論文（IROS 2027，2027-03-01）；依排程估計，目前順序下 P1 初稿約 2027-01-12（餘裕 48 天），建議順序約 2026-12-21（餘裕 70 天），其餘項目完成日不變。維持目前順序也可行。
  2. **T602 設計**：改為每種子一路訓練到 8× 並在 1×／2×／4×／8× 存 checkpoint 評估（估計 50.0 核·時、19 次執行＋評估 1 次），各預算點分開從頭訓練需 87.4 核·時、33 次執行；obstplace 只在 1× 與 8× 加做。
  3. **投稿目標與 AI 撰寫**：查證結果——CASE 2027 明文禁止由生成式 AI 產生的稿件；Springer Nature 把「AI 獨立撰寫結果或討論」列為不允許；IEEE／RAS 與 Elsevier 允許但須揭露（且 AI 撰寫的程式碼須在方法節詳述）。
     因此 P1 首選改為 IROS 2027（原考慮 CASE）、P2 不投 RCIM（建模與模擬類論文一般不在範圍內）而投 Robotics and Autonomous Systems、P3 投 Empirical Software Engineering 但結果與討論須由人類作者撰寫。
     建議把 T801–T803 的產出定位為「供作者改寫的草稿＋每個數字的出處表＋AI 揭露聲明草稿」。
  4. **溯源檢查的盲點**：補充檢索找到 Alfaqeeh 等 2026——AI 代理論文的無依據數字約五分之四「存在於代理自己的檔案但出自錯誤條件」；本專案 T404 的溯源檢查只驗證存在性。建議 T801 起的論文溯源加入條件比對（`finalreport.cooccurrence` 的同列規則升級為檢查）。
- 實作：
  - `docs/papers/PLAN.md`：缺口分析（T501–T503 定位表 38 列 → 三篇論文的判定分布、缺口 G1–G8、最接近研究的判定、不可主張事項）、P1／P2／P3 的主張／貢獻聲明／既有證據／所需 Phase 7 實驗／限制／投稿目標、
    投稿目標查證表（自動段落）、T602 預算與排程（自動段落，由快照 JSON 產生）、建議與待 Dof 決定事項；`docs/papers/P1|P2|P3/OUTLINE.md` 一頁大綱（英文摘要草稿、章節與圖表對應既有媒體、待完成）。
  - `docs/papers/data/venues.json`：15 個投稿目標／出版者規定、54 個事實（已查證 46、沿用上一屆 7、查不到 1），每個附 https 網址＋逐字原句＋查證方式。
  - 最接近既有研究的補充檢索：71 次搜尋（WebSearch／arXiv API／Crossref）→ 每類 8 篇共 24 篇 → `lit_verify.py T504` 24/24 通過併入 refs.bib（共 237 筆，T501–T503 條目逐字不變）；
    `docs/literature/T504_closest_work.md`（分類表、對缺口的判定 6 列、對論文的影響）、`data/T504_{sources,verify,search_log}.json`。
  - `sixaxis/papers.py`（`check_venues`、定位表彙總、`t602_budget`、`schedule`、`check_doc`）、`scripts/t504_plan.py`（`--check`）、`scripts/t504_media.py`；`tests/test_papers.py` 13 項、`tests/test_literature.py` T504 1 項＋參數化 2 項。
  - 兩個子代理平行做投稿目標查證與反例檢索；其結果只當輸入：文獻全部再經權威查核，投稿事實逐一挑選並以 `check_venues` 檢查，Springer Nature 的分級另以 curl 取得原始頁面逐字確認。
  - catalog 加 T504、網站重新產生；FINAL_REPORT 10.1 加 T504 段落、自動段落重新產生（`t404_final.py` 覆寫的 T404 JSON 以 git 還原）；CLAUDE.md 加 `sixaxis/papers.py` 說明。
- 量化：缺口 G1–G8 無一被反例推翻；需修正的主張 2 處（P2「傳統勝出」須以任務範圍界定——同一手臂上只做運動規劃／到達的比較報告 RL 成功率較高；P3 溯源檢查只驗證存在性）；
  PLAN／三份大綱的數值記號 146／13／24／4 個溯源 0 錯誤、連結 0 失效、引用文獻鍵全部在 refs.bib。
- 測試：**763 passed**（兩批：不依賴文件狀態的 688 項 1719.3 s；文件狀態相關的 75 項在 INDEX／網站／總報告更新後重跑；fast 530 項 205.7 s／slow 97 項 1247.0 s／model 61 項 261.3 s；最慢 test_f007 seed1 99.5 s）＝T503 的 747＋本項 16；`ruff check .`、`lit_write.py T501–T504 --check`、`t504_plan.py --check`、`t404_final.py --check`、`t402_site.py --check` 通過
- Repo（提交前）：.git 426 MB、models 104 MB、docs/media 276 MB；新增二進位僅 1 張 PNG 140 kB（文件與資料 JSON 約 0.3 MB）。
- 報告：docs/test-reports/2026-12-19_T504.md；資料：docs/test-reports/data/2026-12-19_T504.json；圖：docs/media/2026-12-19_T504_plan.png（研究定位項目免動畫）。
- 下一步：依目前 ROADMAP 順序為 T601a 跨引擎模型一致性（MuJoCo）；若 Dof 採用建議順序則為 T605 學習式失敗偵測器。

## 2026-12-20（台北 02:37 排程，開發執行）｜T601a 跨引擎模型一致性（MuJoCo）（完成 [x]；T601 → [~]）
- 依時段規則（02 時）為開發執行；ROADMAP 無 `[~]` 與 Fxxx，第一個相依皆完成的 `[ ]` 為 T601a（相依：無）。Dof 尚未回覆 T504 提出的順序調整（T605/T607/T801 提前），依 ROADMAP 現有順序執行。
  新容器依手冊重裝依賴（torch 2.15.0+cpu、numpy 2.4.6、pybullet 3.2.7 編譯成功）＋`mujoco==4.2.0`；MuJoCo 離屏渲染另以 `apt-get install libosmesa6`（容器無 EGL／OSMesa）。
- 實作：
  - `sixaxis/mjsim.py`：`build_mjcf` 由 `SixAxisRobot` 的 pF/RF/com/R_in/I_diag/m **直接**產生 MJCF（不經 URDF；`inertiafromgeom="false"`、無阻尼/電樞、法蘭 site 無質量、可選 `flange_mass` 重現 URDF 佔位質量、UR 型外觀網格與碰撞基本形狀、渲染用地坪/天空）；
    `robots/ur5_like.xml`（`python3 -m sixaxis.mjsim`）；`MJRobot`（介面對應 PBRobot：FK／連桿座標系／質心／Jacobian／逆正動力學／質量矩陣／偏置／能量／自由擺動／力矩步進／渲染；`source="urdf"` 以 MuJoCo URDF 匯入器載入同一 URDF）。
  - `scripts/t601a_report.py`（參數、FK 1000、IK 往返、Jacobian＋奇異點、質量矩陣、逆/正動力學、自由擺動能量與軌跡分離、混沌放大、Erez 2015 式精度–速度、計算力矩控制轉移、效能 → JSON＋5 張圖，約 43 s）、
    `scripts/t601a_media.py`（左 MuJoCo 內建渲染器／右 PyBullet 並排＋移動游標的差異曲線：段 A 計算力矩控制追蹤圓、段 B 自由擺動 0.5 倍速）、`scripts/t601a_write_md.py`；`tests/test_mjsim.py` 10 項（fast，約 2 s）。
  - requirements.txt 加 `mujoco==4.2.0`；pyproject 對 `sixaxis/mjsim.py` 免 E501（同 urdf.py，XML 字串）；CLAUDE.md 技術棧、環境注意與程式結構；catalog 加 T601a、網站重新產生；FINAL_REPORT 新增 10.2 節、自動段落重新產生（`t404_final.py` 覆寫的 T404 JSON 以 git 還原）。
- 量化：MuJoCo（MJCF）vs robot.py：FK 5.7e-16 m、Jacobian 1.1e-15、質量矩陣 4.0e-15 kg·m²、逆動力學 3.6e-14 N·m、正動力學相對 1.4e-13、IK 往返 7094 組解以 MuJoCo FK 驗證殘差 8.7e-13；RK4 1 ms 自由擺動 2 s 差 2.3e-11 rad、能量漂移同為 7.33e-06 J。
  **T002 的三個差異找到原因**：(1) PyBullet 逆動力學 1.3e-05 N·m／質量矩陣 8.8e-07 ＝ URDF 法蘭 1e-6 kg 佔位質量（PB − robot 減去 MuJoCo 只加此質量的效應剩 4.3e-14；設 0 後 2.1e-14；陷阱：PyBullet 逆動力學樹於第一次查詢時快取，之後改質量無效）；
  (2) PyBullet FK 5.5e-08 m ＝ `getLinkState` 輸出連桿座標系的單精度換算（同一呼叫的質心 7.1e-16 m、Jacobian 6.7e-16；q = 0 時 link2 誤差恰等於 float32 捨入 3.060341e-09 m）；
  (3) 2 s 發散 5.40 rad（本次重現）＝半隱式歐拉一階誤差（0.1 ms 在 0.5 s 為 6.2e-04 rad）× 混沌放大（0.5→2 s 再放大 1798 倍、2 s 總放大 3.63e+04、有限時間 Lyapunov 5.25 s⁻¹）。
  PyBullet 步進＝半隱式歐拉：同 URDF 同步長與 MuJoCo Euler 2 s 後差 2.7e-10 rad、能量漂移前 10 位小數相同；MuJoCo implicitfast 在無阻尼模型與 Euler 逐位元相同。精度–速度：歐拉收斂階 0.99、RK4 4.03；
  同一計算力矩控制器在 PB 與 MJ Euler 受控體差 1.5e-07 rad、換 MJ RK4 差 8.7e-05 rad。效能：MuJoCo 逆動力學 5.5 µs、質量矩陣 6.3 µs（robot.py 148／907 µs）。
  → 剛體模型不依賴 PyBullet；跨引擎差異主要來自積分器與步長，T601b 比較接觸情境須統一兩引擎的積分器與步長（或分開報告積分器的貢獻）。
- 開發中發現：最初以為把 PyBullet 法蘭質量設 0 不影響逆動力學差異（先查詢過一次 → 快取），改為建立實例後立即設 0 才確認原因（報告列為陷阱並以 JSON 重現）；MuJoCo URDF 匯入需關接觸（否則 `mj_inverse` 含碰撞幾何重疊的約束力，數值爆大）；
  段 B 動畫最初放地面時手臂擺到地面下看不到 → 兩引擎渲染都不放地面。
- 測試：**773 passed**（兩批：不依賴文件狀態的 737 項 1658.2 s，單行程，numpy 2.4.6；fast 579 項 198.7 s／slow 97 項 1207.1 s／model 61 項 246.5 s；最慢 test_f007 seed1 97.9 s；
  文件狀態相關的 test_docsite／test_finalreport 36 項在 INDEX／網站／總報告更新後重跑）＝T504 的 763＋本項 10；`ruff check .`、`t404_final.py --check`、`t402_site.py --check` 通過。
- Repo（提交前）：.git 425 MB、models 104 MB、docs/media 280 MB；新增二進位約 4.5 MB（GIF 2.98 MB、MP4 0.67 MB、PNG 8 張 0.9 MB）。
- 報告：docs/test-reports/2026-12-20_T601a.md；資料：docs/test-reports/data/2026-12-20_T601a.json、_media.json；動畫：docs/media/2026-12-20_T601a.gif/.mp4。
- 下一步：T601b 接觸情境雙引擎比較（T005 夾持力轉折、T109 倒角滑入力比、F003 持物旋轉後鬆爪、T108 觸地超越量；PyBullet vs MuJoCo vs 解析模型，統一積分器與步長）。若 Dof 採用 T504 建議順序則改為 T605。

## 2026-12-20（台北 14:37 排程，開發執行）｜T601b1 夾持接觸的跨引擎比較（完成 [x]；T601b → [~]，新增 T601b2）
- 依時段規則（14 時）為開發執行。ROADMAP 的 `[~]` 為 T601，子項 T601b 尚未開始；PROGRESS 無今日 10:37 的紀錄（02:37 已完成 T601a）。
  T601b 有 4 個接觸情境，每個都要建一個 MuJoCo 場景，太大 → 拆為 T601b1（夾持接觸：T005 夾持力轉折、F003 鬆爪鎖死）與 T601b2（力控接觸：T109 倒角滑入力比、T108 觸地超越量），本次做 T601b1。
  新容器依手冊重裝依賴（torch 2.15.0+cpu、numpy 2.4.6、pybullet 3.2.7 編譯成功、mujoco 4.2.0、libosmesa6）。
- 實作：
  - `sixaxis/mjsim.py::build_mjcf` 加 5 個插入點（`tool_xml/world_xml/tail_xml/option_attrs/collision_attrs`，預設空，ur5_like.xml 逐字不變）。
  - `sixaxis/mjgrasp.py`：`MJGraspScene`＝T005 `GraspScene` 的 MuJoCo 對應（同夾爪尺寸/質量/慣量、同計算力矩控制 ω_n 60、指 `<position>` 致動器力飽和＝PB 位置馬達、兩指等式約束＝GEAR、所有 geom 摩擦 0.8＝PB 乘積 0.8）；
    同介面 → `graspsim.run_pick_lift(scene=)`、`hold_slip`（＝`static_slip`）、`release_seq`（＝`release_trial(fix=False)`）兩引擎跑同一序列；接觸變體 `CONTACT` 6 種；`creep_prediction`（軟約束蠕滑的無擬合預測，推導在檔頭）。
  - `scripts/t601b1_report.py`（834 次執行，PB 4 行程平行約 2.5 分鐘；`--summary` 由逐筆 rows 重算）、`t601b1_media.py`（左 MuJoCo／右 PyBullet 並排）、`t601b1_write_md.py`；`tests/test_mjgrasp.py` 9 項（fast 8、slow 1）。
  - pyproject 對 `sixaxis/mjgrasp.py` 免 E501（MJCF 字串，同 mjsim.py）；CLAUDE.md 程式結構；catalog 加 T601b1、網站重新產生；FINAL_REPORT 10.2 加 T601b1 段落、自動段落重新產生。
  - `sixaxis/docsite.py`：ROADMAP 解析支援第三層子項（編號 `T601b1`、以縮排堆疊決定父項）。原本 `[TF]\d{3}[a-z]?` 讀不到 T601b1，網站檢查報「catalog 條目不在葉項目中」；其餘 87 個項目的解析不變，`tests/test_docsite.py` 加 1 項多層解析測試。
- 量化（判定表見報告 §5.6）：
  - **與引擎無關**：靜態夾持力轉折 F* MuJoCo 6 種設定 1.230–1.235 N、PyBullet 1.295 N（第一次夾住 1.260 N，之後仍有 3 次掉落＝非單調），解析 1.226 N；PyBullet 重跑 T005 表 10 個值逐位元相同。
  - **PyBullet 專屬**：
    - 「夾得住就不滑」：MuJoCo 以等速蠕滑（3 N 時 1 s 下滑 pyr 5.47、ell 2.98、ell10 0.298、ell_tc4 0.707 mm，noslip ≈ 0）。
      本項推導 v = m g / Σ(B/R)(u·ẑ)²（R、B 讀自 efc_R/efc_KBIP，無擬合），橢圓錐最大誤差 0.38 %，impratio 1→20 比值 20.00，與步長無關。
      金字塔錐只在 F ≥ 2F_min = 2.45 N 成立：逐列邊力顯示 2.4 N 時鉛直對反向邊為 0、2.5 N 起 > 0。
    - 40 N 取放：PB 穿透 0.01 mm、滑移 ≤ 1.2 µm；MuJoCo 預設穿透 1.3–6.1 mm、pyr／ell 滑移 2.6–6.6 mm。
    - **F003 鬆爪鎖死**：PyBullet 18/132（反向點 89 次全在 |Δψ| > 90°，鎖死全部兩指皆有；與 F003 快取 132/132 相同）；MuJoCo 0/264、接觸法向夾角 ≤ 0.14° → 證實為 PyBullet 持久流形假象。
  - **需註明**：T005 快速抬升「轉折包含解析 1.68 N」只在 0.5 N 粗網格成立；細分後 PyBullet 1.8–2.0 N（+7–19 %），MuJoCo 橢圓錐 1.6–1.7 N。
- 開發中發現：
  - MuJoCo 摩擦取兩 geom 最大值（PB 取乘積）→ 全部設 0.8；MuJoCo 4.2 沒有 multiCCD 啟用旗標（已預設啟用）。
  - 金字塔錐的蠕滑預測在 F < 2F_min 失準 → 查逐列邊力，找到法向力由鉛直/水平兩對邊分擔的機制，邊界改為記錄在 JSON 的量測。
  - MuJoCo 閉合撞擊（兩引擎的指都以 4.0 m/s 閉合，PB 未強制 URDF 0.15 m/s）時，指墊暫時深入物件（峰值行程 39.8 mm vs PB 12.0 mm），1.6° 偏角的藍柱被撞轉 92°。
    同時發現 PyBullet 閉合後保留初始偏角（F003 的前提），MuJoCo 會把偏角壓回約一半。
  - 渲染模型重複定義地坪 → 改為 build_mjcf 的地坪並在渲染時關閉其碰撞（有無渲染的 MuJoCo 物理逐位元相同）。
  - 報告初稿有 3 處數字來自臨時探查（邊力比例、noslip 的水平位移、閉合峰值）→ 改為報告腳本的正式量測（edges/decomp/close），報告數字全部來自 JSON。
  - 修正一處過度結論：蠕滑不是與 F 完全無關（F 經穿透改變阻抗），提高夾持力只能略降、不能消除。
- 測試：**783 passed**（兩批：不依賴文件狀態的 746 項 1659.5 s，單行程，numpy 2.4.6；fast 587 項 200.0 s／slow 98 項 1206.2 s／model 61 項 248.7 s；最慢 test_f007 seed1 98.6 s；文件狀態相關的 test_docsite／test_finalreport 37 項在 INDEX／網站／總報告更新後重跑）＝T601a 的 773＋本項 tests/test_mjgrasp.py 9＋docsite 多層解析 1；`ruff check .`、`t404_final.py --check`、`t402_site.py --check`、`t504_plan.py --check` 通過
- Repo（提交前）：.git 383 MB（本容器為淺層 clone，與先前紀錄不可直接比較）、models 104 MB、docs/media 285 MB；新增二進位 4.4 MB（GIF 3.13 MB、MP4 0.43 MB、PNG 7 張 0.94 MB）。
- 報告：docs/test-reports/2026-12-20_T601b1.md；資料：docs/test-reports/data/2026-12-20_T601b1.json、_media.json；動畫：docs/media/2026-12-20_T601b1.gif/.mp4。
- 下一步：T601b2 力控接觸雙引擎比較（T109 倒角滑入力比、T108 觸地超越量）。T504 提出的順序調整（T605/T607/T801 提前）仍待 Dof 決定。

## 2026-12-21（台北 02:37 排程，開發執行）｜T601b2 力控接觸的跨引擎比較（完成 [x]；T601b、T601 → [x]）
- 依時段規則（02 時）為開發執行。ROADMAP 的 `[~]` 為 T601 → T601b，唯一未完成子項 T601b2（相依 T601b1 已完成）。新容器依手冊重裝依賴（torch 2.15.0+cpu、numpy 2.4.6、pybullet 3.2.7 編譯成功、mujoco 4.2.0；libosmesa6 需先 `apt-get update`）。
- 關鍵前提：T109 倒角與 T108 觸地的接觸力**原本就不是 PyBullet 算的**（T109＝自寫罰函數＋錨點摩擦、T108＝Winkler 解析外力），PyBullet 只負責手臂 → 分兩層比較：(1) 只換手臂引擎；(2) 改由引擎原生接觸計算接觸力。
- 實作：
  - `sixaxis/mjforce.py`：A 倒角台 `MJChamferBench`（孔＝72 個凸扇形網格、每片中線上精確；銷＝圓柱自由體；RCC 力用同一個 `PegBody._rcc` 以 `xfrc_applied` 施加；50 µs）、`chamfer_penalty`（＝T109 報告腳本的 `chamfer_bench`，逐位元重現 T109 JSON）、`chamfer_mj`（滑動段逐點接觸：點數、方位角弧、摩擦飽和度 η、穿透）、`chamfer_pb_probe`；
    B 觸地 `MJFinishCell`（＝`FinishCell` 的 MuJoCo 版，共用 `_adm_step/_ref_from/move_j`、雜訊序列相同）、`touchdown_seq`（＝`finish()` 規劃到觸地完成；PyBullet 上與原函式觸地段逐位元相同）、接觸 6 種（pb_w/mj_w/mj_wd/mj_m01/mj_m90/mj_def）、
    一維模型 `predict_touchdown_1d`（spring＝T108 `predict_touchdown` 逐位元相同；soft＝本項推導的 MuJoCo 軟約束律 F = max(0, (K d x + B ẋ + a₀)/(1/Λ + R))、靜態剛性 K d²/((1−d)Â)；K、B、Â 讀自 efc_KBIP/efc_diagA，無擬合）、`impedance`（solimp 函數）。
  - `sixaxis/finishing.py`：`FinishCell(urdf_path=)`（私有暫存 URDF 以平行執行；預設行為不變）。pyproject 對 mjforce.py 免 E501。
  - `scripts/t601b2_report.py`（274 次執行 265 s／4 行程；`--summary` 由逐筆 rows 重算）、`t601b2_media.py`、`t601b2_write_md.py`；`tests/test_mjforce.py` 11 項（fast 6、slow 5）。
  - CLAUDE.md 程式結構；catalog 加 T601b2、網站重新產生；FINAL_REPORT 10.2 加 T601b2 段落、自動段落重新產生。
- 量化：
  - **T109 倒角力比**：MuJoCo 硬接觸（solref 1 ms）金字塔／橢圓錐在 μ 0–0.5、e 0.4–1.0 mm 與 Coulomb (1+μ)/(1−μ) 最大差 0.05 %／0.04 %（T109 原模型 0.46 %）→ 與引擎無關（硬接觸時）。
    MuJoCo 預設接觸偏離且方向相反：pyr −6.0 %（μ 0.5 時 −18.6 %），機制＝摩擦未飽和 η 0.912（(1+ημ)/(1−ημ) 1.7538 vs 接觸力算 1.7583）；ell +3.3 %（μ 0 也 +2.0 %），機制＝穿透 24.4 µm 使接觸展開成 9 點、φ_rms 11.2°。noslip 無效、tc 4 ms 降到 +0.31 %、步長 25 µs 不變（偏差是模型性質）。
    PyBullet 原生接觸不可用：圓柱銷卡在倒角入口（軸向 496 N，接觸點半徑 5.66–5.73 mm ＜ 孔徑 6.08 mm → 碰撞幾何膨脹 ≈ 0.4 mm ≫ 間隙 80 µm）、凸包銷＋邊界 0 停在頂面上方 → 支持 T109 自寫接觸模型。
  - **T108 觸地超越量**：PyBullet 版與 T108 JSON 12 格逐位元相同；只換手臂引擎（同一 Winkler）最大差 0.05 個百分點 → 手臂引擎無關。
    原生接觸不是彈簧：同靜態剛性、阻抗 0.9 時彈簧模型差 19.8 個百分點（k_e 5e4：13.5 % vs 3.3 %）；預設接觸與 k_e 無關（靜態剛性 96765 N/m，D 600 時 2.7 %）；阻抗 0.01 時＝彈簧＋感測晚 1 步（與 mj_wd 差 0.15 個百分點）。
    軟約束一維模型在 k_e ≤ 2e5 預測三種原生接觸誤差 ≤ 2.5 個百分點（k_e ≥ 5e5 失準，同 T108 彈簧模型在穩定邊界的失準）。原生接觸的約束力只能步後讀出 → 力前饋晚 1 步：5e4 +1.1、2e5 +2.2 個百分點，k_e 1e6/D 600 失穩（180.3 % vs 47.6 %）。
- 開發中發現：
  - 第一次執行 summarize 因 e·1e3 的浮點尾數（0.8000000000000002）找不到 e = 0.8 而中斷、未存 rows → 改為任務值覆寫並在彙總前先存 JSON，重跑一次（265 s）。
  - MuJoCo 4.2 的 Python 綁定沒有 `efc_diagApprox`，改名為 `efc_diagA`；實測 R = (1−d)/d·efc_diagA 且 efc_diagA＝body_invweight0（0.2445），不是實際 A（Λ_n 4.94 kg → A 0.202）——一維模型因此分開用 Λ_n 與 Â。
  - 負值 solref 的語意以回讀驗證：MuJoCo 取 K = −solref₀/d_max²（測試 `test_matched_stiffness_readback`）。
  - 原生接觸的 d₀ = 0.9 模擬在 k_e 5e4 的超越量 13.5 % 先以為是錯誤（彈簧模型 3.7 %），推導軟約束律後一維模型給 13.2 %（無雜訊 12.9 %）→ 是 MuJoCo 軟約束的「瞬時傳遞」性質。
  - D = 4000（k_e 2e6 臨界阻尼）時導納外環顯式離散本身不穩（D·dt/M = 2），所有實作皆受影響，不納入模型比較（報告 §7）。
  - 測試初版把扇形邊界方位上的倒角角度當 45°（實為 44.97°，半徑乘 1/cos(π/N)）→ 改量中線。
- 測試：**794 passed**（兩批：不依賴文件狀態的 757 項 1728.5 s，單行程，numpy 2.4.6；fast 593 項 205.2 s／slow 103 項 1268.3 s／model 61 項 252.9 s；最慢 test_f007 seed1 99.0 s；文件狀態相關的 test_docsite／test_finalreport 37 項在 INDEX／網站／總報告更新後重跑）＝T601b1 的 783＋本項 tests/test_mjforce.py 11；`ruff check .`、`t404_final.py --check`、`t402_site.py --check`、`t504_plan.py --check` 通過。
- Repo（提交前）：.git 388 MB（淺層 clone）、models 104 MB、docs/media 287 MB；新增二進位 1.9 MB（GIF 0.85 MB、MP4 0.17 MB、PNG 6 張 0.84 MB），資料 JSON 1.07 MB。
- 報告：docs/test-reports/2026-12-21_T601b2.md；資料：docs/test-reports/data/2026-12-21_T601b2.json、_media.json；動畫：docs/media/2026-12-21_T601b2.gif/.mp4。
- T601 全部完成（4 個接觸情境：與引擎無關＝T005 夾持力轉折、T109 力比（硬接觸）；PyBullet 專屬＝F003 鬆爪鎖死、「夾住不滑」；依接觸模型＝T108 超越量）。
- 下一步：依 ROADMAP 順序為 T602 RL 運算預算縮放（多次執行接續的 RL 訓練）。T504 提出的順序調整（T605/T607/T801 提前）仍待 Dof 決定。

## 2026-12-21（台北 14:37 排程，開發執行）｜T602 RL 運算預算縮放（進行中 [~]，第一輪）
- 依時段規則（14 時）為開發執行。ROADMAP 無 `[~]` 與 Fxxx；第一個相依皆完成的 `[ ]` 為 T602（相依：無）。T504 提出的順序調整（T605/T607/T801 提前）Dof 尚未回覆，依 ROADMAP 現有順序執行。
  新容器依手冊重裝依賴（torch 2.15.0+cpu、numpy 2.4.6、pybullet 3.2.7 編譯成功、mujoco 4.2.0、libosmesa6）。
- 設計（`sixaxis/budget.py`，理由寫在模組說明）：
  - 實測每步 ≈ 15 ms、其中 SAC 梯度更新 ≈ 13 ms（批次 256 × 256 寬網路已是計算瓶頸），8× × 3 種子 × 2 任務 ≈ 44 核·時 → 必須跨多次執行接續。
  - 舊 1× 模型本身就是「每段 ≈ 2100 s、段間回放緩衝清空並重填示範」分段訓練的；改寫成**以步數定義**的協定：1× B₁＝T207 最終模型訓練步數平均取整（place 158 000、randplace 276 000），
    段長 R＝舊協定每段步數（112 000／138 000），預算點 1/2/4/8×；6 條鏈共 84 段，每條鏈每次執行最多推進 1 段（段相依）→ 以「剩餘段數最多者優先」排程，4 核需 21 次執行（達下界 max(16, ⌈84/4⌉)）。
  - Repo 大小：完整 SB3 存檔 3.4 MB/段 × 84 段 ≈ 290 MB → 改為跨段只存權重（actor＋critic＋log α，0.95 MB；新段 critic_target ← critic、Adam 動差歸零、種子 σ = s + 100k），
    預算點快照只存 actor（0.32 MB，last@B 與 best≤B）；全部完成約增加 95–120 MB（checkpoint 84 × 0.95 MB＋預算點快照 48 × 0.32 MB＋best actor 更新 ≤ 84 × 0.32 MB）。
  - 第 0 段與 `rltrain.train` 從頭訓練逐位元相同（測試）。
- 實作：`sixaxis/budget.py`（`config`/`session_bounds`/`run_session`/`load_weights`/`load_actor`/`status`/`plan_slots`/`project_runs`）、`scripts/t602_train.py`（`--status`、指定鏈、`--slots`）、
  `scripts/t602_report.py --interim <TAG> [--anim]`、`scripts/t602_write_md.py`；`tests/test_budget.py` 8 項（fast 5、slow 3：兩段接續與快照、與 rltrain 逐位元相同、續訓時目標網路與最佳化器重設）；CLAUDE.md 程式結構。
- 第一輪訓練（4 核平行，2583 s）：rand_s0／s1／s2 第 0 段（138 000 步，2582／2569／2507 s，每步 16.12／16.04／15.82 ms）、place_s0 第 0 段（112 000 步，2075 s）；共 2.70 核·時。
  評估集成功率（段末／best）：rand 0.24／0.30、0.34／0.46、0.48／0.48；place_s0 0.20／0.20。
  **重現性**：4 條鏈的第 0 段與舊 T204/T205 模型第一段（數週前其他容器訓練）在 48 個共同評估點的平均回報完全相同（最大差 0.000）→ 訓練管線跨容器確定性，1× 可與 T207 直接比較。
- 問題：randplace 一段 42.5 分鐘，略超過 40 分鐘上限（段長是協定的一部分，維持並如實記錄）；第 1 段起因 Adam／目標網路重設不再與舊模型逐位元相同，1× 等價性待 200 情境統計比較。
- 測試：**802 passed**（不依賴文件狀態的 765 項分 4 組平行（共享 URDF 改寫者同組；B 組在 place 段結束後先開始）：A 252／B 81／C 53／D 379 項，wall 409／553／415／487 s，numpy 2.4.6；fast 598 項 221 s／slow 106 項 1375 s／model 61 項 262 s（測試時間合計，平行負載下）；最慢 test_f007 seed1 109.1 s；文件狀態相關的 test_docsite／test_finalreport 37 項在 INDEX／網站／總報告更新後重跑）＝T601b2 的 794＋本項 tests/test_budget.py 8；`ruff check .`、`t404_final.py --check`、`t402_site.py --check`、`t504_plan.py --check` 通過。
- Repo（提交前）：.git 391 MB（淺層 clone）、models 106 MB、docs/media 287 MB；新增二進位：models/t602 5.1 MB（4 個 checkpoint＋4 個 best actor）、媒體 1.71 MB（GIF 1.11 MB、MP4 0.23 MB、PNG 3 張 0.37 MB）。
- 報告：docs/test-reports/2026-12-21_T602.md；資料：docs/test-reports/data/2026-12-21_T602.json；動畫：docs/media/2026-12-21_T602.gif/.mp4。
- 下一步：T602 第二輪 `PYTHONPATH=. python3 scripts/t602_train.py`（排程 rand_s0／s1／s2 第 1 段＋place_s1 第 0 段；rand 鏈第 1 段結束即到 1×），之後依 `--status` 繼續；**勿與訓練同時跑全套 pytest**（先訓練、再分組跑測試）。

## 2026-12-22（台北 02:37 排程，開發執行）｜T602 RL 運算預算縮放（進行中 [~]，第二輪）
- 依時段規則（02 時）為開發執行；ROADMAP 的 `[~]` 為 T602，依 `--status` 排程接續。新容器依手冊重裝依賴（torch 2.15.0+cpu、numpy 2.4.6、pybullet 3.2.7 編譯成功、mujoco 4.2.0）。
- 第二輪訓練（4 核平行，wall 2738 s）：rand_s0／s1／s2 第 1 段（138 000 → 276 000 步，2737／2656／2680 s，每步 16.77／16.33／16.52 ms）＋place_s1 第 0 段（112 000 步，2279 s）；累計 5.58 核·時，剩餘 76 段（預估 19 次執行）。
  rand 三鏈到達 1×（276 000 步）：評估集段末 0.80／0.74／0.68、best≤1× 0.84（270 000）／0.84（240 000）／0.72（270 000）；place_s1 段末 0.40、best 0.54。
- 新增預算點的 200 情境測試評估（與 T207 同情境、同環境、同指標）：`budget.eval_actor`（快照 actor → `compare.run_compare_episode`）、`old_actor`、`TEST_SEEDS/TEST_ENV/OLD_RL`；
  `t602_report.py` 的 `budget_eval`（4 行程、逐回合快取 data/t602_eval/ 不入庫，鍵＝快照 SHA-256＋numpy 版本；JSON 只存成敗字串與彙總）＋`plot_budget`；`t602_write_md.py` §5.3–5.5 與結論。
  **管線檢查**：舊 1× 模型只取 actor 經新管線重評，與 T207a 逐回合紀錄 600/600 回合完全相同（`tests/test_budget.py::test_eval_actor_reproduces_t207a`，model 層，4 回合）。
- **1× 結果（randplace，T207 的 200 情境）**：best≤B 141／163／136 成功（0.705／0.815／0.680），3 種子 0.733 ± 0.072；last@B 0.770／0.815／0.690＝0.758 ± 0.063；舊 1×（T207a）0.720／0.765／0.805＝0.763 ± 0.043。
  同情境合併配對 McNemar：best≤B p = 0.217、last@B p = 0.886 → 分段協定的 1× 與 T207 的 1× 無顯著差異（單一種子 rand_s2 best≤B 顯著較低，p = 0.0022）；best≤B vs last@B p = 0.29（以 50 回合評估集挑 best 在測試集無優勢）。
  T207 結論在 1× 維持：腳本 200/200；RL 6 個快照皆顯著較低（McNemar p ≤ 1.5e-11），放置誤差為腳本的 6.2–7.7 倍、力矩使用率 1.19–1.47 倍，週期為腳本的 0.41–0.50、能耗 0.90–0.98。
- 開發中發現：
  - 第一輪報告的舊協定段邊界判定（第一個非 10 000 倍數的評估）漏掉 T204 s1：舊 `rltrain` 回呼先評估再檢查 wall 預算 2100 s，剛好在評估點超過時段末即該點 → s1 第一段實際止於 90 000 步，place_s1 在 100 000 的「分歧」是舊模型第二段開始。
    改為「第一個累計 wall_s ≥ 2100 s 的評估」（5 個舊紀錄皆符合）→ 第 0 段 5/5 鏈逐點重現（rand 各 13 點、place 各 9 點）。
  - **段邊界的暫時崩落**：本協定（v1）續訓後 rand_s0 0.24 → 0.02（+2 000／+12 000 步）、rand_s2 0.48 → 0.24／0.10，同段內恢復；舊協定同位置只小幅下降。
    受控診斷 `scripts/t602_boundary.py`（由 git b67c925 的第 0 段 checkpoint 接續 20 000 步、只改續訓後 lr 時程；6 個執行各 ≈ 990 s）：reset 變體與第 2 輪紀錄在 140 000／150 000 逐位元相同；
    adam_warm（前 2 000 步 lr = 0 只累積動差）− reset 的續訓後平均（+4 000 起）rand_s0 +0.220、rand_s2 +0.036；lr_warmup、critic_first 在 rand_s0 也不如 adam_warm。
    採用門檻（兩條鏈都 ≥ 0.10；在 rand_s2 跑完前訂定，當時已見 rand_s0 全部與 rand_s2 前 3–4 次評估）未達到 → **協定不變**（曾實作 v2 的 warm_steps 與 v1 紀錄遷移，判定後撤回、未提交）。
    單點評估本身極不穩定（舊 s2 在第一段內 926 步由 0.48 掉到 0.14，無任何重設）；之後以段內評估平均追蹤邊界效應，最終以預算點 200 情境為準。
  - 第一次診斷在後處理中斷（第 0 段最後一次評估在 130 000，不是 138 000），9 分鐘的結果未存 → 改為各執行先存原始結果再彙整，重跑一次。
  - 動畫改用最高預算點的 last@B 快照（checkpoint 下一段會被覆寫，快照不會）：rand_s0 @ 276 000、DR 測試情境 1000 成功。
- 測試：**803 passed**（不依賴文件狀態的 766 項分 4 組平行：A 222（URDF 改寫者同組）／B 175（F 修正與工作站）／C 100（班次與規劃）／D 269（RL 與其他），wall 484／795／569／484 s，numpy 2.4.6；fast 598 項 278 s／slow 106 項 1717 s／model 62 項 327 s（測試時間合計，平行負載下）；最慢 test_f007 seed1 129.1 s；文件狀態相關的 test_docsite／test_finalreport 37 項在 INDEX／網站／總報告與 PROGRESS 更新後重跑）＝第一輪的 802＋本輪 `test_eval_actor_reproduces_t207a` 1；`ruff check .`、`t404_final.py --check`、`t402_site.py --check`、`t504_plan.py --check` 通過。
- Repo（提交前）：.git 396 MB（淺層 clone）、models 112 MB、docs/media 290 MB；新增二進位：媒體 2.31 MB（GIF 1.47 MB、MP4 0.23 MB、PNG 5 張 0.61 MB）＋縮圖 7 KB；models/t602 新檔 3.1 MB（place_s1 三檔＋6 個 1× 快照 0.32 MB）、rand 三鏈 checkpoint／best 更新 3.8 MB。
- 報告：docs/test-reports/2026-12-22_T602.md；資料：docs/test-reports/data/2026-12-22_T602.json、_boundary.json；動畫：docs/media/2026-12-22_T602.gif/.mp4。
- 下一步：T602 第三輪 `PYTHONPATH=. python3 scripts/t602_train.py`（排程 rand_s0／s1／s2 第 2 段＋place_s2 第 0 段），之後 `t602_report.py --interim <TAG> --anim`（新預算點自動評估）；place 鏈的 1× 在第四輪（place_s0 第 1 段）。**勿與訓練同時跑全套 pytest**。T504 提出的順序調整（T605/T607/T801 提前）仍待 Dof 決定。

## 2026-12-22（台北 14:37 排程，開發執行）｜T602 RL 運算預算縮放（進行中 [~]，第三輪）
- **需要 Dof 決定（置頂）**：分段協定（v1：跨段只存權重、續訓時 Adam 動差歸零、critic_target ← critic、σ 換新）在第二個段邊界（276 000 步）的續訓後下降更大，
  新增的窗口追蹤顯示本協定 6 個邊界中 5 個低於段內對照 5 百分位（舊協定 0/3）。若每段都付出這個代價，2×–8× 的縮放會低估連續訓練。選項（報告 §8）：
  **A** 維持 v1（預設，下一輪照常；縮放曲線註明代價）；**B** v2＝checkpoint 另存 Adam 動差與 critic_target（每段 3.46 MB vs 目前 0.95 MB，剩 72 段 git 歷史約 249 MB vs 68 MB；.git 目前 403 MB），自下一段起切換（1× 已與舊協定無顯著差異，不受影響）；
  **C** v1＋Adam 暖機 2 000 步（大小不變；第 2 輪受控診斷只在 1/2 條鏈有效）。未收到指示前依 A 繼續。
- 依時段規則（14 時）為開發執行；ROADMAP 的 `[~]` 為 T602，依 `--status` 排程接續。新容器依手冊重裝依賴（torch 2.15.0+cpu、numpy 2.4.6、pybullet 3.2.7 編譯成功、mujoco 4.2.0）。
- 第三輪訓練（4 核平行，wall 3656 s）：rand_s0／s1／s2 第 2 段（276 000 → 414 000 步，3655／3651／3632 s，每步 22.51／22.54／22.42 ms）＋place_s2 第 0 段（112 000 步，3240 s，24.38 ms）；累計 9.52 核·時，剩 72 段（預估 18 次執行，外推約 53.8 核·時）。
  **本容器 CPU 較慢**（Xeon @ 2.10 GHz；前兩輪 2.30 GHz）：randplace 每步為前兩輪的 1.38 倍，一段 60.5–60.9 分鐘，超過 40 分鐘的單次訓練上限；段長以步數定義、中途切段會改變結果，故跑完並如實記錄（結果與硬體速度無關）。
  rand 三鏈到 1.5×：評估集 410 000 步 0.66／0.70／0.64（1× 時 0.80／0.74／0.68）、best 0.84（270 000）／0.84（240 000）／0.74（400 000，rand_s2 新 best）；place_s2 段末 0.34、best 0.52（80 000）。本輪未到新預算點（rand 2× 在第四輪、place 1× 在第四輪 place_s0 第 1 段）。
- 新增：
  - `budget.boundary_effects`（第 2 輪承諾「之後以段內評估平均追蹤邊界效應」）：窗口差 d＝續訓後 − 續訓前（含邊界）2 次評估平均；對照＝同任務同協定各鏈前後 4 次評估都在同一段內的位置（前窗平均 ≥ 0.10）；
    `min_dt` 只取 t − t0 ≥ 10 000 的後窗（本協定續訓後第一次評估在 +2 000／+4 000 步、舊協定 +10 000 步，對齊偏移）；`recover_dt` 段內恢復到前窗平均的步數。`tests/test_budget.py::test_boundary_effects_windows_and_control`（fast）。
  - `t602_report.py`：`boundary_track`（新／舊協定分開、合併對照百分位）、`plot_bfx`、`ckpt_options`（以 rand_s0 checkpoint 張量量測 v2 大小：參數 actor 317 480＋critic 626 696 位元組 × (1＋1＋2)）、`--prev <TAG>` 與前一輪預算點評估逐回合比對、`--anim-ckpt`（動畫用目前 checkpoint，記 SHA-256）；`t602_write_md.py` §5.3.1、跨容器重評、硬體速度限制、協定決策段。CLAUDE.md 程式結構同步。
- 量化：
  - **段邊界效應**（randplace）：本協定 t0 = 138 000：d −0.22／−0.01／−0.14；t0 = 276 000：−0.56／−0.26／−0.19（前窗平均 0.29 vs 0.75，可掉的空間較大）；6 個邊界平均 −0.230（d₁₀ −0.233），5/6 低於段內對照 5 百分位（對照 n 74、平均 +0.076）；
    舊協定 3 個邊界 +0.02／+0.06／−0.05（平均 +0.010），0/3。恢復到前窗平均：本協定 5/6 在段內恢復（+12 000–94 000 步，rand_s0 @ 276 000 段內未恢復），舊協定 +10 000–20 000 步。
  - **跨容器重評**：1× 的 6 個快照在本容器從空快取重算 200 情境，與第二輪 JSON 逐回合成敗 1200/1200 相同；舊 1× 模型 actor-only 管線檢查 600/600 與 T207a 相同。1× 結論不變（best≤B 0.733 ± 0.072、last@B 0.758 ± 0.063 vs 舊 1× 0.763，McNemar p = 0.217／0.886）。
- 開發中發現：段邊界第一版統計未對齊兩協定的評估偏移（本協定 +2 000 步、舊協定 +10 000 步），加 `min_dt` 後兩者結論相同（d 平均 −0.230 vs −0.233）；第二個邊界的下降較大部分來自續訓前水準較高，報告已註明。
- 測試：**804 passed**（不依賴文件狀態的 767 項分 4 組平行：A 183（URDF 改寫者同組）／B 184（F 修正與工作站）／C 50（班次與規劃）／D 350（RL 與其他），wall 507／1034／560／640 s，numpy 2.4.6；fast 599 項 296 s／slow 106 項 2034 s／model 62 項 407 s（測試時間合計，平行負載、較慢容器）；最慢 test_f007 seed1 156.4 s；文件狀態相關的 test_docsite／test_finalreport 37 項在 INDEX／網站／總報告與 PROGRESS 更新後重跑）＝第二輪的 803＋`test_boundary_effects_windows_and_control` 1；`ruff check .`、`t404_final.py --check`、`t402_site.py --check`、`t504_plan.py --check` 通過。
- Repo（提交前）：.git 403 MB（淺層 clone）、models 114 MB、docs/media 292 MB；新增二進位：媒體 2.16 MB（GIF 1.36 MB、MP4 0.26 MB、PNG 5 張 0.55 MB）＋縮圖；models/t602 新檔 1.25 MB（place_s2 checkpoint＋best）、rand 三鏈 checkpoint 與 rand_s2 best 更新 3.2 MB。
- 報告：docs/test-reports/2026-12-22_T602_r3.md；資料：docs/test-reports/data/2026-12-22_T602_r3.json；動畫：docs/media/2026-12-22_T602_r3.gif/.mp4（rand_s0 @ 414 000 的 checkpoint，DR 測試情境 1000 成功）。
- 下一步：T602 第四輪 `PYTHONPATH=. python3 scripts/t602_train.py`（排程 rand_s0／s1／s2 第 3 段＋place_s0 第 1 段：rand 三鏈到 2×、place_s0 到 1×），之後 `t602_report.py --interim <TAG> --prev 2026-12-22_T602_r3 --anim`（新預算點自動評估）；若 Dof 選 B 或 C，先改 `budget.run_session` 再訓練。**勿與訓練同時跑全套 pytest**。T504 提出的順序調整（T605/T607/T801 提前）仍待 Dof 決定。

## 2026-12-23（台北 02:37 排程，開發執行）｜T602 RL 運算預算縮放（進行中 [~]，第四輪）
- **需要 Dof 決定（沿用第 3 輪，置頂）**：分段協定 A／B／C（見第 3 輪與本輪報告 §8）仍未收到指示，本輪依預設 A（v1）繼續。本輪新證據：第三個段邊界（414 000）續訓後 d −0.33／−0.33／−0.38，本協定 8/9 個邊界低於段內對照 5 百分位（舊協定 0/3）；
  但 200 情境測試的 2× vs 1×（同鏈同情境配對）last@B 0.743 vs 0.758（McNemar p = 0.589）——邊界的暫時崩落在段末大致恢復，加倍訓練本身也沒有帶來改善。B 的大小代價：剩 68 段 git 歷史約 235 MB vs 65 MB。
- 依時段規則（02 時）為開發執行；ROADMAP 的 `[~]` 為 T602，依 `--status` 排程接續。新容器依手冊重裝依賴（torch 2.15.0+cpu、numpy 2.4.6、pybullet 3.2.7 編譯成功、mujoco 4.2.0、libosmesa6）；CPU 仍為 Xeon @ 2.10 GHz。
- 第四輪訓練（4 核平行，wall 3724 s）：rand_s0／s1／s2 第 3 段（414 000 → 552 000 步，3688／3719／3722 s，每步 21.60／22.09／21.90 ms）＋place_s0 第 1 段（112 000 → 224 000 步，3008 s，21.54 ms）；累計 13.44 核·時，剩 68 段（預估 17 次執行，外推約 53.5 核·時）。
  randplace 一段 61.5–62.0 分鐘，仍超過 40 分鐘上限（段長以步數定義，依協定不變並如實記錄）。rand 三鏈到 2×（552 000 步）：評估集段末 0.82／0.74／0.56、best 0.84（270 000）／0.84（240 000）／0.78（550 000）；place_s0 到 1×（158 000）並續到 224 000：評估集 200 000 步 0.92（best）、段末 0.86。
- 新增：
  - `budget.scaling_pairs`（縮放的主要檢定）：同鏈相鄰預算點（m/2 → m）在同一批 200 情境的逐回合配對——每鏈與合併 McNemar、逐鏈差的種子彙總；`t602_report.budget_eval` 為每個 m > 1 的預算點加 `vs_prev`（成敗配對＋6 項指標的逐種子差）；`tests/test_budget.py::test_scaling_pairs_mcnemar_and_pooling`（fast）。
  - `t602_report.old_steps`：舊模型實際訓練步數與 best 步數（記入 JSON、表格與圖例）；預算點成功率圖 y 軸下限依資料調整（place 舊 s0 的 0.01 原本在圖外）、同鏈預算點連線。
  - `t602_write_md.py`：§5.4 縮放配對表與逐種子指標差、best≤B 與前一點為同一快照的偵測與註記、`scaling_conclusion`；修正結論產生器的寫死文字——m > 1 時原本只輸出「。」、1× 結論原本不論 p 值都寫「無法區分」、「RL 6 個快照」「RL 的優勢仍是週期」改由資料判定；單一種子時不輸出標準差；協定決策段改為逐邊界資料驅動。
- 量化（T207 的 200 情境，numpy 2.4.6）：
  - **randplace 2×**：best≤B 3 種子 0.772 ± 0.059、last@B 0.743 ± 0.063；與同鏈 1× 配對（合併 600 回合）：last@B 0.758 → 0.743（前成後敗 114、前敗後成 105，p = 0.589），逐鏈 rand_s0 0.770 → 0.755、rand_s1 0.815 → 0.800、rand_s2 0.690 → 0.675（p 0.79–0.83）；
    best≤B 0.733 → 0.772（p = 0.0117）全部來自 rand_s2（rand_s0／s1 的 best≤2× 與 best≤1× 是同一個快照）＝50 回合評估集的挑選效果，不是加倍訓練的效果。與 T207 的舊 1× 合併：best≤B p = 0.773、last@B p = 0.448。
    last@B 的逐種子差：週期 −0.196 ± 0.124 s（t 區間含 0）、能耗 −1.38 ± 0.28 J（[−2.07, −0.68]，3 種子）、放置誤差 +0.86 ± 0.99 mm。**T207 結論在 2× 維持**：腳本 200/200；RL 6 個快照 0.675–0.815、McNemar p ≤ 1.5e-11，放置誤差為腳本的 6.5–7.7 倍、週期 0.40–0.44。
  - **place 1×（place_s0）**：best≤B 0.605、last@B 0.460（best vs last p = 0.0019），vs 腳本 p ≤ 3.3e-24。同種子舊模型 `sac_place_demo_s0` 只有 0.010——**開發中發現**：T207 的舊 place s0 只訓練了一段（90 000 步，best 在 60 000；T204 只續訓 s1），place 的 B₁ = 158 000 是舊 s0（90 000）與 s1（225 341）的平均，故 s0 的對照不是同預算比較；place 的 1× 等價性改由 place_s1（舊 s1 225 341 步）到達 1× 後判定，報告已註明。
  - 管線檢查：4 個舊模型 actor-only 重評與 T207a 逐回合 800/800 相同；1× 的 6 個快照在本容器從空快取重算，與第 3 輪逐回合 1200/1200 相同。
  - 段邊界（randplace，本協定 9 個）：d 平均 −0.269（d₁₀ −0.279），8/9 低於段內對照 5 百分位、8/9 在段內恢復（+12 000–106 000 步）；舊協定 3 個 +0.010、0/3。place_s0 的第一個邊界 d +0.14（不低於對照）。
- 測試：**805 passed**（不依賴文件狀態的 768 項分 4 組平行：A 252（URDF 改寫者與手冊／範例）／B 216（F 修正與工作站）／C 59（班次與規劃，訓練末段時先跑）／D 241（RL 與其他），numpy 2.4.6；文件狀態相關的 test_docsite／test_finalreport 37 項在 INDEX／網站／總報告與 PROGRESS 更新後重跑）＝第 3 輪的 804＋`test_scaling_pairs_mcnemar_and_pooling` 1；`ruff check .`、`t404_final.py --check`、`t402_site.py --check`、`t504_plan.py --check` 通過。
- Repo（提交前）：.git 410 MB（淺層 clone）、models 116 MB、docs/media 294 MB；新增二進位：媒體 2.03 MB（GIF 1.16 MB、MP4 0.25 MB、PNG 5 張 0.62 MB）＋縮圖；models/t602 新檔 2.55 MB（8 個預算點快照：rand 三鏈 2× 與 place_s0 1× 的 best≤B／last@B）、checkpoint／best／紀錄更新 7.1 MB。
- 報告：docs/test-reports/2026-12-23_T602.md；資料：docs/test-reports/data/2026-12-23_T602.json；動畫：docs/media/2026-12-23_T602.gif/.mp4（rand_s0 的 2× last@B 快照，DR 測試情境 1000 成功）。
- 下一步：T602 第五輪 `PYTHONPATH=. python3 scripts/t602_train.py`（排程 rand_s0／s1／s2 第 4 段＋place_s1 第 1 段：place_s1 到 1×，可做 place 的 1× 等價性判定），之後 `t602_report.py --interim <TAG> --prev 2026-12-23_T602 --anim`；若 Dof 選 B 或 C，先改 `budget.run_session` 再訓練。**勿與訓練同時跑全套 pytest**。T504 提出的順序調整（T605/T607/T801 提前）仍待 Dof 決定。

## 2026-12-23（台北 14:37 排程，開發執行）｜T602 RL 運算預算縮放（進行中 [~]，第五輪）
- **需要 Dof 決定（沿用第 3 輪，置頂）**：分段協定 A／B／C（見第 3 輪與本輪報告 §8）仍未收到指示，本輪依預設 A（v1）繼續。本輪新證據：第四個 randplace 段邊界（552 000）d −0.28／−0.38／−0.42，本協定 11/12 個邊界低於段內對照 5 百分位（舊協定 0/3）；
  但 place 的兩個邊界（112 000）d +0.14／+0.02、0/2——崩落只出現在 randplace；且 place_s1 的等步數對照顯示本協定不劣於舊協定（下述）。B 的大小代價：剩 64 段 git 歷史約 221 MB vs 61 MB。
- 依時段規則（14 時）為開發執行；ROADMAP 的 `[~]` 為 T602，依 `--status` 排程接續。新容器依手冊重裝依賴（torch 2.15.0+cpu、numpy 2.4.6、pybullet 3.2.7 編譯成功、mujoco 4.2.0、libosmesa6）。
- 第五輪訓練（4 核平行，wall 2383 s）：rand_s0／s1／s2 第 4 段（552 000 → 690 000 步，2381／2367／2366 s，每步 14.27／14.20／14.22 ms）＋place_s1 第 1 段（112 000 → 224 000 步，2001 s，14.42 ms）；累計 15.98 核·時，剩 64 段（預估 16 次執行，外推約 47.7 核·時）。
  本容器 CPU 名稱同上一輪（Xeon @ 2.10 GHz）但每步只要約 0.65 倍，randplace 一段 39.4–39.7 分鐘，回到 40 分鐘上限內。rand 三鏈到 2.5×（690 000 步，非預算點）：評估集段末 0.56／0.84／0.68、best 不變（0.84／0.84／0.78）；place_s1 到 1×（158 000）並續到 224 000：評估集 200 000 步 0.94（best）。
- 新增：
  - **等步數對照**（`budget.old_steps`（由 t602_report 移入）、`eqold_path`、`save_eqold`、`save_eqold_chain`）：T207 的舊 place 模型訓練步數不在 1×（s0 90 000＝0.57×、s1 225 341＝1.43×，B₁ 是兩者平均），預算點快照不是同步數對照；
    checkpoint 步數與同種子舊模型訓練步數相差 ≤ 2 % 時，另存 checkpoint 的 actor（last@t）與目前 best actor（best≤t，與舊 `_best.zip` 同一選法）＋meta（`models/t602/<鏈>_eqold_{last,best}.pt`、`_eqold.json`；checkpoint 下一段會被覆寫，只有當輪取得到）。
    訓練腳本每段結束與報告都會呼叫（冪等；本輪的訓練行程在修改前啟動，由報告建立）。`t602_report.equal_step`（與舊模型、同鏈 1× 快照、腳本同情境配對）、`t602_write_md.eq_section`／`short_old_conclusion`（Holm 校正、方向判定）／`eq_scaling_conclusion`。
    `tests/test_budget.py::test_save_eqold_equal_step_snapshot`（fast：容許範圍、不覆寫、步數不符報錯、舊模型步數取自 T207 紀錄）。
  - 預算點圖改依舊模型實際訓練步數繪製（原本一律畫在 1×）並加等步數點；`t602_report.py --anim-chain <鏈>`（place 鏈動畫）。
- 量化（T207 的 200 情境，numpy 2.4.6）：
  - **place 1×**：place_s1 best≤B 0.715（140 000 步）、last@B 0.805；兩種子 best≤B 0.660 ± 0.078、last@B 0.633 ± 0.244。舊 s1（1.43×）0.875：1× 快照較低（best p = 0.000208、last p = 0.0649）——但舊模型多訓練 43 %，不是協定差異的證據。
  - **等步數對照**（place_s1 224 000 vs 舊 s1 225 341 步，同種子、只差協定）：best≤t（兩者 best 都在 200 000 步）0.905 vs 0.875（舊成新敗 11、舊敗新成 17，McNemar p = 0.345）；last@t 0.940 vs 0.875（10／23，p = 0.0351，2 個比較 Holm 校正後 0.0702）→ **本協定不劣於舊協定**（place 只有這 1 個種子可做同步數比較）。
  - **place 的鏈內縮放**：place_s1 1× → 224 000 步（1.42×）同情境配對 best 0.715 → 0.905（p = 2.8e-06）、last 0.805 → 0.940（p = 9.8e-05）——與 randplace 1× → 2× last@B 無改善（0.758 → 0.743，p = 0.59）不同，place 在 1× 仍在上升段。仍顯著低於腳本（McNemar p = 3.8e-06／4.9e-04，腳本 200/200），放置誤差為腳本的 27.6–35.1 倍（同鏈 1× 42.2–45.0 倍）、週期 0.35–0.36 倍；place 的 2×（316 000 步）是 T207 結論在成功率維度的下一個檢驗點。
  - **T207 結論在 1× 維持**（place 4 快照 0.460–0.805、randplace 6 快照 0.680–0.815，皆 McNemar p ≤ 1.5e-11）；randplace 1×／2× 結果與第 4 輪相同（跨容器重評 2800/2800 相同）。
  - 管線檢查：5 個舊模型 actor-only 重評與 T207a 逐回合 1000/1000 相同。
  - 段邊界（§5.3.1）：randplace 本協定 12 個 d 平均 −0.292、11/12 低於段內對照 5 百分位、11/12 段內恢復（+12 000–138 000 步）；舊協定 3 個 +0.010、0/3；place 本協定 2 個 +0.080、0/2。
- 開發中發現：預算點圖把 T207 舊模型一律畫在 1×，place 舊 s0／s1 實際為 0.57×／1.43×（圖會誤導為「同預算比較」）→ 改依實際步數繪製。分組測試的檔案清單產生時結尾空白使 `tests/` 整個目錄被加入，D 組實際在跑全套（與 A 組同時改寫共用 URDF），出現 test_docsite 2 項文件狀態失敗（新報告尚未列入 INDEX，預期）；停止後以正確清單重跑。
- 測試：**806 passed**（不依賴文件狀態的 769 項分 4 組：B 125（F 修正與工作站，報告評估期間先跑）wall 802 s／A 252（URDF 改寫者與手冊／範例）510 s／C 109（班次與規劃）577 s／D 283（RL 與其他）450 s，numpy 2.4.6；
  最慢 test_f007 seed1 117.3 s；文件狀態相關的 test_docsite／test_finalreport 37 項在 INDEX／網站／總報告更新後重跑）＝第 4 輪的 805＋`test_save_eqold_equal_step_snapshot` 1；`ruff check .`、`t404_final.py --check`、`t402_site.py --check`、`t504_plan.py --check` 通過。
- Repo（提交前）：.git 418 MB（淺層 clone）、models 117 MB、docs/media 296 MB；新增二進位：媒體 1.30 MB（GIF 0.51 MB、MP4 0.15 MB、PNG 5 張 0.64 MB）＋縮圖；models/t602 新檔 1.25 MB（place_s1 的 1× 快照 2 個＋等步數對照快照 2 個＋meta）、checkpoint／best 更新 4.1 MB。
- 報告：docs/test-reports/2026-12-23_T602_r5.md；資料：docs/test-reports/data/2026-12-23_T602_r5.json；動畫：docs/media/2026-12-23_T602_r5.gif/.mp4（place_s1 的 1× last@B 快照，T207 測試情境 1000 成功）。
- 下一步：T602 第六輪 `PYTHONPATH=. python3 scripts/t602_train.py`（排程 rand_s0／s1／s2 第 5 段＋place_s2 第 1 段：place_s2 到 1×，place 三種子 1× 齊全），之後 `t602_report.py --interim <TAG> --prev 2026-12-23_T602_r5 --anim`；若 Dof 選 B 或 C，先改 `budget.run_session` 再訓練。**勿與訓練同時跑全套 pytest**。T504 提出的順序調整（T605/T607/T801 提前）仍待 Dof 決定。

## 2026-12-23（台北 17:50 手動觸發，驗證與整備執行）｜QA
- **需要 Dof 決定（置頂）**：
  1. QA 已 13 天沒有執行（上次 12-10，期間 18 次開發執行）：目前排程只在 02:37／14:37 觸發，兩者依規則都是開發。建議恢復 18:37，或加「距上次 QA 超過 6 次開發就改做 QA」。
  2. T602 分段協定：**選項 B、C 處理的不是原因，請不要選**；崩落來自清空回放緩衝。新增選項 D（跨段另存最近 40 000 筆轉移，約 2.4 MB／段）→ ROADMAP **F008**，排在 T602 第六輪之前；採用與否由 Dof 決定，未收到指示前維持 A。
- 依時段規則（17 時、今天已有兩筆開發紀錄）為驗證與整備執行；基準 `1ac879c`。
- 全套測試：`ruff check .` 通過；pytest `1ac879c` **806 passed**（3026.7 s 單行程，與 3 個訓練重現行程並行）；修正後 **809 passed**（分 4 組平行、各用獨立副本，wall 約 10 分鐘；2 項文件狀態測試在網站／總報告重新產生後於主工作樹重跑）； 最慢 test_f007 seed1 213 s。
- 抽查重現（本次 T003、T004、T005、T006、T007、T601a、T601b1、T601b2、T602 第五輪；`scripts/qa_t9_repro.py` 在獨立 worktree 執行）：
  - **T602 第五輪訓練段**：由 `43dc30c` 的 checkpoint 以未修改的 `run_session` 重跑 rand_s0／s1／s2 第 4 段，評估點 42/42、checkpoint 張量 60/60、best 紀錄**逐位元相同**（首次驗證 k ≥ 1 的整段重現）；
    每段 wall 70 分鐘（與測試並行，超過 40 分鐘上限；屬重現、沒有新增 checkpoint）。place_s1 新增 4 個快照在 200 情境重評 800/800 相同。
  - 過去報告：T003／T004／T006／T601a／T601b1（834 筆）／T601b2（274 筆）全部相同，T005／T007 各 2 個夾持力差 1 ulp。
  - 文獻：refs.bib 157 筆 DOI 抽 40 筆獨立查 Crossref，查得到的 36 筆全部相符，4 筆因限流（429）未查。
- 審查（第四、五輪）：統計以獨立程式重算全部一致；兩處推論過強，已修正：
  - 「本協定**不劣於**舊協定」由「無顯著差異」推得、且只有 1 個訓練種子 → 改報配對差區間（等步數 best +0.030 [−0.022, +0.082]、last +0.065 [+0.008, +0.120]），不宣稱不劣於（上一筆第五輪紀錄的該句以此為準）。
  - 「段邊界下降是 Adam／目標網路重設的代價、舊協定沒有」：舊協定的 3 個邊界續訓前水準只有 0.20–0.38，與本協定 ≥ 0.67 的 9 個邊界不可比，且兩協定都清空緩衝。
    **2×2 受控分解**（`scripts/qa_t9_boundary.py`，3 鏈、各 20 000 步）：D 平均 v1 −0.264、v2（選項 B）−0.278、只保留緩衝 +0.032、全部保留 +0.023；主效應 緩衝 **+0.299**（3 鏈 +0.25–0.35）、最佳化器 −0.011。
    選項 D 受控試驗（相對 v1）：N = 40 000 為 +0.113／+0.160／+0.260，達門檻、補回全緩衝效果約 60 %；N = 20 000 平均 +0.059，未達。
  - 影響：randplace 每段約 68 % 的步數（中位 94 000）用在補回邊界損失，「2× 沒有改善」只適用此分段協定；T207 結論不變。
- 修正：`stats.paired_diff_ci`（Agresti & Min 2005）、`t602_write_md.py` 結論產生器（配對差區間、舊協定可比性檢查、2×2 與選項 D）、第五輪報告重新產生（JSON 未動）、INDEX／ROADMAP 同句更正；`tests/test_stats.py` +2、`tests/test_budget.py` +1（809 項）。
- Repo：.git 423 MB（淺層）、GitHub 回報 515 MB（12-10 為 442 MB）、models 117 MB、docs/media 296 MB；今日新增二進位 9.00／6.65 MB，皆 ≤ 15 MB；QA 無二進位。
- 報告：docs/qa/2026-12-23.md；資料 docs/qa/data/2026-12-23_{T602_boundary2x2,T602_partial_buffer,T9_repro}.json。
- 下一步：**F008**（先於 T602 第六輪）。若 Dof 指示維持 A，直接接 T602 第六輪；其第 5 段在 700 000／710 000 步的評估應為 rand_s0 0.34／0.40、rand_s1 0.54／0.40、rand_s2 0.18／0.28（QA v1 分支的預測檢查）。

## 2026-12-24（台北 14:37 排程，開發執行）｜F008a 跨段回放緩衝協定 v3／v3r 與短程受控試驗（完成 [x]；F008 → [~]，新增 F008b、F008c）
- **給 Dof（置頂）**：
  1. T602 分段協定目前**不需要決定**，維持 v1；QA 提出的選項 D（存檔 40 000 筆）證據改列暫定，待 F008c 整段比較後再提供建議。
  2. 延續（未收到指示）：QA 觸發時段（恢復 18:37 或改用次數規則）、T504 的順序調整（T605／T607／T801 提前）。
- 依時段規則（14 時）為開發執行；接續 QA 插入的 F008。整段比較（138 000 步 × 3 鏈）超過單次 40 分鐘的訓練上限 → 拆為 F008a（協定＋短程試驗，本次）／F008b（筆數）／F008c（整段）。T602 訓練段沒有推進。
- 新增：
  - `sixaxis/budget.py`：`run_session(carry=None|"tail"|"refill", save_tail=N, refill=N)`、`pack_tail`／`unpack_tail`／`restore_tail`（float16、next_obs 只存不能由下一筆還原的列、位元組重排＋LZMA）、`refill_seed0`；`rltrain._warmup(seed0=)`；`t602_train.py --save-tail N`。
    預設（v1）逐位元不變：修改前後的程式各跑兩段 randplace（300＋300 步），checkpoint、7 個評估點、紀錄欄位完全相同。
  - `scripts/f008_probe.py`（受控試驗，門檻執行前寫入）、`f008_report.py`（驗證集評估、圖、動畫）、`f008_write_md.py`；`tests/test_budget.py` +8。
- 量化（690 000 步起續訓 20 000 步；rand_s0／s1／s2）：
  - v1（σ）前 4 000 步與 QA 逐位元相同 3/3，直接引用 QA 的 v1／存檔／全緩衝結果。
  - 重新收集 40 000 筆相對 v1 的 gain：σ +0.050／+0.050／+0.290、σ' +0.033／+0.183／+0.120 → **主要判定與重複試驗判定都不成立**（門檻：3 鏈都 ≥ +0.10）；6/6 個執行為正。
  - 驗證集 7000–7199（200 情境）在 +20 000 步：續訓前 0.757、v1 0.293、收集 0.477（σ'）／0.572（σ）；收集 − v1 = +0.183 [+0.132, +0.234]；腳本 200/200。
  - 只換續訓種子，D(v1) 差 −0.013／−0.133／+0.050 → 單次執行不足以選協定，QA 的 N = 40 000 結論（rand_s0 只有 +0.113）改列暫定。
  - 容量：45.8 B／筆，40 000 筆 1.83 MB（QA 的 zlib 2.38 MB），剩餘 33 個 rand 段約 61 MB；重新收集 0 MB、每段多 183 s（3.8 %）與 +29 % 環境互動。
- 開發中發現：
  - 第一次啟動試驗後為加存 actor 而重啟，`pkill` 只停主行程，4 個 spawn 工作行程成為孤兒繼續搶核約 2 分鐘；確認是自己啟動的行程後以 PID 停止，未寫出任何檔案。已記入 CLAUDE.md。
  - 本容器 4 行程平行時每步約 35 ms；原計畫的 100 000 筆描述組在開始執行前移除，試驗 wall 46 分鐘、2.58 核·時，仍略超過 40 分鐘上限。
- 測試：**817 passed**（分 4 組平行，各用工作樹副本：183／169／170／258 項，wall 1052／712／516／901 s，numpy 2.4.6；最慢 test_f007 seed1 194 s；副本的 docs/media 是符號連結，使 test_papers 的 3 項連結檢查在副本中失敗，於主工作樹重跑 13 項全過；test_docsite／test_finalreport 37 項在文件更新後於主工作樹執行）；`ruff check .`、`t404_final.py --check`、`t402_site.py --check`、`t504_plan.py --check` 通過。
- Repo（提交前）：.git 516 MB（完整歷史）、models 117 MB、docs/media 298 MB；新增二進位 媒體 2.97 MB（GIF 1.74、MP4 0.65、PNG 4 張 0.58）＋縮圖；沒有新增模型檔。
- 報告：docs/test-reports/2026-12-24_F008a.md；資料：docs/test-reports/data/2026-12-24_F008a.json；動畫：docs/media/2026-12-24_F008a.gif/.mp4（rand_s2，v1 vs 重新收集）。
- 下一步：**F008b**（重新收集 138 000 筆，主要量改為驗證集 200 情境，判定門檻執行前訂定；`f008_probe.py` 的 `CELLS`／`PLAN` 加組別即可，先做 σ' = s + 550 與本次的 v1、40 000 筆配對）→ T602 第六輪（`t602_train.py --save-tail 40000`，v1；其第 5 段在 700 000／710 000 步的評估應為 rand_s0 0.34／0.40、rand_s1 0.54／0.40、rand_s2 0.18／0.28）→ F008c。

## 2026-12-25（台北 02:37 排程，開發執行）｜F008b 段邊界重新收集的筆數（完成 [x]；F008 仍為 [~]，剩 F008c）
- **給 Dof（置頂）**：
  1. T602 分段協定目前**不需要決定**，維持 v1；F008c（整段比較）完成後再提供建議，候選協定為 v3（另存最近 40 000 筆轉移，每段 1.83 MB）。
  2. 延續（未收到指示）：QA 觸發時段（恢復 18:37 或改用次數規則）、T504 的順序調整（T605／T607／T801 提前）。
- 依時段規則（02 時）為開發執行；接續 `[~]` F008 的下一個子項。T602 訓練段沒有推進。
- 做法：起點、評估、程式同 F008a（`f008_probe.job`），重新收集 138 000 筆 × 3 鏈 × 2 個續訓種子（σ = s + 500、σ' = s + 550），另補 v1（σ）的 20 000 步（F008a 只跑 4 000 步，缺驗證集策略）。
  判定門檻 J1–J4 與候選協定的選擇規則在試驗開始前單獨提交（`70ff173`）。
- 量化（numpy 2.4.6、torch 2.15.0+cpu；驗證集 7000–7199，200 情境 × 3 鏈）：
  - 跨容器對照：v1（σ）6 次評估與 QA 逐位元相同 3/3；續訓前策略的驗證集逐回合成敗與 F008a 相同 3/3（CPU 型號不同）。
  - 成功率（3 鏈平均）：續訓前 0.757、v1 0.387／0.293、收集 40k 0.572／0.477、收集 138k 0.602／0.548。
  - 收集 138k − v1 = +0.215 [+0.162, +0.266]／+0.255 [+0.201, +0.307]（J2 成立）；− 續訓前 = −0.155 [−0.205, −0.104]／−0.208 [−0.262, −0.154]（J1 不成立）；
    − 收集 40k = +0.030 [−0.021, +0.081]／+0.072 [+0.016, +0.127]（J3 不成立）。
  - 評估集 D 平均 −0.163，同筆數、同示範比例（9.8 %）的全緩衝 +0.032，3 鏈都較低，平均差 −0.196（J4 不成立）→ 不支持「只是筆數不夠」；較可能是資料只來自段末的單一策略（暫定：全緩衝每鏈 1 次執行，收集 138k 只換種子 D 就差最多 0.227）。
  - 依事先規則，F008c 的候選協定＝v3（存檔 40 000 筆）。
  - 成本：收集 390 s／段（+10 % 時間）、環境互動 +100 %。試驗 wall 37 分鐘、2.24 核·時（在 40 分鐘上限內）。
- 新增：`scripts/f008b_probe.py`（含 `demo_fraction`、`decide`）、`f008b_report.py`、`f008b_write_md.py`；`f008_report.anim` 參數化；`tests/test_budget.py` +3。
- 開發中發現：第一次安裝時 torch 未指定版本，抓到 2.16.0；報告用 2.15.0+cpu，改裝後才開始訓練（手冊的指令有指定版本）。
- 測試：**820 passed**（分 4 組平行，各用工作樹副本：225／169／201／188 項，wall 505／488／636／588 s，numpy 2.4.6；最慢 test_f007 seed1 126.7 s；test_docsite／test_finalreport 37 項在文件更新後於主工作樹執行）＝F008a 的 817＋3；`ruff check .`、`t404_final.py --check`、`t402_site.py --check`、`t504_plan.py --check` 通過。
- Repo（提交前）：.git 426 MB（淺層 clone）、models 117 MB、docs/media 302 MB；新增二進位 媒體 3.35 MB（GIF 1.94、MP4 0.75、PNG 4 張 0.66）＋縮圖；沒有新增模型檔。
- 報告：docs/test-reports/2026-12-25_F008b.md；資料：docs/test-reports/data/2026-12-25_F008b.json；動畫：docs/media/2026-12-25_F008b.gif/.mp4（rand_s2，v1 vs 重新收集 138k）。
- 下一步：**T602 第六輪** `PYTHONPATH=. python3 scripts/t602_train.py --save-tail 40000`（v1；rand_s0／s1／s2 第 5 段＋place_s2 第 1 段）。預測檢查：第 5 段在 700 000／710 000 步的評估應為 rand_s0 0.34／0.40、rand_s1 0.54／0.40、rand_s2 0.18／0.28。
  報告 `t602_report.py --interim <TAG> --prev 2026-12-23_T602_r5 --anim`。之後 F008c（v3，主要量取段內多個時間點的驗證集平均，門檻執行前訂定）。

## 2026-12-25（台北 14:37 排程，開發執行）｜T602 RL 運算預算縮放（進行中 [~]，第六輪）
- **給 Dof（置頂）**：
  1. T602 分段協定目前**不需要決定**，維持 v1；下一次執行做 F008c（v3 與 v1 的整段比較），完成後提供建議。
  2. 延續（未收到指示）：QA 觸發時段（上次 QA 為 12-23，之後已 3 次開發執行）、T504 的順序調整（T605／T607／T801 提前）。
- 依時段規則（14 時）為開發執行。`[~]` 有 F008 與 T602，F008 剩下的 F008c 相依於 T602 第六輪，故本次做第六輪。
- 訓練（v1，4 核平行，wall 2564 s）：rand_s0／s1／s2 第 5 段（690 000 → 828 000 步，2528／2539／2562 s，每步 15.40–15.50 ms）＋place_s2 第 1 段（112 000 → 224 000 步，2148 s）。randplace 一段 42.1–42.7 分鐘，略超過 40 分鐘上限（段長是協定的一部分，不切段）。
  累計 18.69 核·時，剩 60 段（15 次執行，外推約 43.3 核·時）。段末另存三條 rand 鏈各 40 000 筆線上轉移（1.80–1.81 MB，讀回核對鏈名、步數、筆數），供 F008c 由同一起點開始。
- 新增：
  - `t602_report.seg_end`（段末評估：checkpoint 的 last@t 對同鏈最高預算點 last@B，同一批 200 情境配對、合併 McNemar、Holm 校正；比較方式在訓練產生任何評估結果前先提交，`18c67b6`）、`prediction_check`（QA 續訓分支的逐點比對）。
  - `scripts/t602_pair_anim.py`（同鏈兩個時間點的對照動畫與關節角／速度／力矩／誤差曲線；成敗須與 200 情境評估相同才輸出）；`t602_train.py --tail-task`（只存指定任務的轉移）。
  - `t602_write_md`：1× 的鏈名改列全部種子（place_s2 沒有同種子舊模型，原寫法會把三種子平均標成兩條鏈）；逐種子差附 t 區間；協定段落改為 F008a／F008b 之後的狀態（只作用於 2026-12-25 起的報告，第五輪報告重新產生逐字相同）；預算點圖的圖例移到圖外（原位置蓋住 randplace 3× 的資料點）。
- 量化（T207 的 200 情境，numpy 2.4.6）：
  - 預測檢查：第 5 段在 700 000／710 000 步的評估與 QA 2026-12-23 的 v1 分支逐位元相同 6/6（0.34／0.40、0.54／0.40、0.18／0.28）。
  - **randplace 3×（828 000 步）**：last 0.747 ± 0.113（0.835／0.785／0.620）；對同鏈 2× 0.743 → 0.747（前成後敗 101、前敗後成 103，McNemar p = 0.944；配對差 +0.003 [−0.043, +0.050]；逐鏈 +0.080／−0.015／−0.055）→ 與 1× → 2× 相同，沒有改善的證據；只適用於此分段協定（每段開始清空緩衝）。
  - **place 1×**：三種子齊全，best≤B 0.693 ± 0.080、last@B 0.662 ± 0.180（place_s2 0.760／0.720）。
  - **place 1.42×（224 000 步）**：last 0.907 ± 0.033（0.875／0.940／0.905）；對同鏈 1× 0.662 → 0.907（25／172，p = 3.5e-28，Holm 7.0e-28；配對差 +0.245 [+0.203, +0.286]；三條鏈 +0.415／+0.135／+0.185）。
    限制：逐種子差的 t 區間 [−0.126, +0.616] 含 0（只有 3 個種子、變化幅度差異大）；1× 離段邊界 46 000 步、224 000 步在段末 112 000 步，差異含段內位置的影響。
  - T207 結論維持：所有快照仍顯著低於腳本 200/200（p ≤ 4.9e-04），放置誤差為腳本的 6.6–6.7 倍（randplace）與 32.4–35.9 倍（place）；RL 週期為腳本的 0.35–0.45 倍。
  - 段邊界：690 000 的 d −0.20／−0.35／−0.34（rand_s1 段內未恢復），randplace 累計 14/15 低於段內對照 5 百分位；place 0/3。
  - 管線檢查：舊模型重評 1000/1000、前五輪快照跨容器重評 3200/3200 逐回合成敗相同。
- 測試：**825 passed**（F008b 的 820＋`tests/test_budget.py` 5 項：存檔任務過濾、預測檢查須完全相等、段末評估分組與配對、報告鏈名與 F008 段落的日期條件、第六輪 JSON 可重算且報告逐字可重建；
  以 4 核工作佇列在 5 份工作樹副本上逐檔執行，numpy 2.4.6，最慢 test_f007 seed1 181 s；test_docsite／test_finalreport 37 項與 test_budget 29 項在最終工作樹執行）；`ruff check .`、`t404_final.py --check`、`t402_site.py --check`、`t504_plan.py --check` 通過。
- Repo（提交前）：.git 438 MB（淺層 clone）、models 123 MB、docs/media 305 MB；新增二進位約 13 MB：媒體 3.0 MB（GIF 1.63、MP4 0.54、PNG 6 張 0.86）、轉移存檔 5.4 MB、checkpoint／best 更新 4.1 MB、place_s2 的 1× 快照 0.6 MB。
- 報告：docs/test-reports/2026-12-25_T602_r6.md；資料：docs/test-reports/data/2026-12-25_T602_r6.json；動畫：docs/media/2026-12-25_T602_r6.gif/.mp4（place_s0，1× vs 1.42×，情境 1001／1023）。
- 下一步：**F008c**。先為 `run_session` 加只讀的段內 actor 快照選項（不入庫；v1 逐位元不變），判定門檻執行前提交；由 828 000 步的 `_ckpt.pt`＋`_tail.xz` 以 `carry="tail"` 在獨立目錄訓練三條鏈一整段（不可覆寫 `models/t602/` 的 v1 檔案）。
  對照的 v1 同一段由 T602 第七輪產生（同樣開啟段內快照），兩者都完成後做整段比較。

## 2026-12-26（台北 02:37 排程，開發執行）｜F008c1 協定 v3 的整段訓練與第一條對照鏈（完成 [x]；F008c → [~]，新增 F008c2）
- **給 Dof（置頂）**：
  1. T602 分段協定目前**不需要決定**，維持 v1；F008c2 完成後會附上是否改用 v3 的建議（下一次開發執行可望完成）。
  2. 延續（未收到指示）：QA 觸發時段（上次 QA 為 12-23，之後已 4 次開發執行）、T504 的順序調整（T605／T607／T801 提前）。
- 依時段規則（02 時）為開發執行；接續 `[~]` F008 的 F008c。整段比較需要 v3 與 v1 各 3 條鏈共 6 段，單次執行只能訓練 4 段 → 拆為 F008c1（本次：v3 三條鏈＋v1 rand_s0）／F008c2（T602 第七輪訓練 v1 rand_s1／s2 後比較）。
  v1 rand_s0 就是 T602 的正式第 6 段（`models/t602/rand_s0_*` 到 966 000 步），剩 59 段／15 次執行。
- 新增：
  - `budget.run_session(snap_dir=)`、`t602_train.py --snap-dir`：段內每次評估與段末的 actor 快照（只讀、不入庫；v1 逐位元不變由測試確認）。
  - `stats.cluster_diff_ci`：同一情境在多個時間點重複評估時，以情境為群集的配對差區間（模擬涵蓋率測試）。
  - `scripts/f008c_segment.py`（訓練、評估、判定；W1／W3 門檻於訓練前提交 `28b9af5`）、`f008c_media.py`、`f008c_write_md.py`；`t602_pair_anim.py` 拆出共用的 `write_media`。
- 量化（驗證集 7000–7199，200 情境；numpy 2.4.6、torch 2.15.0+cpu）：
  - v3：段內 7 個時間點平均 0.687／0.641／0.633，段末（966 000 步）0.810／0.735／0.730，起點 0.755／0.710／0.555。
  - 續訓後（840k、860k 平均 − 起點）：v3 合併 −0.103 [−0.145, −0.062]，**仍有下降**；v1 rand_s0 −0.378 [−0.451, −0.304]。
  - 同鏈對照 rand_s0：段內平均 v3 − v1 +0.159 [+0.123, +0.196]，段末 0.810 vs 0.680（+0.130 [+0.050, +0.207]）→ 方向有利於 v3，但只有 1 條鏈，依事先規則**不判定**。
  - 評估集恢復步數：v3 三條鏈都是 42 000 步，v1 rand_s0 102 000 步。
  - 成本：每段存檔 1.79–1.80 MB，剩餘 27 段約 49 MB；接回時間 < 0.1 s。
- 訓練 4 段平行 wall 3332 s（3.63 核·時）：本次容器每步 19.6–20.5 ms（第六輪約 15.5 ms），每段 52.9–55.5 分鐘，**超過 40 分鐘上限**（段長是協定的一部分，不切段）。驗證集評估 7 000 回合，18 分鐘。
- 測試：**829 passed**（第六輪的 825＋4：`tests/test_budget.py` 3 項、`tests/test_stats.py` 1 項；4 核工作佇列、4 份工作樹副本逐檔執行 792 項，wall 665 s，numpy 2.4.6，最慢 test_f007 seed1 129 s；
  test_docsite／test_finalreport 37 項與 test_budget 32 項在最終工作樹執行）；`ruff check .`、`t404_final.py --check`、`t402_site.py --check`、`t504_plan.py --check` 通過。
- Repo（提交前）：.git 451 MB（淺層 clone）、models 132 MB、docs/media 308 MB；新增二進位約 14 MB（≤ 15 MB）：媒體 3.9 MB（GIF 2.40、MP4 0.90、PNG 4 張 0.59）、`models/f008c/` 9.2 MB（checkpoint 2.9、轉移 5.4、best 1.0；採用 v3 時由此接續）、v1 rand_s0 checkpoint 0.95 MB。
  F008c2 判定後若維持 v1，`models/f008c/` 與 `models/t602/*_tail.xz`（5.4 MB）可由工作樹移除。
- 報告：docs/test-reports/2026-12-26_F008c1.md；資料：docs/test-reports/data/2026-12-26_F008c1.json；動畫：docs/media/2026-12-26_F008c1.gif/.mp4（rand_s0，v1 vs v3，情境 7001／7017）。
- 下一步：**T602 第七輪＋F008c2（同一次執行，段內快照不入庫）**：
  1. `F008C_CACHE=<暫存> PYTHONPATH=. python3 scripts/t602_train.py --snap-dir <暫存>/v1`（排程 rand_s1、rand_s2、place_s0、place_s1）。
  2. `F008C_CACHE=<暫存> PYTHONPATH=.:scripts python3 scripts/f008c_segment.py --eval --tag <日期>_F008c2 --pairs v1:rand_s1,v1:rand_s2 --merge 2026-12-26_F008c1` → W1／W3 判定、`f008c_media.py --tag ...`、報告與給 Dof 的建議。
  3. 以 F008c2 為該次的一項；T602 第七輪的階段報告可併入下一次（段末 checkpoint 已入庫，之後再評估即可）。

## 2026-12-26（台北 14:37 排程，開發執行）｜F008c2 協定 v3 與 v1 的整段比較與協定建議（完成 [x]；F008、F008c 隨之完成）
- **需要 Dof 決定（置頂）**：
  1. **T602 的 randplace 剩餘 27 段是否改用協定 v3**（每段另存最近 40 000 筆轉移，下一段開始時接回）？依訓練前訂定的門檻，**建議改用**。
     改用：由 `models/f008c/` 的 966 000 步接續（不必重訓），repo 約多 49 MB，縮放曲線須註明 828 000 步以前為 v1；不改用：整條曲線同一協定，但 4×／8× 會低估連續訓練。
     收到指示前維持 v1。
  2. 延續（未收到指示）：QA 觸發時段（上次 QA 為 12-23，之後已 5 次開發執行）、T504 的順序調整（T605／T607／T801 提前）。
- 依時段規則（14 時）為開發執行；接續 `[~]` F008 的最後一個子項。所需的 v1 對照段由 T602 第七輪的正式訓練產生。
- 訓練（v1，4 核平行，wall 2111 s，在 40 分鐘上限內）：rand_s1／s2 第 6 段（828 000 → 966 000 步，2108／2077 s，每步 12.7–12.9 ms）、place_s0／s1 第 2 段（224 000 → 336 000 步，1682／1658 s，過 2× 預算點並存快照）。
  T602 累計 21.71 核·時，剩 55 段（14 次執行）。place 兩段本次不評估。
- 量化（驗證集 7000–7199，200 情境 × 3 鏈；numpy 2.4.6、torch 2.15.0+cpu）：
  - **段內 7 個時間點平均**：v3 0.654、v1 0.489；v3 − v1 = **+0.165 [+0.145, +0.184]**，逐鏈 +0.159／+0.175／+0.160，3 鏈 t 區間 [+0.143, +0.187] → W1 成立。
  - **段末 966 000 步**：v3 − v1 = +0.088 [+0.040, +0.136]（McNemar p = 0.000391）→ W3 成立。
  - 續訓後下降：v3 −0.103 [−0.145, −0.062]、v1 −0.324 [−0.364, −0.285]，v3 減輕但沒有消除。恢復步數 v3 42 000、v1 102 000–112 000。
  - 差距集中在段的前中段（840k–940k +0.133 到 +0.243），960k 只剩 +0.033；評估集（另一批情境）的段內平均差 +0.159，方向一致。
  - 跨執行對照：rand_s1／s2 起點策略重評 400/400 與 F008c1 相同。
  - 限制：每鏈每協定只訓練 1 次、只比較 1 段，v3 連續多段的累積效果沒有測試。
- 新增：`scripts/f008c2_write_md.py`（結果產生前先提交 `d83d896`）；`f008c_segment.py` 併入後依鏈名排序、記錄事先評估的區塊數；`f008c_media.py` 只取本次新增對照的鏈做動畫（原規則會選到與 F008c1 完全相同的一段）；
  `f008c_write_md.py` 的表格可供兩份報告共用（F008c1 報告重新產生逐字相同）；`tests/test_budget.py` +1。
- 測試：**830 passed**（4 核工作佇列、4 份工作樹副本逐檔執行 62 個檔案，wall 723 s，全部通過；test_budget／test_docsite／test_finalreport 70 項在文件更新後於主工作樹執行；numpy 2.4.6）；`ruff check .`、`t404_final.py --check`、`t402_site.py --check`、`t504_plan.py --check` 通過。
- Repo（提交前）：.git 457 MB（淺層 clone）、models 133 MB、docs/media 311 MB；新增二進位約 8.5 MB（≤ 15 MB）：媒體 3.1 MB（GIF 1.82、MP4 0.64、PNG 4 張 0.60）、checkpoint／best 更新 4.1 MB、place 的 2× 快照 1.3 MB。
- 報告：docs/test-reports/2026-12-26_F008c2.md；資料：docs/test-reports/data/2026-12-26_F008c2.json；動畫：docs/media/2026-12-26_F008c2.gif/.mp4（rand_s2，v1 vs v3，情境 7008／7009）。
- 下一步：**T602 第八輪**。
  - Dof 尚未決定時：`t602_train.py place_s0 place_s1 place_s2 rand_s0`（先推進不受協定影響的 place，減少改用 v3 後作廢的 v1 rand 段），階段報告合併第七輪（place 2× 預算點、段末評估）。
  - Dof 決定改用 v3 時：先讓 `t602_train.py` 的 randplace 改由 `models/f008c/` 接續並以 `carry="tail", save_tail=40000` 訓練，報告註明協定分界在 828 000 步。

## 2026-12-27（台北 02:37 排程，開發執行）｜T602 RL 運算預算縮放（進行中 [~]，第八輪；併入第七輪的報告；新增 F009）
- **需要 Dof 決定（置頂）**：
  1. **T602 的 randplace 剩餘段是否改用協定 v3**（延續 F008c2，建議改用）？收到指示前維持 v1，並先推進 place。
  2. **更正 F008c2 報告的一句話**：「place 沒有段邊界下降」只適用續訓前成功率低的邊界。本輪量到續訓前成功率高的 5 個 place 邊界全部下降，因此 place 也可能需要 v3。
     不需要現在決定：下一次執行先做 F009（place 的 v3 vs v1 整段比較），完成後附建議。若 Dof 想直接兩個任務都改用 v3，請告知，F009 就取消。
  3. 延續（未收到指示）：QA 觸發時段（上次 QA 為 12-23，之後已 6 次開發執行）、T504 的順序調整（T605／T607／T801 提前）。
- 依時段規則（02 時）為開發執行；`[~]` 只有 T602，Dof 尚未決定 randplace 協定，依既定計畫排 place 三條鏈＋rand_s0。
- 訓練（v1，4 核平行，wall 2012 s，在 40 分鐘上限內）：place_s0／s1 第 3 段（336 000 → 448 000 步，1617／1578 s）、place_s2 第 2 段（224 000 → 336 000 步，1587 s，過 2×）、
  rand_s0 第 7 段（966 000 → 1 104 000 步，2011 s，到 4×），每步 11.9–12.3 ms。累計 23.59 核·時，剩 51 段（13 次執行）。
  開始 5 分鐘後中止並重新開始，以便在段末另存 place 三條鏈各 40 000 筆轉移（1.19–1.22 MB）；兩次執行共同的 8 個評估點成功率與回報完全相同。
- 量化（T207 的 200 情境，numpy 2.4.6；比較方式在任何 200 情境評估前提交 `f9bdf04`）：
  - **主要比較 place 1× → 2×（last@B，3 鏈）**：0.662 → 0.882，前成後敗 39、前敗後成 171，McNemar p = 6.55e-21；配對差 +0.220 [+0.175, +0.263]；逐鏈 +0.425／+0.140／+0.095。
    限制：種子間 t 區間 [−0.225, +0.665] 含 0；兩點離段起點 46 000 與 92 000 步。
  - 次要比較（段末 vs 同鏈 2×，Holm 校正）：place 336 000 步 0.882 → 0.882（p = 1，同段內相隔 20 000 步的短距離波動）；**place 448 000 步（2 鏈）0.915 → 0.840**（−0.075 [−0.119, −0.030]，Holm 0.00421）；
    randplace 966 000 步 0.743 → 0.690（−0.053 [−0.103, −0.003]，Holm 0.0867）。
  - rand_s0 的 4×：last 0.800（對同鏈 2× 0.755，p = 0.321）；只有 1 條鏈，不下縮放結論。
  - 縮放曲線（last）：place 1× 0.662 → 1.42× 0.907 → 2× 0.882 → 2.13× 0.882 → 2.84× 0.840（2 鏈）；randplace 1× 0.758 → 2× 0.743 → 3× 0.747 → 3.5× 0.690 → 4× 0.800（1 鏈）。
    兩個任務都不是隨步數單調上升，目前不能外推到腳本 99 % 所需的預算。
  - T207 結論在 2× 維持：所有快照仍顯著低於腳本 200/200（place 2× 0.790–0.945，p ≤ 0.00098），放置誤差為腳本的 35.9–47.9 倍（place）；RL 週期為腳本的 0.34–0.44 倍。
  - **段邊界**：place 續訓前成功率 0.85–0.96 的 5 個邊界 d 為 −0.16／−0.08／−0.28／−0.29／−0.32（平均 −0.226）；同水準的段內對照 21 個位置平均 −0.007、5 百分位 −0.130（4/5 低於它）、最小 −0.280（2/5 低於它）。
    依水準分組是看到資料後才做的，只作描述。place 的 8× 預算點離段起點只有 32 000 步，而 4/5 個高水準邊界恢復要 54 000–96 000 步，v1 會低估 8×。randplace 累計 18/19 個邊界低於段內對照 5 百分位。
  - 管線檢查：舊模型重評 1000/1000、第 6 輪快照跨容器重評 3600/3600 逐回合成敗相同。
- 新增：`t602_report.py`——`--prev-ckpt <rev>`（被覆寫的段末 checkpoint 由 git 取回）、`seg_points`、`scaling_curve`／`plot_scaling`、`level_control`（同水準的段內對照）；`t602_pair_anim.py --mult`（兩個預算點的對照動畫）；
  `t602_write_md.py` 的第 8 輪段落（第 5、6 輪報告重新產生逐字相同）。F008c2 報告與產生器加註更正。
- 測試：**832 passed**（F008c2 的 830＋`tests/test_budget.py` 2 項：前一輪 checkpoint 併入段末組與縮放曲線、第八輪 JSON 可重算且報告逐字可重建）。
  62 個檔案 760 項以 4 核工作佇列在 4 份工作樹副本逐檔執行（wall 596 s，最慢 test_f007 seed1 149 s）；test_budget 35 項、test_docsite／test_finalreport 37 項在最終工作樹執行；numpy 2.4.6。
  `ruff check .`、`t404_final.py --check`、`t402_site.py --check`、`t504_plan.py --check` 通過。
- Repo（提交前）：.git 470 MB（淺層 clone）、models 138 MB、docs/media 314 MB；新增二進位約 12 MB（≤ 15 MB）：媒體 2.8 MB（GIF 1.30、MP4 0.45、PNG 7 張 1.05）、checkpoint 3.8 MB、轉移 3.6 MB、best 與 2×／4× 快照 1.9 MB。
- 報告：docs/test-reports/2026-12-27_T602_r8.md；資料：docs/test-reports/data/2026-12-27_T602_r8.json；動畫：docs/media/2026-12-27_T602_r8.gif/.mp4（place_s0，1× vs 2×，情境 1001／1017）。
- 下一步：**F009**（Dof 沒有另外指示時）。
  1. 把 `scripts/f008c_segment.py` 的設計推廣到 place：每條鏈由第八輪段末的 `_ckpt.pt`＋`_tail.xz` 開始，主要量＝段內等距時間點的驗證集成功率平均，門檻訓練前提交；v3 放獨立目錄，不可覆寫 `models/t602/`。
  2. 第一次執行訓練 v3 三條鏈＋v1 一條鏈（v1 就是 T602 的正式下一段，開 `--snap-dir`），第二次執行補 v1 兩條鏈後判定。
  3. Dof 決定 randplace 改用 v3 時：由 `models/f008c/` 的 966 000 步以 `carry="tail"` 接續，v1 的 rand_s0 4× 只作對照。

## 2026-12-27（台北 14:37 排程，開發執行）｜F009a place 段邊界的協定比較：v3 整段訓練與第一條對照鏈（完成 [x]；F009 → [~]，新增 F009b、F010）
- **給 Dof（置頂）**：
  1. **仍待決定：T602 的 randplace 剩餘段是否改用協定 v3**（F008c2，建議改用）？收到指示前維持 v1。place 目前不需要決定，F009b 完成後附建議。
  2. **新發現**：部分 RL 取放回合的關節速度瞬間超過模型上限 180 deg/s（本次最大 762 deg/s，q6），T204 腳本沒有。T207 的比較只列力矩使用率，沒有列這一項 → 新增稽核項目 F010。
  3. 延續（未收到指示）：QA 觸發時段（上次 QA 為 12-23，之後已 7 次開發執行）、T504 的順序調整（T605／T607／T801 提前）。
- 依時段規則（14 時）為開發執行；依上次計畫做 F009。整段比較需要 v3 與 v1 各 3 條鏈共 6 段，單次執行只能訓練 4 段 → 拆為 F009a（本次：v3 三條鏈＋v1 place_s2）／F009b（T602 第九輪訓練 v1 place_s0／s1 後判定）。
- 設計與門檻於訓練前提交（`701ac01`）：主要量＝段內 5 個等距時間點（間隔 20 000 步，同 F008c）的驗證集成功率平均，W1／W3 門檻值同 F008c。三條鏈起點不同，以離段起點的步數對齊。
- 訓練（4 核平行，wall 2420 s，略超過 40 分鐘上限；每步 17.4–18.3 ms，第八輪約 12 ms）：v3 place_s0／s1（448 000 → 560 000 步）、v3 place_s2 與 v1 place_s2（336 000 → 448 000 步）。
  v1 place_s2 就是 T602 的正式第 3 段；T602 累計 24.27 核·時，剩 50 段（13 次執行），這一段的 T207 情境評估留待第九輪報告。
- 量化（驗證集 7000–7199，200 情境；numpy 2.4.6、torch 2.15.0+cpu）：
  - v3：段內平均 0.765／0.830／0.885，段末 0.840／0.915／0.895，起點 0.725／0.915／0.900；續訓後（P1、P2 平均 − 起點）合併 −0.063 [−0.096, −0.031]，仍有下降。
  - 同鏈對照只有 place_s2：段內平均 v3 − v1 = +0.134 [+0.098, +0.170]；續訓後變化 v3 −0.083、v1 −0.163。
  - **與預期不一致的一點**：在 8× 預算點的段內位置（P2），v3 比 v1 低 0.075（[−0.145, −0.004]，McNemar p = 0.0534）；段末 +0.025 [−0.037, +0.086] 分不出高低。
    同一次執行內相鄰時間點的成功率最多變動 0.225，單一時間點不足以解讀。F009 的動機「v1 會低估 8×」目前沒有得到支持，也沒有被否定。
  - 只有 1 條對照鏈，依事先規則**不判定**。
  - 關節速度（前 20 個驗證情境）：4 個段末策略有 0–3 個回合超過 180 deg/s，腳本 0/20。
  - 成本：v3 每段存檔 1.16–1.20 MB，place 剩餘 22 段約 26 MB。
- 新增：`scripts/f009_segment.py`（`--train`／`--eval`／`--speed`）、`f009_media.py`、`f009_write_md.py`；`f008c_segment.py` 的 `compare`／`decide`／`segment_curve` 可指定鏈與時間點（預設值不變，F008c 兩份 JSON 可重算）。
- 開發中發現：第一版設計取 10 個時間點，理由是「較穩」，但那是把兩個標準差讀反了（10 點 0.056、5 點 0.038）；訓練前改回 5 點並更正說明。
- 測試：**834 passed**（第八輪的 832＋`tests/test_budget.py` 2 項）。62 個檔案 760 項以 4 核工作佇列在 4 份工作樹副本逐檔執行（wall 685 s，最慢 `test_seed1_pair_escalates_and_is_cleared` 156 s）；test_budget 37 項、test_docsite／test_finalreport 37 項在最終工作樹執行；numpy 2.4.6。
  `ruff check .`、`t404_final.py --check`、`t402_site.py --check`、`t504_plan.py --check` 通過。
- Repo（提交前）：.git 479 MB（淺層 clone）、models 145 MB、docs/media 316 MB；新增二進位約 10 MB（≤ 15 MB）：媒體 2.0 MB（GIF 1.12、MP4 0.40、PNG 4 張 0.48）、`models/f009/` 7.3 MB（checkpoint 2.8、轉移 3.5、best 0.9；採用 v3 時由此接續）、v1 place_s2 checkpoint 0.93 MB。
- 報告：docs/test-reports/2026-12-27_F009a.md；資料：docs/test-reports/data/2026-12-27_F009a.json；動畫：docs/media/2026-12-27_F009a.gif/.mp4（place_s2，v1 vs v3，情境 7002／7016）。
- 下一步：**F009b＋T602 第九輪的 place 段**。
  1. `F009_CACHE=<暫存> PYTHONPATH=. python3 scripts/t602_train.py place_s0 place_s1 <另 2 鏈> --snap-dir <暫存>/v1`。另 2 核可排 place_s2 或 rand 鏈的 v1 段，但若之後決定改用 v3，這些段會作廢。
  2. `f009_segment.py --eval --tag <日期>_F009b --pairs v1:place_s0,v1:place_s1 --merge 2026-12-27_F009a` → W1／W3 判定（門檻不可改）、`f009_media.py --tag ...`、判定報告（`f009_write_md.py` 只供未齊全時使用，須另寫產生器，可參考 `f008c2_write_md.py`）。
  3. 之後做 F010（關節速度稽核），再接 T602。

## 2026-12-28（台北 02:37 排程，開發執行）｜F009b place 協定 v3 與 v1 的整段比較與協定建議（完成 [x]；F009 隨之完成）
- **需要 Dof 決定（置頂）**：
  1. **T602 剩餘的訓練段是否改用協定 v3**（每段另存最近 40 000 筆轉移，下一段接回）？收到指示前兩個任務都維持 v1。
     - randplace（26 段）：F008c2 建議改用，證據明確（段內平均差 +0.165，3 條鏈一致）。
     - place（22 段）：本次依事先規則也建議改用，但餘裕很小（見下）。
     - 看法：randplace 若改用，place 一起改，兩個任務維持同一協定（repo 約多 26 MB）；randplace 若不改，只為 place 改用的理由不強。
  2. 延續（未收到指示）：QA 觸發時段（上次 QA 為 12-23，之後已 8 次開發執行）、T504 的順序調整（T605／T607／T801 提前）。
- 依時段規則（02 時）為開發執行；接續 `[~]` F009 的最後一個子項。
- 訓練（v1，T602 第九輪）：place_s0／s1 第 4 段（448 000 → 560 000 步，wall 37.0／36.4 分鐘，在 40 分鐘上限內；每步 16.4–16.5 ms）。
  只訓練這 2 段：其他鏈的 v1 段在改用 v3 後會作廢；另外 2 核同時執行全套測試，之後評估已存在的快照。T602 累計 25.48 核·時，剩 48 段（12 次執行）。
- 量化（驗證集 7000–7199，200 情境 × 3 鏈；門檻於 F009a 訓練前提交，沒有修改；numpy 2.4.6、torch 2.15.0+cpu）：
  - **段內 5 點平均**：v3 0.827、v1 0.768；v3 − v1 = **+0.059 [+0.037, +0.080]**，逐鏈 +0.001／+0.041／+0.134 → W1 成立。
  - **段末**：v3 − v1 = −0.017 [−0.051, +0.017]（McNemar p = 0.387）→ W3 成立。
  - **餘裕（看到結果後加做，不改變判定）**：place_s0 在 1000 次評估中只差 1 次成功；去掉 place_s2 後平均差 +0.021；把段末併入平均為 +0.046，且 place_s0 變成 −0.012；以鏈為單位的 t 區間 [−0.111, +0.228] 含 0。
  - 續訓後變化：v3 −0.063 [−0.096, −0.031]、v1 −0.110 [−0.147, −0.073]。
  - **8× 預算點的段內位置（P2）**：v3 − v1 = −0.010 [−0.053, +0.033]，F009a 的反方向沒有一致重複（−0.020／+0.065／−0.075）。
    兩種協定在 P2 都低於續訓前（−0.088／−0.078）。place 最後一段只有 32 000 步，8× 點一定在段邊界後 32 000 步量測，改用 v3 不能解決 → 訓練該段前要先決定量測方式。
  - 跨執行對照：place_s0／s1 起點策略重評 400/400 與 F009a 相同。
- 新增：`scripts/f009b_write_md.py`（兩種結果的判定文字在評估前先提交 `635dd76`；§5.3 餘裕與 §5.4 後段是看到結果後加的，報告中有標明）；`tests/test_budget.py` +2。
- 環境：`pip install -r requirements.txt` 在隔離建置下編譯 pybullet 失敗，整批套件都沒有裝上，但指令經管線後結束碼為 0。須先裝其他套件，再以 `--no-build-isolation` 單獨編譯 pybullet（約 2 分鐘）。
- 測試：**836 passed**（F009a 的 834＋`tests/test_budget.py` 2 項）。62 個檔案 760 項以 2 核工作佇列在 2 份工作樹副本逐檔執行（與 2 個訓練行程並行，wall 約 20 分鐘，最慢 `test_seed1_pair_escalates_and_is_cleared` 144 s）；
  test_budget 39 項、test_docsite／test_finalreport 37 項在最終工作樹執行；numpy 2.4.6。`ruff check .`、`t404_final.py --check`、`t402_site.py --check`、`t504_plan.py --check` 通過。
- Repo（提交前）：.git 474 MB（淺層 clone）、models 145 MB、docs/media 318 MB；新增二進位約 4.3 MB（≤ 15 MB）：媒體 2.1 MB（GIF 1.06、MP4 0.42、PNG 4 張 0.58）、checkpoint／best 2.2 MB。
- 報告：docs/test-reports/2026-12-28_F009b.md；資料：docs/test-reports/data/2026-12-28_F009b.json；動畫：docs/media/2026-12-28_F009b.gif/.mp4（place_s0，v1 vs v3，情境 7025／7001）。
- 下一步：
  1. **F010**（RL 回合關節速度超限的稽核；相依：無）。不受協定決定影響，先做。
  2. 再接 T602：Dof 決定 v3 時，由 `models/f008c/`（rand）與 `models/f009/`（place）以 `carry="tail"` 接續；未決定則先排 place 的 v1 段，並把 place_s0／s1 560 000 步與 place_s2 448 000 步的 T207 情境評估併入階段報告。

## 2026-12-28（台北 14:37 排程，開發執行）｜F010 RL 回合關節速度超限的稽核（完成 [x]；新增 F011，拆為 F011a／F011b）
- **需要 Dof 決定（置頂）**：
  1. **T602 剩餘的 48 段是否暫停**？F010 發現手臂與夾爪模型有兩個缺項，修正後 RL 的訓練環境會和現在不同。
     建議先做 F011a（不必重新訓練），再決定 T602 在舊模型上收尾，或在新模型上以較少的預算點重做。收到指示前先做 F011a。
     v3 協定的決定（randplace／place）也可以一併延後。
  2. **T207c 的「取放任務最佳 RL 有效產能高於傳統」目前不可引用**（T207a／T207c 報告與總報告 §6.4、表 14 已加註）。
  3. 延續（未收到指示）：QA 觸發時段（上次 QA 為 12-23，之後已 9 次開發執行）、T504 的順序調整（T605／T607／T801 提前）。
- 依時段規則（14 時）為開發執行；T602 等待協定決定，依上次計畫做 F010。
- 作法：`SpeedMeter` 掛在環境既有的 `substep_cb`，逐 2 ms 子步只讀關節速度、接觸與手指速度；T207 的 200 情境 × 19 方法。判準 J1–J4 與機制假說在評估前提交（`2e45cb3`）。
- 量化（numpy 2.4.6、torch 2.15.0+cpu）：
  - **普遍程度**：取放任務的 7 個 RL 模型 1 309/1 400 回合超過 180 deg/s；reach 0/800；傳統基準為 pick 1、place 2、randplace 38、reach 0、obstplace 0（各 200 回合）。
    place 的事件長度中位數只有 4 ms，F009a 每 50 ms 取樣，所以當時嚴重低估。
  - **超限視為失敗時**：J1 成功率排序 14/14 維持；J2 reach 維持；J3 週期較短有 4 個模型因共同成功情境太少無法判定；
    **J4 改變**——最佳 RL／傳統的有效產能比 pick 1.53 → 0.00、place 1.62 → 0.07、randplace 1.13 → 0.02（reach 2.10 不變）。
    對停止條件敏感：只計連續 > 10 ms 的超限時，place 為 1.07，其餘仍低於 1。
  - **原因**：第一個事件發生時，內環的參考速度全部在上限內，所以是接觸反應。
    事先假說「手指沒有速度上限（實測 3.2 m/s 撞擊）是主因」**未達門檻**：限速 0.15 m/s 後超限只減少 32 %（門檻 50 %），只解釋關節 4、5（551 → 2 個）。
  - **看到結果後加做的探索**：連桿 6 加 0.1 kg·m² 的薄圓盤（近似馬達轉子的反射慣量，原模型沒有）後超限減少 82 %，最佳模型的 pick、place 產能比回到 1.44、1.50。慣量值取自第三方模型，只試一個值。
  - 工作站共用的夾爪在受控試驗中也有閉合撞擊（偏心 2 mm → 416 deg/s），實際任務是否超限尚未量測 → F011a。
  - 管線檢查：3 800 回合中 3 775 回合與 T207a 完全相同；其餘 25 回合掛／不掛量測器逐位元相同，差異不是量測造成（成敗不同 1 回合）。
- 新增：`sixaxis/speedaudit.py`、`scripts/f010_report.py`、`f010_media.py`、`f010_write_md.py`＋`f010_text.py`、`tests/test_speedaudit.py`（9 項）。
- ROADMAP 調整：新增 F011；T603、T604 都要從頭訓練，相依改為 F011a。
- 測試：**845 passed**（F009b 的 836＋9 項）。62 個檔案 760 項以 3 核工作佇列在 3 份工作樹副本執行（與評估並行）；test_budget 39 項、test_docsite／test_finalreport 37 項、test_speedaudit 9 項在最終工作樹執行；numpy 2.4.6。
  `ruff check .`、`t404_final.py --check`、`t402_site.py --check`、`t504_plan.py --check` 通過。
- Repo（提交前）：.git 476 MB（淺層 clone）、models 145 MB、docs/media 320 MB；新增二進位約 1.9 MB（≤ 15 MB）：GIF 0.82、MP4 0.48、PNG 5 張 0.58；逐回合資料 JSON 7.0 MB。
- 報告：docs/test-reports/2026-12-28_F010.md；資料：docs/test-reports/data/2026-12-28_F010.json；動畫：docs/media/2026-12-28_F010.gif/.mp4（place，情境 1098：原模型／手指限速／腕部慣量）。
- 下一步：**F011a**。
  1. 查核 UR5 關節轉子慣量與減速比的可引用來源；查不到就掃描 0.01–0.3 kg·m² 並標明是假設值。
  2. 環境與工作站加入兩個選項（轉子慣量、手指速度上限），預設關閉時逐位元不變。PyBullet 沒有 armature，改連桿慣量時須滿足三角不等式，且要在第一次 step 之前。
  3. 用 `SpeedMeter` 重新稽核 19 個方法與工作站任務，報告 J1–J4 對慣量值的敏感度。

## 2026-12-29（台北 02:37 排程，開發執行）｜F011a 模型選項（轉子反射慣量、手指速度上限）與重新稽核（完成 [x]；F011 → [~]，新增 F012）
- **需要 Dof 決定（置頂）**：
  1. **是否以修正後的模型（轉子慣量文獻值＋手指 0.15 m/s）進行 F011b**，從頭訓練 place 3 種子一段？建議採用。
  2. **T602 剩餘的 48 段**：建議停在目前的預算點收尾，不再於舊模型上續訓；v3 協定的決定也就不再急迫。
     理由：在修正後的模型上，現有 RL 模型的取放產能低於傳統，舊模型的產能結論不能直接用於實機情境。
  3. 延續（未收到指示）：QA 觸發時段（上次 QA 為 12-23，之後已 10 次開發執行）、T504 的順序調整（T605／T607／T801 提前）。
- 依時段規則（02 時）為開發執行；依上次計畫做 F011a。
- 數值來源：Raviola 2023（UR5，減速比 101）與 Clochiatti 2024（UR5e，減速比 100）的全文數值表，書目以 Crossref 核對。反射慣量：基座三軸 2.18、腕部 0.234 kg·m²（UR5e 為 1.5–1.9 與 0.21）。
- 實作：`sixaxis/drivetrain.py`，RL 環境與工作站各設定類別加入 `rotor`／`finger_vmax`，預設關閉。PyBullet 沒有 armature：接觸響應以連桿軸向慣量近似，自由運動以力矩換算做到與精確模型相同。
- 量化（不重新訓練，T207 的 200 情境；判準 K1–K4 於正式評估前提交 `9ed49da`；numpy 2.4.6、torch 2.15.0+cpu）：
  - **K1 成立但餘裕很小**：兩個選項都開時，取放 7 個 RL 模型超限 1,309 → 134/1,400（9.6 %，門檻 10 %，Wilson 95 % [8.1 %, 11.2 %]）；103 個來自成功率 0 的 `sac_pick_s1`。
  - **K2**：J1–J3 維持；J4 改變。產能比 pick／place／randplace：只加轉子 1.54／1.46／1.09，再限手指後 0.69／0.86／0.86；四個慣量倍率（0.05–1）都低於 1。
  - **K3**：T111、T208a、T305b 在原模型上沒有超限（13 回合）；開啟後成敗相同、產出合計相同。班次在急停時力矩需求短暫超過額定（最高 2.03 倍、數 ms），依判準記為受影響；受控試驗中夾限在額定後，停止行程最多多 0.22 mm。
  - **K4**：5 個傳統基準的成功率都沒有下降 → 建議 F011b 採用 full。
  - **新限制**：RL 的指令使馬達力矩飽和（1,193/1,400 回合，原模型 58）。
  - 交叉驗證：偏心 4–12 mm 閉合的關節峰值，PyBullet 近似與 MuJoCo 原生 armature 都降到 14 deg/s 以下（原模型 165–392）。
- 開發中發現並處理：
  - T110 的 RRT* 在解的成本等於直線下界時拋出 ValueError（既有缺陷）→ 已修正並加回歸測試；既有報告不受影響（以前遇到就會中斷）。
  - T111 的 `SortCell` 沒有套用 F003 修正，一個「只加轉子」的回合因此把圓柱拖出料箱；套用後成功 → 列為 F012，連同工作站控制器缺少力矩夾限。
- 測試：**863 passed**（F010 的 845＋`tests/test_drivetrain.py` 17 項、`tests/test_planning.py` 1 項）。其餘檔案 774 項以 3 份工作樹副本逐檔平行執行（wall 780 s，最慢 `test_f007.py` 327 s）；
  test_papers 13 項、test_budget 39 項、test_docsite／test_finalreport 37 項在正式工作樹執行（test_papers 在副本中因 `docs/media` 是符號連結而誤報 4 項，正式工作樹 13 項全過）；numpy 2.4.6。
  `ruff check .`、`t404_final.py --check`、`t402_site.py --check`、`t504_plan.py --check` 通過。
- Repo（提交前）：.git 479 MB（淺層 clone）、models 145 MB、docs/media 322 MB；新增二進位約 2.9 MB（≤ 15 MB）：GIF 1.49、MP4 0.61、PNG 6 張 0.79；逐回合資料 JSON 6.0 MB。
- 報告：docs/test-reports/2026-12-29_F011a.md；資料：docs/test-reports/data/2026-12-29_F011a.json；動畫：docs/media/2026-12-29_F011a.gif/.mp4（randplace，情境 1110：原模型 vs 轉子慣量＋手指限速）。
- 下一步：
  1. 收到指示前先做 **F012**（不依賴 RL 模型的決定）：`SortCell` 套用 F003 修正並量化掉出率、`GraspScene` 力矩夾限選項。
  2. Dof 同意後做 **F011b**：先加入速度指令的加速度限制（或縮小 `e_max`），再以 `rotor=1.0, finger_vmax=0.15` 從頭訓練 place 3 種子一段。
  3. 之後依序 T603／T604（從頭訓練，用修正後的模型）或 T605（不需重新訓練 RL）。

## 2026-12-29（台北 14:37 排程，開發執行）｜F012 工作站的兩個既有缺口：`SortCell` 鬆爪接觸修正、控制器力矩夾限（完成 [x]）
- **需要 Dof 決定（置頂，延續 F011a，未收到指示）**：
  1. **是否以修正後的模型進行 F011b**（從頭訓練 place 3 種子一段）？建議採用；本次結果補充兩點：工作站用轉子慣量時一併設 `tau_clip=1.0`，RL 環境從頭訓練時一併加入鬆爪接觸修正。
  2. **T602 剩餘的 48 段**是否取消或改在新模型上重做？建議停在目前的預算點收尾。
  3. QA 觸發時段（上次 QA 為 12-23，之後已 11 次開發執行）、T504 的順序調整（T605／T607／T801 提前）。
- 依時段規則（14 時）為開發執行；F011b 與 T602 等 Dof 決定，依規則做下一個 Fxxx。
- 實作：
  - `SortConfig.release_fix`（預設開啟）：F003 的修正補到 T111 的 `SortCell`；`t111_report.py`、`f011a_report.py` 固定為舊行為。
  - `tau_clip`（× 額定，預設關閉）：`GraspScene` 與分類、上下料、行為樹、班次的設定都有。未飽和時逐位元不變。
  - 量測工具：`contactfix.ReleaseProbe`（只讀鬆爪普查）、`drivetrain.stop_1dof`／`stop_trial`（停止的單軸模型與受控試驗台）。
- 量化（判準於正式評估前提交 `ca99af0`；numpy 2.4.6、torch 2.15.0+cpu）：
  - **鬆爪**（174 個場景、1,042 次鬆爪）：反向舊點 126 次，其中 42 次把物件帶走 > 5 mm；修正後 0/123。場景失敗 1 → 0（種子 5025，原模型：兩指鎖死，藍長方柱被提起 112 mm 後掉在工作台），沒有場景變差。
  - T111 的 54 個場景重現時成敗、件數、週期完全相同；當時有 22/324 次鬆爪帶走物件，但仍在正確的箱內，所以沒有發現。
  - **事先判準 A2（開啟後 0 次）嚴格不成立**：剩 1 次，是圓柱在搬運中於手中擺動；持續清除過期接觸點也不能防止，原因沒有查明。
  - **夾限**（轉子慣量＋手指限速）：預觸停止行程最多 +0.22 mm；失手急停在搬運中的行程 4 → 11 mm，偏離原路徑 ≤ 1.5 mm。6 個故障班次的產出（合計 167 件）、介入次數與 11 個滑脫回合的成敗都不變。
  - 普查（描述）：RL 取放模型 23/1,136 次鬆爪有反向舊點，腳本基準沒有。
- 開發中發現並處理：
  - 煙霧測試發現黏住的物件是被往上提，水平位移只有 0.2 mm → 提交判準前把量測改為三維位移。
  - 報告初稿把「物件對鉛直的傾斜」當成手內傾斜；查證時發現 RRT* 繞行會讓工具本身傾斜到 112° → 改量物件相對夾爪的傾斜，並改寫兩處說明。
- 測試：**875 passed**（F011a 的 863＋`tests/test_f012.py` 12 項）。63 個檔案 760 項以 3 份工作樹副本逐檔平行執行（wall 774 s，最慢 `test_f004.py` 144 s）；test_budget 39 項、test_docsite／test_finalreport 37 項、test_papers／test_literature 39 項在正式工作樹執行；numpy 2.4.6。
  `ruff check .`、`t404_final.py --check`、`t402_site.py --check`、`t504_plan.py --check` 通過。
- Repo（提交前）：.git 482 MB（淺層 clone）、models 145 MB、docs/media 324 MB；新增二進位約 1.6 MB（≤ 15 MB）：GIF 0.80、MP4 0.20、PNG 5 張 0.61；JSON 0.85 MB。
- 報告：docs/test-reports/2026-12-29_F012.md；資料：docs/test-reports/data/2026-12-29_F012.json；動畫：docs/media/2026-12-29_F012.gif/.mp4（新場景種子 5025：沒有修正 vs 有修正）。
- 下一步：
  1. Dof 同意後做 **F011b**：先加入速度指令的加速度限制（或縮小 `e_max`）與鬆爪接觸修正，再以 `rotor=1.0, finger_vmax=0.15` 從頭訓練 place 3 種子一段。
  2. 未收到指示時做 **T605 學習式失敗偵測器**。T603／T604 排在前面，但都要從頭訓練，訓練設定（指令加速度限制）要由 F011b 先決定，現在做可能需要重訓。


## 2026-12-30（台北 02:37 排程，開發執行）｜T605 學習式失敗偵測器（完成 [x]）
- **需要 Dof 決定（置頂，延續 F011a／F012，未收到指示）**：
  1. **是否以修正後的模型進行 F011b**（從頭訓練 place 3 種子一段）？建議採用。T603／T604 的訓練設定也要等這一步。
  2. **T602 剩餘的 48 段**是否取消或改在新模型上重做？建議停在目前的預算點收尾。
  3. QA 觸發時段（上次 QA 為 12-23，之後已 12 次開發執行；排程目前沒有落在台北 16–23 時）、T504 的順序調整（T607／T801 提前）。
- 依時段規則（02 時）為開發執行；F011b、T602 等 Dof 決定，T603／T604 受其牽制，依上次計畫做 T605。
- 實作：
  - `sixaxis/learndetect.py`：只讀訊號記錄器、因果特徵、事件計分（早於真值的報警算誤報）、三種模型、線上版偵測器、課程資料集讀寫。
  - `FailureMonitor.tap`（預設 None，行為不變）；`_apply` 內重複的 Jacobian／FK 只算一次，`robot.jacobian` 改用既有的純量外積（20,000 組逐位元相同），RL 偵測回合每回合 1.38 → 1.07 s（各量 3 回合平均）。
  - 相依新增 scikit-learn 1.10.0。
- 量化（判準於測試評估前提交 `63a324f`、`329c618`；numpy 2.4.6、torch 2.15.0+cpu、scikit-learn 1.10.0）：
  - 資料：訓練 1,200、測試 2,400（警報、三類真值、殘差峰值與 T208b 逐回合相同）、修正後模型 1,200 回合。
  - **滑落**：梯度提升樹 265/297 = 89.2 %，T208b 162/297 = 54.5 %，同一批資料重新調整的門檻 194/297 = 65.3 %；誤報率 4.3 %／3.3 %／4.8 %。
  - **判準 P1 不成立**：誤報率差的 98.3 % 區間 [−0.5, +2.5]，超過事先訂的 +2 個百分點。勝過重新調整的門檻（P3）成立。碰撞相當，抓取失敗無法判定。
  - **泛化差**：訓練時拿掉夾持力下降，滑落命中率 11.0 %（門檻法 64.6 %）；修正後的模型上滑落誤報率 80.8 %（門檻法 3.2 %），加入 10 個種子的新資料重訓後為 86.8 %／4.7 %。
  - 結論：三類都不符合採用規則，**線上偵測維持 T208b／T208c 的門檻法**。
- 開發中發現並處理：
  - 測試集第一次收集時有 33/2,400 回合的殘差與 T208b 不同，全在障礙物條件：結果與同一行程連續執行的分塊有關，改用 T208b 的 50 回合分塊後逐回合相同。
  - 報告初稿把新模型上的誤報歸因於「閉合時殘差較大」，逐特徵比對後不成立（最近 0.4 s 最大殘差 0.38 vs 0.42 倍門檻）；實際是負載估測只有重量的一半（−0.51 vs −1.00），已改寫。觀測器為什麼有這個偏差沒有查明。
- 測試：**898 passed**（F012 的 875＋`tests/test_learndetect.py` 23 項）。64 個檔案以 2 份工作樹副本逐檔平行執行（與資料收集並行，wall 1,292 s，最慢 `test_seed1_pair_escalates_and_is_cleared` 120 s）；
  之後只改了 `learndetect.py`、T605 腳本與文件，重跑 test_learndetect 23 項、test_detect／test_manual／test_recovery 36 項；test_budget 39 項、test_docsite／test_finalreport／test_papers／test_literature 76 項在正式工作樹執行。
  `ruff check .`、`t404_final.py --check`、`t402_site.py --check`、`t504_plan.py --check` 通過。
- Repo（提交前）：.git 484 MB（淺層 clone）、models 145 MB、docs/media 326 MB；新增二進位約 9.5 MB（≤ 15 MB）：課程資料集 7.1、GIF 1.03、MP4 0.46、PNG 6 張 0.91。
- 報告：docs/test-reports/2026-12-30_T605.md；資料：docs/test-reports/data/2026-12-30_T605.json；動畫：docs/media/2026-12-30_T605.gif/.mp4（滑落：門檻法漏報的 RL 回合 1009、門檻法誤報的腳本回合 1001）。
- 下一步：
  1. Dof 同意後做 **F011b**：先加入速度指令的加速度限制（或縮小 `e_max`）與鬆爪接觸修正，再以 `rotor=1.0, finger_vmax=0.15` 從頭訓練 place 3 種子一段。
  2. 未收到指示時做 **T606 SSM 方向性速度上界與等待姿態**（相依：無，不需重新訓練 RL）。

## 2026-12-30（台北 14:37 排程，開發執行）｜T606 SSM 方向性速度上界與等待姿態（完成 [x]）
- **需要 Dof 決定（置頂，延續 F011a／F012／T605，未收到指示）**：
  1. **是否以修正後的模型進行 F011b**（從頭訓練 place 3 種子一段）？建議採用。T603／T604 的訓練設定也要等這一步。
  2. **T602 剩餘的 48 段**是否取消或改在新模型上重做？建議停在目前的預算點收尾。
  3. QA 觸發時段（上次 QA 為 12-23，之後已 13 次開發執行；排程目前沒有落在台北 16–23 時）、T504 的順序調整（T607／T801 提前）。
- 依時段規則（14 時）為開發執行；F011b、T602 等 Dof 決定，T603／T604 受其牽制，依上次計畫做 T606。
- 實作：
  - `sixaxis/ssmdir.py`：`dir`（沿路徑驗證的方向性位移，附安全性證明）、`dirn`（最近點速度分量，只供反例）、沒有物理的證偽試驗 `KinCase` 與逐段重播。
  - `CrewConfig.policy="dir"`、`wait_pose="clear"`；預設不變，T306a／T306b 的條件逐位元相同。
- 量化（判準於正式評估前提交 `8863108`；班次以 numpy 2.5.3 執行，同 T306b）：
  - **反例**：`dirn` 在最壞情況 3,603/3,946 例低於 C，試驗台 13/48 個闖入回合在運動中接觸。
  - **安全性不退化**：`dir` 在 2,000 條路徑的證偽試驗（最小 0.239 m）、試驗台（0.274 m）、12 個班次（0.333 m）都 ≥ C = 0.208 m。
  - **P1 不成立**：dir − ssm 損失時間 -2.0 [-35.8, +31.9] s、總產出 -1.0 [-4.2, +2.2] 件（6 種子）。逐運動段重播（探索性）：損失時間 595.1 s 減為 572.2 s（-3.8 %）。
  - **P2 不成立且變差**：等待姿態的損失時間 +29.0 [+8.9, +49.1] s、總產出 -1.7 [-4.5, +1.1] 件。
  - 原因：74 % 的損失發生在 S < S₀ = 0.438 m；料箱 B 站位的人員離肩部外殼 0.427 m，與姿態無關。
  - 重現：ssm 種子 1–3 與 T306b 的成品時刻、損失時間、最小分離距離完全相同；試驗台 16 回合完成時間相同。
- 開發中發現並處理：
  - 從等待姿態直接下料會撞機台前牆並一直失敗（下料假設手臂在門外點）→ 先回門外點，加測試。
  - 班次產出差受事件分歧主導（種子 2 的一次夾爪故障走到不同分支，差 7 件），所以加做逐段重播。
  - 背景工作達 2 小時上限，最後一個班次（none 種子 6，只作參考）被中止後重跑。
- 測試：**909 passed**（T605 的 898＋`tests/test_t606.py` 11 項）。65 個檔案 793 項以 2 份工作樹副本逐檔平行執行（wall 1,374 s，最慢 `test_f007.py` 348 s），test_t606 的報告資料檢查與 test_budget／test_docsite／test_finalreport／test_papers／test_literature 共 116 項在正式工作樹執行；numpy 2.4.6。
  第一次執行時 `test_tiers` 失敗：T605 的一個測試名稱含「trained」但不讀模型檔，違反 T401 的命名規則；**這個失敗在本項之前的 main 上就存在**（T605 紀錄的 898 passed 沒有涵蓋最後的更名），已更名修正，分層檢查沒有放寬。
  `ruff check .`、`t404_final.py --check`、`t402_site.py --check`、`t504_plan.py --check` 通過。
- Repo（提交前）：.git 493 MB（淺層 clone）、models 145 MB、docs/media 332 MB；新增二進位約 5.4 MB（≤ 15 MB）：GIF 2.85、MP4 1.61、PNG 9 張 0.92；JSON 0.17 MB。
- 報告：docs/test-reports/2026-12-30_T606.md；資料：docs/test-reports/data/2026-12-30_T606.json；動畫：docs/media/2026-12-30_T606.gif/.mp4（ssm／dir／dirn 並排：人員直衝與相鄰工位）。
- 下一步：
  1. Dof 同意後做 **F011b**：先加入速度指令的加速度限制（或縮小 `e_max`）與鬆爪接觸修正，再以 `rotor=1.0, finger_vmax=0.15` 從頭訓練 place 3 種子一段。
  2. 未收到指示時做 **T607 工作站數位分身 what-if 工具**（相依：無），並納入人員站位與料箱容量的掃描。

## 2026-12-31（台北 02:37 排程，開發執行）｜T607 工作站數位分身 what-if 工具（完成 [x]；新增 F013）
- **需要 Dof 決定（置頂，延續 F011a／F012／T605／T606，未收到指示）**：
  1. **是否以修正後的模型進行 F011b**（從頭訓練 place 3 種子一段）？建議採用。T603／T604 的訓練設定也要等這一步。
  2. **T602 剩餘的 48 段**是否取消或改在新模型上重做？建議停在目前的預算點收尾。
  3. QA 觸發時段（上次 QA 為 12-23，之後已 14 次開發執行；排程目前沒有落在台北 16–23 時）、T504 的順序調整（T801 提前）。
- 依時段規則（02 時）為開發執行；F011b、T602 等 Dof 決定，T603／T604 受其牽制，依上次計畫做 T607。
- 實作：
  - `sixaxis/whatif.py`：情境、解析式、事件式快速模型（與物理班次同一組來料與故障亂數，約 0.02 s/班次）、SSM 進場損失的重播、物理模擬介面。
  - `scripts/t607_whatif.py`：`--set`／`--sweep`／`--tornado` 數秒回答，`--verify` 物理複核；評估流程同一支腳本。元件參數 `data/T607_components.json`。
  - `ssmshift.CrewConfig` 新增換箱批量 `swap_batch` 與站位外移 `stand_off`（預設不變）。
- 量化（預測與判準於物理驗證前提交 `5d6f1cc`；班次以 numpy 2.5.3 執行，同 T606）：
  - 無故障（4 個新情境＋基準，各 3 種子）：總產出逐班次最多差 2 件。故障與人員進場 6 個情境：平均誤差 3.1 %，最大 4.9 %。
  - M1、M4 成立；**M2 有 2/10 個情境不成立**（人員回應 15／180 s，差 3.8／4.0 件，門檻 3）；**M3 有 1/5 個不成立**（加工 15 s 時三個環節接近平衡）。
  - 瓶頸是加工機：加工 30 → 15 s 總產出 +21.0 [+7.2, +34.8] 件。
  - 每 4 箱走入一次＋站位外移 0.25 m（6 種子）：手臂損失時間 -94 s，總產出 +4.0 [+1.0, +7.0] 件（未校正多重比較，校正後下界 -0.1）。
  - **追加驗證不成立**：快速模型推論加工 15 s 時這兩項措施更有用（+6.6 件），物理只有 +2.7 件（+3、-2、+7）。手臂接近滿載又有故障時，快速模型偏樂觀。
  - 基準班次種子 1–3 的完工時刻與 T305b 標稱班次逐一相同。
- 開發中發現並處理：
  - 解析式提交版把「下料時掉落」的條件機率用在所有掉落，高估停機。提交的預測保留，更正版並列（平均誤差 6.2 % → 3.7 %），M4 仍成立。
  - C_both 種子 2 有兩件正常零件被報廢：靠護欄夾取後抬升碰到護欄，手臂停在低處擋住相機，誤判遺失。重跑確認順序後列為 **F013**，本項不修。
  - 背景工作 2 小時上限包含排隊等待時間，C 組種子 5–6 被中止後由快取補跑。
- 測試：**926 passed**（T606 的 909＋`tests/test_whatif.py` 17 項）。65 個檔案 794 項以 2 份工作樹副本逐檔平行執行（最慢 `test_f007.py` 的班次測試 118 s），之後 `sixaxis/` 只改解析式的一個機率；其餘 132 項在正式工作樹執行；numpy 2.4.6。
  `ruff check .`、`t404_final.py`、`t402_site.py`、`t504_plan.py --check` 通過。
- Repo（提交前）：.git 507 MB（淺層 clone）、models 145 MB、docs/media 336 MB；新增二進位約 4.2 MB（≤ 15 MB）：GIF 2.12、MP4 1.51、PNG 8 張與縮圖；JSON 0.27 MB。
- 報告：docs/test-reports/2026-12-31_T607.md；資料：docs/test-reports/data/2026-12-31_T607.json（預測 `_predictions.json`、`_predictions_extra.json`）；動畫：docs/media/2026-12-31_T607.gif/.mp4（基準 vs 改善，下方疊上事先算好的快速模型）。
- 下一步：
  1. **F013**（接觸中止後手臂停在低處）：依規則 Fxxx 優先於新的 Txxx。
  2. Dof 同意後做 **F011b**；未收到指示時，F013 之後做 **T608 LLM 高階指令前端**。

## 2026-12-31（台北 08:42，Dof 指示）｜F013 → F011b 進行中（狀態註記）
- Dof 指示「先修 F013 然後 F011b」：同意以修正後的手臂模型從頭訓練（F011b）。T602 剩餘 48 段沒有指示，維持暫停。
- 兩項由目前的互動 session 進行，完成後各自推送。**在這兩項完成前，排程執行請跳過 F013 與 F011b，改做 T608。**

## 2026-12-31（台北 08:42 起，Dof 指示，互動執行）｜F013 接觸中止後手臂停在低處
- 原因：抓取檢查只看張開的指墊。零件離 10 mm 護欄 ≤ 1 mm 時，指墊落在護欄外側而通過檢查，閉合就把護欄夾住；抬升以 `COLLISION` 中止後沒有退離，手臂擋住相機 → 誤報遺失。
- 實作（`CellConfig.contact_fix`／`ShiftConfig.contact_fix` 預設開啟，`f013=False` 為舊行為；既有報告／media 腳本固定舊行為）：
  - `sorting.jaw_sweep`、`grasp_candidates(sweep=True)`：閉合掃過的區域不能有障礙；死結分析用同一檢查。
  - `GuardCell._on_contact`／`_contact_retreat`：停住 → 降回抓取高度才張爪 → 鉛直退離；夾著零件停在高處則不放開，升級 `contact_stuck`；放置後上升中的接觸視同完成。
  - 手臂擋住取料相機時不清點；規劃起點在接觸中時先退離。
- 量化：試驗台 78 次 × 3 種設定，誤報遺失 13 → 0，可完成的試驗 44 → 44；強制接觸 19 例：15 例自動恢復、4 例升級、無誤報；原事件班次誤報 2 → 0（成品 23 → 24、分類 38 → 40，單一班次不能推論產能），其餘 7 個班次與 T607 逐位元相同。判準 J1–J3 成立。
- 評估抓到兩個修正本身的問題（判準不變，改程式後重跑）：
  1. 閉合檢查的垂直餘裕 4 mm 太大，把由護欄上方通過的綠圓柱夾取也排除（14 個試驗由完成變成不能抓）→ 2 mm。
  2. 零件已放進料箱／料盤後上升時接觸，被當成失敗而誤報遺失（2/17 例）→ 視同完成這段上升。
- 發現（未改）：離護欄 1–27 mm 的綠圓柱其實可由護欄上方夾取，只差 1 mm 餘裕；T607 的 49 個班次有 30 次「無法夾取」呼叫，放寬可能減少人員進場。
- 測試：**946 passed**（T607 的 926＋test_f013 13 項＋test_f011b 7 項）；74 個檔案以 4 份工作樹副本平行執行約 11 分鐘，文件檢查在正式工作樹重跑；numpy 2.4.6。`ruff check .` 通過。
- 報告：docs/test-reports/2026-12-31_F013.md；資料：docs/test-reports/data/2026-12-31_F013.json；動畫：docs/media/2026-12-31_F013.gif/.mp4。
- 下一步：**F011b**（同一 session 接著進行：以修正後的手臂模型從頭訓練 place 3 種子一段）。

## 2026-12-31（Dof 指示，互動執行）｜F011b 修正後手臂模型上的 RL 重新訓練
- **需要 Dof 決定**：T602 剩餘的 48 段原本要在舊環境訓練，建議不要再做；改為由 T602 現有的 place checkpoint 在修正後環境接續訓練一段（F011c，3 條鏈、一次執行）。未收到指示前，F011c、T602、T603、T604 都不動，排程做 T608。
- 實作（預設關閉，原環境逐位元不變）：`PickEnv(acc_max=, e_max=<每軸>, release_fix=)`——關節速度指令等比限制加速度、步內等加速度＋前饋、設定點最多領先預測位置 e_max；`drivetrain.TRAIN_KW` 為之後取放訓練的共同環境（上限取工作區可用加速度的一半，最壞力矩 76 % 額定）。
- 量化（判準訓練前提交 `491d6c0`；place 3 種子 × 112 000 步、T207 的 200 情境）：
  - T1 可訓練性**不成立**：段末成功率 0.487 → 0.145（區間平均 0.156 → 0.100 在容許範圍內）。約六成失敗是物件已到目標但夾爪沒有放開。
  - T2 **成立**：新模型 600 回合 0 超限、力矩飽和的控制步 0.07 %。T3 產能**不成立**：最佳新模型為腳本的 0.38 倍。
  - 探索性移植（看到結果後加做）：舊環境訓練的策略不重新訓練就沒有超限。產能比：T207 最佳 1.04 [0.88, 1.23]；T602 最新三種子平均 1.12 [1.01, 1.25]，逐種子 0.49／1.31／1.57。區間只含情境抽樣誤差，不能推論一般性的優勢。
  - 指令限制的作用：T602 最新策略的力矩飽和由 6–20 % 的控制步降到 0.03 % 以下，成功率 +0.098；和原環境相比仍損失 0.135。
- 開發中發現：位置誤差夾限若以步初位置計算，會把穩態速度限制在 e_max/Δt（關節 2 只剩 0.38 rad/s）；訓練前由測試發現並改為相對於預測位置。
- 訓練 44–45 分鐘，超過每次約 40 分鐘的上限（第 4 核同時在跑對照評估）；之後訓練期間不再並行其他工作。
- 測試：**948 passed**（F013 的 946＋2）；4 份工作樹副本平行執行，文件檢查在正式工作樹重跑；numpy 2.4.6。`ruff check .` 通過。
- 報告：docs/test-reports/2026-12-31_F011b.md；資料：docs/test-reports/data/2026-12-31_F011b.json；動畫：docs/media/2026-12-31_F011b.gif/.mp4；模型：models/f011b/。
- 下一步：排程做 **T608 LLM 高階指令前端**；F011c 等 Dof 決定。

## 2026-12-31（台北 14:37 排程，開發執行）｜T608a LLM 高階指令前端：介面、語料與本機模型評估（完成 [x]；T608 → [!]，新增 T608b）
- **需要 Dof 決定或提供（置頂）**：
  1. **T608b**：雲端模型需要在環境設定加入 `ANTHROPIC_API_KEY`（或 `ant auth login`）並指定模型；另外需要約 100 句以上的**真人指令**（可執行與應拒絕各半），語意規格見 docs/llm/T608_SEMANTICS.md。
  2. **F011c**（由 T602 的 place checkpoint 在修正後環境接續訓練一段）是否進行；未收到指示前 F011c、T602、T603、T604 都不動。
  3. QA 觸發時段（上次 QA 為 12-23，排程目前沒有落在台北 16–23 時）、T504 的順序調整（T801 提前）。
- 依時段規則（14 時）為開發執行；依上次計畫做 T608。環境沒有 API 金鑰，但可以下載開放權重模型，所以在本機 CPU 用真實的 LLM 評估，沒有用模擬回應代替。
- 實作：`sixaxis/llmfront.py`（文法優先 → LLM 草案 → 格式與 T304 驗證 → 字面證據檢查 → 複誦確認 → T304 執行）、後端 llama.cpp／Claude API／測試用／快取重播；語意規格、280 句語料、回應快取；`scripts/t608_report.py` 等；手冊 6.7 節。
- 量化（提示詞、檢查規則、語料、判準於收集測試集前提交 `f36af45`；主要模型 Qwen3.5-9B，240 句測試語句）：
  - 可執行的語句完全正確 95/120（79.2 %）；只用 T304 文法 0/120。
  - 接受內容錯誤的程式：只用 LLM 12/240，完整流程 0/240（95 % 區間上界 1.6 %）。
  - **不能推廣**：T304 產生器的長句負例，提交版仍誤接受 6/60，都是文法已指出 `MISSING`／`INVALID_DEST` 卻交給 LLM 重新判斷的句子。改為文法的明確拒絕一律算數（現在的預設值），同一批 0，但新種子的句子仍誤接受 1/40（模型省略句尾「幫我整理一下」，字面檢查看不出來），測試集正例少 1 句。這是看到結果後才改的，判準仍以提交版判定。
  - 判準：L1 成立、L2 成立、L3 **不成立**、L4 **不成立**、L5 成立。L3 要求誤擋 ≤ 5 個百分點，實際 6.7。
  - 工作站：40 句執行、40 句完成且最後擺放與原意相同；55 句在移動前拒絕。
  - 模型大小（同一批 60 句，完整流程的完全正確率）：Qwen3.5-4B 73 %、Qwen3.5-9B 80 %；每句 8／14 s。
  - 盲點：階段先後顛倒只擋下 10/80，必須靠操作員確認。
- 開發中發現並處理：
  - 小模型偶爾重複輸出到 token 上限 → 在輸出文法限制 `check` 欄長度。
  - 正規形 JSON 太冗長 → 任務改寫成固定字串，輸出較短，而且「全部」必須明寫。
  - 提示詞的反例「紅色圓柱」讓模型誤以為綠色圓柱也不存在 → 拿掉反例，由字面檢查與文法把關。
  - 原訂比較的 2B 模型因時間不足沒有執行。
  - 容器在 08:33 UTC 重新啟動，中斷兩個背景工作（原因不明）；測試集回應已存檔，其餘重跑。
- 測試：**1036 passed**（F011b 的 948＋`tests/test_llmfront.py` 88 項）；67 個檔案 819 項以 4 份工作樹副本平行執行（834 s），其餘在正式工作樹執行；numpy 2.4.6。`ruff check .` 通過。
- Repo（提交前）：514M .git（淺層 clone）、models 149M、docs/media 343M；新增二進位約 2.7 MB（≤ 15 MB）；語料與回應快取 0.29 MB
- 報告：docs/test-reports/2026-12-31_T608a.md；資料：docs/test-reports/data/2026-12-31_T608a.json；動畫：docs/media/2026-12-31_T608a.gif/.mp4。
- 下一步：**T609 實機驗證協定與資料管線**（相依：無）；Dof 提供金鑰與真人語句後做 T608b，同意後做 F011c。

## 2026-12-31（台北 18:25，Dof 指示）｜F011c 進行中（狀態註記）
- Dof 回覆「按照你的建議改」：T602 剩餘 48 段不再於舊環境訓練；改做 F011c——由 T602 現有的 place checkpoint（560 000／560 000／448 000 步）在 `TRAIN_KW` 環境接續訓練一段。
- 由目前的互動 session 進行。**完成前排程執行請跳過 F011c、T602、T603、T604，改做 T609。**

## 2026-12-31（台北 18:25 起，Dof 指示，互動執行）｜F011c 在修正後環境接續訓練一段
- Dof 同意 F011b 的建議：T602 剩餘 48 段不再於舊環境訓練，改由現有 place checkpoint 在 `TRAIN_KW` 環境接續一段。
- 結果（判準訓練前提交 `a032181`；3 鏈 × 112 000 步，驗證集 7000–7199、測試情境 1000–1199）：
  - D1 成立：後段平均 − 直接移植 +0.051 [+0.019, +0.083]。**D2 不成立**：逐鏈 +0.155／+0.052／-0.055（門檻 −0.05）。D3 成立：0/600 超速。D4 不成立：段末產能比 1.30／1.86／0.88。
  - **依判準不通過 → T602 不再訓練，只剩收尾報告。** D1、D2 都離門檻很近，種子不同就可能翻轉，但判準不修改。
  - 補充結果（不在判準內）：以固定評估集挑選的段內最佳策略，測試成功率 0.825／0.955／0.905、產能比 1.20／2.08／1.64。每次失敗另加約 12 s 處理時間，優勢就消失。
  - 續訓初期成功率平均下降 0.20，約 60 000 步後恢復；段末的單一時間點不可靠（種子 2 由 0.950 降到 0.750）。
- 更正：F011b 把訓練超過 40 分鐘歸因於並行評估，本次沒有並行仍要 44–46 分鐘（每步 19.6 ms）。報告與 CLAUDE.md 已改；之後在此環境段長取約 96 000 步。
- 測試：**1041 passed**（T608a 的 1036＋5）；4 份工作樹副本平行執行，文件檢查等 11 項在正式工作樹重跑；numpy 2.4.6。`ruff check .` 通過。
- 報告：docs/test-reports/2026-12-31_F011c.md；資料：docs/test-reports/data/2026-12-31_F011c.json；動畫：docs/media/2026-12-31_F011c.gif/.mp4；模型：models/f011c/（含 40 000 筆轉移）。
- 下一步：排程依序做 **T602 收尾報告**（不再訓練）、**T609**；T603／T604 的訓練方式已依 F011c 更新說明。T608b 仍等 Dof 提供金鑰與真人語句。

## 2027-01-01（台北 02:37 排程，開發執行）｜T602 RL 運算預算縮放：最終結論（完成 [x]，不再訓練）
- **需要 Dof 決定或提供（置頂）**：
  1. `models/f008c/`、`models/f009/`（協定 v3 的存檔）不再用於接續訓練，是否刪除；沒有指示前保留。「是否改用 v3」因 T602 收尾不再需要決定。
  2. T608b 仍需要 API 金鑰與約 100 句真人指令。
  3. 驗證與整備執行（QA）上次是 2026-12-23，之後沒有執行落在台北 16–23 時；請確認 18:37 的排程有觸發。
- 依時段規則（02 時）為開發執行；依上次計畫做 T602 收尾。沒有訓練，只評估既有存檔。
- 實作：`sixaxis/scaling.py`（四種學習曲線的擬合、所需預算、回溯檢驗、外推規則）、`scripts/t602_final.py`（由 git 歷史取回 36 個段末 checkpoint，另加快照、最佳與 v3 存檔，在訓練環境與 F011b 修正後環境各跑 T207 的 200 情境並量關節速度）、`t602_final_media.py`、`t602_final_write_md.py`、`t602_final_text.py`。
- 結果（判準 S1–S4 於評估前提交 `540a762`）：
  - S1：成功率在 1–1.42 倍預算後不再上升。place 0.71 → 1.42 → 2.84 倍：0.487 → 0.907 → 0.855；randplace 0.5 → 1 → 3.5 倍：0.380 → 0.763 → 0.690。後段的下降在同鏈存檔的起伏內，不能說越訓練越差。
  - S2：外推到 99 % **不成立**。最佳曲線的漸近值 0.894／0.747；純冪律的 9.9 倍（place）與 1244 倍（randplace）只當下限參考，回溯檢驗高估 0.090／0.127。place 的資料分不出「到頂」與「很慢地上升」。
  - S3：T207 的成功率、放置誤差、週期結論在 40 組比較全部維持。有效產能（修正後環境、三鏈平均）place 0.53–1.39 倍、randplace 0.25–0.86 倍。
  - S4：協定 v3 不改變結論（randplace 段末 +0.087，仍顯著低於腳本）。
  - 訓練環境的段末存檔有 80–99 % 回合超速；修正後環境 14,800 回合只有 1 個。
- 開發中發現並處理：
  - 設計檔頭寫「randplace 的預算點就是段末存檔」不正確：預算點快照比同步數的 checkpoint 少最後一次梯度更新。補評 7 個快照後，兩者在 200 個情境有 22–42 個成敗不同，成功率最多差 0.035 → 單一存檔的成功率不能當精確值。
  - 事先的外推規則有漏洞：把超速視為失敗時，place 形式上通過，但算出約 1e35 倍預算。照實列在報告，不採用。
- 重現檢查：先前 46 組評估（T602 第 6、8 輪與 F011b）共 9,200 個情境逐一相同。
- 未做到：8 倍預算點（最多 place 3.54 倍、randplace 4 倍）、原訂為輔的 obstplace。
- 測試：**1057 passed**（F011c 的 1041＋16：`tests/test_scaling.py` 9 項、`tests/test_t602_final.py` 7 項）。73 個檔案 1000 項以 4 份獨立工作樹平行執行（778 s），文件檢查與 `test_t602_final.py` 57 項在正式工作樹執行；numpy 2.4.6。`ruff check .` 通過。
- Repo（提交前）：634M .git（完整歷史，非淺層 clone）、models 157M、docs/media 349M；新增二進位約 4.4 MB（≤ 15 MB）。
- 報告：docs/test-reports/2027-01-01_T602.md；資料：docs/test-reports/data/2027-01-01_T602.json；動畫：docs/media/2027-01-01_T602.gif/.mp4。
- 下一步：**T609 實機驗證協定與資料管線**（相依：無），之後 T603／T604。

## 2027-01-01（台北 14:38 排程，開發執行）｜T609 實機驗證協定與資料管線（完成 [x]；新增 T610 [!]）
- **需要 Dof 決定或提供（置頂）**：
  1. **T610 執行實機驗證**：(a) 用哪一台手臂與夾爪、可用時段；(b) 有沒有雷射追蹤儀或同級設備；(c) 圍柵或協同作業方式（後者要先完成安全評估報告）；(d) 要不要做 E6D（需另寫外部控制程式）。細節見 docs/realrobot/PROTOCOL.md 第 11 節。
  2. T608b 仍需要 API 金鑰與約 100 句真人指令；`models/f008c/`、`models/f009/` 是否刪除（未指示前保留）。
  3. 驗證與整備執行（QA）上次是 2026-12-23，請確認 18:37 的排程有觸發。
- 依時段規則（14 時）為開發執行；依上次計畫做 T609。**沒有任何實機資料，所有結果都是合成資料。**
- 實作：
  - 協定 `docs/realrobot/PROTOCOL.md`：6 組、553 次試驗、12 個指標，事先訂好模擬預期值與容許帶；設備、安全（引用《工業用機器人危害預防標準》原文）、步驟、剔除規則、關卡。外部規格與法規 22 筆逐字比對，存在 `data/sources.json`。
  - `sixaxis/realrobot.py`：計畫產生（區塊隨機、雜湊鎖定、碰撞與 TCP 速度檢查）、RTDE 紀錄匯入、資料檢查、估計式、三態判定。
  - `sixaxis/realtwin.py`：虛擬實機（PyBullet 物理演練＋不跑物理的快速 session＋蒙地卡羅）。
  - `scripts/t609_session.py`（現場用 new／check／gate／force／analyse）、`t609_report.py`、`t609_protocol.py`、`t609_media.py`、`t609_write_md.py`。
- 結果（判準 V1–V5 於評估前提交 `7803efd`）：
  - V1 成立：95 % 區間涵蓋率最低 0.931（重複精度）。V2 成立：真值在容許帶邊緣時誤判最高 0.041。V3 成立：判一致 ≥ 0.999、判不同 ≥ 0.926。
  - V4 成立：34 種注入的資料錯誤全被拒絕，100 個乾淨 session 沒有誤拒。擋不住的：成功／失敗填反、座標對調、TCP 偏移差 5 mm。
  - **V5 不成立**：演練的判定全部正確（A 12/12 一致；B 的 9 個注入偏差都判不同），但真值落在 95 % 區間內只有 13/18。原因是判準的真值寫成控制器設定值（離散執行的等效頻寬是 64.2，不是 60）、儀器雜訊，以及 0.3 % 以下的系統誤差。判準不改。
- 開發中發現並修正：
  1. 夾持力水準若在出發前固定，夾爪實際出力偏低時會全部失敗 → 改由現場量到的 μ 與力增益換算。
  2. 偏移過大時 PyBullet 會把工件壓翻再夾起來，被算成成功 → 下降途中壓到工件即停止並記為失敗。
  3. 計畫的命令速度超過（`movej`）或等於（`movel`）協定的 250 mm/s 上限 → 降速並加自動檢查。
  4. 100 mm 高的工件以中心夾持會穿入夾爪掌體 5 mm，看起來像滑移；看動畫才發現 → 夾在中心上方 20 mm，以測試檢查掌體接觸力為 0。
  3、4 是提交判準之後才修，每次都全部重跑。
- 測試：**1086 passed**（T602 的 1057＋`tests/test_realrobot.py` 29 項）。69 個檔案 912 項以 4 份工作樹副本平行執行（715 s），其餘 174 項在正式工作樹執行；numpy 2.4.6。`ruff check .` 通過。物理演練以最終程式重跑，兩個 session 的全部指標逐位元相同。
  - `test_budget.py` 有 2 項會用 `git show` 讀舊 commit，在淺層 clone 失敗；`git fetch --unshallow origin main` 後通過。之後的執行請在測試前先取回完整歷史。
- Repo（提交前）：637M .git（完整歷史）、models 157M、docs/media 352M；新增二進位約 2.3 MB（≤ 15 MB）。
- 報告：docs/test-reports/2027-01-01_T609.md；資料：docs/test-reports/data/2027-01-01_T609.json；動畫：docs/media/2027-01-01_T609.gif/.mp4。
- 下一步：**T603 感知閉環的估測時效與動作歷史**（相依已完成；做法依 F011b、F011c、T602 的結論：在 `TRAIN_KW` 環境由現有策略接續、段長約 96 000 步、比較多個時間點的平均），之後 T604。

## 2027-01-02（台北 02:37 排程，開發執行）｜T603a 估測時效與動作歷史：基準、資訊量與前兩對訓練（完成 [x]；T603 → [~]）
- **需要 Dof 決定或提供（置頂）**：
  1. **T603b 是否照原計畫做**：判準 A1 已確定不成立，T603b 只會把種子間差異估計得更準。沒有指示就照原計畫執行（4 段訓練，每段約 53 分鐘，超過原訂的 40 分鐘）。
  2. T610 實機驗證的設備與時段、T608b 的 API 金鑰與約 100 句真人指令、`models/f009/` 是否刪除（`models/f008c/` 是 T603 的起點，T603b 完成前不可刪）。
  3. 驗證與整備執行（QA）上次是 2026-12-23，請確認 18:37 的排程有觸發。
- 依時段規則（02 時）為開發執行；依上次計畫做 T603。一次最多訓練 4 段，所以拆成 T603a／T603b。
- 實作：
  - `sixaxis/rlhist.py`：觀測 42 → 63 維（估測時效＋過去 4 步動作）、權重擴充（新輸入由 0 開始，起始策略不變）、評估條件。
  - `budget.run_session(init=)`：第 0 段可由既有權重開始，預設行為不變；`ObjectEstimator.k_seen` 只記錄、不影響估測。
  - `scripts/t603_report.py`、`t603_media.py`、`t603_write_md.py`、`t603_text.py`。
- 結果（判準 A1–A4 於訓練前提交 `5f1d7b5`；驗證集 7000–7199，60 000–96 000 步四個時間點的平均）：
  - 起點策略直接移植：相機條件 0.670／0.500／0.490，無感知誤差 0.820／0.580／0.560；遮擋造成的損失 +0.067 [+0.028, +0.106]。
  - 加新觀測 − 對照（相機條件）：種子 0 -0.066 [-0.113, -0.019]，種子 1 +0.171 [+0.123, +0.219]，方向相反。種子 0 低於逐對下限 −0.05，A1 已確定不成立；正式判定等 T603b。
  - 兩組續訓後都比起點低 0.23–0.29，到 96 000 步沒有恢復。F011c 的接續做法不適用於感知環境。
  - 時效大致等於經過時間；評估時換成時鐘，成功率只差 +0.007 [-0.007, +0.022]。原觀測已含有不少失準線索（AUC 0.913），加時效只多 0.012，區間含 0。
- 開發中發現並處理：
  - **判準 A2 有漏洞**：clean 條件的時效恆為 0，是訓練時沒有的輸入，加新觀測的策略在 clean 因此偏低。事後加 `clean_age`（位置真值、時效同相機），A2 的差由 +0.127 變成 +0.033 [-0.005, +0.070]。原定義仍保留，兩者並列。
  - 訓練每步約 26 ms，一段 50–53 分鐘，比事先估計的 40 分鐘久。
- 測試：**1097 passed**（T609 的 1086＋`tests/test_rlhist.py` 6 項＋`tests/test_t603.py` 5 項）。80 個檔案以 4 份工作樹副本平行執行（897 s）；第一次有 2 項失敗（把 T603 的設定放進 T602 的預算表），移到獨立的表後，受影響的 7 個檔案 80 項重跑全過；numpy 2.4.6。`ruff check .` 通過。
- Repo（提交前）：644M .git（完整歷史）、models 162M、docs/media 354M；新增二進位約 7.8 MB（≤ 15 MB，其中模型 5.3 MB）。
- 報告：docs/test-reports/2027-01-02_T603a.md；資料：docs/test-reports/data/2027-01-02_T603a.json；動畫：docs/media/2027-01-02_T603a.gif/.mp4；模型：models/t603/。
- 下一步：**T603b 後兩對訓練與最終判定**（`NOW = (2, 11)`），之後 T604。

## 2027-01-02（台北 14:37 排程，開發執行）｜T603b 估測時效與動作歷史：後兩對訓練與最終判定（完成 [x]；T603 結案 [x]）
- **需要 Dof 決定或提供（置頂）**：
  1. **T604 的規模**：T603b 量到「重新訓練一次」造成的差異標準差約 0.10，原訂 3 個種子只能分辨約 0.26 以上的成功率差。沒有指示就照 ROADMAP 的建議：先不訓練，把起點策略與腳本放進延遲／頻寬掃描，看可改善的空間有多大，再決定要不要訓練、用幾個種子。
  2. T610 實機驗證的設備與時段、T608b 的 API 金鑰與約 100 句真人指令。
  3. `models/f008c/`、`models/f009/` 是否刪除。T603 已結案，但 `tests/test_t603.py`、`scripts/t602_final.py --eval` 等仍會讀取，刪除前要先改這些地方；沒有指示前保留。
  4. **驗證與整備執行（QA）自 2026-12-23 起沒有跑過**：最近的排程紀錄都在台北 02:37 與 14:37，沒有落在 16–23 時，所以依時段規則不會進入 QA。請確認排程時間，或指定其中一次改做 QA。
- 依時段規則（14 時）為開發執行；依上次計畫接續 `[~]` 的 T603b。
- 實作：`scripts/t603_report.py` 加 `--part b`、`--check`、`--test` 與四對合併分析（逐對 t 區間、種子間差異、測試集）；`t603b_media.py`、`t603b_write_md.py`、`t603b_text.py`；後兩對的存檔在 `models/t603/`。補充規定於訓練前提交 `7347d97`，原判準不變。
- 結果：
  - 相機條件（驗證集，60 000–96 000 步平均），加新觀測 − 對照：-0.066／+0.171／+0.061／-0.018，平均 +0.037；含種子間差異的 95 % 區間 [-0.128, +0.202] 包含 0。
  - 測試集 200 情境（最佳存檔）：-0.035 [-0.082, +0.012]，方向與驗證集相反。
  - A1、A4 不成立；A3 成立；A2 原定義成立，但那是判準漏洞造成的，修正版 +0.023 [-0.004, +0.051] 不成立。
  - 續訓後都比起點直接移植差：0.562 → 對照 0.407、加新觀測 0.373；腳本 1.000。「估測已失準還照舊位置去夾」的失敗沒有減少。
  - **結論：不採用。**
- 重現檢查：種子 0、1 的段末存檔在新容器重評 4 × 25 個情境，成敗與 T603a 的 JSON 全部相同。
- 訓練每段 36–38 分鐘（每步 18–20 ms），在 40 分鐘上限內；T603a 是 50–53 分鐘，處理器型號相同，原因沒有查。
- 測試：**1102 passed**（T603a 的 1097＋`tests/test_t603.py` 新增 5 項）。74 個檔案 1002 項以 4 份工作樹平行執行（640 s），其餘 6 個檔案 100 項在正式工作樹執行；numpy 2.4.6。`ruff check .` 通過。
- Repo（提交前）：652M .git（完整歷史）、models 167M、docs/media 357M；新增二進位約 8.2 MB（≤ 15 MB，其中模型 5.3 MB）。
- 報告：docs/test-reports/2027-01-02_T603b.md；資料：docs/test-reports/data/2027-01-02_T603b.json；動畫：docs/media/2027-01-02_T603b.gif/.mp4。
- 下一步：**T604 延遲與伺服頻寬的 domain randomization**，第一步先做不訓練的掃描。
