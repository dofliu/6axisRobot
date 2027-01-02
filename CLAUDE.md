# 6axisRobot 專案規則

## 目標
建立具物理與數學模型基礎的六軸機械手臂模擬系統，能依指令執行工廠常見動作，最終以強化學習達成主動動作控制與主動判斷完成工作。
由排程 Routine 自動開發：**每次執行只推進 `docs/ROADMAP.md` 的一項**。
Phase 1–5 已於 2026-12-16 完成（總報告 `docs/FINAL_REPORT.md`）。2026-12-18 起依 Dof 要求進行第二期（Phase 6–9）：
文獻檢索與研究定位 → 研究延伸實驗 → 機器學習課程教材（講義、學習單、notebook）→ 論文撰寫。規則見下方「Phase 6–9 規則」。

## 技術棧
Python 3.11+、NumPy/SciPy（自寫運動學與動力學）、PyBullet（物理、碰撞、DIRECT 離屏渲染）、pytest、ruff、
imageio/ffmpeg（GIF/MP4）、matplotlib；Phase 3 加入 Gymnasium + Stable-Baselines3（PPO/SAC）；T601 起加入 MuJoCo（跨引擎驗證，`sixaxis/mjsim.py`）。版本見 `requirements.txt`。

環境安裝注意：pybullet 無現成 wheel，需 `python3 -m pip install --ignore-installed "setuptools<70" wheel` 後
`python3 -m pip install --no-build-isolation pybullet==3.2.7`（約 2 分鐘；不加 `--ignore-installed` 時 pip 認為系統的 Debian 版 setuptools 已符合，編譯完才以 `install_layout` 錯誤失敗）；系統 `pip` 可能對應其他 Python，請一律用 `python3 -m pip`。
直接執行 scripts 需 `PYTHONPATH=.`。MuJoCo 離屏渲染（只有媒體腳本需要）：容器無 GPU，需 `apt-get install -y libosmesa6`，並在匯入 mujoco 之前設 `MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa`（程式結束時 OSMesa 的 `__del__` 例外訊息無害）。
numpy 版本：容器預裝 numpy 2.5.3，`pip install -r requirements.txt` 會降到 2.4.6。工作站類模擬（T112/T208/T304）的完工時間對 numpy 版本敏感
（成敗與決策相同、時間差 ms–0.5 s；T304 報告為 2.5.3，見 docs/qa/2026-12-07.md）。重現時用報告所用版本，新報告請在 JSON 記錄 `numpy.__version__`。
RL 取放回合也敏感：T205/T207a/T302b 報告為 2.4.6（T401 實測 400/400 回合逐回合相同），2.5.3 下 13/400 回合成敗翻轉（9 個模型；`tests/test_models.py` 以兩版本快照精確比對）。

## 程式結構
* `sixaxis/robot.py`：參數、FK/IK/Jacobian、RNE 動力學（`SixAxisRobot`）
* `sixaxis/urdf.py`：由 DH + 外觀產生 `robots/ur5_like.urdf` 與 `robots/meshes/*.obj`（改參數/外觀後需重新產生：`python3 -m sixaxis.urdf`）
* `sixaxis/appearance.py`、`sixaxis/meshgen.py`：UR 型外觀（只影響 visual/collision，不影響慣性與運動學）
* `sixaxis/pbsim.py`：PyBullet 介面（`PBRobot`）。數值比對請用不含地面的實例；渲染才加地面（`plane=True`，含工廠地坪貼圖）；`render()` 已含光影/陰影/反鋸齒，展示動畫請沿用
* `sixaxis/tasks.py`、`sixaxis/stacking.py`、`sixaxis/tracking.py`：Phase 2 任務產生器與量測（搬運/取放/疊棧碼垛、堆疊穩定判據、
  輸送帶追蹤抓取：α-β 估測 + CLIK 線上追蹤）。注意：報告腳本與 pytest 不可同時執行（都會重寫 `robots/ur5_gripper.urdf`）
* `sixaxis/welding.py`：Phase 2 連續路徑製程（T105 銲接）：銲槍工具 `robots/ur5_torch.urdf`、焊道 `Seam`/`turtle_seam`、work/travel 角姿態、
  等速時間律、`WeldCell`（自動選 roll、碰撞預檢、量測；工具 URDF/TCP 可由 `tool_writer`、`t_tcp` 替換）。其報告腳本與 pytest 同樣不可同時執行（重寫 `robots/ur5_torch.urdf`）
* `sixaxis/spraying.py`：T106 噴塗：直式噴槍 `robots/ur5_spray.urdf`、beta 分佈點源沉積模型 `SprayModel`（解析單道/多道、CV 與道距）、
  面板 `Panel`、光柵路徑 `raster_path`、固定姿態規劃 `plan_spray`、`SprayCell(WeldCell)`（扳機、膜厚積分、量測）。報告腳本與 pytest 不可同時執行
* `sixaxis/screwing.py`：T107 鎖螺絲：電動起子 `robots/ur5_driver.urdf`、`ThreadModel`（VDI 2230 扭力–夾緊力、柔度法接合剛性）、`Nutrunner`（主軸動力學 10 kHz 子步、
  二段式扭力/扭力–轉角策略、監控窗）、`bench_test`（無手臂接合模擬台）、`ScrewCell(WeldCell)`（浮動起子頭彈簧、入孔捕捉/螺旋搜尋、跟隨進給、
  反作用外力與前饋）。報告腳本與 pytest 不可同時執行（重寫 `robots/ur5_driver.urdf`）
* `sixaxis/finishing.py`：T108 去毛邊/拋光：研磨主軸 `robots/ur5_polisher.urdf`、工件高度場 `Surface`（形狀誤差/毛邊稜）、
  `PadModel`（Winkler 墊接觸、Coulomb 摩擦、Preston 移除）、`FinishCell(WeldCell)`（法向力導納外環 + 計算力矩內環、F/T 感測雜訊/低通、
  力前饋、位置控制基準）、理論 `loop_model`/`predict_touchdown`（含伺服柔度 Λ_n）/`routh_kcrit`/`pass_depth`。報告腳本與 pytest 不可同時執行
* `sixaxis/insertion.py`：T109 軸孔插入：力感測器＋RCC 工具 `robots/ur5_peg.urdf`、`Hole`（倒角孔有號距離、孔口稜線）、`PegBody`（RCC 6 自由度彈簧＋銷體剛體
  20 kHz 子步、罰函數接觸＋錨點切向摩擦可黏著）、`InsertCell(WeldCell)`（位置/軸向導納＋側向力歸零、螺旋搜孔、MISS/JAM/OVERFORCE 判定、`urdf_path` 可指定暫存 URDF 以平行執行）、
  準靜態理論 `capture_radius`/`chamfer_ratio`/`chamfer_forces`/`tilt_depth_limit`/`wedge_angle`/`two_point_statics`。報告腳本動畫段與 pytest 不可同時執行
* `sixaxis/planning.py`、`sixaxis/scenarios.py`：T110 避障規劃：`CollisionChecker`（私有暫存 URDF、障礙物 16 個一組複合體、自碰撞對、
  間隙 f = d − 餘裕）、保證式邊檢查 `edge_free`（Lipschitz 上界 D = Σ R_i|Δq_i|，f_a + f_b > D 即證明無碰撞，否則二分）、
  `RRTStar`（star=False 即 RRT；k-nearest、Informed 取樣、多目標 IK 解）、`shortcut`、`time_path`（逐段 rest-to-rest）；
  `scenarios.wall_scenario`/`random_scenario`/`add_to_sim`（T006 工作站＋額外方塊障礙物）。規劃部分可多行程平行（不改寫 robots/）
* `sixaxis/sorting.py`：T111 多物件分類揀選：俯視相機 `OverheadCamera`（深度反投影、背景高度圖、最小外接矩形、色度分類、手臂遮擋重拍）、
  抓取規劃 `grasp_candidates`（指墊/掌體俯視矩形 vs 鄰物與靜態體 2.5D 檢查）、序列 `plan_sequence`（Held–Karp DP／貪婪／掃描，含可抓相依與死結部分解）、
  `SortCell`（F012 起預設套用 F003 鬆爪接觸修正 `SortConfig.release_fix`；t111／f011a 腳本固定 False 以重現報告；滾動時域：拍照→排序→T110 規劃器＋其餘物件＋夾持工件 `CollisionChecker.attach/set_movable`→放料盤/料箱）。用私有暫存 URDF，可與 pytest 並行
* `sixaxis/tending.py`：T112 機台上下料：`Machine`（運動學自動門梯形曲線＋光幕、稜柱關節虎鉗（力上限＝夾緊力、鉗口位置窗＋座面檢知）、
  主軸循環＋側向切削力、加工結束換成品、PLC 信號與互鎖/預約啟動）、`TendCell`（S1 依序／S2 緩衝交換、門洞教導直線、切屑/空格恢復；
  大範圍移動用 T110 檢查，`goto_tcp` 固定 ψ 不用對稱解——ψ+π 解使工具自轉 180° 時夾爪夾持異常）、`cycle_model`/`period_terms`、
  `vise_capture_test`/`clamp_hold_test`（無手臂）。`PBRobot.render(eye=...)` 可指定相機位置。用私有暫存 URDF，可與 pytest 並行
* `sixaxis/rlenv.py`：T201 Gymnasium `ReachEnv`（`gym.make("SixAxisReach-v0")`，需先 `import sixaxis.rlenv`）：20 Hz 策略、2 ms 物理子步、
  joint（關節速度）/ee（末端線速度＋姿態保持 DLS）動作 → q_ref 積分 → 計算力矩內環（PyBullet ID）；dense/sparse 獎勵、成功（d<2 cm 且停住）/碰撞終止；
  基準 `PlannerPolicy`（IK＋五次多項式）、`ResolvedRatePolicy`、`RandomPolicy`、`run_episode`（共同指標）、`throughput`。不改寫 robots/，可平行
* `sixaxis/rltrain.py`：T202 SB3 PPO/SAC 訓練（`train`：固定評估集學習曲線、wall-time 預算、`models/<algo>_<mode>_best/_last.zip` 與 `_log.json`、`resume=True` 續訓（上一輪 `_best.zip` 不存在時本輪重新追蹤 best，舊紀錄移到 `best_prev_missing`）；
  `SB3Policy` 接 `run_episode`、`load`）。需 torch（CPU 版）＋ stable-baselines3；訓練用 `scripts/t202_train.py`（4 組各 1 核平行）。不改寫 robots/，可平行
* `sixaxis/rlpick.py`：T203 Gymnasium `PickEnv`（`gym.make("SixAxisPick-v0")`，需先 `import sixaxis.rlpick`）：手臂＋T005 夾爪（私有暫存 URDF）＋工作台＋方塊，
  4 維動作（TCP 速度、工具朝下姿態保持＋DLS；a₄>0 夾爪 40 N 閉合）、分段 dense 獎勵（robosuite Lift 式）、成功不終止、碰撞/掉落終止；每回合重建物件以保持決定性；
  `ScriptedPickPolicy`（FSM 基準）、`run_pick_episode`。`rltrain.train(task="pick")`；訓練 `scripts/t203_train.py`；最佳模型名記於 `models/T203_best.txt`。可平行
* `sixaxis/rlplace.py`：T204 Gymnasium `PlaceEnv(PickEnv)`（`gym.make("SixAxisPlace-v0")`，需先 `import sixaxis.rlplace`）：目標條件化取放（36 維觀測＝pick 30 維＋g＋p_obj−g）、
  分階段取 max 獎勵、success＝at_goal∧夾爪張開∧無指墊接觸（不終止，160 步）；`ScriptedPlacePolicy`、`run_place_episode`、`collect_demos`（加噪腳本示範）。
  `sixaxis/sacbc.py`：`SACBC`（SB3 SAC 子類：示範專屬緩衝＋Q-filter BC＋TD3+BC 尺度）；`rltrain.train(task="place", algo="sacbc", demo_episodes=N)`。
  訓練 `scripts/t204_train.py`（`--resume` 接續，SAC 續訓時重新收集示範）；報告 `t204_report.py --interim`（階段）／無參數（最終，寫 `models/T204_best.txt`）。可平行
* `sixaxis/rlrand.py`：T205 Gymnasium `RandPlaceEnv(PlaceEnv)`（`gym.make("SixAxisRandPlace-v0")`，需先 `import sixaxis.rlrand`）：物件 yaw 隨機＋長方塊（長邊可 > 開口 80 mm）、
  5 維動作（TCP 速度＋繞 z 轉速 ψ̇＋夾爪）、42 維觀測（含 cos/sin 2Δ、尺寸、ψ_ref）、domain randomization（尺寸/質量/摩擦/夾持力/伺服頻寬＋物件位姿觀測雜訊；`dr=False` 只隨機位姿）；
  `ScriptedRandPlacePolicy`（含方位對齊；`k_psi=0` 為不轉夾爪）、夾持幾何 `effective_width`/`strip_extent`/`clear_misalignment`。`rltrain.train(task="randplace")`；訓練 `scripts/t205_train.py`。可平行
* `sixaxis/rlobst.py`：T206a Gymnasium `ObstPlaceEnv(PlaceEnv)`（`gym.make("SixAxisObstPlace-v0")`，需先 `import sixaxis.rlobst`）：物件→目標走廊上 1–3 個立柱/矮牆（`sample_obstacles`，拒絕取樣）、
  64 維觀測（36＋3 槽×8 障礙物幾何＋最近間隙/方向）、障礙物碰撞終止＋排斥塑形；`set_joint_target` 供規劃基準直接給 q_ref；`PlannedPlacePolicy`（T110 規劃＋T204 FSM，RRT* 以迭代數為上限可重現）、
  `run_obst_episode`（間隙/能耗/規劃統計）。報告 `scripts/t206a_report.py`。可平行
  T206b：示範策略 `ViaPointPlacePolicy`（動作空間內可視圖 `visibility_path` 繞立柱＋越牆高度；`PlannedPlacePolicy` 走關節目標，動作標籤不可當示範）；
  `rltrain.train(task="obstplace", curriculum={})`（課程 `rlobst.CURRICULUM`/`set_stage`）；訓練 `scripts/t206b_train.py`（`--resume`、`--group sac|sacbc|cur`）；最終模型 `models/T206_best.txt`、評估 `scripts/t206b_report.py`（需 `PYTHONPATH=.:scripts`；`T206B_ALGO`/`T206B_TAG` 指定演算法與新標籤）、各輪比較 `scripts/t206b_compare.py`
* `sixaxis/compare.py`：T207 傳統 vs RL 統一比較（`make(task, name)`、`run_compare_episode`：逐子步能耗 `EnergyMeter`（有號功供功–能定理驗證）、`TimedPolicy` 運算計時、精度/週期/力矩使用率；`summarize`、`paired_stats`（McNemar＋配對 t/Wilcoxon））；報告 `scripts/t207a_report.py`（4 行程 ≈ 8.5 分鐘）。可平行
* `sixaxis/robust.py`：T207b 單因子擾動注入 `Perturbation(env, kind, level)`（push 物件中途位移／obs_noise 物件位置觀測雜訊（`wrap_policy` 讓腳本 FSM 看到同一份雜訊）／mass／friction／wn 伺服頻寬／delay 設定點延遲 `PickEnv.cmd_delay`）；
  標稱值不安裝 hook（逐位元相同），擾動亂數 `default_rng([seed, 207])` 不動 env.np_random；`run_robust_episode`；掃描 `scripts/t207b_report.py`（8 方法 × 19 條件 × 200 情境 ≈ 80 分鐘/4 行程）。可平行
* `sixaxis/cost.py`：T207c 成本量測（`sloc`/`code_inventory` 方法專屬邏輯行數、`training_ledger` 由 `models/*_log.json` 彙總訓練步數/核·時、`dev_sessions` 解析 PROGRESS、
  `policy_footprint` 參數量/乘加數、`effective_throughput`/`break_even_success`/`hybrid_throughput` 有效產能）；報告 `scripts/t207c_report.py`（≈ 1 分鐘）。可平行
* `sixaxis/bt.py`、`sixaxis/taskcell.py`：T208a 任務層：反應式行為樹（Sequence/Fallback/Condition/Action，`progress=True` 技能成功回 RUNNING、`Tracer` 決策軌跡）；
  `TaskCell(TendCell)` 整合工作站（T112 加工機＋料盤＋輸送帶＋T111 取料區散置物件與俯視相機＋移位料箱 `BINS`），觀測＝PLC 信號＋料盤存在感測器＋相機；
  技能 load/unload/sort/refill/wait；`build_tree` 優先序（下料 > 上料 > 加工中「放得進剩餘時間」的補料/分類 > 等待），`DurationModel` 線上校正時間估計；
  policy `bt`（含前瞻 W > K）/`bt_strict`/`greedy`/`tend_first`/`sort_first`；評估 `scripts/t208a_report.py`（4 行程 ≈ 30 分鐘）、圖與動畫 `scripts/t208a_media.py`。用私有暫存 URDF，可平行
* `sixaxis/detect.py`：T208b 失敗偵測（只讀感測器）：`FailureMonitor`（包住 `pbr.apply_torques` 逐子步：廣義動量觀測器 `MomentumObserver` 碰撞＋負載消失、驅動器飽和旗標去彈跳；
  逐控制步：指開口抓取判定/滑落；回合末 `TopCamera` 俯視深度放置驗證，手臂先移到 `park_q`）、`GroundTruth`（模擬真值事件）、`Fault`（perception/slip(夾持力下降)/bump/obstacle/torque，
  亂數 `[seed, 208]` 不動 env.np_random）、`run_detect_episode`、`confusion`；評估 `scripts/t208b_report.py`（校正種子 0–99 → 門檻，測試 1000–1199，4 行程 ≈ 25 分鐘）、
  分析/圖/動畫 `scripts/t208b_analyse.py`（需 `PYTHONPATH=.:scripts`）。不改寫 robots/，可平行
* `sixaxis/faults.py`：T301 故障注入平台：`FaultSpec(kind, level, trigger, t_on, duration, mode)`＋`FaultInjector(env, specs)`（實例屬性 hook，`close()` 還原；無故障不安裝 hook）；
  kind＝move（最後下降段物件位移）/slip（夾持力降為 F_low）/noise（物件位置雜訊突增窗，`wrap_policy` 讓腳本看到同一份）/delay（`cmd_delay` 20–60 ms）/torque（τ_max 降額）/
  gripper（no_close/no_open/drop）/obstacle（T208c：起點–目標中點未建模方塊）；觸發 reset/time/approach/lifted/close_cmd/open_cmd/released；第 i 個故障亂數 `default_rng([seed, 301, i])` 不動 env.np_random；
  `catalogue()` 命名情境、理論 `slip_force_min`/`ramp_lag`/`derate_margin`；評估 `scripts/t301_report.py`＋`t301_analyse.py`。不改寫 robots/，可平行
* `sixaxis/recovery.py`：T208c 恢復策略：`RecoveryPlacePolicy`（T204 腳本 FSM 超集；`recover=False` 時與 `ScriptedPlacePolicy` 逐位元相同）——指開口（grasp_miss/no_close/slip/drop/no_open）、
  手–物視覺一致性、追蹤誤差碰撞＋看門狗、退離後放置驗證 → 重抓／退離抬高 via-point 重新規劃／等待張開／重放／升級（安全停止，持握中不放掉物件）；
  `FallbackPolicy`（RL＋監督器，警報/逾時 T_rl → 腳本 FSM 無擾接手：重設 `env.q_ref`）；`run_recovery_episode`（T301 注入，320 步）、`scenarios()`；
  T301 新增 kind `obstacle`（中點未建模方塊）。`detect.GroundTruth.final` 的「在手中」改以夾爪指令為準。評估 `scripts/t208c_report.py`＋`t208c_analyse.py`。不改寫 robots/，可平行
* `sixaxis/guard.py`：T208d 主動判斷整合：`GuardCell(TaskCell)`（`guard=False` 與 T208a 逐位元相同）＝技能內只讀感測監控（指編碼器＋驅動器出力：no_close vs 被擋、持握中 5 ms 失手、張開確認）＋恢復（重閉、原地等張開、失手依來源以相機/料盤存在感測/虎鉗再夾緊再定位）＋升級分支（`gripper_ok`、完工前相機盤點、`do_escalate` 無可行動作安全網、機台 BLOCKED）；
  `CellFaultInjector`/`CellFault`（工作站版 T301：no_close/no_open/drop/move，觸發序號 nth、亂數 [seed, 301, i]；欄位名 `inject`，勿用 `faults`＝TendCell 紀錄）；`scenarios(seed)` 分層 nth、`run_guard_cell`、模型 `reclose_needed`/`open_wait`；評估 `scripts/t208d_report.py`（`--rerun-guard`）＋`t208d_analyse.py`＋`t208d_media.py`。用私有暫存 URDF，可平行
  F001 修正（預設開啟）：`CellConfig.low_release`（`TaskCell._pick_bench` 置中檢查失敗且物件在指間 → 沿原鉛直線下降到物件最低點離台面 3 mm（`lowest_offset` 支撐函數，最多 3 段補降）才張爪，取代在 Z_CLEAR 張爪）＋`GuardConfig.recount`（取料失敗後重拍清點，該類別一致偵測數 < 未完成數 → `part_lost` 升級）；`run_guard_cell`/`run_order(f001=False)` 為修正前行為。`t208d_report.py`/`t304_report.py`/兩個 media 腳本固定修正前行為以重現既有報告；比較 `scripts/f001_report.py`（`--repro` 需 numpy 2.4.6 重現 T208d JSON）、`scripts/f001_media.py`
  F002 修正（預設開啟）：`sixaxis/pretouch.py`＋`CellConfig.pretouch`——`_pick_bench` 最後下降段以指尖朝下測距光束（`PreTouch`，每指墊 5×3 道、200 Hz、σ 1 mm、亂數 [seed, 2002]，取樣在子步 hook 內不推進模擬）預測指墊會落在表面上即停止（設定點前移 q̇/ω_n、零速度：臨界阻尼趨近無超越、行程 v/ω_n、峰值力矩 ≤ 59 % 額定；設定點＝目前姿態會使 J2 達 103 %，勿用）→ 上升 → 重拍 → 重規劃（避開被中止的 ψ）；閉合前以朝內光束 `jaw_verdict`（中線命中、閉合方向偏心 ≤ 8 mm、曲面切點 |x_t| ≤ 8 mm）拒絕偏心夾取；中止計 `aborts` 不計 fails（> 2 次才轉失敗）、GuardCell 記 `pretouch` 警報；`run_guard_cell`/`run_order(f002=False)` 為 F001 行為。t208a/t208d/t304/f001 報告與 media 腳本固定 `pretouch=False`；評估 `scripts/f002_report.py`（`--control` 受控推移 `push_trial`）、`scripts/f002_media.py`（需 `PYTHONPATH=.:scripts`）。注意：T208d `move` 注入器的落點可能與鄰物重疊（瞬移後物件自行傾倒，F002 評估以 overlap_mm 記錄），也可能與靜態治具 `fix_back` 重疊（overlap_mm 不量靜態體；QA 2026-12-09：seed 51/61 被彈出撞到鄰件，見 `scripts/qa_t7_fixture.py`；F005 已加靜態體間隙檢查、舊規則落點不重疊時原樣採用），與鄰物重疊的落點仍照舊（改掉會破壞既有報告的可比性）
  F003 修正（預設開啟）：`sixaxis/contactfix.py`＋`CellConfig.release_fix`——PyBullet 持久接觸流形的世界法向不隨持物轉動更新，持物淨轉角 |Δψ| > 90° 後指墊上留下「拉回」舊點（兩指皆有且 ≳ 130° 鎖死、否則張開時拖走物件）；`Gripper.open` 前若指墊內面接觸 cos θ ≤ −0.02 即以原群組/遮罩 `setCollisionFilterGroupMask` 指連桿（重建寬相代理、清除流形），只在有反向點時動作（`Gripper.release_fix` 預設 None，其他模組不變）；`GuardConfig.jam_detect`：未張開時有號驅動器出力＋指墊力區分 jammed（→ `part_jammed`）與驅動器無回應（原 no_open）；`run_guard_cell/run_order(f003=False)`、`ShiftConfig(release_fix=False, jam_detect=False)` 為 F002 行為，t208a/t208d/t304/f001/f002/t305a 報告與 media 腳本固定舊行為；清除會改變約一半工作站回合的後續軌跡（逐位元重現舊報告需旗標）；受控試驗 `contactfix.release_trial`（私有 URDF，可平行）、評估 `scripts/f003_report.py`、`scripts/f003_shift_check.py`、`scripts/f003_media.py`
  F004 修正（預設開啟）：`CellConfig.ban_fix`——F002 預觸中止的抓取角排除 `PsiBan`（索引 [0:3] 同舊 (x, y, ψ)）另存中止時刻與預觸命中點（指墊會落上的表面，最多 6 點）；排除只在「偵測位置不變（< 5 mm）且新深度影像中命中點 4 mm 內仍有高度 ≥ z − 10 mm 的表面」時有效，表面已移走即自動失效（不用偵測清單判斷鄰域：相機會把相鄰件合併成一個偵測，T305b λ_f = 20 seed 1）；`_grasp_psi`（行為樹 first_fit）、`loadable`/`raw_available`（上料）、`side_capacity` 與 `_pick_bench` 用同一排除；全部候選被排除＝暫不可抓（`_ban_skip`，不計中止/失敗）；中止後技能回 RUNNING 結束本次 tick（下一次 tick 重拍再決策）；GuardCell 只因排除而無候選 > `BAN_ESC` 60 s → `pretouch_blocked`（附命中點），`ShiftFaultCell` 人員移除命中點上的其他零件（找不到才移除目標）；相機 `detect(out=)` 另回傳 `P`（反投影點）與 `robot` 遮罩；`run_guard_cell/run_order(f004=False)`、`ShiftConfig(ban_fix=False)` 為 F003/T305b 行為，f002/f003/t305a/t305b 報告與 media 腳本、qa_t6 固定舊行為；無預觸中止的回合逐位元相同；評估 `scripts/f004_report.py`（`--cf` 反事實）、`scripts/f004_media.py`（需 `PYTHONPATH=.:scripts`）
  F005 修正（預設開啟，屬測試平台）：`sixaxis/injectgeom.py`（物件頂點→鉛直範圍＋俯視凸包、凸多邊形 SAT 有號距離、`static_clearance` 對軸對齊靜態方塊，工作台以名稱排除＋鉛直重疊 ≤ 1 mm 不計）＋`GuardCell.inject_static`/`CellFaultInjector.static_check`——T208d 推移落點先照舊規則（`_legacy_target`）選，與靜態體重疊才改選（accept：合格且靜態不重疊 → best_clear：ZONE 內縮內、靜態與鄰物皆不重疊者中心距最大 → shrink：各方向 0.5 mm 步長縮短推移距離取最大可行者 → blocked：不動；替代落點一律留在取料區，落在區外會被相機 ROI 截斷）；舊規則落點與間隙一律記於 `legacy_*`，另記 `static_clear_mm`/`items_clear_mm`/`rule`；解析間隙是尖角幾何，PyBullet getClosestPoints 把邊角以 1 mm 碰撞邊界圓角，差 m(|cos ψ|+|sin ψ|−1)（判定偏保守）；`run_guard_cell/run_order(f005=False)` 為舊注入器，t208d/t304/f001–f004/qa_t7 報告與 media 腳本、`test_f003`/`test_f004` 的 seed 51 固定舊注入器；T305b 的 `ShiftFaultInjector` 有自己的輸送帶落點規則，不受影響；評估 `scripts/f005_report.py`（含只讀相機合併普查 `instrument_camera`）、`scripts/f005_media.py`（需 `PYTHONPATH=.:scripts`）
  F006 修正（預設開啟）：`sixaxis/segment.py`＋`OverheadCamera(segment=)`/`CellConfig.seg_fix`/`ShiftConfig.seg_fix`——取料區與輸送帶末端相機的前景連通區合併判別（cores：≥ 2 個水平頂面核心（3×3 高度極差 ≤ 0.5 mm、≥ 400 px、σ ≤ 1.5 mm），或唯一核心低於頂面帶 z98 − 4 mm（凸體朝上水平面必在最高處）；oversize：頂面高度合類別且凸包面積 > 1.5 × 類別頂面（同類貼合，單一零件任何靜置姿態 ≤ 1.17）；residual：一致偵測輪廓∪與頂面帶平滑相連（3×3 極差 ≤ 2 mm）表面的凸包外擴 3 mm 外有 ≥ min_px 且最遠 ≥ 25 mm 的像素；手臂遮擋 > OCCL_PX 的影像不分割、經手臂像素相連的同高核心合併）→ 每個核心長回頂面帶成一個零件偵測（`source`＝split；oversize 以 2-means 二分且兩半須合類別尺寸 ±4 mm＝split2）、像素依俯視輪廓半平面距離歸屬（色度/像素數只取歸屬像素）、未解釋區域 ≥ min_px → `source="unknown"`、consistent=False 的障礙偵測（不當取物目標，`OrderCell.check_blocking` 亦排除）；未觸發判別的連通區偵測逐位元不變（同一段舊程式）；`detect` = `capture` + `detect_image(rgb, depth, seg, ..., segment=)`（可對同一張影像跑新舊兩版）；`Detection.source` 預設 "cc"；`run_guard_cell/run_order(f006=False)`、`ShiftConfig(seg_fix=False)` 為 F005 以前的偵測，t208a/t208d/t304/t305a/t305b/f001–f005/qa_t6/qa_t7/qa_t304 報告與 media 腳本（48 處）、`test_f003` seed 51、`test_f004` seed 51 與 170 s 迴歸重播固定舊偵測；SortCell（T111）相機預設 segment=False 不變；受控試驗台 `segment.PairBench`（工作站＋兩相機、零件以精確間隙擺放不推進模擬，`pair_offset`）；評估 `scripts/f006_report.py`（--control 受控掃描、--cells F005 回合集重跑＋同影像新舊偵測普查）、`scripts/f006_media.py`（需 `PYTHONPATH=.:scripts`）。注意：分割讓 T305b λ_f = 20 seed 1 的藍#68/紅#75 現形後成為互相擋住抓取角的死結，ShiftCell「無事可做＝等待」不升級（F004 時靠誤認→預觸→`pretouch_blocked` 間接升級）→ F007
  F007 修正（預設開啟，只在班次）：`sixaxis/deadlock.py`＋`ShiftConfig.deadlock_fix`——T111 抓取 2.5D 檢查對「移走鄰物」單調 → 貪婪閉包不動點 R 與取走順序無關（`closure`/`analyse`：可取＝一致、存活、已累積且靜止的偵測，其餘偵測＝不可取障礙，靜態＝`BELT_FP`；無候選且 ∉ R＝暫時阻擋（等待）、∈ R＝永久阻擋：static（只有靜態體也無候選）/mutual/obstacle）；`ShiftCell._check_deadlock`（每張影像算一次、快取）：R 成員連續 > `DL_ESC` 60 s → `grasp_deadlock` 升級（附 R 成員與 `suggest_removal`：釋放最多 → 單獨候選最少 → 最靠擋料板），`ShiftFaultCell._clear_deadlock` 人員移走建議件（人員時間用預設 30 s）；`ShiftCell.loadable` 只列有候選的胚料（舊行為：上料首選件無候選即計失敗）；班末稽核 `_stuck`：未處置的 R 件＝deadlock、末端相機 ROI 內靜止 > `T_STALE` 60 s 卻無一致偵測對應＝hidden（`_track_dwell` 只讀真值靜止起點）；分析只讀、不耗用亂數：無死結的班次逐位元相同；`ShiftConfig(deadlock_fix=False)` 為 F006 行為，t305a/t305b/f003–f006/qa_t6 報告與 media 腳本（13 處）、`test_f004` 170 s 迴歸重播固定舊行為；T208d/T304 單回合不啟用（完工盤點 `unverified_remaining`/`no_feasible_action` 已會升級）；受控試驗台 `shiftfault.belt_cell`（清空到達、λ_f = 0、T_m 600 s，零件直接擺上輸送帶）；評估 `scripts/f007_report.py`（--control 相機 vs 真值幾何、--bench 試驗台、--shifts）、影子模式 `scripts/f007_shadow.py`（F007 關的班次只讀跑閉包分析，量測舊行為靜默留下的死結件）、`scripts/f007_media.py`（需 `PYTHONPATH=.:scripts`）。注意：`grasp_candidates` 每次約 0.1 s（純 Python 多邊形距離），閉包分析 O(n²) 次；靠擋料板的零件只能跨帶閉合（ZPA 停止間隙 19–20 mm 使沿 x 閉合的前指墊撞 40 mm 擋料板），並排鄰件 < 24–29 mm 即互相阻擋、紅/綠離護欄 ≤ 28 mm 即 static（藍不會）；每次升級＝90 s 保護停止，seed 5 KPI 低於舊行為（舊行為靜默留件）；QA 2026-12-10：人員一次只移走建議件，介入結束後仍在 R 的已升級成員以 `dl_rearm` 自介入結束重新計時、> `DL_ESC` 再升級（修正前永不再升級，只在班末稽核標 deadlock；`scripts/qa_t8_rearm.py`）
  F013 修正（預設開啟）：`CellConfig.contact_fix`／`ShiftConfig.contact_fix`——(1) 抓取檢查納入閉合掃過的區域（`sorting.jaw_sweep`、`grasp_candidates(sweep=True)`、`deadlock.analyse(sweep=)`）：零件邊緣離 10 mm 護欄 ≤ 1 mm 時，全開的指墊會落在護欄外側而通過舊檢查，閉合就夾到護欄；(2) `TendCell.lin/goto` 遇 `COLLISION` 呼叫 `_on_contact`，`GuardCell._contact_retreat` 沿鉛直線慢速退離（持物先降到離面 3 mm 才張爪；低於 `CONTACT_LOW` 才可放、否則保持夾持並升級 `contact_stuck`），以 `ContactStop` 結束該技能；`goto` 起點在接觸中時 `_unblock_start` 先脫離；(3) 手臂遮擋取料相機（`_cam_blocked`）時不清點。預設行為的 hook 在 `TendCell` 都不做事；`run_guard_cell/run_order(f013=False)`、`ShiftConfig(contact_fix=False)` 為 T607 以前的行為，所有既有報告／media 腳本與 `test_f003`／`test_f004` 固定舊行為；沒有接觸中止的班次逐位元相同；`whatif.run_physics(..., contact_fix=)` 可指定（`t607_whatif.py` 重現報告固定 False，`--verify` 用新行為）；評估 `scripts/f013_report.py`（`--bench`／`--forced`／`--cells` 需 numpy 2.5.3／`--analyse`，快取 data/f013_runs/）、`f013_media.py`、`f013_write_md.py`（文字在 `f013_text.py`，需 `PYTHONPATH=.:scripts`）
* `sixaxis/orders.py`、`sixaxis/ordercell.py`：T304 高階任務指令：受控語言（中/英）與 JSON → 正規形 `{"stages": [[task…]]}`（task＝move/tend/wait；「然後」分階段、「同時」同階段由行為樹交錯；未給數量＝全部；不在文法內一律拒絕不猜測）、錯誤碼（語言層 SYNTAX/UNKNOWN_OBJECT/INVALID_DEST/RANGE/MISSING/AMBIGUOUS、規劃層 INSUFFICIENT/CAPACITY/CONFLICT＋執行層幾何預檢 BLOCKED）、`plan_program`（觀測庫存逐階段資源模擬、胚料來源分配 from_tray/from_bench、預期技能數）、語言測試語料 `realize`/`negative_utterance`/`perturb`、手寫語料 `data/t304_corpus.json`；`OrderCell(GuardCell)` 逐階段配額行為樹（T208a 優先序＋T208d 監控恢復；黑板只列配額內物件，指令未提到的物件不動）、`check_blocking`（T111 夾取 2.5D 檢查的單調貪婪閉包：要取的物件被指令未提到的物件擋住 → 執行前拒絕）、完工相機盤點、`run_order`；`TaskCell.dest_of` hook（預設同 `DEST`）。評估 `scripts/t304_report.py`（--lang/--exec/--faults/--summary）、媒體 `scripts/t304_media.py`。用私有暫存 URDF，可平行
* `sixaxis/shift.py`：T305a 長時程班次工作站：`ShiftCell(GuardCell)`＝輸送帶來料（`arrival_schedule`：間隔 T_a·U(1±j)、類別 i.i.d.、亂數 [seed, 305]，不同 T_a 共用類別序列）＋零壓力累積（`Workcell.belt_target`；前方俯視 AABB 間隙 < `ZPA_GAP` 20 mm 該件停止驅動；3–6 mm 時相機透視使相鄰件連成一塊）＋機器人區域互鎖（TCP 在帶上方且 < 0.25 m 全線停）＋末端相機（只取已累積、未被 ROI 截斷的偵測）→ T208a/T208d 行為樹（無事可做＝等待、不升級）→ 分類（料箱 2 格，滿箱換箱 T_bin_swap）／補料／上料 → 下料成品碼垛（`pallet_slot` 2×2×2、ψ = 90°、+1 mm 鬆爪，滿板換板 T_pallet_swap，期間不下料）；`shift_metrics`（班次窗 KPI、流程時間、Little 有限時窗恆等式、機台週期/稼動、上游阻塞、換箱）、`throughput_model`（瓶頸 min(λ_r, 1/T_c, 手臂)）。班次中物件會被移除：夾爪 `g.obj` 以標記體代位、`g.spawn` 會改 `g.obj` 需還原、`s.rec` 每 tick 清空（記憶體）；`TaskCell._grasp_others`、`GuardCell._n_expect`、`Workcell.belt_target` 是 T305 用的 hook（預設行為逐位元不變）。評估 `scripts/t305a_report.py`（30 分鐘 × 2 條件 × 3 種子，3 行程 ≈ 25 分鐘，快取 data/t305a_runs/）、媒體 `scripts/t305a_media.py`（--anim/--plots）、報告 `scripts/t305a_write_md.py`。用私有暫存 URDF，可平行
* `sixaxis/shiftfault.py`：T305b 隨機故障班次：`fault_schedule`（Poisson λ_f 次/h、種類 `FAULT_MIX`、亂數 [seed, 3051]，共同亂數：高故障率＝同序列時間壓縮；第 i 個故障參數仍用 [seed, 301, i]）、`ShiftFaultInjector`（`CellFaultInjector._due` 改時間觸發：到達後下一個適用事件發作，no_open 只在指實際閉合時；輸送帶推移 `_displace`：帶寬內且與其他零件俯視 AABB 間隙 ≥ `MOVE_GAP` 12 mm，否則不發作）、`ShiftFaultCell(ShiftCell)`（最高優先分支 `do_intervene`：任何人員呼叫 → 保護停止 D = t_response + Σt_fix（`OperatorModel`，假設值 60 s＋夾爪 120／卡件 60／遺失 30／取料失敗 30／機台 60 s）→ 重置夾爪、以真值移除異常件（報廢）、解除封鎖 → 退到門外；存活物件登錄表 `_live`/`_owners`（PyBullet 重用 body id：GuardCell 預設的清單第一個相符者在長班次會找到已移除的舊物件）、換箱/換板料箱內容稽核、班末稽核）、`loss_model`（Σ max(0, D_i − r_i)/T_c；介入紀錄為模擬絕對時間，班次窗 [t0, t0 + T]，`loss_model(..., t0=)`／`window_downtime`）；λ_f = 0 與 `ShiftCell` 逐位元相同。`GuardCell.injector_cls`/`_owners`、`CellFaultInjector._due` 是 T305b 用的中性 hook。評估 `scripts/t305b_report.py`（飽和 T_a 15 s × nominal/r10/r20 × 種子，快取 data/t305b_runs/）、媒體 `scripts/t305b_media.py`（--anim/--plots）。用私有暫存 URDF，可平行
* `sixaxis/ssm.py`：T306a 人機協作速度與分離監控（ISO/TS 15066 SSM）：`protective_distance`（S_p = v_h(T_r + T_s) + v_r T_r + v_r²/2a_s + C + Z_d + Z_r，等減速停止）、`v_limit`（S_p(v) ≤ S 的正根）、`static_fields`（固定保護區 R_stop/R_warn = S_p(v_max)、R_prot = S_p(v_red)）；`SSMConfig`（v_h 1.6、T_r = T_scan 40 + T_lat 50 + T_cyc 10 ms、C 208 mm（ISO 13855 d = 40 mm）、Z_d 50、Z_r 20 mm、a_s 2 m/s²、v_red 0.25 m/s，皆假設值）；機器人速度上界 `speed_bound`＝max_g(|v_o_g| + |ω_g| ρ_g)（連桿群 L1…L5、L6＋法蘭＋夾爪＋持握件；ρ 由 PyBullet 碰撞 AABB 角點剛性附著 `link_geometry`）、`SpeedProfile` 前瞻窗 v̄_W；人員 `HumanPath`/`HumanBody`（運動學膠囊 R 0.25 m、身高 1.8 m，碰撞群組/遮罩 0：不產生接觸力，分離距離 ≤ 0 記為接觸）、`Tracker`（掃描＋截斷高斯雜訊＋延遲，亂數 [seed, 306]）；`SSMLayer(scene, ex, humans, policy)` 包 `wc.pre_step`＋設 `Executor.override`：`commands.Executor._play_scaled` 路徑參數時間縮放 τ̇ = α（q̇ = q'α、q̈ = q''α² + q'α̇；`override=None` 走原逐步播放、逐位元不變），停止律 α̇ = −a_s/v̄_b（減速中 v̄ 凍結在開始值，否則前瞻窗前移納入停止路徑外的高速段使停止時間超出模型 ≈ 7 %，實測）；策略 none/stop/zone/ssm/trigger；真值（只讀）運動中最小分離距離、停止事件（停止時間/包絡角點位移）；試驗台 `SSMBench`（T006 工作站＋側台，T007 指令來回搬運方塊）、`run_bench`、`stop_test`、情境 `SCENARIOS`（A_visit/B_visit 共用工作點、near 相鄰工位、pass 路過）/`intrude_path`（最壞情況穿過家具筆直闖入）；評估 `scripts/t306a_report.py`（快取 data/t306a_runs/）、媒體 `scripts/t306a_media.py`。不改寫 robots/，可平行
* `sixaxis/ssmshift.py`：T306b 班次整合：`CobotShiftCell(ShiftFaultCell)`＝T305b 班次中的人員作業改為人員實際走入（`HumanJob`）——換箱/換棧板＝料箱滿即派遣、T_swap 內「走入＋更換」（完成時刻同 T305a，`ShiftCell._service` 不變）後走出；
  介入＝t_call + t_response 抵達站位、停留 Σt_fix、t_call + D 於下一個 tick 套用 T305b 處置（`_operator_fix`），**不做全線保護停止**（手臂照常做其他工作，只有夾爪故障/卡件時 `do_await` 原地等待，重置後才退到門外）；
  站位 `ACCESS`（家具外 ≥ 50 mm、輸送帶相機視錐外、待命點離基座 4 m＞R_stop）；`CrewLayer(SSMLayer)`：安全監控的世界模型在另一個 DIRECT client（手臂關節與持握件代理體由編碼器/位姿鏡像、人員與影子膠囊），
  物理世界只被讀取 → policy `none`（只觀測、不覆寫 Executor）與 T305b 逐位元相同；stop/zone/ssm 經 `Executor.override`。注意：在物理世界新增任何物體（即使碰撞遮罩 0）都會改變接觸求解順序，
  `CrewConfig(visible=True)`（物理世界人員視覺副本）只用於動畫/相機視錐測試。`ShiftFaultCell.sk_intervene` 拆出 `_operator_fix`/`_operator_retreat`/`_after_intervention`（行為不變）、`belt_cell(cell_cls=, cell_kw=)`、
  `SSMLayer._move_humans`/`part_half`（預設不變）。評估 `scripts/t306b_report.py`（`--calib` 校正 v_max；legacy/none/stop/zone/ssm × 3 種子 30 分鐘班次，快取 data/t306b_runs/）、媒體 `scripts/t306b_media.py`（需 `PYTHONPATH=.:scripts`）。不改寫 robots/，可平行
* `sixaxis/ssmdir.py`：T606 SSM 的方向性位移——policy `dir`（沿已知路徑預算停止過程的距離下界 `Outline`＋最壞人員位移，`PlanGrid` 的 Safe(α) 格點；模組說明內有安全性證明與「不比 ssm 慢」「S < S₀ 仍不得啟動」三個性質）與 `dirn`（最近點速度分量，**不安全，只供反例**，班次拒絕使用）；`SSMLayer`／`CobotShiftCell` 的 `policy` 直接指定，其他策略逐位元不變。
  `KinCase`：沒有物理的運動學證偽試驗（追趕／直衝／靜止人員、最壞量測誤差，每例 < 0.1 s）與 `replay`（同一段路徑、同一人員路徑下比較控制律；與班次實際歷時的差：90 % 的片段 ≤ 0.04 s，但距離剛好在 S₀ 附近的片段可差數秒，須取多組雜訊平均）——**改 SSM 控制律時先跑這個**。
  等待姿態 `CrewConfig.wait_pose="clear"`（`ssmshift.Q_CLEAR`，預設 None）；離開後下料必須先回門外點（`TendCell.enter` 的前提）。評估 `scripts/t606_report.py`（`--kin`／`--bench`／`--cells`／`--replay`／`--table`／`--pose`／`--analyse`，快取 data/t606_runs/）、`t606_media.py`、`t606_write_md.py`（文字在 `t606_text.py`）。
  T606（2026-12-30）：字面的速度分量法會在運動中接觸人員（不可使用）；`dir` 可證明安全但班次產能沒有改善（損失時間 -2.0 [-35.8, +31.9] s，逐段重播 -3.8 %），等待姿態變差 +29.0 [+8.9, +49.1] s → **預設維持 `policy="ssm"`、`wait_pose=None`**；74 % 的損失在 S < S₀（與方向、姿態無關）。班次的產出差受事件分歧主導，比較控制律請用 `replay`。背景工作單次上限 2 小時，21 個班次約 100 分鐘，超過要分批。
* `sixaxis/whatif.py`：T607 班次 what-if 工具——`Scenario`（來料、加工、料箱、故障、回應時間、`safety` timer／none／ssm、換箱批量 `swap_batch`、站位外移 `stand_off`）；三層模型：
  `closed_form`（`throughput_model`＋可用率＋進場攤提）、`fast_shift`／`fast_mean`（事件式，行為樹規則與物理班次相同、同一組來料與故障亂數、技能只用平均耗時，約 0.03 s/班次）、`run_physics`（T305b／T306b 班次）。
  元件參數 `data/T607_components.json`（只由基準條件產生；改技能、佈局或手臂速度後要重跑 `--calib --components`）；`VisitReplay` 以校正班次的關節路徑重播 SSM，得到每次進場的損失。
  命令列 `scripts/t607_whatif.py`（`--set`／`--sweep`／`--tornado` 數秒；`--verify` 物理複核；報告流程 `--calib`→`--components`→`--predict`→`--physics`→`--analyse`，快取 data/t607_runs/）、`t607_media.py`、`t607_write_md.py`（文字在 `t607_text.py`，需 `PYTHONPATH=.:scripts`）。
  物理端新增 `CrewConfig.swap_batch`（料箱滿後自動換空箱，人員每 k 箱才走入）、`stand_off`（站位沿路線外移，`ssmshift.moved`），預設逐位元不變；料箱實體只有 2 格，更大容量用 `swap_batch` 表示。
  T607（2026-12-31）：無故障時總產出逐班次最多差 2 件，可取代物理模擬做參數選擇；故障／SSM 情境的平均誤差 3.1 %，但連鎖故障會低估損失，關鍵決定仍要 `--verify`。背景工作 2 小時上限包含排隊等待的時間，排隊命令要另外預留。
* `sixaxis/llmfront.py`：T608a LLM 高階指令前端——`translate(text, backend)`：T304 文法優先（讀得懂就不呼叫 LLM；`FINAL_CODES` 的拒絕 LLM 不能翻案）→ LLM 草案（JSON，任務為固定字串 `move blue binA 2`／`tend all`／`wait 30`，`parse_reply` 不修補）
  → `orders.normalize` → 字面證據 `evidence`（件數／時間／類別／料箱雙向對照、子句內配對、條件／含糊／無此能力／繞過規則字樣，不用 LLM）→ 複誦；`run_llm_order(..., confirm=)` 沒有確認就不執行，之後與 T304 `run_order` 相同。
  後端 `LlamaCppBackend`（GGUF，本機 CPU，需 `llama-cpp-python`，不在 requirements）、`AnthropicBackend`（未實際呼叫過）、`ScriptedBackend`、`CachedBackend`（JSONL 重播；**改提示詞／範例／schema 會使 `data/t608_cache/` 全部失效**，`prompt_sha`）。
  語意規格 docs/llm/T608_SEMANTICS.md、語料 data/t608_corpus.jsonl（dev 40／test 240；**測試集已看過，改規則後要用新語句評估**）；評估 `scripts/t608_report.py`（`--collect`／`--exec`／`--analyse`）、`t608_media.py`、`t608_write_md.py`（文字在 `t608_text.py`、`t608_results.py`）。
  9B 模型執行時約佔 11 GB 記憶體，勿與 `--exec` 或多行程測試同時跑（2026-12-31 同時跑時容器重啟過一次）；每句約 8–20 s，240 句約 55 分鐘。
* `sixaxis/realrobot.py`＋`sixaxis/realtwin.py`＋`docs/realrobot/`：T609 實機驗證（**沒有實機資料；任何 `synthetic: true` 的結果都不可當成實機結果引用**）。
  `realrobot`：`Setup`（機型 ur5／ur5e、開口、工件、速度）、`make_plan`（區塊隨機、雜湊鎖定；改了計畫產生方式須升 `PROTOCOL` 版本）、`load_session`（資料檢查，有錯就拒絕分析；`only=` 只看部分組別）、`analyse`、三態 `verdict`（95 % 區間對事先訂的容許帶；不可用「沒有顯著差異」當一致）；
  估計式：ISO 9283 `repeatability`、剛體配準 `abs_accuracy`、多正弦 `servo_from_log`、Firth `logistic50`、`grip_ratio`、`time_law`；安全檢查 `check_paths`（T110 無碰撞證明）與 `tcp_speeds`（≤ `speed_tcp`）。
  `realtwin`：虛擬實機 `Twin`（PyBullet，私有 URDF，可平行）、`Truth`、`rehearse`（物理演練）、`quick_session`（不跑物理，測試用）、`draw_*`（蒙地卡羅）。預期值 `docs/realrobot/data/expected.json` 由 `t609_report.py --expected` 產生；外部規格與法規的逐字引文在 `sources.json`。
  現場工具 `scripts/t609_session.py new／check／gate／force／analyse`；協定的自動段落 `scripts/t609_protocol.py`（`--check`）；評估 `scripts/t609_report.py`（`--expected`／`--design`／`--mc`／`--gate`／`--rehearse`／`--analyse`，快取 data/t609_runs/，合計約 9 分鐘）、`t609_media.py`、`t609_write_md.py`（需 `PYTHONPATH=.:scripts`）。
  T609（2027-01-01）：夾高的工件時，TCP 上方 45 mm 就是掌體底面，以中心夾 100 mm 高的工件會穿透掌體而被誤讀成滑移；偏移過大時 PyBullet 會把工件壓翻再夾起來，所以取放類試驗要檢查「下降途中不得壓到工件」。實際執行為 T610（等 Dof）。
* `sixaxis/rlhist.py`：T603 感知取放＋估測時效與動作歷史——`HistPerceptPlaceEnv`（`gym.make("SixAxisHistPlace-v0")`，63 維＝42＋時效 1＋過去 4 步動作 20；`use_age=False, k_act=0` 與 `PerceptRandPlaceEnv` 逐位元相同；`shadow_age=True`：位置取真值、時效取自影子估測器）、
  `expand_weights`（checkpoint 的第一層在新輸入處補 0，起始策略不變）、`HistPolicy(blank="age"|"act"|"both"|"clock")`（評估時換掉新觀測）、評估條件 `CONDS`／`make_cond`／`run_hist_episode`；`budget.run_session("histplace", ..., init=<權重>)` 由既有權重開始一段。
  評估 `scripts/t603_report.py`（設計與判準 A1–A4、T603b 補充規定在檔頭；`--part a|b`、`--base`／`--info`／`--check`／`--train`／`--eval`／`--posthoc`／`--test`／`--analyse`，快取 data/t603_runs/）、`t603_media.py`、`t603_write_md.py`（文字在 `t603_text.py`）、T603b 用 `t603b_media.py`、`t603b_write_md.py`（文字在 `t603b_text.py`，需 `PYTHONPATH=.:scripts`）；模型 `models/t603/{aug,base}/`。
  T603a（2027-01-02，四對中的前兩對）：兩對方向相反；**在感知環境接續訓練 T205 系列策略 96 000 步後仍比直接移植低 0.23–0.29，不要沿用 F011c 的接續做法**；俯視相機下時效大致就是時鐘；clean 條件的時效恆為 0 是訓練時沒有的輸入，比較「有無感知誤差」要用 `clean_age`。新觀測加入策略前，先檢查每個評估條件給的數值在訓練時出現過。4 行程一段約 53 分鐘（每步 26 ms；T603b 為 36–38 分鐘、每步 18–20 ms）。
  T603b（2027-01-02，T603 結案）：四對的差 -0.066／+0.171／+0.061／-0.018，測試集 -0.035，**沒有可重複的效果，不採用**。接續訓練的逐對差標準差約 0.10：**比較 RL 訓練設定時，3 對只能分辨約 0.26 以上的差；報告必須同時列以「對」為單位的 t 區間（`contrast()["between"]`、`spread`），不可只用情境群集區間下結論**。
* `sixaxis/perception.py`：T302 感知閉環：`TableCamera`（RL 工作台 overhead/oblique RGB-D、192 px、Kinect 類深度雜訊 σ_z(r)、機器人自我遮罩、頂面最小外接矩形＋百分位延伸、
  partial 遮擋旗標；TinyRenderer 像素取樣慣例 x = 2u/n − 1、y = 1 − 2(v+1)/n，用像素中心會有半像素偏差）、`ObjectEstimator`（10 Hz、延遲 50 ms、`prelook` 工件到位預拍、遮擋時保持、
  持握中以指編碼器＋運動學手上追蹤）、`VirtualCamera`（不渲染理想相機＋標定偏差）、`PerceptionHook(env, mode)`（camera/clean/bias/yawbias，重建 T205 42 維觀測；clean 與
  `RandPlaceEnv(obs_noise=False)` 逐位元相同；`wrap_policy` 讓腳本讀估測 z0）；評估 `scripts/t302_report.py`、圖與動畫 `scripts/t302_media.py`。不改寫 robots/，可平行；
  多行程評估請設 `OMP_NUM_THREADS=1`/`OPENBLAS_NUM_THREADS=1`（否則 BLAS 執行緒超額訂閱）
  T302b：`ModelCamera`（不渲染的相機誤差模型：每回合標定偏差＋T302a 實測每張影像誤差 `CAM_ERR`＋`occlusion_grid` 射線遮擋；與渲染偵測器遮擋一致 99.5 %、T205 DR 成功率等價）、
  `PerceptionHook(mode="model", level=b_max)`（無種子 reset 沿用亂數串流＝每回合重抽偏差）、訓練環境 `PerceptRandPlaceEnv`（`gym.make("SixAxisPerceptPlace-v0")`；`privileged=True` 觀測＝[估測 42 | 真值 42]、`percept=None` 為 T205 原觀測）；
  `sixaxis/asym.py` 非對稱 actor-critic（`AsymSACPolicy`、`from_standard`/`to_standard`）；`rltrain.train(init_from=<zip>, warmup_steps=N, asym=True, hparams=...)`（init_from 時 hparams 須在 load 時傳入，已處理）；
  由收斂模型微調到感知環境會下降（見 T302b 報告），正式訓練為從頭訓練 `scripts/t302b_train.py`（`--resume` 第二輪；`_last.zip` 已刪除，需由 git 歷史 2e418b2 取回）；評估 `scripts/t302b_report.py`（無參數＝最終 4 條件評估，寫 data/2026-12-07_T302b*.json；`--fidelity` 誤差模型保真度）、最終圖與動畫 `scripts/t302b_final_media.py`、結論：等預算下誤差模型訓練無法改善相機條件（絕對落差縮小是基準率效應，比較落差請同時看比值/條件保留率）；
  圖與動畫 `scripts/t302b_media.py`（需 `PYTHONPATH=.:scripts`）、微調試驗重現 `scripts/t302b_finetune.py`
* `sixaxis/mismatch.py`：T303 動力學失配（sim-to-sim）：`DynMismatch(env, kind, level)`（`PickEnv.id_body/id_cid` 改指向另一個 DIRECT client 的標稱模型，受控體以 `changeDynamics` 改連桿參數；
  link_scale 全連桿質量＋慣量 × s、link_rand 逐連桿 U(1±a)（亂數 [seed, 303]）；標稱不安裝，逐位元同 T207b）、`Condition(env, {kind: level})` 組合 T207b `robust.Perturbation`（friction/wn/delay）並可 `close()` 完整還原、
  `run_mismatch_episode`（另記 q_ref 夾限 clip_frac/e_ref_max）；理論：`gravity_sag` e_ss = (s−1)M̂⁻¹ĝ/ω_n²、`inner_params` ω' = ω_n/√s、ζ' = 1/√s、`clip_boundary` s* = 1 + e_max ω_n²/max|M̂⁻¹ĝ|、
  腳本外迴路一自由度取樣資料代理 `outer_loop_matrix`/`spectral_radius`/`boundary`（延遲失穩 T_d* ≈ 0.36 s）、`ramp_response`；評估 `scripts/t303_report.py`（4 行程 ≈ 70 分鐘；引用 T207b JSON 的 ω_n/延遲/摩擦水準）、
  表格 `scripts/t303_write_md.py`（需 `PYTHONPATH=.:scripts`）、圖與動畫 `scripts/t303_media.py`。不改寫 robots/，可平行
* `sixaxis/stats.py`：多種子統計（Wilson 成功率區間、種子間平均 ± 標準差與 t 區間、Welch 檢定、配對成功率差區間 `paired_diff_ci`）；T205 多種子交叉評估 `scripts/t205_seeds.py`（最終等預算版 `scripts/t205_final.py`，最佳模型 `models/T205_best.txt`；T205 的 `_last.zip` 已移除）
* `sixaxis/docsite.py`（＋`docsite.css`/`docsite.js`）：T402 文件網站（GitHub Pages：main 分支 `/docs`，`docs/.nojekyll`）——解析 ROADMAP（階段/狀態/子項；子項可多層，例 T601 → T601b → T601b1，編號 `[TF]\d{3}([a-z]\d?)?`）與 `docs/test-reports/INDEX.md`（報告、媒體、N passed），
  合併 `docs/site/catalog.json`（每個已完成葉項目：一句話摘要 ≤ 90 字＋2–4 個指標，`quote` 須逐字在該任務報告中（忽略空白/**/`）、`value` ⊂ `quote`、quote ≥ 6 字；`reports` 可指定他項報告）
  → 單檔 `docs/index.html`（內嵌 CSS/JS、無外部資源、報告連 GitHub blob、媒體用相對路徑）＋縮圖 `docs/site/thumbs/<報告名>.jpg`（主要 MP4 40 % 時刻、寬 480）；`perturbation_control` 數字竄改負對照。
  **每次完成任務或 QA 後**：catalog 加條目（QA 只需重新產生）→ `PYTHONPATH=. python3 scripts/t402_site.py`（`--check` 只檢查、`--draft` 草稿）→ 提交 index.html 與新縮圖；`tests/test_docsite.py` 檢查可溯源、頁面為最新、連結存在。
  媒體與瀏覽器量測 `scripts/t402_media.py`（呼叫 Node 版 Playwright `scripts/t402_capture.js`）
* `docs/MANUAL.md`＋`examples/`：T403 使用手冊（安裝、JSON 指令、製程任務、高階指令、RL 訓練/評估、讀報告、疑難排解）與 3 個範例
  （`ex1_json_commands.py` 指令程式 dry-run＋物理取放、`ex2_high_level_order.py` 高階指令 → OrderCell、`ex3_rl_train_eval.py` RL vs 腳本＋`--check-report` 逐回合對照 T204 JSON＋`--train-seconds` 訓練示範；
  指令程式在 `examples/programs/`）。`tests/test_manual.py` 執行 `<!-- check -->` 片段並逐行比對輸出、檢查路徑/連結/錨點/腳本選項/環境 ID/錯誤碼/`模組.名稱`；
  `tests/test_examples.py` 執行範例並與 `<!-- output:exN -->` 區塊逐行比對（numpy 2.4.6，牆鐘遮蔽）。**改動手冊引用的 API、腳本選項或範例輸出時須同步更新手冊**；
  報告資料 `scripts/t403_report.py`、媒體 `scripts/t403_media.py`（`--videos`/`--plots`）
* `sixaxis/finalreport.py`＋`docs/FINAL_REPORT.md`：T404 技術總報告。數值溯源規則：本文每句/表格列的數值記號（前後接英文字母、數字或「.數字」者不算）須以完整記號出現在該句連結的 repo 檔案中（句內無連結用整個區塊與上層清單項目、表格列用表說的連結），有數字無連結即錯；豁免標題/程式碼/`$…$`/日期/章節與圖表編號/文獻 [N]/`<!-- nocheck -->`；另查連結與跨檔錨點、已完成葉項目涵蓋、圖表編號、文獻（第一作者須出現在所附專案檔案）。表 1、附錄 A/B 為 `<!-- auto:… -->` 自動段落。**改 ROADMAP/INDEX/媒體/測試檔後**執行 `PYTHONPATH=. python3 scripts/t404_final.py`（`--check` 只檢查）；`tests/test_finalreport.py` 要求最新且 0 錯誤。圖與彙整動畫 `scripts/t404_media.py`、報告 `scripts/t404_write_md.py`
* `sixaxis/literature.py`：Phase 6 文獻查核（T501–T503 共用）：候選 `docs/literature/data/<Task>_sources.json`（識別碼＋預期標題/第一作者/年份＋貢獻/關係/證據原句）→ `scripts/lit_verify.py <Task>`（Crossref／arXiv API／出版頁 citation_* 逐識別碼比對，標題比值 ≥ 0.93、姓氏相同、年份相符；快取 data/lit_cache/ 不入庫；`--offline`）→ `<Task>_verify.json` → `scripts/lit_write.py <Task>`（refs.bib 只由權威紀錄產生、文獻回顧 md 的 `<!-- auto:… -->` 段落；`--check`）。離線驗證：證據原句逐字在 arXiv 摘要、數據/貢獻句數字在原句/摘要、關係句數字在所連報告（`{T207a}` 佔位連結，對照表 `links`）；改了識別碼/預期/證據原句須重跑 lit_verify（`src_hash`）。T502 起：Crossref 紀錄完全無日期時年份取自論文集/會議名稱中唯一的年份（`year_source`）、專書 `@book`、報告資料 `scripts/lit_report.py <Task> <日期>`、總覽圖 `scripts/lit_media.py <Task> <日期>`（T501 仍用 t501_*）；refs.bib 由各任務查核紀錄合併，同鍵只能屬於一個任務，改查核器時須確認舊任務條目逐字不變（`test_bib_shared_keys_stable`）；ScienceDirect 對自動請求回 403，Elsevier 摘要以 OpenAlex/Semantic Scholar/WebSearch 閱讀。T503 起：arXiv/出版頁只有全名時多字姓氏（Le Lidec）以全名最後 n 字比對（`compare`）、Springer 非 LNCS 叢書 `SERIES_ABBR`、論文集縮寫修正 `ACRONYM_FIX`（SP → IEEE S&P）、全大寫姓氏顯示轉首字大寫（只影響 md 顯示，T501/T502 md 不變）；`lit_report.py` 第 4 節含 `### 4.x` 子節、儲存格內 `\|` 跳脫、判定關鍵詞由候選清單 `verdict_words` 指定；識別碼搜尋的暫存快取勿放在 repo 內。T504 的「最接近既有研究」補充檢索也走同一管線（`docs/literature/T504_closest_work.md`，檢索紀錄 `data/T504_search_log.json`：71 次搜尋＋未列入的 `also_considered`，後者未經查核不可引用）。`tests/test_literature.py`
* `sixaxis/papers.py`＋`docs/papers/`：T504 研究定位與投稿規劃（Phase 9 共用）——`PLAN.md`（缺口 G1–G8、三篇論文的主張／貢獻／所需實驗／投稿目標、T602 預算與排程估計）、`P1|P2|P3/OUTLINE.md`（1 頁大綱）、`data/venues.json`（投稿目標事實：每個附 https 網址＋逐字原句＋WebFetch／curl 查證方式，`check_venues` 檢查值的數字在原句、截稿日為 ISO 且原句或頁面緊鄰的 `shown` 含同一日期、未公布者標 precedent＋edition）；`check_doc(path)`＝T404 數值溯源（出處相對該檔目錄）＋連結錨點＋`[@key]` 在 refs.bib——T801–T803 的稿件沿用。PLAN 的自動段落由**快照** `docs/test-reports/data/2026-12-19_T504.json` 產生（之後 ROADMAP／models 改變不會使其過期），`PYTHONPATH=. python3 scripts/t504_plan.py`（重算快照）／`--check`；圖 `scripts/t504_media.py`；`tests/test_papers.py`。查證要點：CASE 2027 禁止由生成式 AI 產生的稿件、Springer Nature 不允許 AI 獨立撰寫結果與討論、IROS 2026 起 8 頁含參考文獻且無 RA-L+IROS；ieee-ras.org／IROS／CASE 網站／acm.org 對腳本回 403（只能 WebFetch）
* `sixaxis/mjsim.py`：T601a MuJoCo 介面——`build_mjcf` 由 DH/慣性參數**直接**產生 MJCF（不經 URDF；`robots/ur5_like.xml` 由 `python3 -m sixaxis.mjsim` 產生，test 檢查為最新）、`MJRobot`（介面對應 `PBRobot`：`fk/link_pose/jacobian/inverse_dynamics/mass_matrix/bias_torque/forward_dynamics/energy/free_swing/apply_torques/step/render`；`source="urdf"` 以 MuJoCo URDF 匯入器載入同一個 URDF、`flange_mass=` 重現 URDF 法蘭 1e-6 kg 佔位質量）。數值比對預設關接觸、放寬限位；注意：PyBullet 的逆動力學樹在第一次 `calculateInverseDynamics` 時建立並快取，之後 `changeDynamics` 改質量不會反映；`getLinkState` 的連桿座標系位置有單精度捨入（質心位置與 Jacobian 為倍精度）；PyBullet 步進＝半隱式歐拉（與 MuJoCo `Euler` 同步長逐步一致），跨引擎比較須統一積分器與步長。報告 `scripts/t601a_report.py`＋`t601a_write_md.py`、動畫 `scripts/t601a_media.py`（需 `PYTHONPATH=.:scripts`）。執行時不改寫 robots/（只有 `python3 -m sixaxis.mjsim` 會寫 ur5_like.xml），可平行
* `sixaxis/mjgrasp.py`：T601b1 夾持接觸的 MuJoCo 版——`MJGraspScene`＝`graspsim.GraspScene` 的對應（`build_mjcf` 的 `tool_xml/world_xml/tail_xml/option_attrs/collision_attrs` 插入點加 T005 夾爪、台面、物件；預設皆空，ur5_like.xml 不變）；
  同介面 → `graspsim.run_pick_lift(scene=)`、`hold_slip`（＝`static_slip`）、`release_seq`（＝`contactfix.release_trial(fix=False)`）在兩引擎跑同一序列，PyBullet 上與原函式逐位元相同；`pb_scene`/`make_scene('pb'|'mj')`（PB 用私有暫存 URDF，可平行）；
  接觸變體 `CONTACT`（pyr 預設／pyr_ns／ell／ell10／ell_ns／ell_tc4）、`creep_prediction`（軟約束蠕滑 v = m g / Σ(B/R)(u·ẑ)²，讀 efc_R/efc_KBIP、無擬合；金字塔錐需 F ≥ 2F_min）。
  注意：MuJoCo 摩擦取兩 geom 最大值（PB 取乘積），故所有 geom 設 0.8；MuJoCo 4.x 預設已啟用 multiCCD（只有停用旗標 `mjDSBL_MULTICCD`）；渲染用地坪不碰撞（有無渲染物理逐位元相同）；
  指以約 4 m/s 閉合時 MuJoCo 軟接觸會讓指墊暫時深入物件。報告 `scripts/t601b1_report.py`（`--summary` 由逐筆 rows 重算）、`t601b1_media.py`、`t601b1_write_md.py`。不改寫 robots/，可平行
* `sixaxis/mjforce.py`：T601b2 力控接觸的 MuJoCo 版——A 倒角滑入台：`MJChamferBench`（孔＝72 個凸扇形網格 `sector_vertices`、銷＝圓柱自由體，
  RCC 力用同一個 `PegBody._rcc` 以 `xfrc_applied` 施加、50 µs）、`chamfer_mj`/`chamfer_penalty`（＝T109 報告腳本 `chamfer_bench`，逐位元重現 T109）、
  `chamfer_pb_probe`（PyBullet 原生接觸在 mm 尺度不可用：銷卡在倒角入口，或停在頂面上方 0.3 mm）、接觸變體 `CONTACT`（T601b1 六種＋solref 1 ms 的 pyr_tc1/ell_tc1）、
  滑動段逐點接觸 `slide_contacts`（接觸弧 φ、摩擦飽和度 η）；B 力控觸地：`MJFinishCell`（＝`FinishCell` 的 MuJoCo 版，共用 `_adm_step/_ref_from/move_j`，
  contact＝mj_w（同一 Winkler 外力）／mj_wd（感測晚 1 步）／mj_m01、mj_m90（原生接觸、定值阻抗、負值 solref 使靜態剛性＝k_e）／mj_def（預設 solref/solimp））、
  `touchdown_seq`（＝`finish()` 規劃到觸地完成，PyBullet 上逐位元相同）、`pb_finish_cell`（私有暫存 URDF；`FinishCell(urdf_path=)`）、
  一維模型 `predict_touchdown_1d`（spring＝T108 `predict_touchdown` 逐位元相同；soft＝MuJoCo 軟約束 F = (K d x + B ẋ + a₀)/(1/Λ + R)＋感測延遲）、
  `impedance`（solimp 函數，與 efc_KBIP 一致）、`static_stiffness`。注意：MuJoCo 4.2 的 `efc_diagApprox` 改名為 `efc_diagA`（R = (1−d)/d·efc_diagA，取自 body_invweight0，非實際 A）；
  負值 solref 時 MuJoCo 取 K = −solref₀/d_max²；原生接觸的約束力依賴本步施加力矩，只能步後讀出 → 力前饋必晚 1 步。
  報告 `scripts/t601b2_report.py`（`--summary` 由逐筆 rows 重算）、`t601b2_media.py`、`t601b2_write_md.py`。不改寫 robots/，可平行
* `sixaxis/budget.py`：T602 RL 運算預算縮放——以步數定義的分段訓練協定（1× B₁＝T207 最終模型訓練步數平均取整：place 158 000／randplace 276 000；段長 R＝舊協定每段步數 112 000／138 000；預算點 1/2/4/8×）；跨段只存權重 checkpoint `models/t602/<鏈>_ckpt.pt`（actor＋critic＋log α ≈ 0.94 MB；新段 critic_target ← critic、Adam 動差與回放緩衝重設、同一組示範重新預填、種子 σ = s + 100k），預算點快照 `_b{m}_last.pt`／`_b{m}_best.pt`（只存 actor ≈ 0.32 MB，`load_actor` 讀回評估）；第 0 段與 `rltrain.train` 從頭訓練逐位元相同（也逐點重現舊 T204/T205 模型第一段的學習曲線）；排程 `plan_slots`/`project_runs`（剩餘段數最多者優先，6 鏈 84 段、4 核 → 21 次執行）；訓練 `scripts/t602_train.py`（`--status`、指定鏈、`--slots`；每次執行各鏈推進 1 段，rand 段 ≈ 44 分鐘）、階段報告 `scripts/t602_report.py --interim <TAG> [--anim] [--no-eval]`（需 `PYTHONPATH=.:scripts`）＋`t602_write_md.py <TAG> <輪次>`；
  預算點評估 `eval_actor`（快照 actor → T207 的 200 情境 `compare.run_compare_episode`，與 T207a 載入完整存檔逐回合相同，test 以 T207a JSON 驗證）、`old_actor`（T207a 舊 1× 模型），報告與 T207a 舊模型/腳本同情境配對（McNemar），逐回合快取 `data/t602_eval/`（不入庫，鍵＝快照 SHA-256＋numpy 版本）；
  舊協定段邊界＝第一個累計 wall_s ≥ 2100 s 的評估（`t602_report.old_first_session`；T204 s1 止於 90 000 步）；段邊界受控診斷 `scripts/t602_boundary.py`（由 git b67c925 的第 0 段 checkpoint 接續 20 000 步、只改續訓後 lr 時程；結論：協定不變）；
  第 3 輪起段邊界效應以 `budget.boundary_effects`（窗口差 d＝續訓後 − 續訓前 2 次評估平均、同任務同協定合併的段內對照百分位、`min_dt` 對齊舊協定 +10 000 步偏移、`recover_dt`）追蹤；`t602_report.py --prev <TAG>` 與前一輪預算點評估逐回合比對（跨容器重評）、`--anim-ckpt` 動畫用目前 checkpoint（記 SHA-256）。第 4 輪起縮放以 `budget.scaling_pairs`（同鏈相鄰預算點 m/2 → m 在同一批 200 情境的逐回合配對 McNemar；best≤B 可能與前一點是同一快照＝挑選效果，加倍訓練本身看 last@B）判定；`budget.old_steps`（第 4 輪的 `t602_report.old_steps`）記舊模型實際訓練步數（T207 的 place 舊 s0 只訓練一段 90 000 步＝0.57×、舊 s1 225 341 步＝1.43×，皆不是 1× 對照；place 的 B₁ 是兩者平均）；第 5 輪起 `budget.save_eqold`/`save_eqold_chain`（訓練每段結束與報告都會呼叫、冪等）在 checkpoint 步數與同種子舊模型訓練步數相差 ≤ 2 % 時另存等步數對照快照 `<鏈>_eqold_{last,best}.pt`＋`_eqold.json`（checkpoint 下一段會覆寫），報告 `equal_step` 與舊模型同情境配對（place_s1 224 000 vs 舊 s1 225 341）；`t602_report.py --anim-chain <鏈>` 可做 place 鏈動畫。
  QA 2026-12-23（`scripts/qa_t9_boundary.py`：由同一狀態的 2×2 受控分解）：randplace 續訓後的崩落來自**清空回放緩衝**（主效應 +0.30），不是 Adam／目標網路重設（−0.01）→ 選項 B／C 無效；另存最近 40 000 筆轉移（float16，≈ 2.4 MB／段）補回約 60 %、20 000 筆不足 → ROADMAP F008（先於 T602 第六輪）。
  F008a（2026-12-24）跨段緩衝協定：`run_session(carry=None|"tail"|"refill", save_tail=N, refill=N)`（預設 None＝v1，逐位元不變、紀錄欄位不變）——v3 `pack_tail`/`unpack_tail`/`restore_tail`（示範之後的最近 N 筆線上轉移：float16、next_obs 只存不能由下一筆還原的列、位元組重排＋LZMA，≈ 46 B/筆、40 000 筆 1.83 MB，`models/t602/<鏈>_tail.xz`，載入時核對鏈名與步數）；v3r 以 checkpoint 隨機性策略重新收集（`rltrain._warmup(seed0=refill_seed0(s, k))`，不計入訓練步數，另記 `carry`）；`t602_train.py --save-tail N`。
  受控試驗 `scripts/f008_probe.py`（690 000 步起 20 000 步，結果快取於 `F008_CACHE`，中斷後可續）＋`f008_report.py --eval --media`＋`f008_write_md.py`：重新收集 40 000 筆只補回部分下降、未達事先門檻。注意：只換續訓種子 D 就差到 0.133 → 段邊界比較要有重複試驗，並以驗證集 7000–7199（200 情境，選協定用；1000–1199 留給預算點的最終評估）為主要量；`Pool`（spawn）的主行程被 kill 後工作行程會變孤兒繼續佔核，重啟前以 `ps -eo pid,ppid,cmd | grep spawn_main` 檢查。
  第 6 輪起（2026-12-25）：段末評估 `t602_report.seg_end`（checkpoint 的 last@t 對同鏈最高預算點 last@B 的同情境配對，各任務合併 McNemar＋Holm；checkpoint 會被下一段覆寫，JSON 記 SHA-256）、
  預測檢查 `prediction_check`（QA 的 v1 續訓分支）、段末對照動畫 `t602_pair_anim.py <TAG> --task place|randplace`；`t602_train.py --save-tail 40000 --tail-task randplace` 只存 randplace 鏈的轉移（`models/t602/rand_s{0,1,2}_tail.xz`＝828 000 步，F008c 的起點，F008c 完成前不可覆寫）。
  F008b（2026-12-25，`scripts/f008b_probe.py`＋`f008b_report.py --eval --media`＋`f008b_write_md.py`，沿用 f008_probe 的 `job`；引用組別直接讀 F008a JSON 的逐情境成敗）：重新收集 138 000 筆（與全緩衝同筆數、同示範比例 n_d/(n_d + n + u)）仍比續訓前低 0.155–0.208、D −0.163 vs 全緩衝 +0.032，比收集 40 000 筆沒有可重複的改善 → 補足筆數沒有解決；依事先規則 F008c 候選＝v3 存檔 40 000 筆（v3r 不列入）。同一次執行內評估集成功率可擺動 0.54、只換續訓種子 D 差最多 0.227 → 後續比較取多個時間點的平均。
  F008c（2026-12-26 起，v3 vs v1 整段比較；拆為 F008c1／F008c2）：`scripts/f008c_segment.py`（`--train`／`--eval`；設計與 W1／W3 門檻在檔頭，訓練前提交）、`f008c_media.py`、`f008c_write_md.py`；
  段內 actor 快照 `run_session(snap_dir=)`／`t602_train.py --snap-dir <目錄>`（只讀、不入庫，v1 逐位元不變；段末快照＝checkpoint，段內快照＝該次評估的策略）；v3 鏈在獨立目錄 `models/f008c/`（966 000 步的 ckpt＋tail，採用 v3 時可直接接續）；
  主要量＝段內 7 個等距時間點的驗證集成功率平均，區間用 `stats.cluster_diff_ci`（同一情境重複評估彼此相關，先對情境取平均差）；F008c2 以 `--merge 2026-12-26_F008c1` 併入本次的逐情境成敗（快照不入庫，起點策略重評須逐情境相同）。T602 的 rand_s0 第 6 段（v1）已在 F008c1 訓練，rand_s1／s2 在第七輪訓練。
  F008c2（2026-12-26 完成，`f008c2_write_md.py`；`f008c_segment.py --eval` 可先以快取分批評估快照，JSON 記 `eval_cached`）：3 鏈段內平均 v3 − v1 +0.165 [+0.145, +0.184]、段末 +0.088 [+0.040, +0.136] → 事先門檻成立，**建議 randplace 改用 v3，待 Dof 決定**；未收到指示前維持 v1，且 T602 先排 place 三鏈＋1 條 rand（v1 的 rand 段在改用 v3 後會作廢）。採用時由 `models/f008c/` 的 966 000 步以 `carry="tail"` 接續；`models/f008c/` 在決定前不可刪除或覆寫。
  第 8 輪起（2026-12-27）：`t602_report.py --prev-ckpt <rev>`（`prev_ckpts`：已被本輪覆寫、先前報告沒評估過的段末 checkpoint 由 git 取回，`seg_points` 併入同步數的段末組）、`scaling_curve`（預算點 last@B＋各輪段末 last@t 的累計縮放曲線，段末取自各輪 JSON）、`t602_pair_anim.py <TAG> --task place --mult 2`（兩個預算點快照的對照動畫）；
  新輪的文字以日期條件 `t602_write_md.R8` 加入，舊報告須逐字可重建（`test_round6_*`、`test_round8_*`）。place 的段邊界在續訓前成功率高（≥ 0.8）時也下降（5/5，d −0.08 到 −0.32；`bfx_level` 為同水準的段內對照），「place 沒有段邊界下降」只適用 112 000 步的低水準邊界；place 的 8× 預算點在段起點後 32 000 步，v1 會低估 → ROADMAP F009。
  `models/t602/place_s{0,1,2}_tail.xz`＝第八輪段末（448 000／448 000／336 000 步）的 40 000 筆轉移，F009 的起點，F009 完成前不可覆寫（`t602_train.py --save-tail` 會覆寫同名檔）。
  F009（2026-12-27 起，place 的 v3 vs v1 整段比較；拆為 F009a／F009b）：`scripts/f009_segment.py`（設計與 W1／W3 門檻在檔頭，訓練前提交；比較／判定／併入共用 `f008c_segment` 的函式，`compare(val, chains=, points=, dip=, start=, end=)` 預設值為 F008c）、`f009_media.py`、`f009_write_md.py`（未齊全時的報告；判定報告由 F009b 另寫）；
  三條鏈起點不同（s0／s1 448 000、s2 336 000 步），時間點用相對位置 P1…P5（段起點後 12 000／14 000 步起、間隔 20 000 步），P2＝place 的 8× 預算點在段內的位置；v3 鏈在 `models/f009/`（採用 v3 時可直接接續，F009b 判定並由 Dof 決定前不可刪除或覆寫）；段內快照不入庫（`F009_CACHE`）。
  F009a（2026-12-27）：v1 只有 place_s2，不判定；段內平均 v3 較高（+0.134），但 P2 方向相反（−0.075）。同一次執行內相鄰時間點的成功率可差 0.225，單一時間點（P2、段末）的差不可解讀為協定效果。
  F009b（2026-12-28 完成，`scripts/f009b_write_md.py`）：3 鏈段內平均 v3 − v1 +0.059 [+0.037, +0.080]、段末 −0.017 [−0.051, +0.017] → 事先門檻成立，**依規則建議 place 改用 v3，待 Dof 決定**；餘裕很小（place_s0 只差 1/1000 次成功、去掉 place_s2 為 +0.021、t 區間含 0），引用時不可寫成「效果明確」。
  P2 兩種協定分不出高低且都低於續訓前（v3 −0.088、v1 −0.078）；place 最後一段只有 32 000 步（1 232 000 → 1 264 000），8× 點一定在段邊界後 32 000 步量測，訓練該段前須先決定量測方式。採用 v3 時由 `models/f009/`（560 000／560 000／448 000 步）以 `carry="tail"` 接續；決定前 `models/f009/` 與 `models/f008c/` 都不可刪除或覆寫。`models/t602/place_s*_tail.xz` 在 F009 完成後可覆寫。
  `f009_segment.py --speed`（`--eval` 會覆寫 JSON，須在其後執行）：RL 環境沒有關節速度上限，部分 RL 回合 q6 瞬間達 544–762 deg/s（模型上限 180），腳本 0/20（每 50 ms 取樣，低估；F010 以 2 ms 重量測）；引用 RL 成功率時注意。
  成功率比較一律附 `stats.paired_diff_ci`（配對差區間），不得由 p ≥ 0.05 推得「不劣於／等價」。不改寫 robots/，可平行；勿與訓練同時跑全套 pytest（搶核使段超過 40 分鐘）
* `sixaxis/scaling.py`：T602 收尾——成功率對訓練預算的曲線擬合（plateau／exp／power／power_floor，網格＋封閉解，可一次處理全部重抽樣本）、AICc、達到指定成功率所需的預算（達不到＝∞，JSON 存 null）、回溯檢驗 `hindcast`、
  外推規則 `can_extrapolate`、配對差讀法 `verdict`。評估 `scripts/t602_final.py`（`--ckpt` 由 git 歷史取回每段段末 checkpoint，淺層 clone 先 `git fetch --unshallow`；`--eval` 4 行程約 100 分鐘、可續跑；`--analyse`；快取 data/t602_final/）、`t602_final_media.py`、`t602_final_write_md.py`（文字在 `t602_final_text.py`，敘述依據的事實以 assert 檢查）。
  T602（2027-01-01 完成，不再訓練）：成功率在 1–1.42 倍預算後不再上升；外推到 99 % 不成立（最佳曲線漸近值 0.894／0.747）；T207 的成功率、精度、週期結論在每個預算點與修正前後的手臂模型都維持；8 倍未達成。引用時註明「舊環境訓練、分段協定、最多 4 倍」。
  預算點快照 `_b{m}_last.pt` 與同步數的段末 checkpoint **不是同一組權重**（差最後一次梯度更新，200 情境有 22–42 個成敗不同）；同一條鏈 1 倍以後各存檔的成功率標準差 0.04–0.10 → 比較訓練設定要用多個存檔的平均。
  「是否改用 v3」不再需要決定；`models/f008c/`、`models/f009/` 不再用於接續訓練，但 `t602_final.py --eval` 仍會讀取；刪除前須先由 Dof 決定。
* `sixaxis/speedaudit.py`：F010 關節速度稽核——`SpeedMeter(env)`（掛 `substep_cb`，逐 2 ms 子步只讀 q̇、接觸、手指速度；事件＝超過 `RobotParams.qd_max` 180 deg/s 的連續區間，
  歸因看起點前 1/ω_n 內的接觸與夾爪指令）、`run_audit_episode`（T207 `run_compare_episode`＋欄位 `speed`，與 T207a 逐回合相同）、`strict`（超限即視為失敗）、`limit_finger_speed(env, 0.15)`（反事實：手指限速）、
  受控試驗台 `close_bench(y_mm, v_max)`、`impulse_response`（Δq̇ = M⁻¹Jᵀŷ）；評估 `scripts/f010_report.py`（`--eval`／`--bench`／無參數＝重算）、`f010_media.py`、`f010_write_md.py`（文字在 `f010_text.py`）。
  F010（2026-12-28）：取放任務的 RL 回合 1 309/1 400 超限（reach 0/800、randplace 腳本 38/200），超限視為失敗時 T207c 的「最佳 RL 有效產能高於傳統」（pick／place／randplace）不成立，J1 成功率排序與 reach 結論不變；參考速度沒有超限，是接觸反應。
  兩個模型缺項：**手指沒有速度上限**（實際約 3.2 m/s，URDF 的 0.15 m/s 沒有被 PyBullet 強制；事先假說它是主因，未達門檻，只減少 32 %）、**關節沒有馬達轉子的反射慣量**（M₆₆ ≈ 4.7e-4 kg·m²；`add_wrist_inertia(env, 0.1)` 探索試驗減少 82 %，但慣量值取自第三方模型）→ ROADMAP F011。
  F010 當時的結論由 F011a 更新（見 `drivetrain.py` 條目）。工作站共用的 `Gripper` 有同樣的閉合撞擊（偏心 2 mm → 416 deg/s），但 T111／T208a／T305b 的實際任務沒有超限（F011a）。PyBullet 沒有 armature；改連桿慣量須滿足三角不等式，且要在第一次 step 之前。
  關節速度要用子步取樣：事件通常只有數到數十 ms，每 50 ms 控制步取樣會漏掉大部分（F009a 即低估）。不改寫 robots/（`bench_cell` 例外，會重寫 `robots/ur5_gripper.urdf`），可平行
* `sixaxis/drivetrain.py`：F011a 驅動系統選項（預設關閉、逐位元不變）——`rotor`（None／倍率 × `ROTOR_UR5`／6 個值；Raviola 2023 UR5：N = 101，D = N²(J_M + J_WG) ＝ 基座三軸 2.18、腕部 0.234 kg·m²，Clochiatti 2024 UR5e 交叉核對）、
  `finger_vmax`（單指速度上限 [m/s]，用 0.15）。入口：`PickEnv`/`PlaceEnv`/`RandPlaceEnv`/`ObstPlaceEnv(rotor=, finger_vmax=)`、`ReachEnv(rotor=)`、`GraspScene(...)`、`SortConfig`/`TendConfig`/`CellConfig`/`ShiftConfig` 同名欄位。
  PyBullet 沒有 armature：連桿慣性張量加軸向分量（`changeDynamics`）近似接觸響應（水平差 ≈ 3 %、垂直偏低 ≈ 31 %），`PBRobot.apply_torques(τ)` 的 τ 是**馬達力矩**，內部換算使自由運動與精確模型 (M + diag D) 完全相同；
  `calculateInverseDynamics`/`calculateMassMatrix` 因快取仍回傳**不含轉子**的標稱模型，控制器另加 D∘q̈（自寫控制器時別漏）。`DynMismatch`（T303）與 rotor 同時使用會拋例外；`MomentumObserver` 已含 D。
  F011a（2026-12-29，`scripts/f011a_report.py --rl/--cells/--bench/--extra/--analyse`、`f011a_media.py`、`f011a_write_md.py`；快取 `F011_CACHE`）：兩者都開時取放 RL 超限 1 309 → 134/1 400、傳統基準成功率不變；J4 產能比只加轉子 1.54／1.46／1.09、再限手指 0.69／0.86／0.86（未重新訓練）→ **現有 RL 模型的取放產能優勢不可引用**，待 F011b。
  從頭訓練的項目（F011b、T603、T604）用 `rotor=1.0, finger_vmax=0.15`；訓練前先限制速度指令加速度或縮小 `e_max`（基座三軸位置誤差 0.06–0.09 rad、速度階躍 0.7–1.1 rad/s 即飽和）。工作站量測器 `speedaudit.CellSpeedMeter(scene)`（逐 1 ms 關節速度、力矩需求與事件，只讀）。
  F011b（2026-12-31）：取放環境新增 `PickEnv(acc_max=, e_max=<純量或 6 個值>, release_fix=)`（子類別通用，預設關閉、逐位元不變）——關節速度指令整個向量等比縮放使 |Δu_j| ≤ acc_max_j Δt，步內等加速度＋加速度前饋，步末設定點夾在 [q, q + q̇Δt] 外擴 e_max（若相對步初位置夾限，穩態速度會被限制在 e_max/Δt）；`drivetrain.TRAIN_KW`＝轉子＋手指限速＋指令限制＋鬆爪修正，**之後 RL 取放訓練與評估一律用它**。
  結果：從頭訓練 place 112 000 步不如舊環境（段末 0.145 vs 0.487，多半到位後不鬆爪）→ 不建議從頭訓練；舊環境訓練的策略直接移植即 0 超限、力矩不飽和，產能對腳本 T207 最佳 1.04 [0.88, 1.23]、T602 最新三種子 0.49／1.31／1.57（引用時須附逐種子，不可只引平均 1.12）；pick／randplace 未重新評估。
  評估 `scripts/f011b_report.py`（`--limits`／`--train`／`--eval`／`--extra`／`--analyse`，快取 data/f011b_runs/，舊 checkpoint 自動由 git 歷史取回）、`f011b_media.py`、`f011b_write_md.py`（文字在 `f011b_text.py`，需 `PYTHONPATH=.:scripts`）；模型 `models/f011b/`（ckpt 含 critic，可接續）。新環境每步約 19–20 ms（2.10 GHz、3 行程），112 000 步一段要 44–46 分鐘，超過 40 分鐘上限；之後在此環境規劃訓練時，段長取約 96 000 步。
  F011c（2026-12-31）：T602 的 place checkpoint 在 `TRAIN_KW` 接續一段（`scripts/f011c_segment.py --train/--eval/--analyse`、`f011c_media.py`、`f011c_write_md.py`；模型 `models/f011c/`，紀錄 `init_from` 記起點 SHA-256）→ 判準 D2 不成立，**T602 不再訓練、只做收尾**。換環境接續的做法：複製 checkpoint、紀錄的 cfg 換成新環境、curve／best 清空（`start_files`），不接舊環境的轉移。續訓後先降 0.2 再升，≥ 60 000 步才恢復；**部署或引用時用評估集挑選的 `_best.pt`，不要用段末**；引用產能（1.20／2.08／1.64 倍）須同時附成功率與失敗處理時間 12 s 的條件（`handling_limit`）。
  T110 `RRTStar` 修正：解的成本已等於最近目標的直線距離時停止迭代（原本 Informed 取樣從空清單取亂數而拋 ValueError；其他情況逐位元不變）。等待行程結束的迴圈勿用 `pgrep -f <腳本名>`（會比對到迴圈自己）。
  F012（2026-12-29）：`tau_clip`（× 額定 τ_max；`GraspScene`／`SortConfig`／`TendConfig`／`CellConfig`／`ShiftConfig`，預設 None＝不夾限，未飽和時逐位元不變）——夾限的是馬達力矩指令，需求留在 `scene.tau_need`（`CellSpeedMeter` 讀它）；
  工作站用 `rotor=1.0` 時建議一併設 `tau_clip=1.0`。停止有兩種：F002 預觸（設定點前方 q̇/ω_n）與 `lost`／升級急停（設定點＝目前姿態，需求為兩倍，夾限後搬運中行程 2.6 倍且會退回）；`stop_1dof`（單軸模型，與模擬差 < 1 %）、`stop_trial`（受控試驗台）。
  `contactfix.ReleaseProbe`：只讀鬆爪普查（Δψ、反向舊點、物件三維位移；黏住的物件會被往上提，只看水平位移會漏掉）。量持物傾斜要用「物件相對夾爪」：T110 的 RRT* 路徑不限制工具朝下，工具本身可傾斜超過 90°。
  評估 `scripts/f012_report.py`（`--sort`／`--stop`／`--cells`／`--rl`／`--trace`／`--analyse`，快取 `F012_CACHE`）、`f012_media.py`、`f012_write_md.py`（文字在 `f012_text.py`）。圓柱在搬運中於手中擺動（T111 即有，2–3 件/千次）原因未查明。
* `sixaxis/learndetect.py`：T605 學習式失敗偵測器——`SignalTap(mon)` 掛在 `FailureMonitor.tap`（只讀，逐位元不影響回合）記錄 100 Hz 訊號 `SIG` 與 20 Hz 彙整 `FRAME`／門檻法統計量 `THR`（> 1 ⇔ T208b 在該控制步報警）；
  事件計分 `Scores`/`outcomes`（嚴格時序：早於真值超過 ε 算誤報，分母為全部回合；`strict=False` 為 T208b 的回合層定義）、`match_threshold`（誤報預算下的最低門檻）、`pauc`、`boot_diff`（以情境種子為群集）；模型 `LR`/`GBT`/`CNN`、`OnlineDetector`（與離線逐步相同）；
  課程資料集 `data/T605_detector_dataset.npz`（`write_dataset`/`read_dataset`，T703 用）；評估 `scripts/t605_report.py`（`--collect train|test|shift`／`--cv`／`--test`／`--explore`／`--export`，快取 data/t605_runs/，4 核合計約 1.5 小時）、`t605_media.py`、`t605_write_md.py`（文字在 `t605_text.py`）。需 scikit-learn。不改寫 robots/，可平行。
  T605（2026-12-30）：滑落命中率 54.5 % → 89.2 %（同感測器、訓練分布內），但沒看過的故障與 F011a 修正後的模型上失效（誤報率 80.8 %）→ **線上偵測維持 T208b／T208c 門檻法**；引用「學習式較好」時必須同時引用泛化結果。
  T208b 平台的障礙物條件與「同一行程連續執行的分塊」有關（障礙物在重設後才建立）：要逐回合重現 T208b 的 2400 回合須用 50 個種子一塊。
* `tests/`、`scripts/`（報告/動畫產生）、`docs/`（ROADMAP、PROGRESS、test-reports、media、site）
* T401 測試分層（`tests/conftest.py`、README）：`-m fast`（≈ 3.6 分）／`-m slow`（≈ 20 分）／`-m model`（≈ 3.4 分）互斥；未標記者自動 fast；
  新測試在參考執行中 ≥ 3 s 標 `@pytest.mark.slow`，讀 `models/*.zip` 必須標 `@pytest.mark.model`（稽核 hook 會讓非 model 層讀模型檔在 teardown 報錯）；
  `scripts/t401_tiers.py --propose <junit.xml>` 檢查分層、`--regress` 記錄新 numpy 版本的 model 層快照。推送前仍須 `python3 -m pytest` 全過。`tests/test_budget.py` 等會用 `git show` 讀舊 commit，淺層 clone 要先 `git fetch --unshallow origin main`

## 每次執行流程
0. **取得 repo 寫入權（務必最先做）**：用 ToolSearch 載入 `select:mcp__claude-code-remote__add_repo`，
   呼叫 `add_repo(owner=dofliu, repo=6axisRobot, access=push)`（即使 repo 已可讀/已 clone 也要呼叫，否則 push 會 403）。
   依回傳的路徑使用 clone（不要重複 clone）。只有載入並呼叫後仍失敗才停止，並回報完整錯誤、ToolSearch 查詢與 Dof 該做的事；
   不得改推其他 repo/分支。
   然後 `git fetch origin && git checkout main && git reset --hard origin/main`。已授權直接 commit/push 到 `main`（不開 PR）。
1. 閱讀本檔、`docs/ROADMAP.md`、`docs/PROGRESS.md` 最新一筆。
2. 選工作：優先接續 `[~]`，否則第一個相依皆完成的 `[ ]`；太大就拆子項，只做第一個。
3. 實作並寫測試：`ruff check .` 與 `python3 -m pytest` 全過才可推送。
4. 產生畫面動作：PyBullet 離屏多視角渲染 → `docs/media/<日期>_<TaskID>.gif`（≲8MB）與 `.mp4`，另存關鍵畫面 PNG、
   關節角/速度/力矩/誤差曲線（matplotlib）。
5. 測試報告 `docs/test-reports/<YYYY-MM-DD>_<TaskID>.md`（繁體中文：目的、模型與參數、可重現指令、指令序列、
   量化結果表、圖表與動畫、問題與限制、結論），更新 `docs/test-reports/INDEX.md`。數字須來自實際執行（可參考
   `scripts/t002_report.py` + `scripts/t002_write_md.py` 的「JSON → 報告」做法）。
6. 更新 ROADMAP 狀態（`[ ]`/`[~]`/`[x]`/`[!]`）與 `docs/PROGRESS.md`（日期、TaskID、內容、測試結果、下一步）。
7. commit（訊息 `T0xx: ...`）→ `git push origin main`（網路失敗 2s/4s/8s/16s 退避重試；403 回到第 0 步補 add_repo）。
8. 結束回報（繁體中文）：工作編號與標題、測試結果與關鍵數值、報告與動畫的 GitHub 連結
   （https://github.com/dofliu/6axisRobot/blob/main/...）、commit SHA、下次預計工作；之後呼叫 `/cloud-chat-log`，
   傳送「雲端記錄: TEAM DofLab」。Roadmap 全部完成則回報並停止。

## 硬性規則
* 一次只完成一項；絕不推送測試失敗的程式碼。無法完成時標 `[!]`，在 PROGRESS.md 記錄原因與嘗試，只推文件。
* 物理與數學模型須有依據（公式來源寫在 docs/ 或程式註解）；數值結果須來自實際執行，不得捏造。
* 不刪除既有測試報告與動畫。
* RL 訓練單次執行上限約 40 分鐘；未完成存 checkpoint 到 `models/`（單檔 < 50MB，必要時只存最佳）並下次接續。

## Phase 6–9 規則（2026-12-18 新增）
* **選工作**：仍依第 2 步（`[~]` → Fxxx → 由上而下第一個相依皆完成的 `[ ]`）；ROADMAP 的項目順序就是執行順序。
* **文獻項目（Phase 6）**：每筆文獻都要用 WebSearch／DOI（doi.org、Crossref、出版社或 arXiv 頁面）查核確實存在、
  且作者／標題／年份／出處一致；查不到或不一致就不列入，不得憑記憶補寫書目或 DOI。輸出 `docs/literature/<TaskID>_*.md`
  並併入 `docs/literature/refs.bib`（BibTeX，每筆附查核來源 URL 於 `note` 欄）；測試報告列查核統計（查詢數、通過、剔除與原因）。
  `tests/test_literature.py` 檢查 bib 格式、鍵唯一、md 引用的鍵都在 bib 中。文獻項目免動畫，以表格／圖代替。
* **實驗項目（Phase 7）**：規則同 Phase 2–4（實際執行、≥ 3 種子、固定 200 測試情境、Wilson 區間、報告＋動畫＋JSON）。
* **課程項目（Phase 8）**：`docs/course/unitNN_<slug>/` 內含 `lecture.md`、`worksheet.md`＋`worksheet.pdf`（可列印學習單，
  PDF 由 HTML 以 Chromium 列印產生）、`notebook.ipynb`（學生版，CPU ≤ 15 分鐘、固定種子）、`solution.ipynb`＋`answers.md`（教師版）、
  `rubric.md`；`tests/test_course_unitNN.py` 實際執行教師版 notebook 並檢查答案（≥ 3 s 標 slow）。資料只取自本專案模組或報告 JSON。
  每單元的測試報告說明學習目標、預估時數、notebook 執行時間與關鍵輸出；可用既有動畫或新圖代替新動畫。
* **論文項目（Phase 9）**：`docs/papers/<P1|P2|P3>/` 放 Markdown 與 LaTeX 原始檔；數值須通過 `sixaxis/finalreport.py` 的溯源檢查，
  參考文獻只取自 `docs/literature/refs.bib`；依目標期刊規定揭露 AI 協助；附自我審查清單。
* **需要外部資源的項目**（實機、LLM API 金鑰等）：先完成雲端可完成的部分（介面、協定、合成資料測試），需要 Dof 的部分標 `[!]`
  並在 PROGRESS 與結束回報置頂說明，不阻擋後續項目。
* **完成後的連動更新**：`docs/site/catalog.json` 加條目並重新產生網站（T402 規則）；`tests/test_finalreport.py` 要求每個已完成葉項目
  出現在 `docs/FINAL_REPORT.md` 並連到其報告，因此在總報告「第 10 章 第二期延伸工作」（第一個完成的第二期項目負責建立此章）補一段，
  再執行 `PYTHONPATH=. python3 scripts/t404_final.py`。
