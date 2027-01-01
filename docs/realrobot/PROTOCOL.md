# 實機驗證協定（T609）

版本 T609-1.0｜2027-01-01｜狀態：**尚未在實機執行**，目前只有以合成資料驗證過的分析程式。

本協定回答一個問題：本專案在模擬中得到的結論，有哪些可以搬到真實手臂上？
做法是在同一組條件下量測 12 個指標，每個指標事先訂好模擬預期值與容許帶，量完後由程式判定「一致」「不同」或「無法判定」。

- 分析程式與合成資料驗證：[T609 測試報告](../test-reports/2027-01-01_T609.md)
- 現場工具：`scripts/t609_session.py`；資料格式與估計式：`sixaxis/realrobot.py`
- 預期值：[data/expected.json](data/expected.json)；外部規格與法規的原文：[data/sources.json](data/sources.json)

## 1. 要驗證什麼

| 組別 | 量測 | 對應的模擬結論 |
|---|---|---|
| E1 | 位姿重複精度、DH 模型的絕對精度 | 正運動學模型（[T002](../test-reports/2026-11-01_T002.md)）能否直接用在實機 |
| E2 | 伺服延遲與頻寬 | 實機落在模擬失效邊界（[T303](../test-reports/2026-12-07_T303.md)）的哪一側 |
| E3 | 摩擦係數、夾持力校正、夾持力轉折 | Coulomb 夾持下限 F = mg/(2μ)（[T005](../test-reports/2026-11-03_T005.md)、[T601b1](../test-reports/2026-12-20_T601b1.md)） |
| E4 | 取放成功率、放置誤差 | 取放精度（[T102](../test-reports/2026-11-10_T102.md)） |
| E5 | 移動時間、取放週期 | 相加式週期模型（[T112](../test-reports/2026-11-21_T112.md)） |
| E6 | 閉合方向偏移邊界、延遲失效邊界 | 失效邊界（[T102](../test-reports/2026-11-10_T102.md)、[T303](../test-reports/2026-12-07_T303.md)） |

這是失效邊界的子集。負載質量與連桿質量失配沒有列入：故意讓控制器的負載設定與實際不符，會影響協作手臂的碰撞偵測。

## 2. 設備

| 項目 | 需求 | 用在 |
|---|---|---|
| 手臂 | UR5 或 UR5e（其他 UR 機型要先在 `realrobot.ROBOTS` 加 DH 與規格） | 全部 |
| 夾爪 | 兩指平行夾爪，可設定力量；2F-85 的夾持力為 20–235 N | E3、E4、E6 |
| 位置量測（重複精度） | 三軸千分表或雷射追蹤儀。總不確定度要 ≤ 重複精度規格的 25 %：UR5 ≤ 0.025 mm、UR5e ≤ 0.0075 mm | E1R、E1U |
| 位置量測（絕對精度） | 雷射追蹤儀、光學追蹤或三次元量床，不確定度 ≤ 0.1 mm | E1A |
| 力量計 | 量程 ≥ 100 N，夾在兩指之間 | E3C |
| 傾斜台＋角度計 | 0–45°，解析度 0.1° | E3M |
| 工件 | 鋼塊 50×50×100 mm（約 2.0 kg）、50 mm 方塊（約 0.2 kg）、50 mm **泡棉**方塊（E6Y 用） | E3、E4、E6 |
| 取料治具 | 讓方塊每次放回同一位置的定位角 | E4、E6 |
| 電腦 | 可連到控制器，執行 UR 官方 RTDE 用戶端 | E1A、E2、E5 |

沒有追蹤儀時可以只做 E2–E6 與 E1R：E1A 各列填 `reason = equipment`，該指標會列為「未執行」，不影響其他指標。

## 3. 安全

**這一節的每一項都完成前不要上電執行。** `manifest.json` 的 `safety` 欄沒有全部填 `true`，分析程式會拒絕這份資料。

法規依據為《工業用機器人危害預防標準》（條文見 [sources.json](data/sources.json)，執行前請以全國法規資料庫的現行版本為準）：

1. **風險評估**（`risk_assessment_done`）：列出本協定每一組的危害與對策，由實驗室負責人簽核。
2. **緊急停止**（`emergency_stop_tested`）：當天第一次上電時實際按一次。第 4 條要求機器人具有可立即停止的緊急停止裝置。
3. **圍柵或協同作業評估**（`safeguard_or_collab_report`）：第 21 條要求在可動範圍外設圍柵或護圍；以協同作業方式不設圍柵時，要先完成安全評估報告。
4. **限速**（`speed_limit_set`）：在控制器的安全設定中把 TCP 速度上限設為 250 mm/s、關節速度上限設為 60 deg/s。計畫內的命令較低：`movel` 200 mm/s、`movej` 的 TCP 速度由程式檢查不超過上限。
5. **負載與 TCP**（`payload_and_tcp_set`）：夾爪質量、重心與 TCP 偏移要與 manifest 相同；E3F 夾著鋼塊時切換負載設定。
6. **淨空**（`workspace_clear`）：工作台上只留該組需要的東西。計畫的碰撞檢查只包含工作台與手臂自身。
7. **監視人員**（`observer_present`）：第 23 條要求在可動範圍外設監視人員；由第二個人站在急停旁。

| 危害 | 哪一組 | 對策 |
|---|---|---|
| 2 kg 鋼塊掉落 | E3F | 只抬 50 mm、四周鋪泡棉、手腳不靠近下方；穿安全鞋 |
| 指尖壓到工件 | E6Y | 用泡棉方塊；下降速度 50 mm/s；設定接觸力停止 |
| 伺服命令不連續造成急動 | E2、E6D | 命令由目前關節角開始、1 s 漸增；先以一半振幅試跑；`servoj` 先用較低的 gain 與較長的 lookahead_time |
| 閉迴路延遲造成振盪 | E6D | 正式試驗前先由 0 ms 逐級往上各試一次（不計入），確認不會振盪；位置誤差 > 50 mm 或出現振盪就停，該水準以上不做 |
| 手指夾傷 | E3C | 力量計用夾具固定，手不拿著力量計 |

**立即停止整個實驗的條件**：未預期的保護停止同一天發生 2 次、任何人員接觸、異音或異味、工件或夾爪受損。

第一次執行每一組時，先在教導模式以低速走一次全部路徑，再以計畫速度執行。

## 4. 座標、單位與檔案

- 長度欄位一律 mm（`*_mm`），關節角 rad，力 N，時間 s，E3M 的角度為度。單位填錯會被程式擋下來，不會自動換算。
- 基座座標採控制器的 Base 座標；本專案的 DH 模型在同一座標下計算。
- E1A 的外部量測座標系不需要對準基座：分析時以剛體配準處理，所以**看不到**整體平移與旋轉誤差。

一次實驗是一個資料夾：

| 檔案 | 內容 |
|---|---|
| `manifest.json` | 機型、夾爪、儀器不確定度、伺服設定、安全確認、計畫雜湊 |
| `plan.csv` | 553 次試驗，順序已隨機化並鎖定；**不可修改** |
| `trials.csv` | 每次試驗一列，由操作員填寫 |
| `rtde_recipe.xml` | 給 UR 官方 `record.py --config` 用的欄位清單 |
| `logs/<trial_id>.csv` | RTDE 紀錄（`record.py` 的原始輸出，可壓成 `.csv.gz`） |

`trials.csv` 的欄位：`done`（1＝已執行）、`x_mm`／`y_mm`／`z_mm`、`value`、`success`（0／1）、`log`、`exclude`（1＝剔除）、`reason`、`note`。

| 組別 | 要填的欄位 |
|---|---|
| E1R、E1U、E1A | x、y、z ＝量測位置；E1A 另填 `log`（靜止 0.4 s 以上） |
| E2 | `log`（含命令角） |
| E3M | value ＝開始滑動的角度 [deg] |
| E3C | value ＝力量計讀數 [N] |
| E3F | value ＝實際下的命令力 [N]；success ＝夾住 |
| E4 | x、y ＝放置誤差；value ＝週期 [s]；success |
| E5 | `log`（含動作標記） |
| E5G | value ＝夾持指令時間＋釋放指令時間 [s] |
| E6Y、E6D | success |

**剔除規則**：只能用下列原因，不能因為結果不好而剔除——`measurement_error`（量測失誤）、`operator_error`（操作失誤）、`wrong_setup`（設定錯誤）、`protective_stop_unrelated`（與試驗無關的保護停止）、`log_lost`（紀錄遺失）。
未執行的列也要保留，`reason` 填 `gate_failed`、`safety_stop`、`equipment` 或 `time`。某一組剔除超過 10 % 時報告會提出警告。

## 5. 步驟

### 5.0 準備
```bash
PYTHONPATH=. python3 scripts/t609_session.py new sessions/2027-xx-xx --robot ur5e --opening 85 --width 50 --mass 2.0 --mu 0.3
```
- `--opening`、`--width`、`--mass` 填現場實測值；`--mu` 只用來決定計畫，粗估即可。
- 命令會產生計畫並證明 E1、E2、E5 的每一段移動不會碰到工作台或自身。
- 手臂暖機 30 分鐘以上再開始 E1。

執行順序就是 `plan.csv` 的 `order`：E2 → E1 → E5 → E3 → E4 → E6。每做完一組就執行一次檢查：
```bash
PYTHONPATH=. python3 scripts/t609_session.py check sessions/2027-xx-xx --only E2
```

### 5.1 E2 伺服鑑別（10 次）
1. 手臂移到 `detail` 的 `q0`。
2. 以 `servoj` 對指定關節送多正弦命令（8 個頻率、0.2–8 Hz），其他關節不動，持續 25 s。位移用 `realrobot.e2_command(t)` 計算：由 0 開始、前 1 s 漸增，最大約 0.08 rad。
3. 送出的命令角同時寫入 RTDE 輸入暫存器 `input_double_register_24` 到 `_29`，才能和實際角在同一筆封包內比較。
4. 在 manifest 記錄 `gain` 與 `lookahead_time`。這兩個設定直接改變結果，之後的 E6D 必須用同一組。
5. 執行 `t609_session.py gate`，結果決定是否做 E6D。

### 5.2 E1 精度（240 次）
1. **E1U**：手臂停在 P1 不動，連續讀 30 次，得到儀器本身的散布。
2. **E1R**：P1→P5 為一個循環，共 30 個循環，每個位姿從同一方向接近、停穩後讀值。單一千分表一次只能量一個位姿時，改成每個位姿各跑 30 個循環並在 `note` 註明。
3. **E1A**：20 個位姿各到 3 次（順序隨機），同時記錄外部座標與 RTDE。
4. 五個位姿的工具傾角與偏航不同，這是刻意的：ISO 9283 要求位姿之間所有關節都要運動，工具保持朝下時第 5 軸不會動。

### 5.3 E5 移動時間（58 次）
1. 以 `movej(q, a, v)` 執行 `detail` 的起點與終點，速度與加速度照表。
2. 機器人程式在動作指令前 `write_output_integer_register(24, 1)`、返回後寫 0；紀錄前後各多留 0.1 s。
3. **E5G**：夾持指令與釋放指令各計時一次，相加填入 value。夾持的到位等待時間要與 E4 相同。

### 5.4 E3 夾持力（65 次）
1. **E3M**：鋼塊放在貼有指墊材料的傾斜台上，慢慢抬高，記下開始滑動的角度。每次換一個接觸位置。
2. **E3C**：力量計夾在兩指間，依表下命令力並讀值。閉合速度要與 E3F 相同，因為夾持力受速度影響。
3. 執行 `t609_session.py force`，得到每個比例要下的命令力。夾持力水準用現場量到的 μ 與力增益換算，不在出發前固定：夾爪實際出力偏低時，固定的水準會全部失敗，量不到轉折點。
4. **E3F**：夾在鋼塊中心上方 20 mm，確認頂面沒有碰到夾爪掌體。直接以目標力閉合 → 1.5 s 抬升 50 mm → 保持 3 s。滑移 < 10 mm 記為成功。
   不要先用大力夾住再降低力：2F-85 有自鎖機構，降低設定值不會減少夾持力（[T005](../test-reports/2026-11-03_T005.md) 在模擬中用的是先夾緊再放鬆，實機不能照做）。

### 5.5 E4 取放（40 次）
1. 方塊放進取料治具，執行 6 段移動與一次夾放，速度固定。
2. 量放置位置相對目標的 x、y 誤差與整個週期時間。
3. 方塊平放且誤差 ≤ 5 mm 記為成功。

### 5.6 E6 失效邊界（140 次）
1. **E6Y**：取料點沿夾爪閉合方向偏移指定距離，夾起並抬升 50 mm 為成功。下降途中指尖壓到工件就停止，記為失敗。**用泡棉方塊。**
2. **E6D**（選做，E2 過關才做）：以外部電腦 20 Hz 閉迴路執行取放腳本，外加指定的命令延遲。工作台與 E4 相同，成功為方塊在目標 20 mm 內且已放開。

## 6. 樣本數與時間

<!-- auto:samples -->
| 組別 | 內容 | 次數 | 每次（估計） | 小計 |
|---|---|---|---|---|
| E2 | 多正弦，2 個關節各 5 次 | 10 | 1 分 | 10 分 |
| E1U | 靜止讀值 | 30 | 0.2 分 | 6 分 |
| E1R | 5 個位姿 × 30 循環 | 150 | 0.25 分 | 38 分 |
| E1A | 20 個位姿 × 3 次 | 60 | 1 分 | 60 分 |
| E5 | 8 段移動 × 3 種速度 × 2 次 | 48 | 0.5 分 | 24 分 |
| E5G | 夾持＋釋放計時 | 10 | 0.5 分 | 5 分 |
| E3M | 斜面摩擦 | 10 | 1.5 分 | 15 分 |
| E3C | 5 個力 × 3 次 | 15 | 1 分 | 15 分 |
| E3F | 8 個比例 × 5 次 | 40 | 1.5 分 | 60 分 |
| E4 | 4 個放置點 × 10 次 | 40 | 1.5 分 | 60 分 |
| E6Y | 兩側各 7 個偏移 × 5 次 | 70 | 1 分 | 70 分 |
| E6D | 7 個延遲 × 10 次（選做） | 70 | 1 分 | 70 分 |
| **合計** | | **553** | | **7.2 小時**（不含架設、暖機與校正） |
<!-- /auto -->

- 樣本數來自檢定力計算（[T609 報告](../test-reports/2027-01-01_T609.md)第 5 節），不是慣例。例如取放 24 次即使全部成功，成功率的 95 % 區間下界也只有 0.86，不足以判定 ≥ 0.9，所以訂 40 次。
- 每次試驗的時間是規劃用的估計，沒有實測依據；第一天結束後應以實際速度重排。

## 7. 預期值與判定

規則：95 % 區間完全落在容許帶內判「一致」，完全落在外面判「不同」，其他為「無法判定」。
「沒有顯著差異」不等於一致，所以資料太少時結果會是「無法判定」，不會是「一致」。

<!-- auto:expected -->
| 指標 | 模擬預期 | 容許帶 | 容許帶的理由 | 預期值來源 |
|---|---|---|---|---|
| 位姿重複精度 RP [mm] | 規格 UR5 0.1、UR5e 0.03 | 0 到規格值 | 模擬沒有重複誤差；容許帶上限為原廠規格（依機型代入） | 附錄 A |
| DH 模型絕對精度（配準後 RMS）[mm] | 0 | 0 到 1 | T102 取點 x 向偏差 4 mm 失敗、2 mm 仍成功；運動學誤差留一半裕度 | [T102](../test-reports/2026-11-10_T102.md) |
| 伺服純延遲 T_d [ms] | 0 | 0 到 53 | RL（DR 訓練）成功率降到標稱 90 % 的延遲為 53.3 ms；超過則模擬成功率不能直接引用 | [T303](../test-reports/2026-12-07_T303.md) |
| 伺服頻寬 ω_n [rad/s] | 25 | ≥ 7.72 | RL（DR 訓練）成功率降到標稱 90 % 的頻寬為 7.72 rad/s；腳本為 4.9 rad/s | [T303](../test-reports/2026-12-07_T303.md) |
| 夾持力增益（實際／命令） | 1 | 0.9 到 1.1 | 模擬的夾持力等於命令值；差 10 % 時，T005 建議的 1.5 倍安全係數仍有 1.35 倍 | [T609](../test-reports/2027-01-01_T609.md) |
| 夾持轉折／Coulomb 下限 κ | 1.015 | 0.8 到 1.25 | Coulomb 下限為 1；本項模擬與 T601b1 的兩個引擎都在 1.00–1.20 | [T609](../test-reports/2027-01-01_T609.md) |
| 取放成功率 | 1 | 0.9 到 1 | 模擬 40/40；下限 0.9 需至少 35 次全成功才能判定 | [T609](../test-reports/2027-01-01_T609.md) |
| 放置誤差平均 [mm] | 0.44 | 0 到 0.94 | 模擬值加 0.5 mm：教點與座標系配準的合理誤差 | [T609](../test-reports/2027-01-01_T609.md) |
| 移動時間尺度 β | 1 | 0.98 到 1.02 | 梯形速度模型 T = d/v + v/a；±2 % 仍可看出 10 % 的限速或速度滑桿設錯 | [T609](../test-reports/2027-01-01_T609.md) |
| 取放週期預測誤差 [%] | 0 | -3 到 3 | 相加式週期模型在模擬的樣本外誤差 ≤ 0.33 %；實機放寬到 3 % | [T112](../test-reports/2026-11-21_T112.md) |
| 閉合方向容許偏移（半寬）[mm] | (開口 − 工件寬)/2 | ±1 | 幾何值 (開口 − 工件寬)/2；容許 ±1 mm（指尖圓角、量測誤差） | [T609](../test-reports/2027-01-01_T609.md) |
| 取放腳本的延遲失效邊界 [ms] | 162 | 132 到 192 | 模擬 50 % 失效點 162 ms；±30 ms 仍可與 RL 的 96 ms 區分 | [T303](../test-reports/2026-12-07_T303.md) |
<!-- /auto -->

伺服兩項的模擬值是 RL 環境的設定（無延遲、25 rad/s），實機不需要等於它，只要不超過模擬中成功率開始下降的位置。

結果的用法：

| 結果 | 可以做 | 不可以做 |
|---|---|---|
| 一致 | 引用對應的模擬結論，並註明容許帶 | 推廣到沒量過的負載、速度或工件 |
| 不同 | 以量測值更新模擬參數後重跑對應的報告 | 引用原本的模擬數值當作實機表現 |
| 無法判定 | 依報告的區間寬度增加次數 | 當成一致 |

## 8. 關卡與順序

- **E2 → E6D**：延遲或頻寬判「不同」時不做 E6D。此時閉迴路的失效邊界已經在模擬範圍之外，繼續做有振盪風險。
- **E3M、E3C → E3F**：沒有前兩組就無法決定命令力。
- **安全 → 全部**：第 3 節任一項未完成就不開始。

## 9. 分析

```bash
PYTHONPATH=. python3 scripts/t609_session.py check   sessions/2027-xx-xx
PYTHONPATH=. python3 scripts/t609_session.py analyse sessions/2027-xx-xx --out docs/realrobot/results/2027-xx-xx
```
輸出 `report.md`、`analysis.json`、`summary.png`。檢查有任何錯誤時不會產生部分結果，避免先看到部分數字再決定怎麼處理其他資料。

## 10. 已知限制

- 程式能擋下格式、單位、缺漏與計畫被修改，但**擋不住看起來合理的錯誤**。已確認測不出來的有：成功／失敗填反一次、E4 的 x 與 y 對調、TCP 偏移差 5 mm。E4 與 E6 請由第二個人核對。
- 伺服頻寬高於約 150 rad/s 時，8 Hz 以內的激勵無法準確估計數值，只能確定它高於下限。
- E6D 用的是模擬環境的取放腳本，實機需要另寫外部控制程式；這部分沒有在任何硬體或 URSim 上測過。
- 夾爪模型的開口是 80 mm。2F-85 為 85 mm，偏移邊界以幾何式 (開口 − 工件寬)/2 換算，沒有在 85 mm 下模擬過。
- ISO 9283 的內容依 1990 版公開試閱頁與引用它的論文整理。較新的版本是 1998 版（ISO 網站拒絕自動查詢，是否仍為現行版請自行確認），正式報告重複精度前請以標準全文核對。

## 11. 需要 Dof 決定

1. 使用哪一台手臂與夾爪，以及可用時段。
2. 有沒有雷射追蹤儀或同級設備（決定 E1A 做不做）、千分表的不確定度能不能到 0.0075 mm（UR5e）。
3. 以圍柵方式還是協同作業方式執行；後者要先完成安全評估報告。
4. E6D 是否執行（需要另外開發外部控制程式）。

## 附錄 A　外部事實的來源

<!-- auto:sources -->
引文為原文逐字（忽略空白），由下載的原始檔比對；查證日期 2027-01-01。

| 用途 | 來源 | 引文 |
|---|---|---|
| UR5 重複精度規格 | [UR5 技術規格（原廠 PDF）](https://www.universal-robots.com/media/1801303/eng_199901_ur5_tech_spec_web_a4.pdf) | ±0.1 mm / ±0.0039 in (4 mils) |
| UR5e 重複精度規格 | [UR5e 技術規格（原廠 PDF）](https://a.storyblok.com/f/169662/x/b160692353/ur5e_techsheet_en.pdf) | Pose repeatability per ISO 9283 ± 0.03 mm |
| UR5e 的 DH 參數與質量 | [UR DH 參數（原廠文章）](https://www.universal-robots.com/articles/ur/application-installation/dh-parameters-for-calculations-of-kinematics-and-dynamics/) | UR5e/UR7e Kinematics a [m] d [m] alpha [rad] Dynamics Mass [kg] Center of Mass [m] Inertia Matrix Joint 1 0 0.1625 π/2 |
| 紀錄頻率 | [RTDE Guide（原廠文件）](https://docs.universal-robots.com/tutorials/communication-protocol-tutorials/rtde-guide.html) | The RTDE can generate output messages at a frequency as high as the real-time control loop frequency (500 Hz on e-Series and ur-Series robots). |
| 掉包是正常現象，分析必須能處理 | [RTDE Guide（原廠文件）](https://docs.universal-robots.com/tutorials/communication-protocol-tutorials/rtde-guide.html) | if the controller lacks computational resources, it will skip some output packages |
| actual_TCP_pose 的定義 | [RTDE Guide（原廠文件）](https://docs.universal-robots.com/tutorials/communication-protocol-tutorials/rtde-guide.html) | Actual Cartesian coordinates of the tool: (x,y,z,rx,ry,rz) where rx, ry and rz is a rotation vector representation of the tool orientation |
| 標記與命令角使用 24 號以後的暫存器 | [RTDE Guide（原廠文件）](https://docs.universal-robots.com/tutorials/communication-protocol-tutorials/rtde-guide.html) | 48 general purpose integer registers (X: [0-23] reserved for Fieldbus/PLC, [24-47] for external RTDE clients) |
| 紀錄檔格式：空白分隔、向量展開成 name_0… | [RTDE_Python_Client_Library csv_writer.py](https://raw.githubusercontent.com/UniversalRobots/RTDE_Python_Client_Library/main/rtde/csv_writer.py) | def __init__(self, csvfile, names, types, delimiter=" "): |
| 週期模型用梯形速度 | [Script Directory e-Series（SW 5.26）](https://www.universal-robots.com/manuals/EN/PDF/SW5_26/scriptmanualG5/script_directory_Poly5.pdf) | The speed and acceleration parameters control the trapezoid speed profile of the move. |
| movej 的速度指導引軸 | [Script Directory e-Series（SW 5.26）](https://www.universal-robots.com/manuals/EN/PDF/SW5_26/scriptmanualG5/script_directory_Poly5.pdf) | v: joint speed of leading axis [rad/s] |
| E2 記錄 gain 與 lookahead_time，並由保守值開始 | [Script Directory e-Series（SW 5.26）](https://www.universal-robots.com/manuals/EN/PDF/SW5_26/scriptmanualG5/script_directory_Poly5.pdf) | A high gain or a short lookahead time may cause instability and vibrations. |
| 2F-85 夾持力範圍 | [Robotiq Adaptive Grippers 產品資料](https://blog.robotiq.com/hubfs/Product-sheets/Adaptive%20Grippers/Product-sheet-Adaptive-Grippers-EN.pdf) | Grip force (adjustable) 20 to 235 N |
| 夾住後降低力設定不會減少夾持力，E3F 改為直接以目標力閉合 | [Robotiq 2F-85/2F-140 手冊](https://blog.robotiq.com/hubfs/support-files/2F-85_2F-140_General_PDF_20210623.pdf) | The Gripper is self-locking. |
| 摩擦係數要實測（E3M） | [Robotiq 2F-85/2F-140 手冊](https://blog.robotiq.com/hubfs/support-files/2F-85_2F-140_General_PDF_20210623.pdf) | The biggest factor in such calculations will always be the friction coefficient, we recommend testing the coefficient. |
| 量測總不確定度 ≤ 受測特性的 25 %（6.5 節；試閱頁掃描文字把 shall 辨識成 sha） | [ISO 9283:1990 公開試閱頁（另有較新的 1998 版，實驗前請以正式文件核對）](https://cdn.standards.iteh.ai/samples/16937/a90ecd3949ee4de7b15f9624bc09cc42/ISO-9283-1990.pdf) | uncertainty of measurement sha not exceed 25 % |
| 位姿間所有關節都要運動（6.8.5 節） | [ISO 9283:1990 公開試閱頁](https://cdn.standards.iteh.ai/samples/16937/a90ecd3949ee4de7b15f9624bc09cc42/ISO-9283-1990.pdf) | All joints shall be exercised |
| 至少 30 次循環 | [MATEC Web of Conferences 244, 01015 (2018)](https://kavs.uniza.sk/images/PDF/Measurement_of_industrial_robot_pose_repeatability_1.pdf) | The measurement process itself consists of at least thirty cycles during which |
| RP＝距離平均＋3 倍標準差 | [arXiv:2502.16908（ISO 9283 應用例）](https://arxiv.org/pdf/2502.16908) | average (µ) and the standard deviation (σ) of the distances |
| 緊急停止 | [工業用機器人危害預防標準（全國法規資料庫）](https://law.moj.gov.tw/LawClass/LawAll.aspx?pcode=N0060025) | 雇主設置之機器人，應具有發生異常時可立即停止動作並維持安全之緊急停止裝置。 |
| 圍柵或協同作業安全評估報告（第 21 條） | [工業用機器人危害預防標準（全國法規資料庫）](https://law.moj.gov.tw/LawClass/LawAll.aspx?pcode=N0060025) | 雇主使用協同作業之機器人時，應符合國家標準 CNS14490 系列、國際標準ISO10218系列或與其同等標準之規定，並就下列事項實施評估，製作安全評估報告留存後，得不受前項規定之限制： |
| 監視人員（第 23 條） | [工業用機器人危害預防標準（全國法規資料庫）](https://law.moj.gov.tw/LawClass/LawAll.aspx?pcode=N0060025) | 雇主對運轉中之機器人，應於可動範圍外可泛視機器人動作之位置設置監視人員，並禁止工作者任意進入機器人可動範圍內。 |
| 教導速度要寫進作業標準（第 24 條） | [工業用機器人危害預防標準（全國法規資料庫）](https://law.moj.gov.tw/LawClass/LawAll.aspx?pcode=N0060025) | 實施教導相關作業時，該作業中操作機之速度。 |
<!-- /auto -->
