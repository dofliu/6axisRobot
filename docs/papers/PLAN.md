# 論文投稿規劃與研究定位（T504）

- 日期：2026-12-19；測試報告：[2026-12-19_T504](../test-reports/2026-12-19_T504.md)；報告資料：[2026-12-19_T504.json](../test-reports/data/2026-12-19_T504.json)。
- 輸入：三份已查核的文獻回顧——[T501 傳統規劃控制 vs RL](../literature/T501_trad_vs_rl.md)、[T502 任務層決策、失敗偵測與恢復、人機協作安全](../literature/T502_judgement_safety.md)、
  [T503 模擬器接觸模型、可重現性與 AI 代理開發](../literature/T503_sim_repro_agents.md)，以及本次「最接近既有研究」的補充檢索（第 2.4 節）。
- 產出：本計畫、三篇論文各 1 頁大綱（[P1](P1/OUTLINE.md)、[P2](P2/OUTLINE.md)、[P3](P3/OUTLINE.md)）、投稿目標查證紀錄 [venues.json](data/venues.json)。
- 規則：敘述中的數字都連到出處（T404 的溯源規則，`sixaxis/papers.py` 的 `check_doc` 檢查）；文獻引用 `[@key]` 只取自 [refs.bib](../literature/refs.bib)；
  投稿目標的每個事實都附官方頁面網址與逐字原句，下一屆尚未公布的規則標「沿用上一屆」或「未查到」，不猜測。
- 自動段落（`<!-- auto:… -->`）由 `PYTHONPATH=. python3 scripts/t504_plan.py` 產生，`--check` 檢查是否最新。

## 1. 總覽

各論文的證據與實驗見第 3–5 節，投稿目標的查證與取捨見第 6 節（[venues.json](data/venues.json)）；P2 的比較協定（每個任務同一組 200 個測試情境）見 [T207a](../test-reports/2026-12-02_T207a.md)，Phase 7 實驗見 [ROADMAP](../ROADMAP.md)。

| 論文 | 暫定題目 | 類型 | 首選投稿目標 | 主要貢獻 | 需要的 Phase 7 實驗 | 撰寫項目 |
|---|---|---|---|---|---|---|
| P1 | Read-Only Sensing, Rule-Based Recovery and Escalation for a Robotic Workcell: Evaluation by Paired Fault Injection and Faulted Production Shifts | 研討會（IEEE 雙欄） | IROS 2027（截稿 2027-03-01；備選 RA-L） | 主動判斷層的**評估方法**：配對故障注入量化「靜默失敗 → 帶診斷升級」、隨機故障班次 KPI 對照解析損失模型 | T607（必要）、T605（建議） | T801 |
| P2 | Engineered Planning and Control versus Deep Reinforcement Learning under One Arm Model: Success, Cycle Time, Precision, Energy, Failure Boundaries and Cost | 期刊 | Robotics and Autonomous Systems（備選 IEEE T-ASE） | 同一模型、同一 200 情境上並列比較成功率、週期、精度、能耗、擾動失效邊界與成本，並以跨引擎與預算縮放檢驗結論的條件 | T601a、T601b、T602、T603、T604（全部必要） | T802 |
| P3 | Weeks of Scheduled Autonomous Development: An Empirical Study of an AI Coding Agent Building a Research Robotics Simulator | 期刊（軟體工程實證） | Empirical Software Engineering（備選 AIware 2027、ASE 2027、ICSE 2028） | 長時程、多 session 代理開發的實證紀錄，以及可信度機制（測試門檻、排程 QA、旗標保留舊行為、數值溯源、文獻查核）抓到的缺陷 | 無（資料取自 git 歷史與文件） | T803 |

## 2. 新穎性缺口分析

### 2.1 方法

1. 把 T501–T503 文獻回顧第 4 節的定位表（共 38 列，[報告資料](../test-reports/data/2026-12-19_T504.json)）逐列對應到論文（對應表 `ROW_PAPERS` 在 `sixaxis/papers.py`），彙總每篇論文的「沿用／同類／延伸／未見報告」（T502、T503 的定位欄）與「一致／矛盾」（T501 的判定欄）。
2. **缺口**＝定位為「延伸」或「未見報告」、且在第 2.4 節的補充檢索中沒有找到已做出同一組合的研究；「沿用」與「同類」只能作為方法或背景，不能當貢獻。
3. 每個缺口寫出最接近的既有研究、它們缺少的部分、本專案已有的證據與還需要的實驗。

### 2.2 定位表彙總

**表 1**：T501–T503 定位表各列對應到三篇論文後的判定分布（一列可對應多篇、一列可兼具多個判定）。

<!-- nocheck -->
<!-- auto:inventory -->
| 論文 | 對應定位表列 | 沿用 | 同類 | 延伸 | 未見報告 | T501 一致／矛盾 | 引用文獻（不重複） |
|---|---:|---:|---:|---:|---:|---|---:|
| P1 | 13 | 4 | 9 | 4 | 1 | 1／0 | 63 |
| P2 | 21 | 3 | 5 | 1 | 1 | 9／3 | 63 |
| P3 | 10 | 0 | 8 | 3 | 2 | 0／0 | 39 |
<!-- /auto:inventory -->
<!-- /nocheck -->

P1 的延伸都在**評估方式**（[T502 文獻回顧](../literature/T502_judgement_safety.md)第 4 節第 4、6、7、9 列），元件本身（行為樹、廣義動量觀測器、SSM 公式）是沿用；P2 大部分是與文獻「一致」的比較結論，
可主張的是比較的**完整性與條件**（同一模型、同一情境、七類指標、失效邊界），而不是任何單一結論；P3 的延伸與未見報告集中在長時程代理開發、數值溯源與模擬器假象（[T503 文獻回顧](../literature/T503_sim_repro_agents.md)第 4.1 節與第 4.3 節）。

### 2.3 缺口清單

| 缺口 | 最接近的既有研究 | 既有研究缺少的部分 | 本專案證據 | 論文 | 補強 |
|---|---|---|---|---|---|
| G1 配對故障注入量化「靜默失敗 → 帶診斷升級」 | 失敗偵測多以單一技能資料集報告偵測率 [@park2018multimodal; @inceoglu2021fino; @agia2024unpacking]；配對注入比較規劃器 [@joy2026alpha]；故障注入多在軟體介面或自駕車 [@hutchison2018robustness; @jha2019ml] | 同一工作站、同一故障序列下，有無監控層的成敗配對比較；以「靜默失敗」為主指標 [@avizienis2004basic] | 55 個有故障的回合：整合版 0 個靜默失敗或無診斷停機，T208a 原樣 16 個靜默、17 個停機（[T208d](../test-reports/2026-12-06_T208d.md)） | P1 | T605 加學習式偵測器對照 |
| G2 隨機故障班次 KPI＋解析損失模型 | 長時程基準以單一任務成功率為單位 [@heo2023furniturebench]；長時間自動恢復的實機組裝 [@kristiansen2020novel]；OEE 與排隊模型 [@muchiri2008performance; @little1961proof] 不在物理模擬中驗證 | 物理模擬工作站＋隨機故障＋班次 KPI（可用率、自動恢復率、人員介入）＋損失模型對照 | 故障偵測 55/55、自動恢復 48/55（87.3 %）、成品損失 25 件 vs 模型 23.46 件（[T305b](../test-reports/2026-12-09_T305b.md)） | P1 | T607：更多種子與參數的模型誤差統計 |
| G3 含故障與人員走入的 SSM 班次 | SSM 產能多為短時間任務試驗 [@byner2019dynamic; @marvel2017implementing] | SSM 放進含故障、人員介入的整個班次；安全監控為只讀數位分身 [@tao2019digital] | 0 接觸；總產出相對不減速 −8.0／−12／−13 %（ssm／zone／stop，[T306b](../test-reports/2026-12-11_T306b.md)） | P1（篇幅允許時）或獨立短文 | T606 |
| G4 同一模型、同一 200 情境的傳統 vs RL 七類指標比較 | 傳統 vs RL 的直接比較：敏捷飛行 [@song2023reaching]、同一手臂上的運動規劃與到達 [@astorquia2025comparative; @albashir2026sim]；操作任務多與 RL 基準比較或提出混合架構 [@luo2025precise; @johannink2019residual] | 成功率、週期、精度、能耗、擾動失效邊界、開發與運算成本在同一組情境並列 | 標稱成功率傳統 100／100／100／100／99.0 % vs 最佳 RL 100／94.0／87.5／80.5／7.5 %（[T207c](../test-reports/2026-12-03_T207c.md)） | P2 | T602 預算縮放、T601b 跨引擎 |
| G5 擾動失效邊界與「範圍外的 DR 不提供穩健度」 | DR 的成功建立在隨機化範圍涵蓋測試差異 [@tobin2017domain; @peng2018sim]；均勻 DR 次佳且變異高 [@mehta2020active] | 傳統與 RL 在同一掃描下的 b50 失效邊界；DR 範圍內外的對照 | 延遲 b50：腳本 166 ms vs RL 94／95 ms（[T303](../test-reports/2026-12-07_T303.md)）；DR 交互作用 −1.5 ± 3.6 pp（[T205](../test-reports/2026-11-29_T205_final.md)） | P2 | T604 納入延遲與低頻寬的 DR |
| G6 驗證流程中發現的模擬器與注入器假象 | 接觸數值近似擴大 reality gap [@lelidec2024contact]；學習代理利用碰撞假象 [@kadian2020sim2real] | 持久接觸流形法向不更新的機制；故障注入器本身製造物理假象 | 持物淨轉角超過 90° 才出現反向舊點（受控 350/350，[F003](../test-reports/2026-12-09_F003.md)）；推移注入穿透 6.4／17.8 mm 被彈出（[F005](../test-reports/2026-12-10_F005.md)） | P3（P2 限制段） | T601b 以 MuJoCo 重做受控試驗 |
| G7 長時程、多 session 的 AI 代理研究型系統開發實證 | 程式代理評估多為單一 issue 級任務 [@jimenez2023swebench; @yang2024sweagent]；時間視野量測 [@kwa2025measuring]；自動化科研系統 [@lu2024ai]；人主導的數週代理開發個案 [@davis2026cheap] | 持續數週、以 repo 文件跨 session 保存狀態、由排程推進的研究型系統開發紀錄 | Phase 1–5 的 54 個已完成項目由排程代理產生（[T404](../test-reports/2026-12-16_T404.md)） | P3 | T803 由 git 歷史萃取指標 |
| G8 可信度機制：數值溯源＋負對照、文獻逐筆查核 | AI Scientist 論文含幻覺數值 [@beel2025evaluating]；數值錯植 [@alfaqeeh2026beyond]；LLM 引用捏造 [@walters2023fabrication] | 把「數字須來自實際執行」做成自動檢查並以負對照量化偵測力 | 總報告 645 個數值記號全部出現在所引的 repo 檔案中（[T404](../test-reports/2026-12-16_T404.md)） | P3 | 無 |

### 2.4 最接近既有研究的補充檢索

T501–T503 的定位只回答「元件在文獻中有沒有對應」。為檢驗缺口是否已被做過，本次針對缺口另做「最接近既有研究」的補充檢索：71 次搜尋（WebSearch、arXiv API、Crossref），
保留 24 篇最接近者並以權威來源逐筆查核，24 篇全部通過並併入 refs.bib（[T504 補充檢索](../literature/T504_closest_work.md)、[測試報告](../test-reports/2026-12-19_T504.md)）。
沒有任何一篇做出任一缺口的完整組合，但有兩處主張必須改寫：

| 缺口 | 判定 | 最接近的文獻 | 對論文寫法的影響 |
|---|---|---|---|
| G1 | 未見完整組合＋部分重疊 | [@joy2026alpha; @bedi2026how; @tian2026east] | 配對故障注入（同種子、配對檢定）與「假成功」可觀測性都已有研究；P1 主張的是有無監控層的配對比較與靜默失敗的轉換 |
| G2 | 未見完整組合＋部分重疊 | [@urrea2026hardware; @kristiansen2020novel; @ademujimi2022digital] | 模擬中的故障注入＋人員確認、長時間無人介入的恢復率都已有；P1 不能主張這些本身，只能主張班次 KPI 與解析損失模型的對照 |
| G3 | 部分重疊（未專門檢索） | [@urrea2026hardware] | 含故障注入的 SSM 模擬評估已有，但沒有班次產能 |
| G4 | 未見完整組合＋**需修正主張** | [@astorquia2025comparative; @albashir2026sim; @louette2024reinforcement] | 同一機器人上的運動規劃／到達比較報告 RL 成功率**高於**傳統；P2 須以任務範圍（夾取、放置、帶物越障）界定「傳統勝出」 |
| G5 | 部分重疊 | [@kim2026robogate] | 以模擬找腳本控制器的失效邊界已有大規模研究；P2 的差異是傳統與 RL 在同一掃描下並列 |
| G6 | 沿用 T503 第 4.1 節的判定 | [@lelidec2024contact] | 未重新檢索 |
| G7 | 未見完整組合＋部分重疊 | [@davis2026cheap; @anderson2026ai; @ferris2026case; @li2026from] | 數週到數月的代理開發個案已有，但為人主導、產品軟體；P3 限定為排程自主、研究型系統、各機制的缺陷計數 |
| G8 | **需修正主張** | [@alfaqeeh2026beyond] | 代理論文的無依據數字多數**存在**於代理自己的檔案、只是出自錯誤條件；本專案的溯源檢查只驗證存在性，P3 須列為限制，Phase 9 的溯源檢查應加入條件比對 |

### 2.5 不可主張的事項

- 行為樹語意 [@colledanchise2018behavior]、廣義動量觀測器碰撞偵測 [@deluca2006collision; @haddadin2017robot]、SSM 保護距離公式 [@marvel2017implementing]、Wilson 區間與 McNemar 檢定 [@brown2001interval; @dietterich1998approximate] 都是沿用，只能寫在方法。
- 「傳統規劃控制勝過 RL」不是一般性結論：只適用於可精確建模的結構化操作任務、單核 CPU 每輪約 35 分鐘的訓練條件（[T501](../literature/T501_trad_vs_rl.md) 第 4 節第 1、9 列）；GPU 大規模平行 [@rudin2022learning] 與精心實作 [@luo2024serl] 會改變成本軸。
- 全部結果來自模擬；人員修復時間、SSM 參數、故障參數是假設值（[T305b](../test-reports/2026-12-09_T305b.md)、[T306a](../test-reports/2026-12-11_T306a.md)）；實機對照的協定已備妥（T609），實際量測需 T610。
- P3 是單一專案、單一代理家族、研究方向由人設定；生產力不能用自評 [@becker2025measuring]。

## 3. P1：主動判斷層與故障注入班次評估

- **主張**：在同一個物理模擬工作站上，只讀感測的失敗偵測＋規則式恢復＋升級，能把故障下的「靜默失敗」轉為自動恢復或帶診斷的升級；
  這個轉換可以用配對故障注入量化，其產能代價可以用解析損失模型預測。
- **貢獻聲明**：
  - C1 整合方法：行為樹任務層中以只讀感測（指編碼器、驅動器出力、動量觀測器、俯視相機）監控技能，偵測種類對應到恢復或升級，標稱行為逐位元不變（[T208d](../test-reports/2026-12-06_T208d.md)）。
  - C2 配對故障注入評估：同一故障序列下比較有無監控層，以靜默失敗、無診斷停機、暫態故障成功率為指標（暫態故障成功 50.0 → 88.6 %，[T208d](../test-reports/2026-12-06_T208d.md)）。
  - C3 隨機故障班次：Poisson 故障、人員介入模型與損失模型 ΔN = Σmax(0, D_i − r_i)/T_c，量測值對照模型（成品損失 25 件 vs 23.46 件，[T305b](../test-reports/2026-12-09_T305b.md)）。
  - C4 經驗：長時程測試與 QA 找到的故障注入器與模擬器假象（[F005](../test-reports/2026-12-10_F005.md)、[F003](../test-reports/2026-12-09_F003.md)），說明評估平台本身也需要驗證。
- **既有證據**：任務層 100 % 完成、完工時間比固定順序快 22.7／20.7 %（[T208a](../test-reports/2026-12-04_T208a.md)）；
  故障注入平台 3600 回合、同種子 180/180 逐位元重現（[T301](../test-reports/2026-12-05_T301.md)）；恢復策略腳本暫態 45.9 → 97.9 %、永久故障 400/400 升級（[T208c](../test-reports/2026-12-05_T208c.md)）；
  標稱班次完工間隔 47.87 ± 0.30 s vs 元件模型 47.48 s（[T305a](../test-reports/2026-12-08_T305a.md)）。
- **需要的新實驗**：
  - T607（必要）：故障班次目前只有 λ_f = 10、20 次/小時 × 種子 1–3（[T305b](../test-reports/2026-12-09_T305b.md)），自動恢復率的區間寬；
    T607 的 what-if 掃描須加入故障率與人員回應時間，並以至少十個種子報告模型誤差統計，才能主張損失模型「可預測」。
  - T605（建議）：審稿人會問「為何用門檻而非學習式偵測器」；以同一校正／測試切分比較 ROC 與偵測延遲 [@fawcett2006introduction; @xu2025can]。
  - T606（選用）：只在篇幅允許放入 SSM 時需要。
- **限制與揭露**：全部模擬；故障參數與人員修復時間為假設值；恢復規則為人工列舉，與 LLM 式恢復 [@liu2023reflect; @huang2023inner] 的取捨要說明；無雜訊模擬可能高估只讀感測的可偵測性 [@bedi2026how]。
- **投稿目標**：見第 6 節；大綱 [P1/OUTLINE.md](P1/OUTLINE.md)。

## 4. P2：同一模型下傳統規劃控制與強化學習的定量比較

- **主張**：在可精確建模的結構化操作任務中，工程化的規劃控制在成功率、精度與擾動穩健度上勝出，RL 在週期上勝出，混合最實用；
  這些結論的條件（訓練預算、DR 範圍、模擬引擎）必須一併量化。
- **貢獻聲明**：
  - C1 同一模型、同一 200 情境、七類指標的並列比較（成功率、週期、精度、最大力矩使用率、能耗、擾動穩健度、開發與運算成本）（[T207a](../test-reports/2026-12-02_T207a.md)、[T207b](../test-reports/2026-12-03_T207b.md)、[T207c](../test-reports/2026-12-03_T207c.md)）。
  - C2 動力學失配與延遲的失效邊界（b50），以及「範圍外的 DR 不提供穩健度」的直接檢驗（[T303](../test-reports/2026-12-07_T303.md)＋T604）。
  - C3 結論的條件：預算縮放曲線（T602）、跨引擎檢驗（T601b）、感知閉環（[T302b](../test-reports/2026-12-07_T302b.md)＋T603）。
  - C4 可重現的比較協定：配對 McNemar、Wilson 區間、校正／測試分離、逐位元重現與函式庫版本影響（numpy 版本使 13/400 個回合成敗翻轉，[T401](../test-reports/2026-12-11_T401.md)）。
- **既有證據**：週期 reach 0.57 vs 1.19 s、place 首次成功 1.49 vs 4.06 s（[T207a](../test-reports/2026-12-02_T207a.md)）；精度傳統 0.3–3 mm vs RL 9–14 mm、RL 全部組態 24.5 核·時（[T207c](../test-reports/2026-12-03_T207c.md)）；
  帶物越障 RL 最佳 5.5 ± 2.3 % vs 規劃 99.0 %（[T206b](../test-reports/2026-12-02_T206b.md)）；RL 主＋腳本退路 87.5 → 95.0 %（[T208c](../test-reports/2026-12-05_T208c.md)）。
- **需要的新實驗**（T802 的相依，全部必要）：T601a 模型一致性、T601b 接觸情境雙引擎、T602 預算縮放（第 7.1 節：設計須改為一路訓練到 8× 並存 checkpoint，[ROADMAP](../ROADMAP.md)）、
  T603 估測時效與動作歷史、T604 延遲與頻寬 DR。審稿人預期會檢查種子數：3 個種子只能偵測大效應 [@colas2018how]（[T503 文獻回顧](../literature/T503_sim_repro_agents.md)），報告須附區間估計 [@agarwal2021deep]。
- **限制與揭露**：單一工作站與單一引擎（T601 部分回應）；RL 以單核 CPU 訓練；排名可能隨設定與任務範圍變動 [@dasari2022rb2]——同一手臂上只做運動規劃或到達的比較報告 RL 成功率較高 [@astorquia2025comparative; @albashir2026sim]。
- **投稿目標**：見第 6 節；大綱 [P2/OUTLINE.md](P2/OUTLINE.md)。

## 5. P3：AI 代理排程開發研究型系統的實證研究

- **主張**：以 repo 內文件保存狀態、每次只推進一項並以全套測試為門檻的排程代理，可以在數週內開發出研究型的機器人模擬系統；
  可信度來自可被機器檢查的機制，而這些機制實際抓到的缺陷類型可以被量化。
- **貢獻聲明**：
  - C1 實證紀錄：由 git 歷史、PROGRESS、QA 報告萃取每項耗時、測試數成長、缺陷來源（T803）。
  - C2 可信度機制的分類與效果：全套測試門檻、排程 QA 重跑抽查、旗標保留舊行為以重現舊報告、數值溯源檢查與負對照、文獻逐筆權威查核（[T404](../test-reports/2026-12-16_T404.md)、[T503](../test-reports/2026-12-19_T503.md)）。
  - C3 缺陷分析：F001–F007 的發現途徑（排程 QA 或長時程測試）與類型（技能邏輯、感知、模擬器假象、注入器假象）（[F003](../test-reports/2026-12-09_F003.md)、[F005](../test-reports/2026-12-10_F005.md)）。
- **既有證據**：G7、G8（第 2.3 節）；文獻查核 213 筆通過，T501 的 69 筆候選中 1 筆被剔除（[T503](../test-reports/2026-12-19_T503.md)、[T501](../test-reports/2026-12-18_T501.md)）。
- **需要的新實驗**：不需要 Phase 7 實驗；T803 須由完整 git 歷史萃取指標（目前工作目錄為淺層複本，需另行取回歷史）。
- **限制與揭露**：被研究的代理系統也是撰寫本專案程式與文件的系統，論文須依出版者規定揭露 AI 協助、由人類作者撰寫結果與討論並負全部責任（第 6 節）；單一專案不能推論到其他領域；方向由人設定 [@huang2023mlagentbench]；數值溯源檢查只驗證存在性、抓不到出自錯誤條件的數字 [@alfaqeeh2026beyond]。
- **投稿目標**：見第 6 節；大綱 [P3/OUTLINE.md](P3/OUTLINE.md)。

## 6. 投稿目標查證

查證日期 2026-12-19；每列的「來源」連到原句所在的官方頁面，原句存於 [venues.json](data/venues.json)。
「沿用上一屆」表示本屆規則尚未公布，投稿前須重查。

<!-- nocheck -->
<!-- auto:venues -->
| 投稿目標 | 論文 | 角色 | 事實 | 值 | 狀態 | 來源 |
|---|---|---|---|---|---|---|
| IROS 2027（IEEE/RSJ，Florence） | P1 | 首選 | 截稿 | 2027-03-01 | 已查證 | [webfetch](https://www.ieee-ras.org/events/category/important-dates/list/) |
| IROS 2027（IEEE/RSJ，Florence） | P1 | 首選 | 會期 | September 27 – October 1, 2027, Florence | 已查證 | [webfetch](https://2027.ieee-iros.org/) |
| IROS 2027（IEEE/RSJ，Florence） | P1 | 首選 | 範圍 | theme: robotics for sustainability, incl. manufacturing | 已查證 | [webfetch](https://2027.ieee-iros.org/) |
| IROS 2027（IEEE/RSJ，Florence） | P1 | 首選 | 篇幅 | up to 8 pages (US letter) | 沿用上一屆（IROS 2026） | [webfetch](https://2026.ieee-iros.org/contribute/call-for-papers/) |
| IROS 2027（IEEE/RSJ，Florence） | P1 | 首選 | 篇幅 | page count includes references and appendices | 沿用上一屆（IROS 2026） | [webfetch](https://2026.ieee-iros.org/contribute/call-for-papers/) |
| IROS 2027（IEEE/RSJ，Florence） | P1 | 首選 | 篇幅 | no paid extra pages (replaces the old 6+2 model) | 沿用上一屆（IROS 2026） | [webfetch](https://2026.ieee-iros.org/contribute/call-for-papers/) |
| IROS 2027（IEEE/RSJ，Florence） | P1 | 首選 | 格式 | double-anonymous review | 沿用上一屆（IROS 2026） | [webfetch](https://2026.ieee-iros.org/contribute/call-for-papers/) |
| IROS 2027（IEEE/RSJ，Florence） | P1 | 首選 | AI 揭露 | generative AI may not be listed as an author | 沿用上一屆（IROS 2026） | [webfetch](https://2026.ieee-iros.org/contribute/call-for-papers/) |
| IROS 2027（IEEE/RSJ，Florence） | P1 | 首選 | AI 揭露 | AI-generated content disclosed in the acknowledgments | 沿用上一屆（IROS 2026） | [webfetch](https://2026.ieee-iros.org/contribute/call-for-papers/) |
| IROS 2027（IEEE/RSJ，Florence） | P1 | 首選 | 審查 | no RA-L+IROS joint submission option | 沿用上一屆（IROS 2026） | [webfetch](https://2026.ieee-iros.org/contribute/call-for-papers/) |
| IEEE Robotics and Automation Letters（RA-L） | P1 | 備選 | 篇幅 | 6 pages; at most 2 extra pages at $175 each | 已查證 | [webfetch](https://www.ieee-ras.org/publications/ra-l/information-for-authors-ra-l/) |
| IEEE Robotics and Automation Letters（RA-L） | P1 | 備選 | 篇幅 | page limit includes figures and references | 已查證 | [webfetch](https://www.ieee-ras.org/publications/ra-l/information-for-authors-ra-l/) |
| IEEE Robotics and Automation Letters（RA-L） | P1 | 備選 | 格式 | double-anonymous review | 已查證 | [webfetch](https://www.ieee-ras.org/publications/ra-l/information-for-authors-ra-l/) |
| IEEE Robotics and Automation Letters（RA-L） | P1 | 備選 | 審查 | first decision within 3 months | 已查證 | [webfetch](https://www.ieee-ras.org/publications/ra-l/information-for-authors-ra-l/) |
| IEEE Robotics and Automation Letters（RA-L） | P1 | 備選 | 審查 | presentation at IROS 2027 requires transfer between August 1, 2026 and April 30, 2027 | 已查證 | [webfetch](https://www.ieee-ras.org/publications/ra-l) |
| IEEE Robotics and Automation Letters（RA-L） | P1 | 備選 | AI 揭露 | RAS: AI may not be listed or cited as an author | 已查證 | [webfetch](https://www.ieee-ras.org/publications/guidelines-for-generative-ai-usage/) |
| IEEE CASE 2027（Linz） | P1 | 備選 | 截稿 | 2027-03-01 | 已查證 | [webfetch](https://2027.ieeecase.org/key-dates/) |
| IEEE CASE 2027（Linz） | P1 | 備選 | 篇幅 | 6 pages incl. references; 2 additional pages at extra charge | 已查證 | [webfetch](https://2027.ieeecase.org/call-for-paper/) |
| IEEE CASE 2027（Linz） | P1 | 備選 | 篇幅 | papers over 8 pages desk-rejected | 已查證 | [webfetch](https://2027.ieeecase.org/call-for-paper/) |
| IEEE CASE 2027（Linz） | P1 | 備選 | 格式 | double-blind review | 已查證 | [webfetch](https://2027.ieeecase.org/call-for-paper/) |
| IEEE CASE 2027（Linz） | P1 | 備選 | AI 揭露 | manuscripts generated by generative AI tools are prohibited | 已查證 | [webfetch](https://2027.ieeecase.org/call-for-paper/) |
| IEEE CASE 2027（Linz） | P1 | 備選 | AI 揭露 | generative AI only for light editing of the authors' own text | 已查證 | [webfetch](https://2027.ieeecase.org/call-for-paper/) |
| IEEE CASE 2027（Linz） | P1 | 備選 | 範圍 | topics include agentic engineering and AI-driven industrial automation | 已查證 | [webfetch](https://2027.ieeecase.org/call-for-paper/) |
| Robotics and Autonomous Systems（Elsevier） | P2 | 首選 | 範圍 | theoretical, computational and experimental aspects of autonomous systems | 已查證 | [webfetch](https://shop.elsevier.com/journals/robotics-and-autonomous-systems/0921-8890) |
| Robotics and Autonomous Systems（Elsevier） | P2 | 首選 | 篇幅 | unconfirmed | 未查到 | — |
| IEEE Transactions on Automation Science and Engineering（T-ASE） | P2 | 備選 | 篇幅 | overlength charge of $175 per page beyond 12 pages | 已查證 | [webfetch](https://www.ieee-ras.org/publications/t-ase/information-for-authors-t-ase/) |
| IEEE Transactions on Automation Science and Engineering（T-ASE） | P2 | 備選 | 格式 | double-column IEEE style | 已查證 | [webfetch](https://www.ieee-ras.org/publications/t-ase/information-for-authors-t-ase/) |
| IEEE Transactions on Automation Science and Engineering（T-ASE） | P2 | 備選 | 格式 | mandatory 100–300 word Note to Practitioners | 已查證 | [webfetch](https://www.ieee-ras.org/publications/t-ase/information-for-authors-t-ase/) |
| IEEE Transactions on Automation Science and Engineering（T-ASE） | P2 | 備選 | 範圍 | methods and technologies improving efficiency, productivity, quality and reliability | 已查證 | [webfetch](https://www.ieee-ras.org/publications/t-ase/information-for-authors-t-ase/) |
| IEEE Transactions on Automation Science and Engineering（T-ASE） | P2 | 備選 | AI 揭露 | RAS guideline: describe AI use in a dedicated part and/or the acknowledgement | 已查證 | [webfetch](https://www.ieee-ras.org/publications/guidelines-for-generative-ai-usage/) |
| Robotics and Computer-Integrated Manufacturing（Elsevier） | P2 | 排除 | 範圍 | modelling and simulation papers generally out of scope | 已查證 | [webfetch](https://shop.elsevier.com/journals/robotics-and-computer-integrated-manufacturing/0736-5845) |
| Elsevier（出版者） | P2 | 出版者規定 | AI 揭露 | separate AI declaration statement in the manuscript | 已查證 | [webfetch](https://www.elsevier.com/about/policies-and-standards/generative-ai-policies-for-journals) |
| Elsevier（出版者） | P2 | 出版者規定 | AI 揭露 | AI-assisted code writing declared in detail in the Methods section | 已查證 | [webfetch](https://www.elsevier.com/about/policies-and-standards/generative-ai-policies-for-journals) |
| Empirical Software Engineering（Springer） | P3 | 首選 | 篇幅 | abstract 150–250 words (no page limit found on the page) | 已查證 | [webfetch](https://link.springer.com/journal/10664/submission-guidelines) |
| Empirical Software Engineering（Springer） | P3 | 首選 | 格式 | single-blind review | 已查證 | [webfetch](https://link.springer.com/journal/10664/submission-guidelines) |
| Empirical Software Engineering（Springer） | P3 | 首選 | AI 揭露 | LLMs do not satisfy authorship criteria; LLM use documented in Methods | 已查證 | [webfetch](https://link.springer.com/journal/10664/submission-guidelines) |
| Empirical Software Engineering（Springer） | P3 | 首選 | 範圍 | applied software engineering research with a strong empirical component | 已查證 | [webfetch](https://link.springer.com/journal/10664/aims-and-scope) |
| Springer Nature（出版者） | P3 | 出版者規定 | AI 揭露 | risk-based policy on how AI is used | 已查證 | [webfetch](https://www.springernature.com/gp/policies/editorial-policies/ai-manuscript-preparation) |
| Springer Nature（出版者） | P3 | 出版者規定 | AI 揭露 | not permitted: AI writing results or discussion independently, or listed as author | 已查證 | [webfetch](https://www.springernature.com/gp/policies/editorial-policies/ai-manuscript-preparation) |
| ASE 2027 Research Papers（IEEE/ACM） | P3 | 備選 | 截稿 | 2027-03-10 | 已查證 | [webfetch](https://conf.researchr.org/track/ase-2027/ase-2027-research-track) |
| ASE 2027 Research Papers（IEEE/ACM） | P3 | 備選 | 篇幅 | main text at most 10 pages incl. figures and appendices | 已查證 | [webfetch](https://conf.researchr.org/track/ase-2027/ase-2027-research-track) |
| ASE 2027 Research Papers（IEEE/ACM） | P3 | 備選 | 格式 | double-anonymous review | 已查證 | [webfetch](https://conf.researchr.org/track/ase-2027/ase-2027-research-track) |
| ASE 2027 Research Papers（IEEE/ACM） | P3 | 備選 | AI 揭露 | IEEE policy on authorship and generative AI | 已查證 | [webfetch](https://conf.researchr.org/track/ase-2027/ase-2027-research-track) |
| AIware 2027（ACM，與 FSE 2027 同地舉行） | P3 | 備選 | 截稿 | 2027-02-26 | 已查證 | [webfetch](https://2027.aiwareconf.org/track/aiware-2027-papers) |
| AIware 2027（ACM，與 FSE 2027 同地舉行） | P3 | 備選 | 篇幅 | 1–2 additional pages for references only | 已查證 | [webfetch](https://2027.aiwareconf.org/track/aiware-2027-papers) |
| AIware 2027（ACM，與 FSE 2027 同地舉行） | P3 | 備選 | AI 揭露 | generative AI content permitted but fully disclosed (ACM) | 已查證 | [webfetch](https://2027.aiwareconf.org/track/aiware-2027-papers) |
| ICSE 2028 Research Track | P3 | 備選 | 截稿 | 2027-06-30 | 已查證 | [webfetch](https://conf.researchr.org/track/icse-2028/icse-2028-papers) |
| ICSE 2028 Research Track | P3 | 備選 | 篇幅 | main text at most 10 pages incl. figures and appendices | 已查證 | [webfetch](https://conf.researchr.org/track/icse-2028/icse-2028-papers) |
| ICSE 2028 Research Track | P3 | 備選 | 格式 | double-anonymous review | 已查證 | [webfetch](https://conf.researchr.org/track/icse-2028/icse-2028-papers) |
| ICSE 2028 Research Track | P3 | 備選 | AI 揭露 | references checked for hallucination; confirmed fabrications desk-rejected | 已查證 | [webfetch](https://conf.researchr.org/track/icse-2028/icse-2028-papers) |
| ICSE 2028 Research Track | P3 | 備選 | 範圍 | areas include agentic software development | 已查證 | [webfetch](https://conf.researchr.org/track/icse-2028/icse-2028-papers) |
| MSR 2027 Technical Papers | P3 | 排除 | 截稿 | 2026-10-23 | 已查證 | [webfetch](https://2027.msrconf.org/track/msr-2027-technical-papers) |
| IEEE（出版者） | P1、P2 | 出版者規定 | AI 揭露 | AI-generated content disclosed in the acknowledgments | 已查證 | [webfetch](https://open.ieee.org/author-guidelines-for-artificial-intelligence-ai-generated-text/) |
| ACM（出版者，經 ICSE 2028 徵稿頁轉引） | P3 | 出版者規定 | AI 揭露 | generative AI may not be listed as an author | 已查證 | [webfetch](https://conf.researchr.org/track/icse-2028/icse-2028-papers) |
<!-- /auto:venues -->
<!-- /nocheck -->

- **P1 → IROS 2027**：截稿 2027-03-01（IEEE RAS 行事曆；官方 2027 徵稿尚未公布、未註明時區）；IROS 2026 的規則為 8 頁含參考文獻、不可付費加頁、雙匿名、
  AI 不可列為作者且 AI 產生的內容須在致謝揭露（[venues.json](data/venues.json)）。CASE 2027 的範圍更貼近製造自動化，但明文禁止由生成式 AI 產生的稿件、
  只允許對作者原文輕度編修，所以只有在 Dof 親自撰寫全文時才能改投 CASE。RA-L 為 6 頁＋最多 2 頁付費、首次決定 3 個月內；IROS 已無 RA-L+IROS 聯合投稿，
  RA-L 論文要在 IROS 2027 發表須在 2027-04-30 前完成接受與轉移，現在投稿時間很緊（[venues.json](data/venues.json)）。
- **P2 → Robotics and Autonomous Systems**（Elsevier；範圍含自主系統的理論、計算與實驗面向；篇幅限制因作者指南回 403 而未查到）；備選 IEEE T-ASE
  （超過 12 頁每頁收費 $175、須附 100–300 字的 Note to Practitioners、雙匿名）。**排除 RCIM**：其範圍說明建模與模擬類論文一般不在範圍內，而 P2 全部來自模擬。
  Elsevier 規定 AI 使用須以獨立聲明揭露、以 AI 撰寫程式碼須在方法節詳述——本專案的程式由 AI 代理撰寫，P2 的方法節必須寫明（[venues.json](data/venues.json)）。
- **P3 → Empirical Software Engineering**（Springer；單盲、摘要 150–250 字、頁面上未見篇幅上限）。Springer Nature 的風險分級把「AI 獨立撰寫結果或討論」「產生科學主張或詮釋」「AI 列為作者」列為不允許，
  「依作者輸入起草段落」列為需謹慎——T803 的產出只能是供人類作者改寫的草稿與證據包，結果與討論須由人類作者撰寫。
  備選：AIware 2027（2027-02-26，ACM，接受個案研究）、ASE 2027（2027-03-10，正文 10 頁、雙匿名）、ICSE 2028（2027-06-30，會檢查幻覺或捏造的參考文獻並直接退稿）；
  MSR 2027 技術論文（2026-10-23）與 FSE 2027 研究論文的截稿已過（[venues.json](data/venues.json)）。
- **共同**：所有出版者都不允許 AI 列為作者，人類作者須對全部內容負責；雙匿名的目標（IROS、RA-L、T-ASE、ASE、ICSE）須準備匿名化的程式與資料連結（repo 名稱含作者帳號）。
  T801–T803 應把「AI 揭露聲明草稿」與「每個數字的出處表」一起交給 Dof，由 Dof 決定改寫幅度。

## 7. 時程與 Phase 7 順序建議

### 7.1 T602 預算估計

以 [models/](../../models) 中 T207 採用的最終模型訓練紀錄為 1× 預算（`sixaxis/cost.py` 的 `training_ledger`），依 [ROADMAP](../ROADMAP.md) 的 T602 把 3 種子放大到 2×／4×／8×：

<!-- nocheck -->
<!-- auto:budget -->
| 任務 | 最終模型數 | 1× 每種子步數 | 1× 每種子核·時 | 各預算點分開訓練（核·時） | 一路訓練到 8×＋checkpoint（核·時） |
|---|---:|---:|---:|---:|---:|
| T204 place（SAC＋示範） | 2 | 157670 | 0.89 | 37.5 | 21.5 |
| T205 randplace（DR） | 3 | 276615 | 1.19 | 49.9 | 28.5 |
| **合計** | | | | **87.4**（33 次執行） | **50.0**（19 次執行） |
<!-- /auto:budget -->
<!-- /nocheck -->

### 7.2 每項執行次數的假設

<!-- nocheck -->
<!-- auto:assumptions -->
| 項目 | 估計執行次數 | 依據 |
|---|---:|---|
| T602 | 20 | 一路訓練到 8×＋checkpoint 的核·時 ÷ 每次 2.67 核·時，另加評估 1 次 |
| T603 | 3 | 3 種子從頭訓練（T302b 等預算約 1.2 核·時/種子）＋4 條件評估 |
| T604 | 3 | 3 種子 DR 訓練＋T303 延遲／頻寬／質量掃描重跑（T303 約 70 分鐘/4 行程） |
| T711 | 2 | 題庫 ≥ 60 題＋教師手冊＋網站 |
| T801 | 2 | IEEE 雙欄研討會稿：Markdown＋LaTeX、圖表、自我審查 |
| T802 | 3 | 期刊長度 |
| T803 | 2 | git 歷史指標萃取＋撰寫 |
| 其餘 | 1 | 第一期與 T501–T503 每項 1 次開發執行完成 |
<!-- /auto:assumptions -->
<!-- /nocheck -->

### 7.3 排程

<!-- nocheck -->
<!-- auto:schedule -->
| 項目 | 估計執行次數 | 目前順序：第幾次執行（預估日期） | 建議順序：第幾次執行（預估日期） |
|---|---:|---|---|
| T605 | 1 | 29（2027-01-03） | 1（2026-12-20） |
| T607 | 1 | 31（2027-01-04） | 2（2026-12-20） |
| T801 | 2 | 46–47（2027-01-11 至 2027-01-12） | 3–4（2026-12-21） |
| T602 | 20 | 3–22（2026-12-21 至 2026-12-30） | 7–26（2026-12-23 至 2027-01-01） |
| T802 | 3 | 48–50（2027-01-12 至 2027-01-13） | 48–50（2027-01-12 至 2027-01-13） |
| T803 | 2 | 51–52（2027-01-14） | 51–52（2027-01-14） |
| 全部剩餘 24 項 | 52 | 最後一項完成 2027-01-14 | 最後一項完成 2027-01-14 |

起點 2026-12-20（下一次開發執行）、每日 2 次開發執行；P1 初稿（T801）完成到 2027-03-01 截稿的餘裕：目前順序 48 天、建議順序 70 天。
<!-- /auto:schedule -->
<!-- /nocheck -->

### 7.4 建議（不自行調整 ROADMAP，由 Dof 決定）

依第 7.3 節的快照（[報告資料](../test-reports/data/2026-12-19_T504.json)），維持目前順序時 P1 初稿（T801）約在 2027-01-12 完成，距 IROS 2027 截稿仍有 48 天；
把 T605、T607、T801 移到 Phase 7 最前面，初稿可提前到 2026-12-21，餘裕 70 天，其餘項目的完成日不變（總執行次數相同）。建議：

1. **T602 改為一路訓練到 8× 並在 1×／2×／4×／8× 存 checkpoint 評估**（ROADMAP 原文「多次執行接續」已允許）：估計 50.0 核·時、19 次執行，
   各預算點分開訓練則需 87.4 核·時、33 次執行（第 7.1 節、[報告資料](../test-reports/data/2026-12-19_T504.json)）。T602 仍是剩餘工作中最大的一項，obstplace（「為輔」）未計入，建議只在預算點 1× 與 8× 加做。
2. **P1 相關項目提前**（Dof 決定）：T605 → T607 → T801 移到 T601a 之前。理由：P1 是唯一有固定截稿日的論文，初稿提前能讓 Dof 有較長的修改與內部審查時間；
   P2、P3 的首選目標是期刊（隨時投稿），不受影響。若維持目前順序，48 天的餘裕（[報告資料](../test-reports/data/2026-12-19_T504.json)）仍足夠，但 QA 插入的 F 修正項會吃掉餘裕。
3. T606（SSM 方向性速度上界）不是 P1 的必要實驗；P1 篇幅（第 6 節）放不下 SSM 時，T606 的結果可另寫短文。

## 8. 待 Dof 決定的事項

1. 是否採用第 7.4 節的順序調整（T605、T607、T801 提前）；不調整時本計畫仍可執行。
2. P1 投稿 IROS 2027（本計畫首選）或 CASE 2027：CASE 2027 禁止由生成式 AI 產生的稿件（第 6 節），只有在 Dof 親自撰寫全文、AI 只做輕度編修時才能投；兩者同一天截稿，不可一稿兩投（[venues.json](data/venues.json)）。
3. P3 的作者與 AI 揭露方式：被研究的代理系統不能列為作者（各出版者規定，第 6 節），人類作者須能為全部內容負責；是否公開完整的代理提示與排程設定。
4. 雙盲投稿（P3 的軟體工程研討會備選）需要匿名化的 repo 鏡像。
5. 實機驗證（T610）若要在 P2 截稿前完成，需 Dof 確認設備時程。
