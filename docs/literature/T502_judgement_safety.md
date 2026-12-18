# T502 文獻檢索 B：工廠任務層決策、失敗偵測與恢復、人機協作安全

- 範圍：行為樹／有限狀態機任務層與技能架構、操作失敗偵測（廣義動量觀測器、觸覺／多模態、偵測評估）、執行監控、恢復與升級（含人員介入）、
  故障注入與長時程／產線評估、ISO/TS 15066 速度與分離監控（SSM）與機器人速度上界。
- 用途：整理本專案 [T208a](../test-reports/2026-12-04_T208a.md)–[T208d](../test-reports/2026-12-06_T208d.md)、[T301](../test-reports/2026-12-05_T301.md)、
  [T305a](../test-reports/2026-12-08_T305a.md)／[T305b](../test-reports/2026-12-09_T305b.md)、[T306a](../test-reports/2026-12-11_T306a.md)／[T306b](../test-reports/2026-12-11_T306b.md)
  的方法在文獻中的定位（第 4 節），並為 Phase 7（T605 學習式偵測器、T606 方向性速度上界、T607 what-if 工具）與論文 P1（T801）提供依據（第 5 節）。
- 書目：[refs.bib](refs.bib)（只由權威紀錄產生，與 [T501](T501_trad_vs_rl.md) 共用）；候選與查核紀錄：[T502_sources.json](data/T502_sources.json)、
  [T502_verify.json](data/T502_verify.json)；引用格式 `[@key]`。
- 測試報告：[2026-12-18_T502](../test-reports/2026-12-18_T502.md)。

## 1. 查核方法

沿用 T501 的程序（[T501 第 1 節](T501_trad_vs_rl.md#1-查核方法)、[`sixaxis/literature.py`](../../sixaxis/literature.py)）：每筆候選寫下識別碼與「預期的標題／第一作者／年份」，
由 [`scripts/lit_verify.py`](../../scripts/lit_verify.py) 逐一查 Crossref REST API（DOI）、arXiv API、出版頁 `citation_*` 標籤（PMLR），
正規化標題比值 ≥ 0.93、第一作者姓氏相同、預期年份 ∈ 紀錄年份三項皆符合才算符合；至少一個權威紀錄符合才列入，BibTeX 只由權威紀錄產生。

本次的補充：

- **識別碼來源**：候選的 DOI／arXiv 編號先以 Crossref 書目搜尋（`query.bibliographic`）與 arXiv 標題搜尋取得，搜尋結果**只當作查詢線索**，
  列入與否仍由上述逐識別碼比對決定（例如記憶中的 De Luca 2003 DOI 末碼與 Crossref 紀錄不同，以搜尋取得正確 DOI 後再查核）。
- **年份規則補充**：De Luca & Mattone 2003／2005 的 Crossref 紀錄沒有任何出版日期欄位（`issued` 為空），第一次查核因「年份不符（紀錄 []）」被剔除。
  檢查紀錄後，改為「紀錄無日期時，年份取自同一權威紀錄的論文集名稱／會議名稱中唯一的四位數年份」（`parse_crossref` 的 `year_source = container-title`），
  兩筆的論文集名稱分別為「2003 IEEE International Conference on Robotics and Automation」與「Proceedings of the 2005 IEEE International Conference on Robotics and Automation」。
  此規則只在紀錄完全沒有日期時生效，T501 的 68 筆不受影響（refs.bib 中 T501 條目逐字不變）。
- **專書**：Crossref 類型 book／monograph／reference-book 產生 `@book`（必要欄位 publisher）。
- **金鑰年份**：與權威紀錄年份一致（PMLR 205 的 Inner Monologue 出版日期為 2023 → `huang2023inner`；arXiv-only 的兩篇為 2017；ACM Computing Surveys 卷期年份 2019 → `khalastchi2019fault`）。
- **內容依據**：有 arXiv 紀錄者，「可比較數據」的英文原句須逐字見於入庫的 arXiv 摘要（附錄 A）；其餘以 OpenAlex／Semantic Scholar 摘要或 WebSearch 結果閱讀（未入庫，附錄 B）。
  ScienceDirect 對自動請求回應 HTTP 403，5 篇 Elsevier 論文改以 WebSearch 取得的出版紀錄摘要為依據。
- **標準文件**：ISO/TS 15066、ISO 13855 等標準沒有 Crossref／arXiv 紀錄，依規則不列入 refs.bib；本文以實作或評估該標準的論文
  （[@marvel2017implementing; @rosenstrauch2018human; @lucci2020combining]）代表，標準條文的引用見 [T306a](../test-reports/2026-12-11_T306a.md)。

## 2. 查核統計與分布

<!-- auto:stats -->
| 項目 | 數量 |
|---|---|
| 候選文獻 | 70 |
| 識別碼查詢（DOI 61／arXiv 28／出版頁 3） | 92 |
| 查詢結果：符合／不符／查無 | 91／1／0 |
| **通過（列入）** | **70** |
| 剔除（整筆不列入） | 0 |
| 通過條目中被剔除的次要識別碼 | 1 |
| 可比較數據原句：逐字見於 arXiv 摘要 | 31/31 |
| 連網查核：HTTP 請求／耗時 | 92／113.1 s |
<!-- /auto:stats -->

**年份 × 類別**（以權威紀錄年份計；2015 年以前者多為各領域的奠基工作：廣義動量觀測器、Little 定理、可靠性術語、SSM 指標）：

<!-- auto:years -->
| 類別 | ≤ 2014 | 2015–17 | 2018–20 | 2021–23 | 2024– | 合計 |
|---|---|---|---|---|---|---|
| A 任務層：行為樹、狀態機與技能架構 | 1 | 5 | 3 | 4 | 0 | 13 |
| B 失敗偵測：動量觀測器、觸覺／多模態、偵測評估 | 8 | 1 | 4 | 1 | 4 | 18 |
| C 執行監控、恢復與升級（含人員介入） | 1 | 3 | 1 | 5 | 0 | 10 |
| D 故障注入、可靠度與長時程／產線評估 | 4 | 1 | 5 | 1 | 0 | 11 |
| E 人機協作安全：SSM、ISO/TS 15066 與速度上界 | 5 | 3 | 9 | 0 | 1 | 18 |
| 合計 | 19 | 13 | 22 | 11 | 5 | 70 |
<!-- /auto:years -->

## 3. 分類文獻表

### A. 任務層：行為樹、狀態機與技能架構

行為樹的語意與理論（Colledanchise & Ögren、Marzinotto）、實務與實作（Ghzouli、Colledanchise & Natale）、工業任務（CoSTAR、eBT、組裝）與技能架構、任務與運動規劃（TAMP）和審議功能綜述。

<!-- auto:cat:A -->
| 文獻 | 出處 | 一句話貢獻 | 與本專案的關係 | 可比較數據 |
|---|---|---|---|---|
| Colledanchise & Ögren 2018 [@colledanchise2018behavior] | 專書（CRC Press） | 第一本行為樹專書：指出有限狀態機在複雜度增加時行為脆弱、難以加功能，行為樹兼具模組化與反應性；涵蓋語意、設計原則、形式分析、學習與任務規劃。 | [T208a](../test-reports/2026-12-04_T208a.md) 的 `sixaxis/bt.py` 依此書第 1–2 章的語意實作反應式（無記憶）Sequence／Fallback，以優先序 Fallback 表達「下料 > 上料 > 補料／分類 > 等待」。 | — |
| Colledanchise & Ogren 2017 [@colledanchise2017how] | IEEE T-RO | 把行為樹視為混成動態系統的切換結構，分析其如何提高模組化、兩棵樹組合時哪些系統性質得以保持，並說明行為樹一般化了序列行為組合、包容式架構與決策樹。 | [T208d](../test-reports/2026-12-06_T208d.md) 在不改動 [T208a](../test-reports/2026-12-04_T208a.md) 原樹的前提下插入監控、恢復與升級分支，標稱回合與 T208a 逐位元相同——對應此文「組合下性質保持」的論點，但本專案以模擬重現驗證而非形式證明。 | — |
| Iovino et al. 2022 [@iovino2022survey] | RAS | 行為樹在 AI 與機器人的完整綜述：有限狀態機擴充與重用困難，行為樹把轉移邏輯組織成階層樹以提升模組化；依方法、應用與貢獻分類並列出開放問題。 | 提供 [T208a](../test-reports/2026-12-04_T208a.md) 在任務層選用行為樹而非有限狀態機的依據；本專案在技能內部（T204 取放、[T208c](../test-reports/2026-12-05_T208c.md) `RecoveryPlacePolicy`）仍用有限狀態機，兩層混用是此文分類中常見的形式。 | FSM 擴展性差、難以擴充與重用<sup>[E]</sup> |
| Ghzouli et al. 2020 [@ghzouli2020behavior] | SLE | 挖掘開源機器人專案中的行為樹使用，比較其語意與狀態圖／活動圖，發現行為樹是務實但未完整規範的語言，專案常自行擴充。 | 本專案 `bt.py` 也自訂了節點語意（技能成功回 RUNNING 的 `progress` 模式、前瞻條件），P1 論文需明確寫出這些語意，否則與其他行為樹實作不可比（[T208a](../test-reports/2026-12-04_T208a.md)）。 | 語言未完整規範、各專案自行擴充<sup>[E]</sup> |
| Colledanchise & Natale 2021 [@colledanchise2021implementation] | IEEE RA-L | 整理行為樹在實機上的實作議題：運作原理有共識，但部分特性取決於所用函式庫的實作選擇；並概述開源函式庫及其在機器人軟體架構中的位置。 | 本專案 `bt.py` 的技能在一次 tick 內以阻塞呼叫完成、等待動作推進一小段模擬後回傳 RUNNING（[T208a](../test-reports/2026-12-04_T208a.md)），與 ROS 函式庫的非同步動作節點不同——這是模擬可逐位元重現的前提，也是移植實機時須改寫之處。 | 部分特性取決於函式庫實作<sup>[E]</sup> |
| Paxton et al. 2017 [@paxton2017costar] | ICRA | CoSTAR：以行為樹為基礎、整合物件分割與位姿估測的任務編輯器，讓非專家為工業機器人編寫穩健的任務計畫（2016 KUKA Innovation Award 得獎系統）。 | 同為「感知＋行為樹＋工業手臂」；CoSTAR 由使用者編寫樹，本專案由 [T304](../test-reports/2026-12-07_T304.md) 高階指令（受控語言／JSON）自動拆解為逐階段配額行為樹，並在手臂移動前以幾何預檢拒絕不可行指令。 | 行為樹編輯器整合分割與位姿估測<sup>[E]</sup> |
| Marzinotto et al. 2014 [@marzinotto2014towards] | ICRA | 指出既有行為樹文獻缺乏機器人與控制應用所需的一致性與數學嚴謹性，提出統一的行為樹框架並建立其與受控混成動態系統的等價關係，以 NAO 抓取任務示範。 | [T208a](../test-reports/2026-12-04_T208a.md) 的節點回傳 SUCCESS／FAILURE／RUNNING 與此框架一致；本專案的嚴謹性改以可重現模擬與逐 tick 決策軌跡（`Tracer`）呈現。 | — |
| Colledanchise et al. 2019 [@colledanchise2019towards] | ICRA | 以反向鏈結（back chaining）規劃自動產生並更新行為樹：外部擾動撤銷動作時重做、外部協助時跳過，皆不需重新規劃。 | [T208a](../test-reports/2026-12-04_T208a.md) 的樹每個 tick 依 PLC 信號、料盤感測與相機重新評估條件，物件被移動後自然改走其他分支；[T208d](../test-reports/2026-12-06_T208d.md) 的取料前推移故障即屬「外部撤銷」，但本專案的樹是手寫優先序而非規劃產生。 | 被撤銷就重做、被協助就跳過，不需重新規劃<sup>[E]</sup> |
| Rovida et al. 2017 [@rovida2017extended] | IROS | 擴充行為樹（eBT）同時描述執行程序與規劃領域：以 PDDL 規劃後展開成階層樹並重排，以節省執行時間與資源；配料（kitting）任務最多節省 20 % 執行時間。 | [T208a](../test-reports/2026-12-04_T208a.md) 以線上校正的技能時間估計與「放得進剩餘時間」判據交錯技能，完工時間比固定順序快 32.8／39.2 s（−22.7／−20.7 %），與 eBT 以重排節省時間同方向；本專案用啟發式優先序而非 PDDL 規劃。 | — |
| Styrud et al. 2022 [@styrud2022combining] | ICRA | 以遺傳規劃產生行為樹，並把自動規劃器的結果放入族群以結合規劃與學習；在多種機器人組裝問題上勝過兩者單用，且可不經再訓練轉移到實機。 | 本專案的樹全為手寫（[T208a](../test-reports/2026-12-04_T208a.md)）；學習產生行為樹是可能的延伸，但 [T207a](../test-reports/2026-12-02_T207a.md) 顯示結構化工廠任務中手寫規則已有很高的成功率，學習的增益空間有限。 | 規劃＋學習勝過單用<sup>[E]</sup> |
| Pedersen et al. 2016 [@pedersen2016robot] | Robotics and Computer-Integrated Manufacturing | 提出通用、可自我確認（self-asserting）的製造用機器人技能：由工廠作業指導書歸納少量技能並轉移到工業行動操作臂，由非專家測試並在合作廠商產線多次部署。 | 本專案技能 load／unload／sort／refill／wait 同屬「帶前後置條件檢查的參數化動作」（[T208a](../test-reports/2026-12-04_T208a.md)）；[T208d](../test-reports/2026-12-06_T208d.md) 的技能內只讀感測監控（指編碼器、驅動器出力、張開確認）相當於此文的自我確認。 | — |
| Garrett et al. 2021 [@garrett2021integrated] | Annu. Rev. Control Robot. Auton. Syst. | 任務與運動規劃（TAMP）綜述：定義含離散任務規劃、離散–連續數學規劃與連續運動規劃的問題類別，依連續子問題的求解策略與離散–連續的整合方式分類演算法。 | 本專案把任務層（[T208a](../test-reports/2026-12-04_T208a.md) 行為樹）與運動層（[T110](../test-reports/2026-11-19_T110.md) RRT* 規劃器、[T111](../test-reports/2026-11-20_T111.md) 抓取 2.5D 檢查）分開，只以「可抓候選是否存在」連接，屬 TAMP 中鬆耦合的一端；[T304](../test-reports/2026-12-07_T304.md) 執行前的閉包預檢是其中一種幾何可行性查詢。 | 離散任務＋離散連續規劃＋連續運動規劃<sup>[E]</sup> |
| Ingrand & Ghallab 2017 [@ingrand2017deliberation] | Artificial Intelligence | 主張在開放環境執行多樣任務的自主機器人需要明確的審議功能，整理規劃、行動、監控、觀測、學習五種功能的特性、設計選擇與限制。 | 本專案主動判斷層涵蓋其中的規劃（[T304](../test-reports/2026-12-07_T304.md) 資源規劃）、行動（[T208a](../test-reports/2026-12-04_T208a.md)）、監控（[T208b](../test-reports/2026-12-04_T208b.md)、[T208d](../test-reports/2026-12-06_T208d.md)）與觀測（完工相機盤點），學習只用在技能層；此五功能框架可作 P1 的架構描述。 | — |
<!-- /auto:cat:A -->

### B. 失敗偵測：動量觀測器、觸覺／多模態、偵測評估

本專案 T208b 的碰撞偵測直接採用 De Luca 等的廣義動量觀測器；其餘為觸覺滑動偵測、多模態學習式偵測器、偵測評估方法（ROC），以及 2024–2025 年針對學得策略的執行期監控（Sentinel、FAIL-Detect）與視覺語言模型失敗偵測（AHA、Code-as-Monitor）。

<!-- auto:cat:B -->
| 文獻 | 出處 | 一句話貢獻 | 與本專案的關係 | 可比較數據 |
|---|---|---|---|---|
| De Luca & Mattone 2003 [@deluca2003actuator] | ICRA | 以廣義動量建構致動器故障偵測與隔離（FDI）：不需加速度估測或模擬標稱動力學，涵蓋一般類型的輸入故障，以 2R 機器人數值驗證並延伸到彈性關節。 | [T208b](../test-reports/2026-12-04_T208b.md) 的碰撞偵測器即採此廣義動量觀測器（觀測器增益 K_O = 25 s⁻¹，門檻由校正種子決定），並以殘差扣除已知負載的方式同時偵測負載消失。 | — |
| de Luca & Mattone 2005 [@deluca2005sensorless] | ICRA | 把機器人任一點與未知障礙物的碰撞視為致動器故障，以同一動態 FDI 技術即時偵測並辨識碰撞連桿，不需額外感測器，偵測後切換到混合力／運動控制。 | [T208b](../test-reports/2026-12-04_T208b.md) 同樣不加外部感測器、只讀關節量測；但本專案偵測後的反應是 [T208c](../test-reports/2026-12-05_T208c.md) 的退離抬高與重新規劃（位置誤差法，接觸力中位 62 N），未實作此文的混合力／運動控制。 | — |
| De Luca et al. 2006 [@deluca2006collision] | IROS | 以總能量與廣義動量只用本體感測偵測碰撞並提供方向資訊，供碰撞後安全反應；含彈性關節延伸，於 DLR-III 輕量臂實驗。 | [T208b](../test-reports/2026-12-04_T208b.md) 的觀測器屬同一只用本體感測的路線，模擬中一階響應與理論相符；但本專案為剛性關節模擬、無實機量測雜訊，門檻移到實機需重新校正。 | — |
| Haddadin et al. 2017 [@haddadin2017robot] | IEEE T-RO | 碰撞事件流程中與情境無關階段（偵測、隔離、辨識）的綜述：回顧、延伸並實驗比較只用本體感測的模型式即時演算法，涵蓋剛性與關節柔性兩種情形。 | [T208b](../test-reports/2026-12-04_T208b.md) 的碰撞偵測對應此流程的「偵測」，[T208c](../test-reports/2026-12-05_T208c.md) 以追蹤誤差判定碰撞後退離屬「反應」；本專案未做隔離（哪一連桿）與辨識（接觸力估測），是 T605 學習式偵測器之外可補的部分。 | — |
| Park et al. 2018 [@park2018multimodal] | IEEE RA-L | 以 LSTM 變分自編碼器融合多模態訊號，用重建異常分數＋狀態相依門檻偵測餵食輔助中的異常；1,555 次執行、12 類異常上 AUC 0.8710，高於 5 個文獻基準。 | [T208b](../test-reports/2026-12-04_T208b.md) 以人工設計特徵＋固定門檻（校正種子 0–99 決定）達到抓取、碰撞、偏移漏報 0.9–1.3 %；T605 將沿用同一校正／測試切分訓練學習式偵測器並以 ROC 比較，此文是其方法與指標的參照。 | 1,555 次執行、12 類異常、AUC 0.8710 高於 5 個基準<sup>[E]</sup> |
| Rodriguez et al. 2010 [@rodriguez2010failure] | CASE | 以組裝接觸階段的力訊號特徵，用 SVM 區分成功與失敗組裝；並顯示單軸荷重元已足夠，以 PCA 壓縮特徵可減少所需訓練樣本。 | 與 [T208b](../test-reports/2026-12-04_T208b.md) 同為「便宜感測器＋判別」的思路：本專案只讀指開口、驅動器出力與關節量測，不用 F/T 感測器；T605 將比較門檻法與學習式分類器。 | — |
| Inceoglu et al. 2021 [@inceoglu2021fino] | IROS | FINO-Net 融合 RGB、深度與聲音偵測並分類操作失敗，在 229 筆實機資料上偵測正確率 98.60 %、分類 87.31 %。 | 其「偵測＋分類」對應 [T208b](../test-reports/2026-12-04_T208b.md) 的五類故障；本專案以 2400 回合模擬資料評估，資料量大但只有模擬感測，兩者的正確率不可直接比較。 | 偵測 98.60 %、分類 87.31 %<sup>[E]</sup>；229 筆實機資料<sup>[E]</sup> |
| Romano et al. 2011 [@romano2011human] | IEEE T-RO | 模仿人類觸覺通道的夾爪控制器：以指尖壓力陣列與加速度計產生觸覺事件，驅動閉合、施力、抬升保持、放回、卸力、張開六個離散狀態，並在偵測到滑動時加大夾持力。 | [T208b](../test-reports/2026-12-04_T208b.md) 的滑落偵測只用指開口（無觸覺），腳本 97.6 %、RL 40 % 偵測；[T208d](../test-reports/2026-12-06_T208d.md) 持握中的失手偵測也只靠指編碼器——觸覺回饋可望改善 RL 慢速滑落的偵測。 | — |
| Calandra et al. 2018 [@calandra2018more] | IEEE RA-L | 以視覺＋GelSight 觸覺的動作條件模型預測抓取調整的結果並迭代重抓，以約 6,450 次抓取訓練，比基準更有效率且施力較小。 | 本專案的重抓是 [T208c](../test-reports/2026-12-05_T208c.md) 的腳本式恢復（偵測 grasp_miss／slip 後重新規劃抓取），不學習調整量；觸覺資料在本專案模擬中不存在。 | 約 6,450 次抓取<sup>[E]</sup> |
| Pastor et al. 2011 [@pastor2011skill] | ICRA | 以示範＋強化學習習得精細操作技能，並由本體感測回饋學習任務結果的預測模型，用於線上監控、在預測失敗時中止執行。 | [T208d](../test-reports/2026-12-06_T208d.md) 也在技能內以本體感測監控並在異常時中止／升級，但判據是解析模型與門檻而非學得的結果預測；[F002](../test-reports/2026-12-08_F002.md) 的預觸停止是「預測會失敗就中止」的幾何版本。 | — |
| Khalastchi & Kalech 2019 [@khalastchi2019fault] | ACM Computing Surveys | 機器人故障偵測與診斷（FDD）綜述：從機器人系統的特性與各類 FDD 方法兩個角度，整理適用方法的優點、挑戰與研究機會。 | 本專案偵測器屬此文分類中的模型式（動量觀測器、Coulomb 夾持）與門檻式；[T208b](../test-reports/2026-12-04_T208b.md) 以注入故障量測誤報率與漏報率，對應 FDD 評估的標準做法。 | — |
| Dong et al. 2019 [@dong2019maintaining] | ICRA | 以 GelSlim 視覺觸覺量測接觸壓痕偏離剛體運動的程度偵測初期滑動（24 Hz），10 個物件 240 次測試正確率 86.25 %，並以回饋調整夾持力。 | [T301](../test-reports/2026-12-05_T301.md) 的 slip 故障（夾持力降為 F_low）與 [T208b](../test-reports/2026-12-04_T208b.md) 的滑落偵測都在滑落發生後判定；此文的初期滑動預測是更早的介入點，而本專案的接觸模型能否重現初期滑動待 T601b 檢驗。 | 10 物件 240 次、86.25 %<sup>[E]</sup>；24 Hz、平移與旋轉初期滑動<sup>[E]</sup> |
| Fawcett 2006 [@fawcett2006introduction] | Pattern Recognition Letters | ROC 圖的入門與研究使用指南：以誤報率–真陽性率平面比較分類器並選擇操作點。 | [T208b](../test-reports/2026-12-04_T208b.md) 以校正種子選門檻、測試種子報誤報／漏報（單一操作點）；T605 與課程 T703 將畫出完整 ROC，以此文為方法依據。 | — |
| Di Lello et al. 2013 [@dilello2013bayesian] | IROS | 以貝氏非參數時間序列模型學習成功執行的力／力矩訊號特徵，線上連續偵測工業機器人任務的偏差，並以各錯誤情境的模型分類人員改動工作空間造成的錯誤。 | 與 [T208b](../test-reports/2026-12-04_T208b.md) 同樣先以標稱回合校正再偵測偏差；本專案用固定門檻、此文用學得的時間序列模型，並指出分類結果可導向針對錯誤的恢復——即 [T208c](../test-reports/2026-12-05_T208c.md) 依偵測種類選擇恢復動作的做法。 | — |
| Duan et al. 2024 [@duan2024aha] | arXiv:2410.00371 | AHA：以自然語言偵測並推理操作失敗的開源視覺語言模型，訓練資料由 FailGen 在模擬中程序化擾動成功示範產生，跨機器人與任務泛化，比次佳模型 GPT-4o 高 10.3 %。 | 其訓練資料以「在模擬中擾動成功示範」產生失敗，與 [T301](../test-reports/2026-12-05_T301.md) 在模擬中注入故障同一思路；本專案的偵測器以感測規則輸出固定診斷碼（[T208b](../test-reports/2026-12-04_T208b.md)），AHA 以語言輸出開放式解釋。 | 在模擬中程序化擾動成功示範產生失敗資料<sup>[E]</sup>；比次佳模型高 10.3 %<sup>[E]</sup> |
| Agia et al. 2024 [@agia2024unpacking] | arXiv:2410.04640 | Sentinel：把學得策略的執行期失敗分為「動作時間一致性不穩」與「任務無進展」兩類，分別以統計量與 VLM 偵測，結合後比單一偵測器多偵測 18 % 的失敗。 | 與 [T208b](../test-reports/2026-12-04_T208b.md)「依失敗類型配置專門偵測器」（指開口、動量觀測器、相機）的設計原則相同；本專案 [T208c](../test-reports/2026-12-05_T208c.md) 的看門狗逾時即任務無進展的偵測。 | 多偵測 18 %<sup>[E]</sup>；互補偵測器結合提高正確率<sup>[E]</sup> |
| Xu et al. 2025 [@xu2025can] | arXiv:2503.08558 | FAIL-Detect：只用成功資料，把模仿學習策略的失敗偵測當作序列分布外偵測，以純量訊號＋conformal prediction 給出統計保證的門檻，偵測比基準更準更快。 | [T208b](../test-reports/2026-12-04_T208b.md) 的門檻也只用標稱（校正種子）回合設定，屬「無失敗資料」設定；此文以 conformal prediction 給門檻的統計保證，是 T605 選門檻時可採用的方法。 | 只用成功資料、序列 OOD 偵測<sup>[E]</sup> |
| Zhou et al. 2024 [@zhou2024code] | arXiv:2412.04455 | Code-as-Monitor：以視覺語言模型產生程式，把反應式（事後）與預防式（事前）失敗偵測統一為時空限制滿足問題，嚴重擾動下成功率高 28.7 %、執行時間少 31.8 %。 | 本專案 [F002](../test-reports/2026-12-08_F002.md) 的預觸停止屬預防式偵測（預測指墊會落在表面上即停止）、[T208b](../test-reports/2026-12-04_T208b.md) 屬反應式；兩者在本專案以手寫幾何限制實作，此文以 VLM 自動產生限制。 | 成功率 +28.7 %、執行時間 −31.8 %<sup>[E]</sup> |
<!-- /auto:cat:B -->

### C. 執行監控、恢復與升級（含人員介入）

從執行監控綜述、請求人員協助，到 LLM 規劃器的閉環回饋、失敗解釋與「何時求助」，以及 RL 訓練中的人員介入與自動重置。

<!-- auto:cat:C -->
| 文獻 | 出處 | 一句話貢獻 | 與本專案的關係 | 可比較數據 |
|---|---|---|---|---|
| Pettersson 2005 [@pettersson2005execution] | RAS | 執行監控綜述：指出機器人領域少把監控當獨立主題，借用工業控制的故障偵測與隔離（FDI）術語，把方法分為解析、資料驅動與知識式三類，其中觀測器式最常見。 | [T208b](../test-reports/2026-12-04_T208b.md) 的偵測器恰好分屬三類（動量觀測器＝解析、門檻校正＝資料驅動、完工盤點規則＝知識式）；[T208d](../test-reports/2026-12-06_T208d.md) 把監控嵌入技能內，而非此文所說的事後附加。 | — |
| Knepper et al. 2015 [@knepper2015recovering] | Autonomous Robots | 機器人自動偵測失敗後，以逆語意演算法產生自然語言請求向人員要求特定協助，人員修復後恢復自主；使用者研究顯示比固定請求更有效。 | [T208d](../test-reports/2026-12-06_T208d.md) 的升級（安全停止＋診斷碼）與 [T305b](../test-reports/2026-12-09_T305b.md) 的人員介入模型（保護停止＝反應時間＋原因別修復時間）對應「請求協助」，但本專案只輸出診斷碼並以假設的修復時間模擬人員，沒有語言生成或人因研究。 | — |
| Ren et al. 2023 [@ren2023robots] | CoRL（PMLR 229） | KnowNo：以 conformal prediction 量測並校準 LLM 規劃器的不確定度，在提供任務完成率統計保證的同時，把向人求助降到最少。 | [T304](../test-reports/2026-12-07_T304.md) 對不在文法內的指令一律拒絕、不猜測，是「不確定就不執行」的保守極端；T608 的 LLM 前端可參考此文，以校準的不確定度決定何時請人員確認。 | 統計保證＋最小化求助<sup>[E]</sup> |
| Huang et al. 2023 [@huang2023inner] | CoRL（PMLR 205） | Inner Monologue：把成功偵測、場景描述與人員互動等環境回饋以自然語言回饋給 LLM 規劃器形成閉環，提升桌面重排與長時程行動操作的指令完成率。 | [T208a](../test-reports/2026-12-04_T208a.md) 行為樹每個 tick 重新讀取感測、[T208d](../test-reports/2026-12-06_T208d.md) 以成功偵測決定重試或升級，屬同一閉環回饋原則；差別在本專案的決策是可列舉的規則，失敗時有確定的診斷碼。 | 閉環語言回饋在 3 個領域顯著提升完成率<sup>[E]</sup> |
| Liu et al. 2023 [@liu2023reflect] | CoRL（PMLR 229） | REFLECT：由多感測觀測產生階層式經驗摘要，讓 LLM 推理失敗原因並引導修正規劃，並建立 RoboFail 失敗資料集。 | 本專案的失敗解釋目前是人工流程：QA 以真值重播與反事實找出根因（如 [F003](../test-reports/2026-12-09_F003.md) 的接觸流形、[F007](../test-reports/2026-12-10_F007.md) 的死結），再寫成偵測規則；自動化失敗解釋可縮短這段流程。 | RoboFail 失敗資料集<sup>[E]</sup> |
| Diehl & Ramirez-Amaro 2022 [@diehl2022why] | IEEE RA-L | 從模擬資料學習因果貝氏網路，以最接近的成功狀態對照失敗狀態產生對比式解釋；疊方塊與投球兩情境的 sim2real 正確率 70 %／72 %。 | [F004](../test-reports/2026-12-09_F004.md) 的反事實檢查（若不停止則指尖會壓倒鄰件）與此文的對比式解釋同一精神，但本專案以模擬器直接重播反事實，不需學因果模型。 | sim2real 70 %／72 %<sup>[E]</sup> |
| Eysenbach et al. 2017 [@eysenbach2017leave] | arXiv:1711.06782 | 同時學習前進與重置策略，以重置策略的價值函數判斷前進策略即將進入不可逆狀態並提前中止，大幅減少人工重置與不安全動作。 | 本專案把人員介入次數列為班次 KPI（[T305b](../test-reports/2026-12-09_T305b.md)：55 次故障中人員介入 7 次）；此文在學習階段以自動中止減少人工介入，本專案則在部署階段以恢復策略減少介入。 | 大幅減少人工重置<sup>[E]</sup> |
| Saunders et al. 2017 [@saunders2017trial] | arXiv:1707.05173 | 形式化 RL 訓練中的人員介入，並以監督學習模仿人員的介入決策以減少人力；簡單的災難類別可全部防止，複雜類別則無法完全消除。 | [T208c](../test-reports/2026-12-05_T208c.md) 的 `FallbackPolicy`（RL＋監督器，警報或逾時即由腳本 FSM 接手）是部署時的自動介入者，使 RL 標稱成功率由 87.5 提升到 95.0 %，但只能攔截偵測器看得到的失敗。 | 簡單災難可全部防止<sup>[E]</sup> |
| Gupta et al. 2021 [@gupta2021reset] | ICRA | 以多任務強化學習讓不同任務互相充當重置，免除人工重置，在靈巧手操作上自主學習。 | 本專案的模擬回合以程式重置（每回合重建物件，[T301](../test-reports/2026-12-05_T301.md) 同種子逐位元重現），不需處理重置問題；此文處理的是實機學習才出現的人員介入來源。 | 多任務設定緩解免重置學習<sup>[E]</sup> |
| Honig & Oron-Gilad 2018 [@honig2018understanding] | Frontiers in Psychology | 回顧 52 篇研究，探討人們何時察覺並處理機器人失敗、機器人如何溝通失敗及其對人的感受的影響，提出機器人失敗的人類資訊處理模型 RF-HIP。 | [T208d](../test-reports/2026-12-06_T208d.md) 只區分帶診斷的停機與靜默失敗（靜默 16 → 0）；此文提醒診斷訊息還需讓人員理解與處理，而本專案的人員模型（[T305b](../test-reports/2026-12-09_T305b.md)）只以固定修復時間表示。 | — |
<!-- /auto:cat:C -->

### D. 故障注入、可靠度與長時程／產線評估

可靠性術語、軟體故障注入與機器人測試的實證研究、自駕車故障注入，以及排隊理論、OEE、製造模擬、數位分身與長時程操作基準。

<!-- auto:cat:D -->
| 文獻 | 出處 | 一句話貢獻 | 與本專案的關係 | 可比較數據 |
|---|---|---|---|---|
| Avizienis et al. 2004 [@avizienis2004basic] | IEEE TDSC | 可靠計算的基本概念與分類：定義可靠性的屬性（可用度、可靠度、安全性、可維護性等）、威脅（故障–錯誤–失效）與達成手段（預防、容錯、移除、預測）。 | [T305b](../test-reports/2026-12-09_T305b.md) 的可用率與自動恢復率、[T208d](../test-reports/2026-12-06_T208d.md) 的靜默失敗，分別對應此文的可用度、容錯與未被偵測的失效；P1 論文可沿用此術語。 | — |
| Natella et al. 2016 [@natella2016assessing] | ACM Computing Surveys | 軟體故障注入綜述：以刻意注入故障預估最壞情境，討論如何達到故障代表性、效率與可用性，以及在容錯系統中的應用。 | [T301](../test-reports/2026-12-05_T301.md) 的故障注入平台（可組合的故障種類、觸發條件與持續時間、獨立亂數串流不動情境）把同一方法用在機器人物理模擬；代表性問題同樣存在——注入的故障種類與參數為假設值。 | — |
| Afzal et al. 2020 [@afzal2020study] | ICST | 訪談機器人從業者的質性研究：歸納 12 種測試實務與 9 項測試挑戰，分為真實世界複雜性、社群與標準、元件整合三大主題。 | 本專案以模擬、分層單元測試與 QA 抽查重現處理元件整合的挑戰（[T301](../test-reports/2026-12-05_T301.md) 每種故障附可重現種子與單元測試）；真實世界複雜性則是模擬無法涵蓋之處，留待 T609 實機協定。 | — |
| Timperley et al. 2018 [@timperley2018crashing] | ICST | 分析開源 ArduPilot 已修復的錯誤，發現多數錯誤在簡單條件下即會出現、可在軟體模擬中重現，而系統組態與輸入形式是觸發錯誤的重要因素。 | 與本專案經驗一致：QA 與 F 修正找到的缺陷多為邏輯與介面問題（如 [F004](../test-reports/2026-12-09_F004.md) 的排除記憶、[F007](../test-reports/2026-12-10_F007.md) 的死結），在模擬中即可重現；但 [F003](../test-reports/2026-12-09_F003.md) 屬模擬器假象，提醒模擬中找到的錯誤也可能來自模擬器本身。 | — |
| Hutchison et al. 2018 [@hutchison2018robustness] | ICSE-SEIP | ASTAA 自動化穩健度壓力測試：五年間測試 17 個真實自主系統、機器人與函式庫，發現數百個錯誤並分析其中 150 多個。 | [T301](../test-reports/2026-12-05_T301.md) 注入的是物理層擾動（物件位移、滑脫、延遲、力矩降額、夾爪故障），ASTAA 注入的是軟體介面的異常輸入；兩者互補，[T304](../test-reports/2026-12-07_T304.md) 的插入錯誤子句負例（誤接受 0）屬介面層的穩健度測試。 | — |
| Jha et al. 2019 [@jha2019ml] | DSN | DriveFI 以機器學習挖掘對自駕車安全影響最大的情境與故障，在不到 4 小時內找到 561 個安全關鍵故障，而數週的隨機注入一個也找不到。 | [T301](../test-reports/2026-12-05_T301.md) 與 [T305b](../test-reports/2026-12-09_T305b.md) 的故障以均勻或 Poisson 隨機取樣（共同亂數），屬此文的隨機注入基準；以搜尋或貝氏方法找出最壞的故障時刻與參數，是 P1 可補的延伸。 | 不到 4 小時 561 個 vs 隨機注入數週找不到<sup>[E]</sup> |
| Little 1961 [@little1961proof] | Operations Research | 證明排隊系統在平穩條件下，平均在系統數 L、到達率 λ 與平均停留時間 W 滿足 L = λW。 | [T305a](../test-reports/2026-12-08_T305a.md) 以有限時窗版本的 Little 恆等式驗證班次在製品統計（兩種算法一致），並顯示班末在製品的邊界項使飽和班次的 λ̂Ŵ/L̄ 偏離 1。 | — |
| Muchiri & Pintelon 2008 [@muchiri2008performance] | International Journal of Production Research | 整體設備效率（OEE）的文獻回顧與實務討論：OEE 量測各類生產損失，比較其衍生指標，以兩個工業案例分析理論與實務差異，並提出生產損失分類框架。 | [T305b](../test-reports/2026-12-09_T305b.md) 的 KPI（可用率、產出、平均週期與瓶頸損失模型）相當於 OEE 的可用率與效能損失分解；本專案未計品質率（異常件以報廢另計）。 | — |
| Negahban & Smith 2014 [@negahban2014simulation] | Journal of Manufacturing Systems | 回顧 2002–2013 年 290 篇製造業離散事件模擬文獻，分為系統設計、系統運作與模擬語言／套件開發三大類，並分析研究趨勢。 | 本專案 [T305a](../test-reports/2026-12-08_T305a.md) 的班次模擬是「物理模擬＋事件邏輯」混合，與此文的純離散事件模擬不同；T607 的 what-if 工具將以 `throughput_model` 做快速解析模型，再以物理班次校驗。 | — |
| Tao et al. 2019 [@tao2019digital] | IEEE TII | 工業數位分身綜述：整理數位分身的關鍵組成與發展現況，以及在產品設計、生產、預測與健康管理的應用，並列出挑戰與未來方向。 | [T306b](../test-reports/2026-12-11_T306b.md) 的安全監控世界模型在另一個 PyBullet client 中以編碼器鏡像手臂與持握件，是小型數位分身；T607 將把 [T305a](../test-reports/2026-12-08_T305a.md) 的班次模擬發展成 what-if 數位分身。 | — |
| Heo et al. 2023 [@heo2023furniturebench] | RSS XIX | FurnitureBench：可重現的實機家具組裝長時程操作基準，提供 200 多小時、5000 多個示範資料、3D 列印模型與模擬器 FurnitureSim。 | 長時程操作基準多聚焦單一複雜任務的成功率；本專案 [T305a](../test-reports/2026-12-08_T305a.md) 以 30 分鐘班次（12 班、模擬 6 小時）評估工作站層級的產出與可用率，評估單位不同。 | 200 多小時、5000 多個示範<sup>[E]</sup> |
<!-- /auto:cat:D -->

### E. 人機協作安全：SSM、ISO/TS 15066 與速度上界

SSM 的實作與指標（Marvel）、路徑一致的安全速度縮放（Zanchettin）、動態 SSM 的產能（Byner）、SSM 與 PFL 的結合、人員佔據預測與控制障礙函數。

<!-- auto:cat:E -->
| 文獻 | 出處 | 一句話貢獻 | 與本專案的關係 | 可比較數據 |
|---|---|---|---|---|
| Marvel & Norcross 2017 [@marvel2017implementing] | Robotics and Computer-Integrated Manufacturing | 說明 ISO/TS 15066 速度與分離監控（SSM）的最小保護距離公式，逐項討論輸入值、實作規格與效能期望，並提供解析分析與測試結果。 | [T306a](../test-reports/2026-12-11_T306a.md) 的保護分離距離 S_p 與允許速度 v_lim 直接依此式的等減速停止形式實作，人員速度、反應時間、侵入距離等參數皆為假設值。 | — |
| Marvel 2013 [@marvel2013performance] | IEEE T-ASE | 提出評估 SSM 的指標：以分離距離與感測不確定度（雜訊、包圍區半徑）表示碰撞潛勢，發生包圍區碰撞時以體積穿透百分比表示嚴重度，兼顧安全與產能。 | [T306a](../test-reports/2026-12-11_T306a.md) 以運動中最小分離距離（真值）與產能損失評估 SSM，對應此文的兩類指標；本專案以運動中接觸次數取代體積穿透。 | — |
| Villani et al. 2018 [@villani2018survey] | Mechatronics | 工業人機協作綜述：涵蓋物理互動安全、直覺式使用者介面、市售協作機器人與主要應用，並討論開放問題。 | [T306a](../test-reports/2026-12-11_T306a.md) 只涵蓋 SSM（不含功率與力量限制、介面設計）；[T304](../test-reports/2026-12-07_T304.md) 的受控語言指令屬此文的直覺介面面向。 | — |
| Haddadin et al. 2009 [@haddadin2009requirements] | IJRR | 以汽車碰撞測試設施對 DLR 輕量臂做衝擊試驗，系統評估人機碰撞的主要傷害機制，分析機器人質量與速度的影響，並討論受夾限的碰撞。 | 本專案 [T306a](../test-reports/2026-12-11_T306a.md) 採 SSM 的「不接觸」原則，運動中接觸即視為失敗；碰撞傷害的量化未建模，人員為無接觸力的運動學膠囊。 | — |
| Zanchettin et al. 2016 [@zanchettin2016safety] | IEEE T-ASE | 以最佳化式即時運動控制把安全（分離）當作硬限制、同時維持最大生產力，在每臂 7 自由度的雙臂機器人上驗證。 | [T306a](../test-reports/2026-12-11_T306a.md) 同樣把安全當硬限制、只縮放速度不改路徑；此文的最佳化可利用冗餘度改變運動，本專案六軸手臂無冗餘，只能時間縮放。 | — |
| Zanchettin & Rocco 2013 [@zanchettin2013path] | IROS | 把安全分離距離限制與生產限制組合，推導在保證安全分離的同時最大化生產力的路徑一致（path-consistent）演算法，並於典型工業場景實驗。 | [T306a](../test-reports/2026-12-11_T306a.md) 的 `Executor.override` 路徑參數時間縮放（路徑不變、只改速度）即同一路徑一致概念；本專案另讓停止律在減速中凍結前瞻窗，使停止時間落在模型內（停止試驗 120/120）。 | — |
| Lasota et al. 2017 [@lasota2017survey] | Foundations and Trends® in Robotics | 安全人機互動綜述：把方法分為控制、運動規劃、預測與心理因素四大類，討論各類近期研究並指出缺口。 | [T306a](../test-reports/2026-12-11_T306a.md)、[T306b](../test-reports/2026-12-11_T306b.md) 屬「控制」類（速度縮放與停止）；人員運動預測（本專案以定速最壞情況代替）與心理因素未涵蓋。 | — |
| Byner et al. 2019 [@byner2019dynamic] | Robotics and Computer-Integrated Manufacturing | 提出兩種同時考慮分離距離與機器人運動方向的速度上限，以協作機台上下料任務實測：連續速度調整的產能明顯優於分區監控與實體圍欄。 | 與 [T306b](../test-reports/2026-12-11_T306b.md) 一致：連續 SSM 的總產出損失（−8.0 %）小於分區（−12 %）與固定保護區停止（−13 %）；此文考慮運動方向的速度上限即 T606 的方向性速度上界。 | — |
| Kumar et al. 2019 [@kumar2019speed] | CASE | 以裝在連桿上的三組飛行時間測距陣列實作 SSM，依人機最小距離與相對速度調變速度，並以動作捕捉建立人與機器人的數位分身，比較不同 SSM 組態的安全、效能與產能。 | [T306a](../test-reports/2026-12-11_T306a.md) 的人員感測是理想化的固定掃描器模型（掃描 40 ms、延遲 50 ms、雜訊 σ 15 mm），不模擬遮擋；此文的機載感測需處理機器人自我遮擋。本專案另把人員站位放在輸送帶相機視錐外，以免人員進入工作站的感知影像（[T306b](../test-reports/2026-12-11_T306b.md)）。 | 3 組連桿上的測距陣列<sup>[E]</sup> |
| Lucci et al. 2020 [@lucci2020combining] | IEEE RA-L | 結合 ISO/TS 15066 的 SSM 與功率力量限制（PFL）：監控機器人每一點的運動狀態並路徑一致地縮放速度，使可能的接觸符合生物力學限制，以放寬對效能的限制。 | [T306a](../test-reports/2026-12-11_T306a.md) 的速度上界同樣監控每一連桿群的最壞點速度（對角點實際速度 3810 樣本 0 次低估）；本專案只做 SSM（必須停止），未納入 PFL 允許的低速接觸。 | — |
| Svarny et al. 2019 [@svarny2019safe] | IROS | 在同一協作任務部署 SSM 與 PFL 並研究兩者切換，以 RGB-D 骨架追蹤做人體部位逐對分離距離；最佳設定是越過距離門檻後降到 PFL 速度，頭部接近時才停止。 | [T306a](../test-reports/2026-12-11_T306a.md) 的 zone 策略（警告區降速、停止區停止）對應此文的安全區監控；本專案人員以單一膠囊表示，沒有分身體部位的距離。 | 越過門檻 → 降到 PFL 速度<sup>[E]</sup> |
| Matthias et al. 2011 [@matthias2011safety] | ISAM | 討論協作組裝機器人的風險評估：現行可行的做法，以及能處理低程度傷害風險的未來方法。 | 本專案 SSM 的人員速度、反應時間與侵入距離皆為假設值（[T306a](../test-reports/2026-12-11_T306a.md)），未經風險評估；實機導入需依此類方法另行評估。 | — |
| Rosenstrauch et al. 2018 [@rosenstrauch2018human] | Procedia CIRP | 以 Kinect V2 偵測人員，由機器人關節角計算各關節與人的最短距離，依 ISO/TS 15066 動態設定速度與加速度，並以模擬的 UR5 測試。 | 與 [T306a](../test-reports/2026-12-11_T306a.md) 同為「量測人員＋機器人運動學 → ISO/TS 15066 速度限制」，且同以 UR5 型手臂模擬；本專案另以真值量測停止事件與運動中最小分離距離。 | — |
| Flacco et al. 2012 [@flacco2012depth] | ICRA | 在深度影像空間快速估計機器人與移動障礙物（含人員）的距離，產生排斥向量做即時避碰，於 KUKA LWR IV＋Kinect 實驗。 | [T306a](../test-reports/2026-12-11_T306a.md) 只做速度縮放與停止、不改路徑；此文的避碰會改變路徑，可改善共用工作點時任何策略都只能停止的情況（[T306b](../test-reports/2026-12-11_T306b.md)）。 | — |
| Ames et al. 2019 [@ames2019control] | ECC | 控制障礙函數（CBF）綜述：以 CBF 驗證並強制安全性質，用於最佳化式安全關鍵控制器，並介紹機器人等應用。 | [T306a](../test-reports/2026-12-11_T306a.md) 的停止律（等減速、停止距離模型）是 SSM 的規則式安全濾波；以 CBF 表達分離距離限制可把速度縮放寫成最小修改的最佳化，是 T606 可考慮的形式化方式。 | 驗證並強制安全性質<sup>[E]</sup> |
| Pereira & Althoff 2018 [@pereira2018overapproximative] | IEEE T-ASE | 以手臂運動學鏈與動力學模型計算人手臂的可達集合，可即時計算且保證過度近似（涵蓋所有可能的未來佔據）。 | [T306a](../test-reports/2026-12-11_T306a.md) 以定速最壞情況的球形擴張表示人員，同屬過度近似；此文的可達集合更緊，可減少 [T306b](../test-reports/2026-12-11_T306b.md) 的產能損失。 | — |
| Ragaglia et al. 2018 [@ragaglia2018trajectory] | Mechatronics | 融合多深度感測器估計人員姿態，預測人在機器人停止時間內可能佔據的凸掃掠體積，據此即時修改軌跡以確保安全且不中斷任務。 | [T306a](../test-reports/2026-12-11_T306a.md) 的保護分離距離同樣以停止時間內人員可能移動的距離為核心，但只縮放速度；此文修改軌跡避免中斷，對應 [T306b](../test-reports/2026-12-11_T306b.md) 等待姿態與站位衝突的改善方向（T606）。 | — |
| Pupa & Secchi 2024 [@pupa2024efficient] | ICRA | 以模型預測控制求解非線性最佳控制問題，在明確遵守 ISO/TS 15066 限制下優先保持規劃路徑並利用冗餘度縮短執行時間，於 Kuka LWR4+ 實機驗證。 | 與 [T306a](../test-reports/2026-12-11_T306a.md) 同樣優先保持路徑（路徑一致時間縮放）；此文以 MPC 最佳化並利用冗餘度，本專案六軸手臂以解析停止律縮放速度，計算量小但較保守。 | — |
<!-- /auto:cat:E -->

## 4. 本專案方法在文獻中的定位（T208／T301／T305／T306）

「定位」欄：**沿用**＝方法直接採用文獻；**同類**＝同一想法、實作與條件不同；**延伸**＝文獻中有對應元件，本專案的組合或評估方式未見於本次檢索的文獻。

| # | 本專案方法與結果（出處） | 文獻中的對應 | 定位 | 說明與差異 |
|---|---|---|---|---|
| 1 | 反應式行為樹任務層：PLC 信號＋料盤感測＋相機為黑板，優先序「下料 > 上料 > 放得進剩餘時間的補料／分類 > 等待」，100 % 完成、完工時間比固定順序快 22.7／20.7 %（[T208a](../test-reports/2026-12-04_T208a.md)） | [@colledanchise2018behavior; @colledanchise2017how; @iovino2022survey; @rovida2017extended; @paxton2017costar] | 沿用（語意）＋同類（工業應用） | 節點語意依 Colledanchise & Ögren；以時間估計交錯技能與 eBT 的重排同方向。差異：樹為手寫優先序，非規劃產生 [@colledanchise2019towards] 或學習產生 [@styrud2022combining]；技能為阻塞呼叫，與 ROS 非同步節點不同 [@colledanchise2021implementation]。 |
| 2 | 只讀感測失敗偵測：指開口、廣義動量觀測器殘差、驅動器飽和、俯視深度相機；2400 回合注入，抓取／碰撞／偏移漏報 0.9–1.3 %、誤報 0.8–2.6 %，滑落腳本 97.6 %／RL 40 %（[T208b](../test-reports/2026-12-04_T208b.md)） | [@deluca2003actuator; @deluca2006collision; @haddadin2017robot; @pettersson2005execution; @khalastchi2019fault] | 沿用（碰撞）＋同類（其他） | 碰撞偵測直接沿用廣義動量觀測器；滑落偵測只用指開口，文獻以觸覺偵測初期滑動 [@romano2011human; @dong2019maintaining]。學習式多模態偵測器 [@park2018multimodal; @inceoglu2021fino] 以 AUC／正確率報告，本專案以門檻法報單一操作點的誤報／漏報——T605 補上 ROC [@fawcett2006introduction]。「依失敗類型配置專門偵測器」與 Sentinel [@agia2024unpacking] 相同；門檻只用標稱回合設定屬 FAIL-Detect [@xu2025can] 的無失敗資料設定。 |
| 3 | 恢復策略：偵測種類 → 重抓／退離抬高重新規劃／等待張開／重放／升級，持握中不放掉物件；RL＋監督器 → 腳本退路；腳本暫態 45.9 → 97.9 %、永久故障 400/400 升級、RL 60.6 → 91.4 %（[T208c](../test-reports/2026-12-05_T208c.md)） | [@dilello2013bayesian; @pastor2011skill; @saunders2017trial; @knepper2015recovering] | 同類 | 「偵測分類 → 針對錯誤的恢復」是 Di Lello 等指出的方向；退路監督器與 RL 訓練中的人員介入者 [@saunders2017trial] 同構，但用於部署。近年 LLM／VLM 方法 [@huang2023inner; @liu2023reflect; @ren2023robots; @duan2024aha; @zhou2024code] 以語言推理產生偵測、解釋、恢復與求助，本專案的恢復為可列舉規則、每次失敗有確定診斷碼。 |
| 4 | 工作站整合：技能內監控＋恢復＋升級分支（完工盤點、無可行動作安全網）；暫態故障成功 50.0 → 88.6 %、靜默失敗 16 → 0、永久故障 11/11 帶診斷停止（[T208d](../test-reports/2026-12-06_T208d.md)） | [@colledanchise2017how; @pedersen2016robot; @avizienis2004basic; @honig2018understanding] | 延伸 | 以行為樹組合在不改原樹下加入監控分支（標稱逐位元相同），對應「組合下性質保持」；以「靜默失敗」為主要指標對應可靠性術語中未被偵測的失效。本次檢索未見在同一工作站上以配對故障注入量化「靜默失敗 → 帶診斷升級」轉換的研究。 |
| 5 | 故障注入平台：六類可組合故障（位移、滑脫、雜訊突增、延遲、力矩降額、夾爪）、觸發與持續時間、獨立亂數串流；3600 回合、同種子 180/180 逐位元重現（[T301](../test-reports/2026-12-05_T301.md)） | [@natella2016assessing; @hutchison2018robustness; @jha2019ml; @afzal2020study] | 同類（物理層） | 刻意注入、追求故障代表性與可重現是軟體故障注入的核心 [@natella2016assessing]；本專案注入的是物理層擾動，與 ASTAA 的軟體介面注入互補 [@hutchison2018robustness]。DriveFI 顯示搜尋式注入比隨機注入更快找出安全關鍵故障 [@jha2019ml]，本專案目前為命名情境與隨機取樣，最壞情況搜尋未做。故障參數（滑脫力、延遲、降額比例）為假設值，代表性未以實機故障統計校正。 |
| 6 | 長時程班次：輸送帶來料、零壓力累積、分類／上下料／碼垛；12 班（模擬 6 小時）0 警報；完工間隔 47.87 ± 0.30 s vs 元件模型 47.48 s；有限時窗 Little 恆等式（[T305a](../test-reports/2026-12-08_T305a.md)） | [@little1961proof; @negahban2014simulation; @muchiri2008performance; @heo2023furniturebench] | 同類（評估方法）＋延伸（物理模擬中驗證） | 以排隊理論與瓶頸模型驗證物理模擬的產出是製造系統分析的標準做法；長時程操作基準 [@heo2023furniturebench] 以單一任務成功率為單位，本專案以班次 KPI 為單位。 |
| 7 | 隨機故障班次：Poisson 故障、人員介入模型、損失模型 ΔN = Σmax(0, D_i − r_i)/T_c；55 個故障偵測 55/55、自動恢復 48/55（87.3 %）、人員介入 7 次、成品損失量測 25 vs 模型 23.46 件（[T305b](../test-reports/2026-12-09_T305b.md)） | [@avizienis2004basic; @muchiri2008performance; @eysenbach2017leave; @jha2019ml] | 延伸 | 可用率、自動恢復率、人員介入次數分別對應可靠性與 OEE 的指標；故障以隨機取樣注入，屬 DriveFI 的隨機基準。本次檢索未見「實體模擬工作站＋隨機故障注入＋班次 KPI＋解析損失模型對照」的組合，是 P1 的主要貢獻候選。 |
| 8 | SSM 安全層：ISO/TS 15066 保護分離距離與允許速度、剛體速度上界（3810 樣本 0 次低估）、路徑一致時間縮放與凍結前瞻窗的停止律（停止試驗 120/120）、最壞闖入 192 回合 0 接觸（[T306a](../test-reports/2026-12-11_T306a.md)） | [@marvel2017implementing; @marvel2013performance; @zanchettin2013path; @lucci2020combining; @byner2019dynamic] | 沿用（公式）＋同類（縮放） | 保護距離公式依 Marvel & Norcross；路徑一致的速度縮放與 Zanchettin 等、Lucci 等、Pupa 等 [@pupa2024efficient] 同類（後者以 MPC 最佳化並利用冗餘度）；速度上界未用運動方向（Byner 等已用）→ T606。人員以定速最壞情況的膠囊表示，比可達集合 [@pereira2018overapproximative] 或掃掠體積預測 [@ragaglia2018trajectory] 保守。 |
| 9 | 班次中的人機協作：換箱／換板／介入改為人員實際走入、介入不停線；ssm／zone／stop 0 接觸，總產出相對不減速 −8.0／−12／−13 %（[T306b](../test-reports/2026-12-11_T306b.md)） | [@byner2019dynamic; @svarny2019safe; @kumar2019speed; @villani2018survey] | 同類（結論一致）＋延伸（班次層級） | 「連續 SSM 產能優於分區與固定保護區」與 Byner 等的機台上下料實測一致；本專案把 SSM 放進含故障與人員介入的整個班次評估產能，且安全監控世界模型是只讀的數位分身 [@tao2019digital]，物理世界逐位元不變。 |
| 10 | 驗證流程中發現的模擬器假象與測試平台缺陷（[F003](../test-reports/2026-12-09_F003.md) 接觸流形鎖死、[F005](../test-reports/2026-12-10_F005.md) 注入器把物件瞬移進治具） | [@timperley2018crashing; @afzal2020study; @hutchison2018robustness] | 同類 | 機器人錯誤多可在模擬中重現 [@timperley2018crashing]，但本專案也發現「錯誤來自模擬器或注入器本身」的反例；系統性的文獻整理留待 T503（模擬器接觸模型與可重現性）。 |

**小結**：本專案主動判斷層的各元件在文獻中都有對應——行為樹語意、廣義動量觀測器與 SSM 公式為直接沿用；
恢復、故障注入與協作安全的速度縮放屬同類方法。延伸之處在於**評估方式**：在同一個物理模擬工作站上，以配對故障注入量化「靜默失敗 → 帶診斷升級」、
以隨機故障班次量測可用率／自動恢復率／人員介入並與解析損失模型對照，並把 SSM 放進含故障與人員介入的班次。
本次 70 篇中，失敗偵測研究多以單一技能或策略的資料集報告偵測率 [@park2018multimodal; @inceoglu2021fino; @dong2019maintaining; @agia2024unpacking]，
故障注入研究多在軟體介面或自駕車 [@hutchison2018robustness; @jha2019ml]，長時程評估多為單一複雜任務 [@heo2023furniturebench]，
SSM 的產能評估多為短時間任務試驗 [@byner2019dynamic; @svarny2019safe]。

## 5. 文獻缺口、對 Phase 7 與論文 P1 的啟示

1. **T605 學習式失敗偵測器**：以 Park 等 [@park2018multimodal]（LSTM-VAE、狀態相依門檻、AUC）與 FINO-Net [@inceoglu2021fino] 為方法參照，
   沿用 T208b 的校正／測試種子切分，以 ROC [@fawcett2006introduction] 比較門檻法；Rodriguez 等 [@rodriguez2010failure] 支持「便宜感測器＋分類」可行；
   只用標稱回合時，可依 FAIL-Detect [@xu2025can] 以 conformal prediction 設門檻並給出誤報率保證。
   須同時報告偵測延遲（本專案掉落偵測 3–7 ms，[T208d](../test-reports/2026-12-06_T208d.md)），因為恢復的成敗取決於偵測時機。
2. **T606 SSM 方向性速度上界與等待姿態**：Byner 等 [@byner2019dynamic] 已以運動方向放寬速度上限並在機台上下料量到產能增益；
   安全性證明可參考可達集合過度近似 [@pereira2018overapproximative] 與控制障礙函數 [@ames2019control] 的形式化；
   共用工作點時「任何策略都只能停」的情況，可考慮修改路徑 [@flacco2012depth; @ragaglia2018trajectory] 而不只縮放速度。
3. **T607 what-if 工具**：以 Little 定理 [@little1961proof] 與 OEE 損失分解 [@muchiri2008performance] 定義輸出指標，製造模擬文獻 [@negahban2014simulation] 與數位分身 [@tao2019digital] 為定位；
   模型 vs 模擬的誤差統計是相對於純離散事件模擬的附加價值。
4. **論文 P1 定位（初步，正式缺口分析在 T504）**：可主張的貢獻候選為「工廠工作站主動判斷層的**整合評估方法**」——只讀感測偵測＋規則式恢復＋升級，
   以配對故障注入與隨機故障班次量化靜默失敗、可用率與人員介入，並以解析模型（恢復時間、瓶頸損失）對照。
   需避免的過度主張：行為樹、動量觀測器、SSM 公式本身不是貢獻；人員修復時間與 SSM 參數為假設值；全部結果來自模擬。
5. **人員介入的建模**：本專案以固定修復時間表示人員（[T305b](../test-reports/2026-12-09_T305b.md)），HRI 文獻 [@honig2018understanding; @knepper2015recovering] 指出診斷訊息的可理解性
   與求助方式會影響修復時間與成效；P1 的限制段應說明此點。

## 6. 剔除紀錄

<!-- auto:rejects -->
| 候選 | 識別碼 | 結果 | 原因 | 處置 |
|---|---|---|---|---|
| `colledanchise2018behavior` | arxiv:1709.00084 | mismatch | 標題不符（比值 0.805：Behavior Trees in Robotics and AI: An Introduction） | 只剔除此識別碼（其他權威紀錄符合） |
<!-- /auto:rejects -->

## 附錄 A：可比較數據原句（arXiv 摘要逐字）

<!-- auto:evidence -->
- [@iovino2022survey]（arXiv:2005.05842v2 摘要）
  - FSM 擴展性差、難以擴充與重用：“the Finite State Machines (FSM) that they used scaled poorly and were difficult to extend, adapt and reuse”
- [@ghzouli2020behavior]（arXiv:2010.06256v2 摘要）
  - 語言未完整規範、各專案自行擴充：“We find that Behavior Trees are a pragmatic language, not fully specified, allowing projects to extend it even for just one model”
- [@colledanchise2021implementation]（arXiv:2106.15227v1 摘要）
  - 部分特性取決於函式庫實作：“While there is broad consensus on how BTs work, some characteristics rely on the implementation choices done in the specific software library used”
- [@paxton2017costar]（arXiv:1611.06145v1 摘要）
  - 行為樹編輯器整合分割與位姿估測：“Our Behavior Tree-based task editor integrates high-level information from known object segmentation and pose estimation with spatial reasoning and robot actions to create robust task plans”
- [@colledanchise2019towards]（arXiv:1611.00230v2 摘要）
  - 被撤銷就重做、被協助就跳過，不需重新規劃：“If an external agent undoes an action the robot reexecutes it without re-planning, and if an external agent helps the robot, it skips the corresponding actions, again without replanning”
- [@styrud2022combining]（arXiv:2103.09036v1 摘要）
  - 規劃＋學習勝過單用：“combining planning and learning performs well on a variety of robotic assembly problems and outperforms both of the base methods used separately”
- [@garrett2021integrated]（arXiv:2010.01083v1 摘要）
  - 離散任務＋離散連續規劃＋連續運動規劃：“TAMP problems contain elements of discrete task planning, discrete-continuous mathematical programming, and continuous motion planning”
- [@park2018multimodal]（arXiv:1711.00614v1 摘要）
  - 1,555 次執行、12 類異常、AUC 0.8710 高於 5 個基準：“For evaluations with 1,555 robot-assisted feeding executions including 12 representative types of anomalies, our detector had a higher area under the receiver operating characteristic curve (AUC) of 0.8710 than 5 other baseline detectors from the literature”
- [@inceoglu2021fino]（arXiv:2011.05817v2 摘要）
  - 偵測 98.60 %、分類 87.31 %：“FINO-Net achieves 98.60% detection and 87.31% classification accuracy on our novel dataset”
  - 229 筆實機資料：“a multimodal dataset, containing 229 real-world manipulation data recorded with a Baxter robot”
- [@calandra2018more]（arXiv:1805.11085v2 摘要）
  - 約 6,450 次抓取：“We train our model with data from about 6,450 grasping trials on a two-finger gripper equipped with GelSight high-resolution tactile sensors on each finger”
- [@dong2019maintaining]（arXiv:1810.13381v1 摘要）
  - 10 物件 240 次、86.25 %：“We test the method on 10 objects 240 times and achieve 86.25% detection accuracy”
  - 24 Hz、平移與旋轉初期滑動：“The method can detect both translational and rotational incipient slip without any prior knowledge of the object at 24 Hz”
- [@ren2023robots]（arXiv:2307.01928v2 摘要）
  - 統計保證＋最小化求助：“KnowNo builds on the theory of conformal prediction to provide statistical guarantees on task completion while minimizing human help in complex multi-step planning settings”
- [@huang2023inner]（arXiv:2207.05608v1 摘要）
  - 閉環語言回饋在 3 個領域顯著提升完成率：“We find that closed-loop language feedback significantly improves high-level instruction completion on three domains”
- [@liu2023reflect]（arXiv:2306.15724v4 摘要）
  - RoboFail 失敗資料集：“we create the RoboFail dataset with a variety of tasks and failure scenarios”
- [@diehl2022why]（arXiv:2204.04483v2 摘要）
  - sim2real 70 %／72 %：“The obtained causal models reach a sim2real accuracy of 70% and 72%, respectively”
- [@eysenbach2017leave]（arXiv:1711.06782v1 摘要）
  - 大幅減少人工重置：“proper use of the reset policy can greatly reduce the number of manual resets required to learn a task”
- [@saunders2017trial]（arXiv:1707.05173v1 摘要）
  - 簡單災難可全部防止：“When the class of catastrophes is simple, we are able to prevent all catastrophes without affecting the agent's learning”
- [@gupta2021reset]（arXiv:2104.11203v1 摘要）
  - 多任務設定緩解免重置學習：“an appropriately chosen multi-task RL setting actually alleviates the reset-free learning challenge”
- [@jha2019ml]（arXiv:1907.01051v1 摘要）
  - 不到 4 小時 561 個 vs 隨機注入數週找不到：“DriveFI found 561 safety-critical faults in less than 4 hours. In comparison, random injection experiments executed over several weeks could not find any safety-critical faults”
- [@heo2023furniturebench]（arXiv:2305.12821v1 摘要）
  - 200 多小時、5000 多個示範：“we provide 200+ hours of pre-collected data (5000+ demonstrations), 3D printable furniture models, a robotic environment setup guide, and systematic task initialization”
- [@kumar2019speed]（arXiv:1904.07379v1 摘要）
  - 3 組連桿上的測距陣列：“using three time-of-flight ranging sensor arrays fastened to the robot links”
- [@svarny2019safe]（arXiv:1908.03046v2 摘要）
  - 越過門檻 → 降到 PFL 速度：“robot operates at full speed until a distance threshold between any robot and human body part is crossed; then, reduced robot speed per power and force limiting is triggered”
- [@ames2019control]（arXiv:1903.11199v1 摘要）
  - 驗證並強制安全性質：“their use to verify and enforce safety properties in the context of (optimization based) safety-critical controllers”
- [@duan2024aha]（arXiv:2410.00371v1 摘要）
  - 在模擬中程序化擾動成功示範產生失敗資料：“FailGen achieves this by procedurally perturbing successful demonstrations from simulation”
  - 比次佳模型高 10.3 %：“It surpasses the second-best model (GPT-4o in-context learning) by 10.3%”
- [@agia2024unpacking]（arXiv:2410.04640v2 摘要）
  - 多偵測 18 %：“Sentinel detects 18% more failures than using either of the two detectors alone”
  - 互補偵測器結合提高正確率：“combining complementary detectors leads to significantly higher accuracy at failure detection”
- [@xu2025can]（arXiv:2503.08558v3 摘要）
  - 只用成功資料、序列 OOD 偵測：“To accurately identify failures from successful training data alone, we frame the problem as sequential out-of-distribution (OOD) detection”
- [@zhou2024code]（arXiv:2412.04455v3 摘要）
  - 成功率 +28.7 %、執行時間 −31.8 %：“CaM achieves a 28.7% higher success rate and reduces execution time by 31.8% under severe disturbances compared to baselines”
<!-- /auto:evidence -->

## 附錄 B：非 arXiv 摘要的內容依據

<!-- auto:basis -->
- [@colledanchise2018behavior]：OpenAlex 摘要（未入庫）（出版社書介）；arXiv:1709.00084 標題多「: An Introduction」，比值未達門檻而未掛載
- [@colledanchise2017how]：OpenAlex 摘要（未入庫）
- [@marzinotto2014towards]：OpenAlex 摘要（未入庫）
- [@rovida2017extended]：OpenAlex 摘要（未入庫）
- [@pedersen2016robot]：WebSearch 結果（Aalborg 大學 VBN 與 Lund 大學出版紀錄的摘要要點；ScienceDirect 對自動請求回 403）
- [@ingrand2017deliberation]：WebSearch 結果（HAL 預印本 hal-01137921 摘要）
- [@deluca2003actuator]：OpenAlex 摘要（未入庫）；Crossref 紀錄無出版日期欄位，年份取自同一紀錄的論文集名稱
- [@deluca2005sensorless]：OpenAlex 摘要（未入庫）；Crossref 紀錄無出版日期欄位，年份取自同一紀錄的論文集名稱
- [@deluca2006collision]：OpenAlex 摘要（未入庫）
- [@haddadin2017robot]：OpenAlex 摘要（未入庫）
- [@rodriguez2010failure]：OpenAlex 摘要（未入庫）
- [@romano2011human]：OpenAlex 摘要（未入庫）
- [@pastor2011skill]：OpenAlex 摘要（未入庫）
- [@khalastchi2019fault]：OpenAlex 摘要（未入庫）
- [@fawcett2006introduction]：Semantic Scholar 紀錄（TLDR）與 Pattern Recognition Letters 出版紀錄
- [@dilello2013bayesian]：OpenAlex 摘要（未入庫）
- [@pettersson2005execution]：WebSearch 結果（索引網站轉載的摘要要點；ScienceDirect 對自動請求回 403）
- [@knepper2015recovering]：Semantic Scholar 摘要（未入庫）
- [@honig2018understanding]：OpenAlex 摘要（未入庫）
- [@avizienis2004basic]：OpenAlex 摘要（未入庫）
- [@natella2016assessing]：OpenAlex 摘要（未入庫）
- [@afzal2020study]：OpenAlex 摘要（未入庫）
- [@timperley2018crashing]：OpenAlex 摘要（未入庫）
- [@hutchison2018robustness]：OpenAlex 摘要（未入庫）
- [@little1961proof]：OpenAlex 摘要（未入庫）
- [@muchiri2008performance]：OpenAlex 摘要（未入庫）
- [@negahban2014simulation]：WebSearch 結果（Penn State Pure 出版紀錄的摘要；ScienceDirect 對自動請求回 403）
- [@tao2019digital]：OpenAlex 摘要（未入庫）
- [@marvel2017implementing]：Semantic Scholar 摘要（未入庫）
- [@marvel2013performance]：OpenAlex 摘要（未入庫）
- [@villani2018survey]：Semantic Scholar 摘要（未入庫）
- [@haddadin2009requirements]：OpenAlex 摘要（未入庫）
- [@zanchettin2016safety]：OpenAlex 摘要（未入庫）
- [@zanchettin2013path]：OpenAlex 摘要（未入庫）
- [@lasota2017survey]：OpenAlex 摘要（未入庫）
- [@byner2019dynamic]：Semantic Scholar 摘要（未入庫）
- [@lucci2020combining]：OpenAlex 摘要（未入庫）
- [@matthias2011safety]：OpenAlex 摘要（未入庫）
- [@rosenstrauch2018human]：OpenAlex 摘要（未入庫）
- [@flacco2012depth]：OpenAlex 摘要（未入庫）
- [@pereira2018overapproximative]：OpenAlex 摘要（未入庫）
- [@ragaglia2018trajectory]：Semantic Scholar 摘要（未入庫）
- [@pupa2024efficient]：OpenAlex 摘要（未入庫）
<!-- /auto:basis -->
