# T501 文獻檢索 A：傳統規劃控制 vs 強化學習的操作任務

- 範圍：sim-to-real 與現實落差、domain randomization（DR）、示範學習（行為複製、RL＋示範、離線資料）、
  RL 演算法的樣本效率與運算預算、傳統規劃控制與 RL 的定量比較與混合架構。
- 用途：為 Phase 7 實驗（T601–T604）與論文 P2（T802）定位；指出本專案 [T207a](../test-reports/2026-12-02_T207a.md)／
  [T207b](../test-reports/2026-12-03_T207b.md)／[T207c](../test-reports/2026-12-03_T207c.md)／[T303](../test-reports/2026-12-07_T303.md)
  結論與文獻一致或矛盾之處（第 4 節）。
- 書目：[refs.bib](refs.bib)（只由權威紀錄產生）；候選與查核紀錄：[T501_sources.json](data/T501_sources.json)、
  [T501_verify.json](data/T501_verify.json)；引用格式 `[@key]`。
- 測試報告：[2026-12-18_T501](../test-reports/2026-12-18_T501.md)。

## 1. 查核方法

每筆候選先寫下識別碼（DOI、arXiv 編號或出版頁 URL）與「預期的標題／第一作者／年份」，再由
[`scripts/lit_verify.py`](../../scripts/lit_verify.py) 逐一查權威紀錄（規則與程式見 [`sixaxis/literature.py`](../../sixaxis/literature.py)）：

| 識別碼 | 權威來源 | 取得欄位 |
|---|---|---|
| DOI | Crossref REST API `api.crossref.org/works/<doi>` | 標題、作者、issued/print/online 年份、期刊/會議、卷期頁、出版者 |
| arXiv | arXiv API `export.arxiv.org/api/query?id_list=` | 標題、作者、首版年份、摘要（arXiv 後設資料為 CC0，摘要入庫供證據比對） |
| 出版頁 | PMLR／JMLR／NeurIPS 頁面的 `citation_*` meta 標籤 | 標題、作者、出版日期、會議/期刊、頁碼 |

- **比對**：正規化標題的 SequenceMatcher 比值 ≥ 0.93、第一作者姓氏（去重音、小寫）相同、預期年份 ∈ 紀錄年份；三項皆符合才算「符合」。
- **通過**：至少一個權威紀錄符合。不符的識別碼一律剔除並記錄（例：預印本標題與期刊版不同時，arXiv 編號不掛在期刊版條目上）；
  沒有任何符合紀錄的候選整筆不列入，**不以搜尋結果或記憶補寫**。
- **書目**：BibTeX 只由權威紀錄產生（[`scripts/lit_write.py`](../../scripts/lit_write.py)），`note` 欄寫查核日期與來源 URL。
- **可比較數據**：表中「可比較數據」欄每一項都附英文原句（附錄 A），原句須逐字出現在入庫的 arXiv 摘要中，數據欄的數字須出現在原句中；
  「一句話貢獻」中的數字須出現在該篇 arXiv 摘要中；「與本專案的關係」中的數字須出現在所連的本專案報告中（`tests/test_literature.py` 離線檢查）。
- 無 arXiv 摘要的條目（期刊版、出版頁）其內容依據列於附錄 B。

## 2. 查核統計與分布

<!-- auto:stats -->
| 項目 | 數量 |
|---|---|
| 候選文獻 | 69 |
| 識別碼查詢（DOI 44／arXiv 61／出版頁 18） | 123 |
| 查詢結果：符合／不符／查無 | 118／5／0 |
| **通過（列入）** | **68** |
| 剔除（整筆不列入） | 1 |
| 通過條目中被剔除的次要識別碼 | 4 |
| 可比較數據原句：逐字見於 arXiv 摘要 | 70/70 |
| 連網查核：HTTP 請求／耗時 | 123／220.1 s |
<!-- /auto:stats -->

**年份 × 類別**（以權威紀錄年份計；2015 年以前者為經典例外）：

<!-- auto:years -->
| 類別 | ≤ 2014 | 2015–17 | 2018–20 | 2021–23 | 2024– | 合計 |
|---|---|---|---|---|---|---|
| A Sim-to-real 與現實落差 | 2 | 0 | 7 | 3 | 0 | 12 |
| B Domain randomization 與非對稱資訊 | 0 | 2 | 4 | 0 | 0 | 6 |
| C 示範學習：模仿、RL＋示範、離線資料 | 2 | 1 | 5 | 5 | 0 | 13 |
| D RL 演算法、樣本效率與運算預算 | 1 | 5 | 8 | 6 | 2 | 22 |
| E 傳統規劃控制 vs RL：定量比較與混合架構 | 0 | 2 | 6 | 5 | 2 | 15 |
| 合計 | 5 | 10 | 30 | 19 | 4 | 68 |
<!-- /auto:years -->

## 3. 分類文獻表

### A. Sim-to-real 與現實落差

從演化機器人的「現實落差」（雜訊、可轉移性）到深度 RL 的 sim-to-real 綜述，以及「在模型難寫的領域，模擬訓練的 RL 勝過人工設計控制器」的足式機器人結果。

<!-- auto:cat:A -->
| 文獻 | 出處 | 一句話貢獻 | 與本專案的關係 | 可比較數據 |
|---|---|---|---|---|
| Jakobi et al. 1995 [@jakobi1995noise] | Advances in Artificial Life（LNCS） | 以 Khepera 機器人實驗顯示：模擬中加入實際量級的雜訊時，演化控制器在模擬與實機的行為對應最好。 | 本專案 [T205](../test-reports/2026-11-29_T205_final.md) DR 也加入物件位姿觀測雜訊；但 [T207b](../test-reports/2026-12-03_T207b.md) 顯示觀測雜訊下的穩健度主要取決於狀態估測而非控制方法。 | — |
| Koos et al. 2013 [@koos2013transferability] | IEEE TEVC | 把「可轉移性」（以代理模型估計的模擬–現實差異）與適應度一起做多目標最佳化，只需約十次實機實驗。 | 對應本專案「模擬器假象」的問題意識：最有效率的模擬解常利用建模不良的現象（[F003](../test-reports/2026-12-09_F003.md)、[F005](../test-reports/2026-12-10_F005.md)）；本專案以受控試驗與 QA 抓出而非以實機評估。 | — |
| Zhao et al. 2020 [@zhao2020sim] | SSCI | 整理深度 RL sim-to-real 的五類方法：domain randomization、domain adaptation、模仿學習、meta-learning、知識蒸餾。 | 本專案 Phase 3 用到其中 DR（[T205](../test-reports/2026-11-29_T205_final.md)）與示範（[T204](../test-reports/2026-11-26_T204.md)）；可作為 P2 論文定位 sim-to-sim 失配實驗（[T303](../test-reports/2026-12-07_T303.md)）的分類框架。 | 五類方法<sup>[E]</sup> |
| Hofer et al. 2021 [@hofer2021sim2real] | IEEE T-ASE | IEEE T-ASE 專刊社論：指出模擬器在摩擦、衝擊、變形等物理現象的建模仍不足，是自動化中 sim2real 的核心挑戰。 | 本專案的接觸類結論（夾持 [T005](../test-reports/2026-11-03_T005.md)、插入 [T109](../test-reports/2026-11-18_T109.md)、鬆爪鎖死 [F003](../test-reports/2026-12-09_F003.md)）都依賴 PyBullet 接觸模型，正是此文所指的弱點；T601 以 MuJoCo 交叉驗證。 | — |
| Muratore et al. 2022 [@muratore2022robot] | Front. Robot. AI | 以 domain randomization 為主軸的 sim-to-real 綜述，強調模擬器「依構造必然不完美」。 | 本專案 [T205](../test-reports/2026-11-29_T205_final.md) 的 DR 範圍（尺寸、質量、摩擦、夾持力、伺服頻寬）與 [T303](../test-reports/2026-12-07_T303.md) 的失配掃描可用此文的分類描述；T604 將把延遲納入 DR。 | 模擬器必然不完美<sup>[E]</sup> |
| Tan et al. 2018 [@tan2018sim] | RSS XIV | 四足步態 sim-to-real：以系統識別、精確致動器模型與「模擬延遲」改善模擬，再以隨機化物理環境學穩健控制器。 | 其成功配方包含模擬延遲；本專案 DR 未納入延遲，[T303](../test-reports/2026-12-07_T303.md) 延遲 b50 為腳本 166 ms vs RL 94／95 ms，與此文一致地指向「延遲需進訓練分布」（T604）。 | 系統識別＋致動器模型＋模擬延遲<sup>[E]</sup> |
| Hwangbo et al. 2019 [@hwangbo2019learning] | Science Robotics | 在模擬中訓練神經網路策略並轉移到 ANYmal 四足機器人，速度追蹤、跑速與跌倒恢復超越先前方法。 | 代表「模型難寫」領域中 RL 勝過人工設計控制器；本專案的結構化工廠取放有精確模型，[T207a](../test-reports/2026-12-02_T207a.md) 結論相反（傳統 100 % vs RL 87.5 %），差異來自任務性質。 | 速度追蹤、跑速、跌倒恢復勝過先前方法<sup>[E]</sup> |
| Lee et al. 2020 [@lee2020learning] | Science Robotics | 以本體感覺訊號的神經網路控制器（模擬中 RL 訓練）在泥、雪、碎石等未見地形零樣本泛化，並指出傳統狀態機控制器複雜度高而穩健度不足。 | 與本專案結論形成對比：在非結構化地形 RL 的穩健度勝過狀態機；本專案結構化取放中，腳本 FSM 對擾動反而較穩健（[T207b](../test-reports/2026-12-03_T207b.md)、[T303](../test-reports/2026-12-07_T303.md)）。 | 傳統控制器＝複雜狀態機<sup>[E]</sup>；訓練分布外仍穩健<sup>[E]</sup> |
| Kumar et al. 2021 [@kumar2021rma] | RSS XVII | RMA：基礎策略＋適應模組，於模擬中訓練、不微調即部署，能在數分之一秒內適應地形與負載變化。 | 以觀測歷史推估潛在動力學參數，是 [T303](../test-reports/2026-12-07_T303.md) 建議「觀測加入動作歷史」與 T603 的直接文獻依據。 | 數分之一秒內適應<sup>[E]</sup> |
| Andrychowicz et al. 2020 [@andrychowicz2020learning] | IJRR | 在大量隨機化（摩擦、外觀等）的模擬中以分散式 RL 訓練 Shadow 手的視覺物體翻轉策略，完全在模擬訓練即轉移到實機。 | 大規模 DR＋大算力的代表；本專案單核 CPU 預算（[T207c](../test-reports/2026-12-03_T207c.md) 共 24.5 核·時）下 DR 未帶來增益（[T205](../test-reports/2026-11-29_T205_final.md)），算力規模差距是解讀時的前提。 | — |
| James et al. 2019 [@james2019sim] | CVPR | RCAN 把隨機化渲染影像轉成標準模擬影像，抓取零樣本轉移 70 %，加 5,000 次實機抓取微調達 91 %。 | 提供「視覺 DR 單獨使用效果有限」的定量證據；本專案 [T302a](../test-reports/2026-12-06_T302a.md) 發現 RL 的瓶頸是對觀測分布改變的敏感度而非感知精度，方向一致。 | 零樣本 70 %<sup>[E]</sup>；5,000 次實機抓取後 91 %<sup>[E]</sup> |
| Chebotar et al. 2019 [@chebotar2019closing] | ICRA | SimOpt：以少量實機回合調整模擬參數分布，取代手動設定 DR 範圍。 | 本專案 DR 範圍為手動設定且未納入延遲（[T205](../test-reports/2026-11-29_T205_final.md)、[T303](../test-reports/2026-12-07_T303.md)）；自動調整分布是 T604 之外可考慮的方向。 | 以實機回合調整 DR 分布<sup>[E]</sup> |
<!-- /auto:cat:A -->

### B. Domain randomization 與非對稱資訊

DR 的視覺（Tobin、Sadeghi）與動力學（Peng）兩條線、均勻 DR 的高變異問題（Mehta）與非對稱 actor-critic（Pinto）。

<!-- auto:cat:B -->
| 文獻 | 出處 | 一句話貢獻 | 與本專案的關係 | 可比較數據 |
|---|---|---|---|---|
| Tobin et al. 2017 [@tobin2017domain] | IROS | 以隨機化渲染訓練物件定位網路，只用模擬影像即在真實影像達 1.5 cm 精度並完成抓取，開創 domain randomization。 | 本專案 [T205](../test-reports/2026-11-29_T205_final.md) 的 DR 直接引用此文；其 1.5 cm 定位精度遠粗於本專案俯視相機的 0.25 mm 誤差（[T302a](../test-reports/2026-12-06_T302a.md)），兩者任務尺度不同。 | 定位 1.5 cm<sup>[E]</sup> |
| Peng et al. 2018 [@peng2018sim] | ICRA | 訓練時隨機化模擬器動力學，使推物策略不需實機訓練即可轉移，且對顯著的標定誤差穩健。 | 本專案 [T205](../test-reports/2026-11-29_T205_final.md) 隨機化質量、摩擦、伺服頻寬但 [T303](../test-reports/2026-12-07_T303.md) 顯示 DR 沒有換到動態失配穩健度（35 條件無一顯著）；差異可能在於失配超出 DR 範圍（延遲、ω_n ≤ 5）。 | 動力學隨機化 → 適應不同動力學<sup>[E]</sup>；對標定誤差穩健<sup>[E]</sup> |
| Mehta et al. 2020 [@mehta2020active] | CoRL（PMLR 100） | 實證顯示均勻取樣的 DR 可能產生次佳且高變異的策略，提出主動學習取樣分布的 Active DR。 | 與 [T205](../test-reports/2026-11-29_T205_final.md) 一致：均勻 DR 沒有帶來可量測的穩健度增益（交互作用 -1.5 ± 3.6 pp），且種子間變異大。 | 均勻 DR → 次佳、高變異<sup>[E]</sup> |
| Sadeghi & Levine 2017 [@sadeghi2017cad2rl] | RSS XIII | CAD2RL：只用高度隨機化渲染的 CAD 模型訓練單目避障飛行策略，零真實影像轉移到四旋翼。 | 視覺 DR 的早期例證；本專案 RL 觀測為物件位姿而非影像（[T302a](../test-reports/2026-12-06_T302a.md) 以相機估測取代），視覺 DR 不適用，屬背景文獻。 | 不需高保真模擬<sup>[E]</sup> |
| Pinto et al. 2018 [@pinto2018asymmetric] | RSS XIV | 非對稱 actor-critic：critic 用模擬完整狀態、actor 只用影像，顯著改善部分可觀測下的學習。 | 本專案 [T302b](../test-reports/2026-12-06_T302b.md) 以 `sixaxis/asym.py` 實作同一想法用於感知觀測微調，未消除效能下降；P2 論文可報告此負面結果與條件差異。 | 非對稱輸入顯著改善<sup>[E]</sup> |
| Matas et al. 2018 [@matas2018sim] | CoRL（PMLR 87） | 以 DR 在模擬中訓練布料操作（摺毛巾、掛布），未見過真實可變形物即部署成功。 | 屬接觸與可變形物 DR 的延伸；本專案物件皆為剛體，背景文獻。 | 純模擬 DR 訓練即部署<sup>[E]</sup> |
<!-- /auto:cat:B -->

### C. 示範學習：模仿、RL＋示範、離線資料

本專案 T204／T206b 的「示範預填＋Q-filter BC＋TD3+BC 尺度」由這一系列組成；近年行為複製（ACT、Diffusion Policy）與 RL＋離線資料（RLPD）列為延伸。

<!-- auto:cat:C -->
| 文獻 | 出處 | 一句話貢獻 | 與本專案的關係 | 可比較數據 |
|---|---|---|---|---|
| Argall et al. 2009 [@argall2009survey] | RAS | 機器人示範學習（LfD）的經典綜述。 | 本專案的示範皆來自腳本策略（[T204](../test-reports/2026-11-26_T204.md)、[T206b](../test-reports/2026-12-02_T206b.md)），屬程式化示範者；人類示範的議題（示範品質）見 Mandlekar 等。 | — |
| Ross et al. 2011 [@ross2011reduction] | AISTATS（PMLR 15） | DAgger：把模仿學習化為無悔線上學習，處理行為複製在自身誘導分布下的誤差累積。 | 本專案示範型 RL 只做離線示範預填（[T204](../test-reports/2026-11-26_T204.md)），未做互動式資料聚合；腳本 FSM 可當專家查詢，DAgger 是 P2 可補的基準。 | 在自身誘導分布下保證效能<sup>[E]</sup> |
| Ravichandar et al. 2020 [@ravichandar2020recent] | Annu. Rev. Control Robot. Auton. Syst. | 近年 LfD 綜述：當理想行為難以程式化、也難寫成最佳化問題但可示範時，LfD 最有吸引力。 | 反向印證本專案情境：取放行為「容易程式化」（腳本 17–63 行，[T207c](../test-reports/2026-12-03_T207c.md)），因此示範學習的優勢不明顯。 | — |
| Vecerik et al. 2017 [@vecerik2017leveraging] | arXiv:1707.08817 | DDPGfD：示範與互動資料共用重播緩衝並以優先重播自動調比例，稀疏獎勵插入任務勝過 DDPG。 | 本專案 [T204](../test-reports/2026-11-26_T204.md) 的「示範預填緩衝」與此同類；SACBC 另加示範專屬緩衝（`sixaxis/sacbc.py`）。 | 4 個插入任務 DDPGfD > DDPG<sup>[E]</sup> |
| Nair et al. 2018 [@nair2018overcoming] | ICRA | 以示範克服稀疏獎勵探索問題（DDPG＋HER＋BC 損失＋Q-filter），模擬疊方塊等多步任務加速一個數量級。 | 本專案 SACBC 的 Q-filter BC 直接採用此文（[T204](../test-reports/2026-11-26_T204.md)）；但 [T206b](../test-reports/2026-12-02_T206b.md) 帶物越障中 SACBC 0.3 ± 0.6 % 未突破瓶頸，與此文的成功形成對比。 | 加速一個數量級<sup>[E]</sup> |
| Hester et al. 2018 [@hester2018deep] | AAAI | DQfD：結合 TD 更新與示範動作的監督分類，小量示範大幅加速 DQN 學習。 | 離散動作版本的「RL＋示範」；本專案為連續控制（SAC），作為示範型 RL 譜系的背景。 | 基準需 83 百萬步才追上<sup>[E]</sup> |
| Rajeswaran et al. 2018 [@rajeswaran2018learning] | RSS XIV | 24 自由度靈巧手：無模型 RL 可從頭學會，加入少量人類示範使樣本量降到相當於數小時機器人經驗，且更穩健。 | 與 [T204](../test-reports/2026-11-26_T204.md) 一致：示範預填是本專案 place 任務 RL 能收斂的關鍵（無示範 SAC 0–2 %，[T207c](../test-reports/2026-12-03_T207c.md)）。 | 示範使樣本量降到數小時經驗<sup>[E]</sup> |
| Zhu et al. 2018 [@zhu2018reinforcement] | RSS XIV | 以少量示範輔助 RL 訓練由 RGB 直接到關節速度的視覺運動策略，勝過單用 RL 或單用模仿。 | 此文動機是「腳本控制器難寫」的任務；本專案取放腳本容易寫且 100 % 成功（[T207a](../test-reports/2026-12-02_T207a.md)），示範型 RL 的相對價值因此較低。 | RL＋模仿 > 單一方法<sup>[E]</sup>；腳本控制器難寫的任務<sup>[E]</sup> |
| Fujimoto & Gu 2021 [@fujimoto2021minimalist] | NeurIPS | TD3+BC：在線上 RL 的策略更新加上行為複製項並正規化資料，即可匹敵當時最佳離線 RL。 | 本專案 SACBC 的 BC 尺度正規化採用此文（[T204](../test-reports/2026-11-26_T204.md)、`sixaxis/sacbc.py`）。 | 加 BC 項＋正規化即可<sup>[E]</sup> |
| Mandlekar et al. 2022 [@mandlekar2022what] | CoRL（PMLR 164） | robomimic：6 種離線演算法在 5 個模擬與 3 個實機多階段操作任務上的大規模研究，指出對設計選擇與示範品質高度敏感。 | 本專案示範品質固定（腳本加噪，[T204](../test-reports/2026-11-26_T204.md)），未掃描示範品質；此文支持把示範數量／品質列為 P2 與課程 T707 的實驗變因。 | 6 演算法 × 5 模擬＋3 實機任務<sup>[E]</sup>；依賴示範品質<sup>[E]</sup> |
| Ball et al. 2023 [@ball2023efficient] | ICML（PMLR 202） | RLPD：對既有離線策略演算法做少數關鍵修改即可有效利用離線資料線上學習，約 2.5 倍改善且無額外運算。 | 本專案 [T204](../test-reports/2026-11-26_T204.md) 示範預填 SAC 屬此類設定；RLPD 的對稱取樣與正規化是 T602 放大預算前可先嘗試的低成本改進。 | 2.5× 改善、無額外運算<sup>[E]</sup> |
| Chi et al. 2023 [@chi2023diffusion] | RSS XIX | Diffusion Policy：以條件去噪擴散過程表示視覺運動策略，在 4 個基準 12 個任務平均改善 46.9 %。 | 現代行為複製的代表；本專案腳本示範單峰，擴散策略處理多峰動作的優勢不顯著，列為課程 T707 的延伸閱讀。 | 12 任務平均 +46.9 %<sup>[E]</sup> |
| Zhao et al. 2023 [@zhao2023learning] | RSS XIX | ACT：動作分塊 Transformer 以 10 分鐘示範在低成本雙臂上學會精細任務，成功率 80–90 %。 | 精細操作成功率 80–90 % 與本專案 RL place 87.5 %（[T204](../test-reports/2026-11-26_T204.md)）同一量級，但本專案傳統方法 100 %；可作 P2「何時用學習」的外部參照。 | 6 任務 80–90 %、10 分鐘示範<sup>[E]</sup> |
<!-- /auto:cat:C -->

### D. RL 演算法、樣本效率與運算預算

本專案使用的演算法（PPO、SAC、TD3 系）、基準與評估、真實世界 RL 的挑戰，以及與 T602 預算縮放直接相關的縮放律與大規模平行訓練。

<!-- auto:cat:D -->
| 文獻 | 出處 | 一句話貢獻 | 與本專案的關係 | 可比較數據 |
|---|---|---|---|---|
| Lillicrap et al. 2015 [@lillicrap2015continuous] | arXiv:1509.02971 | DDPG：把 DQN 推廣到連續動作的確定性策略梯度 actor-critic，以同一超參數解 20 多個模擬物理任務。 | SAC／TD3 的前身；其「與可存取動力學的規劃器表現相當」的比較是早期的傳統 vs 學習對照。 | 20 多個任務同一超參數<sup>[E]</sup>；與完整動力學規劃器相當<sup>[E]</sup> |
| Schulman et al. 2017 [@schulman2017proximal] | arXiv:1707.06347 | PPO：截斷代理目標允許多輪小批次更新，在樣本複雜度、實作簡易與牆鐘時間間取得平衡。 | 本專案 [T202](../test-reports/2026-11-23_T202.md) 的 PPO 基準；reach 任務 PPO 以時間計最快（3.1 分鐘達 90 %），SAC 以樣本計最省，與此文「牆鐘 vs 樣本」取捨一致。 | 樣本、簡易、牆鐘的平衡<sup>[E]</sup> |
| Haarnoja et al. 2018 [@haarnoja2018soft] | ICML（PMLR 80） | SAC：最大熵框架下的離策略 actor-critic，連續控制基準表現優於先前方法且跨種子穩定。 | 本專案 RL 主力演算法（[T202](../test-reports/2026-11-23_T202.md)–[T206b](../test-reports/2026-12-02_T206b.md)）；但本專案仍觀察到可觀的種子間差異（[T205](../test-reports/2026-11-29_T205_final.md) 無 DR 82.7 ± 1.8 %、DR 76.3 ± 4.3 %），多種子評估不可省。 | 跨種子穩定<sup>[E]</sup> |
| Fujimoto et al. 2018 [@fujimoto2018addressing] | ICML（PMLR 80） | TD3：以雙 critic 取最小值、延遲策略更新與目標平滑處理 actor-critic 的高估偏差。 | TD3+BC 與 SAC 的雙 critic 皆源於此；本專案 SACBC 繼承其 BC 尺度（[T204](../test-reports/2026-11-26_T204.md)）。 | 雙 critic 取最小<sup>[E]</sup> |
| Andrychowicz et al. 2017 [@andrychowicz2017hindsight] | NeurIPS | HER：以事後重標目標讓稀疏二元獎勵的推、滑、取放任務可學，並轉移到實體機械臂。 | 本專案取放採分段 dense 獎勵（[T203](../test-reports/2026-11-24_T203.md)）而非 HER；Nair 等的 RL＋示範方法建立在 HER 上，是 P2 可補的基準。 | 3 任務、只用二元獎勵<sup>[E]</sup> |
| Duan et al. 2016 [@duan2016benchmarking] | ICML（PMLR 48） | rllab：連續控制基準套件與多種 RL 演算法的系統化評估，促進可重現性。 | 本專案以固定 200 情境＋多種子＋Wilson 區間評估（[T207a](../test-reports/2026-12-02_T207a.md)）延續此文「共同基準」的精神；可重現性文獻細節留待 T503。 | 連續控制基準套件<sup>[E]</sup> |
| Mahmood et al. 2018 [@mahmood2018benchmarking] | CoRL（PMLR 87） | 在多款市售實體機器人（含 UR5）上評估 4 種 RL 演算法，發現對超參數高度敏感且相對排名跨任務不穩定。 | 與 [T207c](../test-reports/2026-12-03_T207c.md) 一致：RL 有大量失敗組態（sac_pick_s1 0 %、place PPO／無示範 SAC 0–2 %），所有組態算力 24.5 核·時中只有 12.1 核·時屬採用模型。 | 對超參數高度敏感、排名不轉移<sup>[E]</sup> |
| Mania et al. 2018 [@mania2018simple] | NeurIPS | ARS：靜態線性策略的隨機搜尋在 MuJoCo 運動任務達到當時最佳樣本效率，並以數百種子揭示基準評估過於樂觀。 | 支持本專案以多種子與區間報告 RL 結果（[T205](../test-reports/2026-11-29_T205_final.md)、[T207a](../test-reports/2026-12-02_T207a.md)）；「簡單方法可與深度 RL 匹敵」也呼應腳本 FSM 的強勢。 | — |
| Recht 2019 [@recht2019tour] | Annu. Rev. Control Robot. Auton. Syst. | 從最佳化與控制觀點綜述 RL，以未知動力學 LQR 為案例，說明模型的重要性與「通用性的代價」。 | 與本專案 [T207c](../test-reports/2026-12-03_T207c.md) 的成本結論一致：模型式傳統方法 0 訓練算力即 100 %，無模型 RL 花 24.5 核·時仍落後；理論上可作 P2 的論述骨幹。 | 模型的重要性、通用性的代價<sup>[E]</sup> |
| Hilton et al. 2023 [@hilton2023scaling] | arXiv:2301.13442 | 單代理 RL 的縮放律：以「內在效能」度量，效能隨模型大小與環境互動數呈冪律，最佳模型大小隨算力預算冪律成長。 | T602 預算縮放的理論參照：可檢驗本專案成功率–核·時曲線（[T207c](../test-reports/2026-12-03_T207c.md)）是否呈冪律，並外推到接近傳統成功率所需的預算。 | 冪律縮放<sup>[E]</sup> |
| Rudin et al. 2022 [@rudin2022learning] | CoRL（PMLR 164） | 在單張工作站 GPU 上以數千個平行模擬機器人訓練 ANYmal 步態，平地 4 分鐘內、崎嶇地形 20 分鐘。 | 凸顯本專案「單核 CPU、約 35 分鐘一輪」預算的限制（[T207c](../test-reports/2026-12-03_T207c.md)）：RL 結論需註明算力條件，T602 以多輪接續放大預算。 | 平地 < 4 分鐘、崎嶇 20 分鐘<sup>[E]</sup> |
| Raffin et al. 2021 [@raffin2021stable] | JMLR | Stable-Baselines3：經基準比對與高覆蓋單元測試的 PyTorch RL 實作，介面一致。 | 本專案 RL 訓練全部使用 SB3（`sixaxis/rltrain.py`），SACBC 為其 SAC 子類（`sixaxis/sacbc.py`）。 | — |
| Kalashnikov et al. 2018 [@kalashnikov2018qtopt] | CoRL（PMLR 87） | QT-Opt：以 58 萬次以上實機抓取訓練 Q 函數的閉迴路視覺抓取，未見物體成功率 96 %，並自發出現重抓等行為。 | 說明 RL 在「感知不確定、需閉迴路修正」的抓取有優勢；代價是巨量實機資料，與本專案的算力–效能取捨（[T207c](../test-reports/2026-12-03_T207c.md)）同一問題。 | 580k 次抓取 → 96 %<sup>[E]</sup> |
| Levine et al. 2018 [@levine2018learning] | IJRR | 以 6–14 台機械臂兩個月蒐集 80 萬次抓取訓練 CNN，透過視覺伺服實現手眼協調與錯誤修正。 | 大規模資料驅動抓取的代表；本專案抓取以 T111 幾何規劃＋相機（[T111](../test-reports/2026-11-20_T111.md)），屬模型式路線。 | 800,000 次、6–14 台、兩個月<sup>[E]</sup> |
| Gu et al. 2017 [@gu2017deep] | ICRA | 離策略深度 Q 學習可在實體機器人上學 3D 操作（開門），並以多機非同步更新縮短訓練時間。 | 多機平行收集資料對應本專案 4 行程平行訓練（[T202](../test-reports/2026-11-23_T202.md)）；同屬「以平行化換牆鐘」。 | 多機非同步縮短訓練時間<sup>[E]</sup> |
| Ibarz et al. 2021 [@ibarz2021train] | IJRR | Google 機器人深度 RL 案例回顧：整理真實世界 RL 的常見挑戰與因應（樣本、重置、安全、獎勵）。 | 本專案只在模擬中訓練，真實世界挑戰（重置、安全）留給 T609 實機協定；此文可作為 P2 討論模擬結論外推限制的依據。 | 挑戰與因應<sup>[E]</sup> |
| Kober et al. 2013 [@kober2013reinforcement] | IJRR | 機器人 RL 經典綜述：分析模型式 vs 無模型、價值函數 vs 策略搜尋的選擇與先驗知識的角色。 | 本專案的「何時用哪一種」表（[T207c](../test-reports/2026-12-03_T207c.md)）可放在此文的模型式／無模型框架下討論。 | — |
| Kroemer et al. 2021 [@kroemer2021review] | JMLR | 機器學習用於機器人操作的綜述，提出統一的操作學習問題形式化並整理研究機會。 | 可用於 P2 把本專案 pick／place／obstplace 任務放入操作學習的分類（[T207a](../test-reports/2026-12-02_T207a.md)）。 | 統一形式化<sup>[E]</sup> |
| Dulac-Arnold et al. 2021 [@dulacarnold2021challenges] | Machine Learning | 界定並形式化一組讓 RL 難以部署到真實系統的獨立挑戰，分析各挑戰對現有演算法的影響，並以 realworldrl-suite 連續控制環境作為基準。 | 本專案 [T207b](../test-reports/2026-12-03_T207b.md) 的單因子擾動掃描與 [T303](../test-reports/2026-12-07_T303.md) 的失配掃描屬同一類「真實世界挑戰」評估；可對照其基準設計擴充 P2 的穩健度實驗。 | — |
| Tang et al. 2025 [@tang2025deep] | Annu. Rev. Control Robot. Auton. Syst. | 以真實世界成功案例為主軸的深度 RL 機器人綜述，強調需要穩定且樣本效率高的真實世界 RL 與有原則的評估程序。 | 支持本專案以固定情境、多種子、統計檢定比較 RL 與傳統（[T207a](../test-reports/2026-12-02_T207a.md)）；也指出長時程整合是缺口，對應本專案 T208／T305 的主動判斷層。 | 樣本效率、長時程整合、有原則的評估<sup>[E]</sup> |
| Hafner et al. 2025 [@hafner2025mastering] | Nature | DreamerV3：學習世界模型並在想像中改善行為，以單一設定在 150 多個任務勝過專門方法。 | 以世界模型提升樣本效率，是本專案無模型 SAC 之外 T602 可討論的替代路線（本專案未實作）。 | — |
| Zhu et al. 2020 [@zhu2020robosuite] | arXiv:2009.12293 | robosuite：MuJoCo 上的模組化機器人學習模擬框架與基準環境。 | 本專案 [T203](../test-reports/2026-11-24_T203.md) 的分段 dense 取放獎勵依 robosuite Lift 設計；T601 的 MuJoCo 跨引擎驗證可參考其模型組織方式。 | MuJoCo 框架<sup>[E]</sup> |
<!-- /auto:cat:D -->

### E. 傳統規劃控制 vs RL：定量比較與混合架構

直接比較最佳控制與 RL 的研究（Song 2023）、殘差／規劃增強／分層等混合架構，以及工業插入與組裝中的 RL。

<!-- auto:cat:E -->
| 文獻 | 出處 | 一句話貢獻 | 與本專案的關係 | 可比較數據 |
|---|---|---|---|---|
| Song et al. 2023 [@song2023reaching] | Science Robotics | 在無人機競速中系統比較最佳控制與 RL：RL 勝出的根本原因是「最佳化了更好的目標」而非「把目標最佳化得更好」。 | 與本專案部分一致：RL 週期較短（place 1.49 vs 4.06 s，[T204](../test-reports/2026-11-26_T204.md)）因直接最佳化任務目標；但本專案的規劃–控制分解在精度與擾動下勝出（[T207a](../test-reports/2026-12-02_T207a.md)、[T303](../test-reports/2026-12-07_T303.md)），矛盾點在任務是否需要逼近物理極限。 | RL 最佳化了更好的目標<sup>[E]</sup>；規劃–控制分解面對未建模效應較差<sup>[E]</sup>；峰值 12 倍重力加速度、108 km/h<sup>[E]</sup> |
| Kaufmann et al. 2023 [@kaufmann2023champion] | Nature | Swift：模擬中深度 RL 結合實機資料的自主競速無人機，在實賽中擊敗人類世界冠軍。 | RL 在「追求極限性能且難以建模」任務的里程碑；本專案工廠取放以精度與保證為主，結論不同（[T207c](../test-reports/2026-12-03_T207c.md)）。 | — |
| Johannink et al. 2019 [@johannink2019residual] | ICRA | 殘差 RL：把控制問題分解為傳統回授控制可高效解決的部分與由 RL 學習的殘差，完成含接觸的實機組裝。 | 與本專案「混合」結論一致（[T207c](../test-reports/2026-12-03_T207c.md) 表、[T208c](../test-reports/2026-12-05_T208c.md) RL 主＋腳本退路標稱 87.5 → 95.0 %）；殘差式疊加是 P2 可補的另一種混合架構。 | 傳統控制＋RL 殘差<sup>[E]</sup> |
| Silver et al. 2018 [@silver2018residual] | arXiv:1812.06298 | 殘差策略學習（RPL）：在不完美的既有控制器上學殘差，可解純 RL 失敗的長時程稀疏獎勵任務。 | 本專案腳本 FSM 已達 100 %，殘差的空間在擾動條件（[T207b](../test-reports/2026-12-03_T207b.md)、[T303](../test-reports/2026-12-07_T303.md)）；RPL 在模型誤設與感測雜訊下的改善可作 T604 的對照設計。 | 純 RL 失敗的長時程任務<sup>[E]</sup>；6 個含雜訊與誤設的任務<sup>[E]</sup> |
| Yamada et al. 2021 [@yamada2021motion] | CoRL（PMLR 155） | MoPA-RL：把運動規劃器納入 RL 動作空間，大動作時呼叫規劃器，於多障礙操作任務提升學習效率與安全性。 | 與 [T206b](../test-reports/2026-12-02_T206b.md) 完全一致：純 RL 帶物越障最佳 5.5 ± 2.3 %，T110 RRT*＋FSM 99.0 %；此文的規劃增強 RL 是 obstplace 的自然下一步。 | 多障礙使探索困難<sup>[E]</sup>；提升效率、探索與安全<sup>[E]</sup> |
| Xia et al. 2021 [@xia2021relmogen] | ICRA | ReLMoGen：RL 輸出子目標、由運動規劃器生成與執行動作，解決原動作空間 RL 無法解的長時程任務。 | 同樣支持「RL 決策＋規劃器執行」分層；本專案主動判斷層（[T208a](../test-reports/2026-12-04_T208a.md)）是規則式行為樹選技能，RL 子目標選擇可作延伸。 | 全部設定勝過 RL／HRL 基準<sup>[E]</sup> |
| Fishman et al. 2023 [@fishman2023motion] | CoRL（PMLR 205） | MπNets：以 300 多萬個規劃問題訓練的端到端神經運動規劃器，比全域規劃器快並可在實機使用。 | 與本專案 [T207c](../test-reports/2026-12-03_T207c.md) 的運算觀察一致：T110 規劃單步最壞 12–14 s，學習式策略推論 0.4–0.5 ms；學習式規劃器是兼顧兩者的方向。 | 3 million 個問題、500,000 個環境<sup>[E]</sup>；比全域規劃器快<sup>[E]</sup> |
| Qureshi et al. 2019 [@qureshi2019motion] | ICRA | MPNet：由點雲編碼工作空間並生成無碰撞路徑的神經規劃器，所有實驗計算時間低於 1 秒。 | 作為 [T110](../test-reports/2026-11-19_T110.md) RRT* 規劃時間（規劃佔回合牆鐘 75 %，[T207c](../test-reports/2026-12-03_T207c.md)）的對照：學習式規劃可降低最壞情況延遲，但失去機率完備的保證。 | 計算時間 < 1 s<sup>[E]</sup> |
| Faust et al. 2018 [@faust2018prm] | ICRA | PRM-RL：RL 學短程點到點策略、PRM 連接長程路網，任務完成率勝過單用 RL 或單用取樣規劃。 | 分層混合的導航例證；與本專案「長時程用規劃、短程動作可用 RL」的結論（[T207c](../test-reports/2026-12-03_T207c.md)）一致。 | 勝過單用 RL 或規劃器<sup>[E]</sup> |
| Mahler et al. 2017 [@mahler2017dexnet] | RSS XIII | Dex-Net 2.0：以 670 萬筆合成點雲與解析抓取指標訓練 GQ-CNN，0.8 秒規劃、已知物體成功率 93 %。 | 解析模型（抓取指標）產生訓練資料的「模型＋學習」路線；本專案 T111 以解析 2.5D 幾何直接規劃抓取（[T111](../test-reports/2026-11-20_T111.md)）。 | 0.8 s、93 %<sup>[E]</sup> |
| Schoettler et al. 2020 [@schoettler2020deep] | IROS | 工業連接器插入：結合 RL 與先驗（傳統控制器或示範）可在合理的實機互動量內解決含視覺輸入與自然獎勵的插入任務。 | 本專案插入（[T109](../test-reports/2026-11-18_T109.md)）以 RCC＋導納的模型式方法完成；此文說明純 RL 在工業插入需傳統先驗，與 [T207c](../test-reports/2026-12-03_T207c.md)「混合」建議一致。 | RL＋傳統先驗可解<sup>[E]</sup> |
| Luo et al. 2019 [@luo2019reinforcement] | ICRA | 把操作空間力／力矩資訊與力控制器結合進 RL，完成緊配合齒輪組裝（Siemens 機器人學習挑戰）。 | 力控＋學習的組裝例證；本專案力控製程（[T108](../test-reports/2026-11-16_T108.md)、[T109](../test-reports/2026-11-18_T109.md)）全部為模型式導納控制，未用學習。 | RL＋操作空間力控制器<sup>[E]</sup> |
| Inoue et al. 2017 [@inoue2017deep] | IROS | 以 LSTM＋RL 學習緊公差軸孔插入，免去傳統配合方法的大量參數調校並對位置／角度誤差穩健。 | 本專案 [T109](../test-reports/2026-11-18_T109.md) 插入以 RCC 準靜態理論設計參數；此文提出的「調參成本」是 P2 成本比較（[T207c](../test-reports/2026-12-03_T207c.md)）可納入的面向。 | 傳統方法需大量調參<sup>[E]</sup>；對位置／角度誤差穩健<sup>[E]</sup> |
| Luo et al. 2025 [@luo2025precise] | Science Robotics | HIL-SERL：結合示範、人員修正與高效 RL，在 1–2.5 小時實機訓練內達到近乎完美成功率，成功率平均為模仿學習基準的 2 倍、執行快 1.8 倍。 | 與本專案結論的主要張力：此文 RL 在精密組裝達近 100 %，本專案 RL 87.5 %（[T204](../test-reports/2026-11-26_T204.md)）；差異在人員即時修正、真實世界訓練與較寬的訓練預算，P2 須討論此反例。 | 1–2.5 小時、近乎完美成功率<sup>[E]</sup>；成功率 2×、執行 1.8× 快<sup>[E]</sup> |
| Luo et al. 2024 [@luo2024serl] | ICRA | SERL：樣本高效的機器人 RL 軟體套件，每個策略平均 25–50 分鐘訓練即在 PCB 組裝、線纜佈線等達到完美或近乎完美成功率。 | 訓練時間與本專案一輪 ≈ 35 分鐘同級（[T207c](../test-reports/2026-12-03_T207c.md)），但成功率更高；差異（實作細節、影像獎勵、示範）是 T602 前值得檢查的「實作重要性」問題。 | 每策略 25–50 分鐘<sup>[E]</sup>；實作細節與演算法同等重要<sup>[E]</sup> |
<!-- /auto:cat:E -->

## 4. 本專案 T207／T303 結論與文獻：一致與矛盾

| # | 本專案結論（出處） | 相關文獻 | 判定 | 說明 |
|---|---|---|---|---|
| 1 | 同一 200 情境標稱條件下，傳統方法成功率 100／100／100／100／99.0 %，最佳 RL 100／94.0／87.5／80.5／7.5 %（[T207a](../test-reports/2026-12-02_T207a.md)） | [@recht2019tour; @hwangbo2019learning; @lee2020learning; @luo2025precise] | 部分一致，有反例 | 可精確建模的結構化任務中，模型式方法佔優，與 Recht 的「模型的重要性與通用性的代價」一致；反例出現在模型難寫的足式地形（Hwangbo、Lee），以及有人員即時修正與實機訓練的精密組裝（HIL-SERL 近乎完美成功率）。P2 須明確界定本專案的任務類型與訓練條件。 |
| 2 | RL 週期較短：reach 0.57 vs 1.19 s、place 首次成功 1.49 vs 4.06 s（[T207a](../test-reports/2026-12-02_T207a.md)、[T204](../test-reports/2026-11-26_T204.md)） | [@song2023reaching] | 一致 | Song 等指出 RL 的優勢在於直接最佳化任務層目標，規劃–控制分解限制了可表達的行為；本專案腳本的保守時間律正是這種分解的結果。 |
| 3 | 精度：傳統 0.3–3 mm vs RL 9–14 mm（[T207c](../test-reports/2026-12-03_T207c.md)） | [@song2023reaching; @johannink2019residual] | 一致 | 同一分解在需要精確定位時反而是優點；殘差 RL 的動機也是保留傳統控制的精確部分。 |
| 4 | 帶物越障：RL 最佳 5.5 ± 2.3 % vs T110 RRT*＋FSM 99.0 %（[T206b](../test-reports/2026-12-02_T206b.md)） | [@yamada2021motion; @xia2021relmogen; @faust2018prm] | 一致 | 多障礙使 RL 探索困難；文獻的解法是把運動規劃器放進 RL 動作空間或分層，而不是純 RL。 |
| 5 | 示範是 place RL 收斂的關鍵：無示範 SAC／PPO 0–2 %（[T207c](../test-reports/2026-12-03_T207c.md)） | [@nair2018overcoming; @rajeswaran2018learning; @vecerik2017leveraging; @ball2023efficient] | 一致 | 稀疏／長時程操作任務中示範解決探索問題是文獻共識。 |
| 6 | Q-filter BC（SACBC）在帶物越障沒有突破：0.3 ± 0.6 %（[T206b](../test-reports/2026-12-02_T206b.md)） | [@nair2018overcoming; @mandlekar2022what] | 部分矛盾 | Nair 等在疊方塊等多步任務得到一個數量級的加速；本專案瓶頸在帶物越障放置段。Mandlekar 等指出結果依賴示範品質，本專案示範策略本身在立柱情境較弱，可能是原因之一（未驗證）。 |
| 7 | DR（尺寸、質量、摩擦、夾持力、伺服頻寬 20–30 rad/s、觀測雜訊）沒有帶來穩健度增益：交互作用 -1.5 ± 3.6 pp（[T205](../test-reports/2026-11-29_T205_final.md)）；動力學失配 35 個非標稱條件無一顯著（[T303](../test-reports/2026-12-07_T303.md)） | [@peng2018sim; @tobin2017domain; @tan2018sim; @andrychowicz2020learning; @mehta2020active] | 表面矛盾，可解釋 | 文獻中 DR 的成功都建立在「隨機化範圍涵蓋測試時的差異」；T303 造成失敗的因子（延遲、ω_n ≤ 5 rad/s、質量 5 倍）都在本專案 DR 範圍外，DR 也不含延遲。Mehta 等觀察到均勻 DR 會產生次佳、高變異的策略，與 T205 一致。結論應寫成「範圍外的 DR 不提供穩健度」，T604 以納入延遲與低頻寬的 DR 直接檢驗。 |
| 8 | 延遲是 RL 最早退化的因子：b50 腳本 166 ms vs RL 94／95 ms（[T303](../test-reports/2026-12-07_T303.md)） | [@tan2018sim; @dulacarnold2021challenges] | 一致 | Tan 等的 sim-to-real 配方明確在模擬中加入延遲；Dulac-Arnold 等把真實世界部署的困難形式化為一組挑戰並提供基準，可對照本專案的擾動掃描。 |
| 9 | RL 成本：所有組態 24.5 核·時、7.40 M 步，最佳模型仍落後傳統；有完全失敗的組態（[T207c](../test-reports/2026-12-03_T207c.md)） | [@mahmood2018benchmarking; @recht2019tour; @rudin2022learning; @luo2024serl] | 一致，但算力條件不同 | Mahmood 等在實體 UR5 等機器人上同樣觀察到超參數高度敏感；但 GPU 大規模平行（Rudin：數分鐘）與精心實作（SERL：每策略 25–50 分鐘）顯示訓練成本高度依賴實作與硬體。本專案結論須標註「單核 CPU、每輪約 35 分鐘」，T602 量化預算縮放。 |
| 10 | 混合優於純 RL：RL 主＋腳本退路標稱 87.5 → 95.0 %（[T208c](../test-reports/2026-12-05_T208c.md)） | [@johannink2019residual; @silver2018residual; @schoettler2020deep] | 一致 | 文獻的混合多為「控制層疊加」（殘差）；本專案為「監督層切換」（退路），兩者可在 P2 並列比較。 |
| 11 | RL 對觀測分布改變敏感：相機誤差 0.25 mm 遠小於造成損失的等效偏差（[T302a](../test-reports/2026-12-06_T302a.md)）；非對稱 critic 未消除微調下降（[T302b](../test-reports/2026-12-06_T302b.md)） | [@pinto2018asymmetric; @james2019sim; @kumar2021rma] | 部分矛盾 | Pinto 等報告非對稱輸入顯著改善；本專案條件不同（由已收斂模型微調、觀測為估測位姿而非影像），屬負面結果而非反駁。Kumar 等以觀測歷史推估潛在參數，支持 T603 在觀測加入估測時效與動作歷史。 |
| 12 | 運算時間：T110 規劃單步最壞 12–14 s，RL 推論 0.4–0.5 ms（[T207c](../test-reports/2026-12-03_T207c.md)） | [@qureshi2019motion; @fishman2023motion] | 一致 | 學習式規劃器以速度換取完備性保證，是兩者之間的折衷。 |

**小結**：本專案「傳統規劃控制在成功率、精度、擾動穩健度上勝出，RL 在週期上勝出，混合最實用」的結論，與「可精確建模的結構化操作任務」相關文獻一致；
主要反例（足式運動、無人機競速、人員介入的實機 RL）分別來自模型難寫、追求物理極限或訓練條件差異大的設定。
需要修正措辭的是 DR：文獻支持的是「涵蓋差異的 DR」，本專案量到的是「範圍外的 DR 無效」，兩者不矛盾。

## 5. 對 Phase 7 與論文 P2 的啟示

1. **T602 預算縮放**：以 Hilton 等的冪律縮放 [@hilton2023scaling] 擬合成功率／核·時曲線再外推；放大預算前先檢查實作細節
   [@luo2024serl; @ball2023efficient]，避免把實作問題誤判為預算不足。報告須並列算力條件（單核 CPU vs GPU 大規模平行 [@rudin2022learning]）。
2. **T603 估測時效＋動作歷史**：以 RMA 的歷史推估 [@kumar2021rma] 與非對稱資訊 [@pinto2018asymmetric] 為設計依據。
3. **T604 延遲／頻寬 DR**：依 Tan 等 [@tan2018sim] 與 Peng 等 [@peng2018sim] 把延遲與 ω_n 納入隨機化；必要時考慮依失敗率調整分布 [@mehta2020active; @chebotar2019closing]。
4. **T601 跨引擎**：接觸、摩擦是模擬器公認的弱點 [@hofer2021sim2real]，而最有效率的模擬解常利用建模不良的現象 [@koos2013transferability]；
   T601b 的雙引擎比較正是檢驗本專案接觸類結論是否屬此類。
5. **P2 定位（初步，正式缺口分析在 T504）**：本次 68 篇中，傳統與 RL 的直接定量比較集中在敏捷飛行 [@song2023reaching]；
   操作任務的研究多與 RL／模仿基準比較 [@luo2025precise; @zhu2018reinforcement] 或提出混合架構 [@johannink2019residual; @yamada2021motion]，
   未見在同一組情境上以成功率、週期、精度、能耗、擾動失效邊界與開發成本並列比較工程化規劃控制與 RL 的研究——此為 P2 可主張的貢獻候選，需在 T504 以更廣的檢索確認。

## 6. 剔除紀錄

<!-- auto:rejects -->
| 候選 | 識別碼 | 結果 | 原因 | 處置 |
|---|---|---|---|---|
| `andrychowicz2020learning` | arxiv:1808.00177 | mismatch | 第一作者不符（OpenAI） | 只剔除此識別碼（其他權威紀錄符合） |
| `akkaya2019solving` | arxiv:1910.07113 | mismatch | 第一作者不符（OpenAI） | 整筆不列入 |
| `mania2018simple` | arxiv:1803.07055 | mismatch | 標題不符（比值 0.759：Simple random search provides a competitive approach to reinforcement learning） | 只剔除此識別碼（其他權威紀錄符合） |
| `dulacarnold2021challenges` | arxiv:2003.11881 | mismatch | 標題不符（比值 0.573：An empirical investigation of the challenges of real-world reinforcement learnin） | 只剔除此識別碼（其他權威紀錄符合） |
| `hafner2025mastering` | arxiv:2301.04104 | mismatch | 標題不符（比值 0.857：Mastering Diverse Domains through World Models） | 只剔除此識別碼（其他權威紀錄符合） |
<!-- /auto:rejects -->

## 附錄 A：可比較數據原句（arXiv 摘要逐字）

<!-- auto:evidence -->
- [@zhao2020sim]（arXiv:2009.13303v2 摘要）
  - 五類方法：“overview the main methods being utilized at the moment: domain randomization, domain adaptation, imitation learning, meta-learning and knowledge distillation”
- [@muratore2022robot]（arXiv:2111.00956v2 摘要）
  - 模擬器必然不完美：“all simulators are by construction based on models, hence inevitably imperfect”
- [@tan2018sim]（arXiv:1804.10332v2 摘要）
  - 系統識別＋致動器模型＋模擬延遲：“We improve the simulation using system identification, developing an accurate actuator model and simulating latency”
- [@hwangbo2019learning]（arXiv:1901.08652v1 摘要）
  - 速度追蹤、跑速、跌倒恢復勝過先前方法：“ANYmal is capable of precisely and energy-efficiently following high-level body velocity commands, running faster than before, and recovering from falling even in complex configurations”
- [@lee2020learning]（arXiv:2010.11251v1 摘要）
  - 傳統控制器＝複雜狀態機：“conventional controllers for legged locomotion are based on elaborate state machines that explicitly trigger the execution of motion primitives and reflexes”
  - 訓練分布外仍穩健：“The controller retains its robustness under conditions that have never been encountered during training”
- [@kumar2021rma]（arXiv:2107.04034v1 摘要）
  - 數分之一秒內適應：“The combination of these components enables the robot to adapt to novel situations in fractions of a second”
- [@james2019sim]（arXiv:1812.07252v3 摘要）
  - 零樣本 70 %：“transferring it to the real world to attain 70% zero-shot grasp success on unseen objects”
  - 5,000 次實機抓取後 91 %：“by joint finetuning in the real-world with only 5,000 real-world grasps, our method achieves 91%”
- [@chebotar2019closing]（arXiv:1810.05687v4 摘要）
  - 以實機回合調整 DR 分布：“Rather than manually tuning the randomization of simulations, we adapt the simulation parameter distribution using a few real world roll-outs interleaved with policy training”
- [@tobin2017domain]（arXiv:1703.06907v1 摘要）
  - 定位 1.5 cm：“real-world object detector that is accurate to $1.5$cm”
- [@peng2018sim]（arXiv:1710.06537v3 摘要）
  - 動力學隨機化 → 適應不同動力學：“By randomizing the dynamics of the simulator during training, we are able to develop policies that are capable of adapting to very different dynamics”
  - 對標定誤差穩健：“show that the resulting policies are robust to significant calibration error”
- [@mehta2020active]（arXiv:1904.04762v2 摘要）
  - 均勻 DR → 次佳、高變異：“domain randomization may lead to suboptimal, high-variance policies, which we attribute to the uniform sampling of environment parameters”
- [@sadeghi2017cad2rl]（arXiv:1611.04201v4 摘要）
  - 不需高保真模擬：“By highly randomizing the rendering settings for our simulated training set, we show that we can train a policy that generalizes to the real world, without requiring the simulator to be particularly realistic or high-fidelity”
- [@pinto2018asymmetric]（arXiv:1710.06542v1 摘要）
  - 非對稱輸入顯著改善：“using these asymmetric inputs significantly improves performance”
- [@matas2018sim]（arXiv:1806.07851v2 摘要）
  - 純模擬 DR 訓練即部署：“Our agents are fully trained in simulation with domain randomisation, and then successfully deployed in the real world without having seen any real deformable objects”
- [@ross2011reduction]（arXiv:1011.0686v3 摘要）
  - 在自身誘導分布下保證效能：“must find a policy with good performance under the distribution of observations it induces in such sequential settings”
- [@vecerik2017leveraging]（arXiv:1707.08817v2 摘要）
  - 4 個插入任務 DDPGfD > DDPG：“Results on four simulated insertion tasks show that DDPG from demonstrations out-performs DDPG, and does not require engineered rewards”
- [@nair2018overcoming]（arXiv:1709.10089v2 摘要）
  - 加速一個數量級：“provides an order of magnitude of speedup over RL on simulated robotics tasks”
- [@hester2018deep]（arXiv:1704.03732v4 摘要）
  - 基準需 83 百萬步才追上：“on average it takes PDD DQN 83 million steps to catch up to DQfD's performance”
- [@rajeswaran2018learning]（arXiv:1709.10087v2 摘要）
  - 示範使樣本量降到數小時經驗：“with the use of a small number of human demonstrations, the sample complexity can be significantly reduced, which enables learning with sample sizes equivalent to a few hours of robot experience”
- [@zhu2018reinforcement]（arXiv:1802.09564v2 摘要）
  - RL＋模仿 > 單一方法：“our reinforcement and imitation agent achieves significantly better performances than agents trained with reinforcement learning or imitation learning alone”
  - 腳本控制器難寫的任務：“for which engineering a scripted controller would be laborious”
- [@fujimoto2021minimalist]（arXiv:2106.06860v2 摘要）
  - 加 BC 項＋正規化即可：“we can match the performance of state-of-the-art offline RL algorithms by simply adding a behavior cloning term to the policy update of an online RL algorithm and normalizing the data”
- [@mandlekar2022what]（arXiv:2108.03298v2 摘要）
  - 6 演算法 × 5 模擬＋3 實機任務：“we conduct an extensive study of six offline learning algorithms for robot manipulation on five simulated and three real-world multi-stage manipulation tasks”
  - 依賴示範品質：“the dependence on the quality of the demonstrations”
- [@ball2023efficient]（arXiv:2302.02948v4 摘要）
  - 2.5× 改善、無額外運算：“can provide a $\mathbf{2.5\times}$ improvement over existing approaches across a diverse set of competitive benchmarks, with no additional computational overhead”
- [@chi2023diffusion]（arXiv:2303.04137v5 摘要）
  - 12 任務平均 +46.9 %：“We benchmark Diffusion Policy across 12 different tasks from 4 different robot manipulation benchmarks and find that it consistently outperforms existing state-of-the-art robot learning methods with an average improvement of 46.9%”
- [@zhao2023learning]（arXiv:2304.13705v1 摘要）
  - 6 任務 80–90 %、10 分鐘示範：“ACT allows the robot to learn 6 difficult tasks in the real world, such as opening a translucent condiment cup and slotting a battery with 80-90% success, with only 10 minutes worth of demonstrations”
- [@lillicrap2015continuous]（arXiv:1509.02971v6 摘要）
  - 20 多個任務同一超參數：“Using the same learning algorithm, network architecture and hyper-parameters, our algorithm robustly solves more than 20 simulated physics tasks”
  - 與完整動力學規劃器相當：“Our algorithm is able to find policies whose performance is competitive with those found by a planning algorithm with full access to the dynamics of the domain and its derivatives”
- [@schulman2017proximal]（arXiv:1707.06347v2 摘要）
  - 樣本、簡易、牆鐘的平衡：“strikes a favorable balance between sample complexity, simplicity, and wall-time”
- [@haarnoja2018soft]（arXiv:1801.01290v2 摘要）
  - 跨種子穩定：“in contrast to other off-policy algorithms, our approach is very stable, achieving very similar performance across different random seeds”
- [@fujimoto2018addressing]（arXiv:1802.09477v3 摘要）
  - 雙 critic 取最小：“taking the minimum value between a pair of critics to limit overestimation”
- [@andrychowicz2017hindsight]（arXiv:1707.01495v3 摘要）
  - 3 任務、只用二元獎勵：“run experiments on three different tasks: pushing, sliding, and pick-and-place, in each case using only binary rewards”
- [@duan2016benchmarking]（arXiv:1604.06778v3 摘要）
  - 連續控制基準套件：“we present a benchmark suite of continuous control tasks”
- [@mahmood2018benchmarking]（arXiv:1809.07731v1 摘要）
  - 對超參數高度敏感、排名不轉移：“We find that state-of-the-art learning algorithms are highly sensitive to their hyper-parameters and their relative ordering does not transfer across tasks”
- [@recht2019tour]（arXiv:1806.09460v2 摘要）
  - 模型的重要性、通用性的代價：“theory and experiment demonstrate the role and importance of models and the cost of generality in reinforcement learning algorithms”
- [@hilton2023scaling]（arXiv:2301.13442v2 摘要）
  - 冪律縮放：“intrinsic performance scales as a power law in model size and environment interactions”
- [@rudin2022learning]（arXiv:2109.11978v3 摘要）
  - 平地 < 4 分鐘、崎嶇 20 分鐘：“The parallel approach allows training policies for flat terrain in under four minutes, and in twenty minutes for uneven terrain”
- [@kalashnikov2018qtopt]（arXiv:1806.10293v3 摘要）
  - 580k 次抓取 → 96 %：“can leverage over 580k real-world grasp attempts to train a deep neural network Q-function with over 1.2M parameters to perform closed-loop, real-world grasping that generalizes to 96% grasp success on unseen objects”
- [@levine2018learning]（arXiv:1603.02199v4 摘要）
  - 800,000 次、6–14 台、兩個月：“we collected over 800,000 grasp attempts over the course of two months, using between 6 and 14 robotic manipulators at any given time”
- [@gu2017deep]（arXiv:1610.00633v2 摘要）
  - 多機非同步縮短訓練時間：“training times can be further reduced by parallelizing the algorithm across multiple robots which pool their policy updates asynchronously”
- [@ibarz2021train]（arXiv:2102.02915v1 摘要）
  - 挑戰與因應：“we discuss commonly perceived challenges in deep RL and how they have been addressed in these works”
- [@kroemer2021review]（arXiv:1907.03146v3 摘要）
  - 統一形式化：“We describe a formalization of the robot manipulation learning problem that synthesizes existing research into a single coherent framework”
- [@tang2025deep]（arXiv:2408.03539v3 摘要）
  - 樣本效率、長時程整合、有原則的評估：“emphasizing the need for stable and sample-efficient real-world RL paradigms, holistic approaches for discovering and integrating various competencies to tackle complex long-horizon, open-world tasks, and principled development and evaluation procedures”
- [@zhu2020robosuite]（arXiv:2009.12293v3 摘要）
  - MuJoCo 框架：“robosuite is a simulation framework for robot learning powered by the MuJoCo physics engine”
- [@song2023reaching]（arXiv:2310.10943v2 摘要）
  - RL 最佳化了更好的目標：“the fundamental advantage of RL over OC is not that it optimizes its objective better but that it optimizes a better objective”
  - 規劃–控制分解面對未建模效應較差：“This decomposition limits the range of behaviors that can be expressed by the controller, leading to inferior control performance when facing unmodeled effects”
  - 峰值 12 倍重力加速度、108 km/h：“achieving a peak acceleration greater than 12 times the gravitational acceleration and a peak velocity of 108 kilometers per hour”
- [@johannink2019residual]（arXiv:1812.03201v2 摘要）
  - 傳統控制＋RL 殘差：“decomposing them into a part that is solved efficiently by conventional feedback control methods, and the residual which is solved with RL”
- [@silver2018residual]（arXiv:1812.06298v2 摘要）
  - 純 RL 失敗的長時程任務：“RPL can perform long-horizon, sparse-reward tasks for which reinforcement learning alone fails”
  - 6 個含雜訊與誤設的任務：“We study RPL in six challenging MuJoCo tasks involving partial observability, sensor noise, model misspecification, and controller miscalibration”
- [@yamada2021motion]（arXiv:2010.11940v1 摘要）
  - 多障礙使探索困難：“in environments with many obstacles that complicate exploration”
  - 提升效率、探索與安全：“MoPA-RL increases learning efficiency, leads to a faster exploration, and results in safer policies that avoid collisions with the environment”
- [@xia2021relmogen]（arXiv:2008.07792v2 摘要）
  - 全部設定勝過 RL／HRL 基準：“In all settings, ReLMoGen outperforms state-of-the-art Reinforcement Learning and Hierarchical Reinforcement Learning baselines”
- [@fishman2023motion]（arXiv:2210.12209v1 摘要）
  - 3 million 個問題、500,000 個環境：“M$π$Nets are trained on over 3 million motion planning problems in over 500,000 environments”
  - 比全域規劃器快：“Our experiments show that M$π$Nets are significantly faster than global planners”
- [@qureshi2019motion]（arXiv:1806.05767v2 摘要）
  - 計算時間 < 1 s：“the computation time of MPNet consistently remains less than 1 second in all presented experiments”
- [@faust2018prm]（arXiv:1710.03937v2 摘要）
  - 勝過單用 RL 或規劃器：“Our results show improvement in task completion over both RL agents on their own and traditional sampling-based planners”
- [@mahler2017dexnet]（arXiv:1703.09312v3 摘要）
  - 0.8 s、93 %：“a GQ-CNN trained with only synthetic data from Dex-Net 2.0 can be used to plan grasps in 0.8sec with a success rate of 93% on eight known objects with adversarial geometry”
- [@schoettler2020deep]（arXiv:1906.05841v2 摘要）
  - RL＋傳統先驗可解：“methods that combine RL with prior information, such as classical controllers or demonstrations, can solve these tasks from a reasonable amount of real-world interaction”
- [@luo2019reinforcement]（arXiv:1903.01066v2 摘要）
  - RL＋操作空間力控制器：“Our approach combines RL with force/torque information by incorporating a proper operational space force controller”
- [@inoue2017deep]（arXiv:1708.04033v2 摘要）
  - 傳統方法需大量調參：“Conventional part mating methods used in the current manufacturing requires tedious tuning of numerous parameters before deployment”
  - 對位置／角度誤差穩健：“shows robustness against position and angle errors for the peg-in-hole task”
- [@luo2025precise]（arXiv:2410.21845v3 摘要）
  - 1–2.5 小時、近乎完美成功率：“learn policies that achieve near-perfect success rates and fast cycle times within just 1 to 2.5 hours of training”
  - 成功率 2×、執行 1.8× 快：“with an average 2x improvement in success rate and 1.8x faster execution”
- [@luo2024serl]（arXiv:2401.16013v4 摘要）
  - 每策略 25–50 分鐘：“acquiring policies for PCB board assembly, cable routing, and object relocation between 25 to 50 minutes of training per policy on average”
  - 實作細節與演算法同等重要：“the particular implementation details of these algorithms are often just as important (if not more so) for performance as the choice of algorithm”
<!-- /auto:evidence -->

## 附錄 B：無 arXiv 摘要條目的內容依據

<!-- auto:basis -->
- [@jakobi1995noise]：Springer 出版頁摘要（未入庫）
- [@koos2013transferability]：OpenAlex 摘要
- [@hofer2021sim2real]：OpenAlex 摘要
- [@andrychowicz2020learning]：OpenAlex 摘要
- [@argall2009survey]：標題（摘要未能取得：Crossref、OpenAlex 無摘要，出版頁回 403）
- [@ravichandar2020recent]：OpenAlex 摘要
- [@mania2018simple]：NeurIPS 論文頁摘要（未入庫）
- [@raffin2021stable]：JMLR 論文頁摘要（未入庫）
- [@kober2013reinforcement]：OpenAlex 摘要
- [@dulacarnold2021challenges]：Springer 出版頁摘要（未入庫）
- [@hafner2025mastering]：OpenAlex 摘要
- [@kaufmann2023champion]：OpenAlex 摘要
<!-- /auto:basis -->
