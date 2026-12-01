# 食物熱量與食譜查詢系統(CLIP 期末專題)

## 專案目標

使用者上傳菜色照片、自由輸入菜名或描述,或兩者一起,系統用 CLIP 檢索最相似的菜色 / 食譜,
回傳**每 100 g 熱量**、食材組成與做法。健康提醒與類似菜色是次要功能,最後才做。

## 現階段:以 Food-101 為主(2026-11-29 決定)

Recipe1M+ 需申請,先以 Food-101 跑通整條流程:

- **檢索單位 = Food-101 的 101 個菜色類別**(之後再擴充成食譜層級)
  - 類別文字向量:prompt 模板集成(`retrieval/food101.py`),中文查詢用 `ZH_NAMES` 對照
  - 類別圖片向量:train split 每類圖片向量平均後 L2 normalize(類別原型)
- **每 100 g 熱量來源:RecipeNLG 食譜計算**(2026-11-29 決定)
  - 標題規則比對到 101 類(`training/recipe_classes.py`),排除衍生品與非成品
  - 食材行自寫規則解析(`nutrition/parse.py`)→ USDA SR Legacy 比對(`nutrition/fdc.py`)
    → 體積 / 計數用 USDA 份量資料換公克 → 烹煮係數(`nutrition/cooking_yields.yaml`,每筆須附出處)
  - 篩選:所有食材行都換算成功、每 100 g 在 [10, 900] kcal、類內 3·MAD 離群值剔除
  - 食譜層級索引:文字向量 = CLIP(標題 + 食材);圖片向量 = 所屬類別的圖片原型(RecipeNLG 沒有圖片)
  - RecipeNLG 沒有人份數 → `servings` 為 NULL,介面不顯示「1 人份」

## CPU 方案(無 GPU,2026-11-29 決定)

- **CLIP 本體一律凍結**。圖片只編碼一次並快取成 `data/features/*.npz`,之後全部在快取向量上運算
- 主模型 `ViT-B-32`(openai);速度對照 `MobileCLIP-S1`;中文對照 `xlm-roberta-base-ViT-B-32`
- 不跑 ViT-L/14、不做全模型微調。取代方案(都在快取向量上、CPU 數分鐘內):
  - Linear probe(`training/linear_probe.py`)
  - Tip-Adapter 免訓練(`training/tip_adapter.py`)
  - CLIP-Adapter + InfoNCE(`training/clip_adapter.py`)——報告中的「對比學習」
- 因為本體不更新,不會有災難性遺忘;報告寫成設計優點
- train split 預設每類抽 100 張(`--per-class 100`)
- 超參數只用 train 內切出的驗證集挑選,test 只在最後評估一次
- 若之後要全模型微調,改到 Kaggle / Colab 免費 GPU 跑,向量下載回本機

## 已確定的設計決策

1. **熱量以每 100 g 為主**。照片與文字無法判斷份量,所以不從照片估份量。
   - 每 100 g 熱量 = 食譜總熱量 ÷ 成品總重 × 100
   - 成品總重要考慮烹煮重量變化(米麵吸水變重、肉類失水變輕),係數需有出處
   - 取 top-k(預設 10,**不限類別**)相似食譜的每 100 g 熱量,顯示加權平均與最小到最大範圍
     (2026-12-01 依 Nutrition5k 評估由「先選類別、k=3」改為此設定;點選辨識候選可只看該類別)
   - Nutrition5k 學到的線性校正**不套用**在網站上(只適用混合餐盤,會嚴重低估單一高熱量菜色)
2. **使用者自行輸入食用量(公克)**,總熱量 = 每 100 g 熱量 × 公克數 ÷ 100,在前端計算。
   - 快捷選項:食譜 1 人份、100 / 200 / 300 g、整份食譜
   - 人份數缺失時不顯示「1 人份」選項,預設 100 g
3. **檢索方式**:圖片、文字、圖文混合。
   - q = α·f_img(image) + (1−α)·f_text(text),再 L2 normalize,α 預設 0.6
   - 資料端存文字向量與圖片向量,用 FAISS 內積檢索
4. **健康提醒(次要)**:規則引擎,門檻寫在 `health/rules.yaml`,不寫死在程式中。
   - LLM 只做文字轉代碼,風險判斷一律走規則引擎;過敏原是硬限制,獨立顯示
   - 門檻數值必須查證國健署與各疾病學會指引,不可使用示意值

## 資料集分工

| 資料集 | 用途 |
|---|---|
| Food-101 | **現階段主資料**:檢索單位、零樣本基準、微調、災難性遺忘檢查 |
| USDA FoodData Central(FNDDS)、台灣食品成分資料庫 | 每 100 g 營養素 |
| RecipeNLG | 之後的食譜文字庫(食材含用量、做法) |
| Recipe1M+ | 申請核准後:食譜層級圖文檢索與微調 |
| Nutrition5k | 驗證每 100 g 熱量誤差(真值 = 實測總熱量 ÷ 實測總重) |

## 程式結構

```
food-calorie/
├─ app.py          # Gradio 介面(待做)
├─ retrieval/      # CLIP 載入、編碼、融合、FAISS 查詢、Food-101 類別
├─ nutrition/      # 每 100 g 計算、top-k 彙整、食用量換算
├─ health/         # rules.yaml、規則引擎(待做)
├─ db/             # SQLite(待做)
├─ training/       # 零樣本評估、建索引、微調
├─ tests/          # python -m pytest
├─ results/        # 實驗結果 JSON(不進版控)
└─ data/           # 原始資料、特徵快取、索引、adapter 權重(不進版控)
```

`retrieval/`、`nutrition/`、`health/` 寫成與介面無關的純函式。

## 開發順序

1. Food-101 下載、特徵快取、零樣本基準(Top-1 / Top-5,英文與中文 prompt) ← 程式已寫
2. 建類別索引(文字 + 圖片原型)、w_img 消融 ← 程式已寫
3. Linear probe / Tip-Adapter / CLIP-Adapter 比較 ← 程式已寫
4. RecipeNLG 食譜計算入庫、食譜層級索引 ← 程式已寫;待補 fdc_overrides、cooking_yields、人工核對
5. Gradio demo(`app.py`)
6. 評估與消融(單圖 / 單文 / 融合、α、k)
7. 次要功能:健康提醒、類似菜色

指令與預估時間見 README.md。

## 目前實驗數字(ViT-B/32 openai,CPU)

- 零樣本 Food-101 test 全部 25,250 張:top-1 84.1%、top-5 97.4%
- 類別索引 w_img 消融:0 → 84.1%、0.25 → 85.0%、0.5 → 84.7%、1.0 → 80.7%
  - 注意:目前是在 test 上挑 w_img,報告前要改用 train 切出的驗證集挑選
- 網站預設 w_img = 0.25;瀏覽器模型(圖片 q8 + 文字 q4)約比 Python fp32 低 3 個百分點

## 食譜資料現況(2026-11-30)

- RecipeNLG 來源:HF 鏡像 SandhyaKilari/RecipeNLG_dataset(與官方 full_dataset.csv 同格式);USDA SR Legacy 2018-04
- 全量 2,231,142 筆 → 保留 3,102 筆、95 類;食材行失敗率 25%
- 沒有食譜的類別:beef_carpaccio、bibimbap、fried_calamari、sashimi、seaweed_salad、tuna_tartare
- 烹煮係數(`cooking_yields.yaml`,40 條,每條附出處):
  - 米麵豆:由 SR Legacy 生熟成對條目的熱量比推算(`training/derive_yields.py`)
  - 肉類:USDA Table of Cooking Yields for Meat and Poultry(2012-12),含脂肪流失(假設滴油倒掉)
  - 套用到 662 / 3,099 筆食譜。中位數變化例:carbonara 313→180、fried_rice 258→198、ramen 201→150、
    pad_thai 209→133(下降);steak 104→116、chicken_wings 128→169(上升,肉類失水)
  - 未處理:蒸發(湯、燉菜)、烘焙失水(蛋糕、麵包)、油炸失水
- 油炸用油(`nutrition/frying.yaml`):油炸類菜色的「oil for frying」行不計入,改以 SR Legacy 炸好成品的
  脂肪 /(蛋白質 + 碳水)比值估算吸油量,加成一行「(估算)油炸吸油」;其他類別的抹鍋油略過
  - 3,121 筆食譜中有 41 筆加了吸油量;beignets 中位數 458 → 307、falafel 300 → 327、french_fries 92 → 102
  - french_fries 仍偏低,因為保留的 50 筆多數是烤箱薯條(資料本身如此),不是計算錯誤
  - 吸油量以「全部食材」為基準,食譜含非油炸配料(沾醬、配菜)時會高估
- 網站的食譜權重用 softmax(T=100),幾乎等於只取 top-1;k 與權重方式應以 Nutrition5k 評估決定

## Nutrition5k 評估(2026-12-01,`training/eval_nutrition5k.py`)

- test 502 盤(depth_test_ids 的俯視照片);真值每 100 g 中位數 119 kcal;Python fp32 CLIP
- **系統目前輸給簡單基準**:
  - 固定猜 Nutrition5k train 中位數:MAE 73.5、MdAPE 38.5%
  - 網站設定(α=0.6、先選類別、k=3、softmax):MAE 119.1、MdAPE 52.0%、Spearman −0.12
  - 掃描中最好(α=0.6、全食譜檢索、k=10、softmax):MAE 86.3、MdAPE 49.1%、Spearman 0.19
- 系統性高估約 +32~42 kcal/100 g(食譜庫中位數 ~181,自助餐盤多蔬菜、密度低)
- 「全食譜檢索」在每個 α 都優於「先選類別」;k 越大越好(平均化降低變異)
- **正式結果(train 2,743 盤選設定與校正,test 只評一次)**:
  - train 5-fold CV 選出:α=1.0(只用圖片)、全食譜檢索、k=20、等權;線性校正 truth ≈ 39.2 + 0.500·pred
  - test:MAE 71.0、bias +4.8、MdAPE 37.0%、Spearman 0.26
  - 對照:train 中位數基準 MAE 73.5 / ρ 0.03;未校正 MAE 87.5;網站目前設定 MAE 119.1 / ρ −0.12
  - 只小幅贏過基準(未做顯著性檢定);b=0.5 代表預測被大幅往平均拉回,檢索訊號弱
  - 未校正時 train 上 α=0.4~0.6 融合最好,校正後只用圖片最好(差距都很小)
- 原因(報告需寫):Nutrition5k 是自助餐廳混合餐盤,多數不屬於 Food-101 的 101 類;RecipeNLG 偏甜點烘焙

## 中文查詢與「不在資料庫」判斷(2026-12-02,`training/eval_multilingual.py`)

- **多語文字編碼器不採用**:sentence-transformers/clip-ViT-B-32-multilingual-v1 與官方實作輸出一致(cos 1.000),
  但模型本身太弱:Food-101 零樣本英文 43.8%(OpenAI 84.1%)、中文 19.7%;中文菜名對到正確類別僅 14%,
  不同中式菜都對到壽司 / 牛排。`retrieval/multilingual.py` 保留作為報告中的負面結果
- 網站的中文處理:字典翻譯菜名;有翻到時去掉其餘中文贅字;完全翻不到 → 視為不在資料庫
  (有照片:忽略文字只用照片;只有文字:顯示「找不到這道菜」,不給數字)
- 「可能不在資料庫」警示(meta.ood):
  - 圖片:top-1 類別分數 < 0.4194(Food-101 test 第 5 百分位,瀏覽器 q8 模型);Nutrition5k 餐盤 77.7% 會被提醒
  - 英文文字:< 0.74(in/out 中位數 0.82/0.66 的中點);40 個中台式菜英文名 100% 低於此值
  - 字典規則:40 個不在 Food-101 的中台式菜名 100% 被判為不在資料庫,101 類中文名 100% 通過
- 下一步(C):擴充中式 / 台式菜(下廚房食譜語料 + TFDA 食品營養成分資料集)

## 網站(GitHub Pages)

- 前端在 `docs/`,CLIP 用 transformers.js 3.8.1 在瀏覽器執行,詳見 README
- 文字模型不可用 q8(量化失真),用 q4
- transformers.js 依序嘗試 jsdelivr → unpkg(本機網路曾連不到 jsdelivr),ONNX wasm 跟著用同一個 CDN;
  model.js 延後到第一次查詢才載入,CDN 失敗時顯示錯誤而不是整頁沒反應
- `docs/data/` 由 `training/export_web.py` 產生,要 commit

## 已知限制(報告需寫明)

- 101 個類別不涵蓋多數台灣菜;類別層級熱量無法反映同類菜色的做法差異
- 標題比對有誤差(例如美式 chicken and dumplings 會被歸到 dumplings)
- 成品總重是估計值:烹煮蒸發的水分無法得知,湯品與燉菜的每 100 g 熱量可能偏低
- 只保留所有食材都換算成功的食譜,可能偏向食材較簡單的食譜
- 鈉與糖多來自調味,照片看不出來
- 健康提醒是一般性提醒,不是醫療建議

頁尾固定免責聲明:數值為估算,僅供一般飲食參考,不能取代醫師或營養師建議。
