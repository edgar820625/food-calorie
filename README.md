# 食物熱量與食譜查詢系統(CPU 版)

課程期末專題:上傳菜色照片或輸入菜名,用 CLIP 檢索相似食譜,估算每 100 g 熱量。
網站在 `docs/`,以 GitHub Pages 發布,模型在使用者瀏覽器中執行。

**網站:<https://edgar820625.github.io/food-calorie/>**(第一次查詢需下載約 220 MB 模型,之後由瀏覽器快取)

> 數值為估算,僅供一般飲食參考,不能取代醫師或營養師建議。本專案僅供教育用途。

## 資料來源與授權

| 資料 | 用途 | 授權 / 條款 |
|---|---|---|
| [RecipeNLG](https://recipenlg.cs.put.poznan.pl/)(Bień et al., INLG 2020),經 HF 鏡像 SandhyaKilari/RecipeNLG_dataset 取得 | 食譜標題、食材行、原始連結(`docs/data/recipes.json`,不含做法) | 限非商業研究與教育用途 |
| [USDA FoodData Central](https://fdc.nal.usda.gov/) SR Legacy (2018-04) | 食材營養素、份量換算、米麵生熟比 | 美國公有領域 |
| USDA Table of Cooking Yields for Meat and Poultry (2012-12) | 肉類烹煮產率與脂肪流失 | 美國公有領域 |
| [Food-101](https://data.vision.ee.ethz.ch/cvl/datasets_extra/food-101/)(Bossard et al., ECCV 2014) | 菜色類別、類別圖片原型(只發布向量,不發布圖片) | 見原網站 |
| [Nutrition5k](https://github.com/google-research-datasets/Nutrition5k)(Thames et al., CVPR 2021) | 每 100 g 熱量評估(不發布) | CC BY 4.0 |
| OpenAI CLIP ViT-B/32、[Xenova/clip-vit-base-patch32](https://huggingface.co/Xenova/clip-vit-base-patch32) | 圖文編碼 | MIT |

本 repo 的程式碼以 MIT 授權釋出(見 LICENSE);上表資料依各自條款,不在 MIT 範圍內。

所有指令都在 `food-calorie/` 資料夾下執行。

## 安裝

1. 安裝 Python 3.11(python.org,安裝時勾選 "Add python.exe to PATH")
2. 建立虛擬環境並安裝套件:

虛擬環境放在短路徑,避免 Windows 260 字元路徑上限(專案資料夾路徑太長時 pip 會失敗):

```powershell
python -m venv $env:USERPROFILE\.venvs\food-calorie
& $env:USERPROFILE\.venvs\food-calorie\Scripts\Activate.ps1
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
python -m pytest
```

資料同樣放短路徑。每次開新的終端機都要先設定:

```powershell
$env:FOOD_CALORIE_DATA = "$env:USERPROFILE\food-data"
```

## 實驗流程(依序執行)

| # | 指令 | 說明 | 預估時間(CPU) |
|---|---|---|---|
| 0 | `python -m training.download_food101_hf --splits validation train` | 從 Hugging Face 下載 Food-101 parquet(test 1.2 GB + train 3.8 GB),可續傳 | 依網速 |
| 1 | `python -m training.extract_features --split test` | 編碼 25,250 張 test(HF 上叫 validation) | 見下方實測 |
| 2 | `python -m training.extract_features --split train --per-class 100` | 每類 100 張 train | 見下方實測 |
| 3 | `python -m training.eval_zeroshot` | 零樣本 Top-1 / Top-5 | 1 分內 |
| 4 | `python -m training.build_index` | 建類別索引 + w_img 消融 | 1 分內 |
| 5 | `python -m training.linear_probe` | Linear probe | 數分 |
| 6 | `python -m training.tip_adapter` | Tip-Adapter | 1–2 分 |
| 7 | `python -m training.clip_adapter` | CLIP-Adapter + InfoNCE | 數分 |

結果 JSON 存在 `results/`。第 1、2 步會印出實際速度(張/秒)。

實測(ViT-B/32,本機 CPU):約 14.6 張/秒 → test 全部約 30 分鐘、train 每類 100 張約 12 分鐘。

快速試跑:第 1 步加 `--per-class 10`(1,010 張),再用
`python -m training.eval_zeroshot --features $env:FOOD_CALORIE_DATA\features\vitb32_test_n10.npz`。

注意:HF 版的類別編號順序和 torchvision 不同(cheesecake / cheese_plate 互換),
`training/food101_hf.py` 會依名稱自動對應,不要直接使用 HF 的 label 數字。
舊的 torchvision 來源仍可用:`--source torchvision --download`(5 GB 單檔,不能續傳)。

換模型時加 `--model`,例如 `--model mobileclip-s1`、`--model xlmr-b32`(中文 prompt 用 `--langs en zh`)。
每個模型都要重跑第 1、2 步的特徵擷取。

若電腦記憶體不足或 DataLoader 在 Windows 出錯,加 `--workers 0`。

## 網站(GitHub Pages 純前端版)

網站在 `docs/`,CLIP 用 transformers.js 在使用者瀏覽器中執行,不需要伺服器,照片也不會上傳。

### 架構

| 部分 | 來源 |
|---|---|
| 頁面與程式 | `docs/index.html`、`docs/js/`(`core.js` 為純函式,對應 Python 的 fusion / index / per100g) |
| CLIP 模型 | 瀏覽器從 Hugging Face 下載 `Xenova/clip-vit-base-patch32`:圖片 q8(89 MB)、文字 q4(126 MB),之後由瀏覽器快取 |
| 索引與營養資料 | `python -m training.export_web` 產生 `docs/data/`(類別向量、食譜向量 int8、recipes.json) |

### 瀏覽器版與 Python 版的差異(`training/check_browser_parity.py` 實測,test 303 張)

| 組合 | Top-1 |
|---|---|
| Python fp32 | 84.2% |
| 網站(圖片 q8 + 文字 q4) | 約 81% |

文字模型不能用 q8:量化失真太大(與 fp32 的 cosine 最低 0.61,零樣本 top-1 掉到 65%)。

### 更新網站資料

```powershell
python -m training.build_index --per-class 100
python -m training.export_web --per-class 100 --w-img <依 build_index 消融結果>
```

`--include-steps` 會把做法全文放上網站,公開前請先確認 RecipeNLG 授權是否允許再散布;預設只放熱量、食材表與原始連結。

### 本機預覽

```powershell
python -m http.server 8765 --directory docs
```

開 http://localhost:8765(不能直接雙擊 index.html,瀏覽器會擋住 module 與 fetch)。
`http://localhost:8765/tests.html` 是 `core.js` 的單元測試。

### 部署到 GitHub Pages

1. 在 GitHub 建立 repository,把 `food-calorie/` 的內容推上去(`docs/data/` 要一起 commit)
2. Repository → Settings → Pages → Source 選 **Deploy from a branch**,Branch 選 `main`、資料夾選 `/docs`
3. 等一兩分鐘,網址為 `https://<帳號>.github.io/<repo 名稱>/`

## 食譜與熱量資料(RecipeNLG + USDA)

### 需要手動下載的資料

| 資料 | 取得方式 | 放置位置 |
|---|---|---|
| RecipeNLG | recipenlg.cs.put.poznan.pl,同意使用條款後下載 `dataset.zip`,解壓出 `full_dataset.csv` | `data/recipenlg/full_dataset.csv` |
| USDA FDC SR Legacy | fdc.nal.usda.gov → Download Datasets → SR Legacy(CSV) | `data/fdc/sr_legacy/`(需要 `food.csv`、`food_nutrient.csv`、`food_portion.csv`) |

### 流程

| # | 指令 | 說明 |
|---|---|---|
| 8 | `python -m training.build_recipes --limit 200000` | 先小量試跑,看 `results/build_recipes_summary.json` 的失敗率 |
| 9 | 補 `nutrition/fdc_overrides.yaml` | 依 `results/unmatched_names.csv` 補常見但比對不到的食材 |
| 10 | 補 `nutrition/cooking_yields.yaml` | 查 USDA 烹煮係數表,每筆附出處 |
| 11 | `python -m training.build_recipes --overwrite` | 全量重建 `recipes.db` |
| 12 | 人工核對 `results/parse_audit.csv` | 50 行公克數,計算解析錯誤率(報告用) |
| 13 | `python -m training.build_recipe_index` | 食譜層級 CLIP 索引(需先完成第 2 步) |

第 8–12 步可以反覆跑:每補一輪 overrides,通過篩選的食譜就會變多。
