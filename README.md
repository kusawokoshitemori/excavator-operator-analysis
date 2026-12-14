# excavator-operator-analysis

ショベルカーの操作ログから経路ごとに7つの特徴量を計算し，熟練者の操作を基準にして，
初心者の操作を k-means（k = 3）で分類する研究用コード．

## 環境
Python 3.12 / scikit-learn 1.9.1．GPU は不要（全経路で約30秒）．

```
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## データ
ログ `ExtractedFeatures.csv` はリポジトリに含めていない．
[InvRL_Auto-Evaluate](https://github.com/pranavAL/InvRL_Auto-Evaluate/blob/main/datasets/ExtractedFeatures.csv)
から入手し，`data/ExtractedFeatures.csv` に置く．

## 実行
```
python -m excavator_kmeans.run [ログのCSV] [出力先]    # 既定: data/ExtractedFeatures.csv, outputs/
pytest
```

`outputs/` に経路ごと（`XX` = 01〜11）に次のファイルができる．

| ファイル | 内容 |
|---|---|
| `result_routeXX.csv` | 各操作者のクラスタ番号と特徴量 |
| `centers_routeXX.csv` | クラスタごとの人数と中心（元の単位） |
| `summary.csv` | 経路ごとの目的関数値 J |

## 構成
- `excavator_kmeans/data.py`       ログの読み込み，操作者・経路の整理，熟練者の判定
- `excavator_kmeans/features.py`   行ごとの量，バケットの動作の区切り，特徴量，熟練者の基準
- `excavator_kmeans/dataset.py`    経路ごとの特徴量データセット
- `excavator_kmeans/clustering.py` 前処理と k-means
- `excavator_kmeans/run.py`        全経路の実行
- `tests/`                         テスト
