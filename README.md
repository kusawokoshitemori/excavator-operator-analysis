# excavator-operator-analysis

ショベルカー操作ログ（ExtractedFeatures.csv）から経路ごとに6つの特徴量を計算し，
熟練者の基準との差をもとに初心者の操作を k-means で分類する研究用コード．
主成分分析（PCA）は今後追加予定．

実装は，Claude と作成した設計書（非公開）に従う．

## 環境
- Python 3.12 / scikit-learn 1.9.1（`requirements.txt`）
- GPU は不要（sklearn の KMeans は CPU 専用．11経路で約30秒）

```
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## データ
`ExtractedFeatures.csv` はリポジトリに含めない．入手元: （ここに書く）
`data/ExtractedFeatures.csv` に置く．

## 構成
- `src/features/`  設計書 2〜7節（利用者・経路・特徴量）
- `src/clustering/` 設計書 8〜10節（標準化と k-means）
- `src/pca/`        今後追加
- `tests/`          設計書 11節のテスト
