"""定数（設計書 0節）"""
DELTA = 0.01       # 止まりとみなす1行の高さの変化 [m]
BIG_RATIO = 0.2    # 大きい動作の境目 = BIG_RATIO * D
V_TH = 0.1         # x5 で数える V の閾値
EXPERT_TH = 75     # 熟練者とみなす最終の点数（以上）
K = 3              # クラスタ数
N_ROUTES = 11      # 経路数
TRUNC_INC = 1.0    # 途中で切れた経路の判定に使う最後の所要時間の増分 [s]
TRUNC_TOL = 1e-6   # 上の「ちょうど」の許容（浮動小数点誤差の分）

COL_USER = "Session id"
COL_SCORE = "Current trainee score at that time"
COL_PATH_TIME = "Current path time"
COL_THETA = "Bucket Angle"
COL_H = "Bucket Height"
COL_P = [
    "Tracks Ground Pressure Front Left",
    "Tracks Ground Pressure Front Right",
    "Tracks Ground Pressure Rear Left",
    "Tracks Ground Pressure Rear Right",
]
