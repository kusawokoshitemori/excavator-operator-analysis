"""定数と列名．"""

DELTA = 0.01       # 上げ・下げ・止まりを判断する閾値 [m]
BIG_RATIO = 0.2    # 大きい動作の境目 = BIG_RATIO * D
V_TH = 0.1         # x5 で数える V の閾値
EXPERT_TH = 75     # 熟練者とみなす最終的な点数（以上）
K = 3              # クラスタ数
N_ROUTES = 11      # 経路数

COL_SESSION = "Session id"
COL_SCORE = "Current trainee score at that time"
COL_GOAL = "Exercise Number of goals met"   # 目標の番号 = 経路番号
COL_PATH_TIME = "Current path time"
COL_THETA = "Bucket Angle"
COL_HEIGHT = "Bucket Height"
COL_PRESSURE = [
    "Tracks Ground Pressure Front Left",    # FL
    "Tracks Ground Pressure Front Right",   # FR
    "Tracks Ground Pressure Rear Left",     # RL
    "Tracks Ground Pressure Rear Right",    # RR
]

FEATURES = ["f1", "f2", "f3", "f4", "f5", "f6", "f7"]
RATIO_FEATURES = ["f1", "f4", "f6", "f7"]   # log をとる（熟練者の典型が 1）
COUNT_FEATURES = ["f2", "f3", "f5"]          # log1p をとる（回数）

