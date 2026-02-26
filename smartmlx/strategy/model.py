from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

class ModelStrategy:
    def decide(self, profile, complexity, log):
        if complexity < 0.3:
            log.add("Low complexity → Logistic Regression")
            return "logistic"
        if complexity < 0.6:
            log.add("Medium complexity → Random Forest")
            return "rf"
        if profile["samples"] > 50000:
            log.add("High complexity + large data → LightGBM")
            return "lgbm"
        log.add("High complexity → XGBoost")
        return "xgb"

    def build(self, name):
        if name == "logistic":
            return LogisticRegression(max_iter=1000)
        if name == "rf":
            return RandomForestClassifier(n_estimators=300)
        if name == "xgb":
            return XGBClassifier(eval_metric="logloss", use_label_encoder=False)
        if name == "lgbm":
            return LGBMClassifier()