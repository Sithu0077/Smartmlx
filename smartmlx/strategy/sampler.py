from imblearn.over_sampling import SMOTE

class SamplerStrategy:
    def decide(self, profile, log):
        if profile["imbalance_ratio"] > 5:
            log.add("Imbalance detected → SMOTE applied")
            return "smote"
        log.add("No sampling required")
        return "none"

    def apply(self, X, y, strategy):
        if strategy == "smote":
            return SMOTE().fit_resample(X, y)
        return X, y