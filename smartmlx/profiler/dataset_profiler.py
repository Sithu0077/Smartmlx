import pandas as pd
import numpy as np

class DatasetProfiler:
    def __init__(self, df, target):
        self.df = df
        self.target = target

    def profile(self):
        X = self.df.drop(columns=[self.target])
        y = self.df[self.target]

        return {
            "samples": len(self.df),
            "features": X.shape[1],
            "task": "classification" if y.nunique() < 10 else "regression",
            "imbalance_ratio": y.value_counts().max() / y.value_counts().min(),
            "missing_ratio": X.isnull().mean().mean(),
            "sparsity": (X == 0).mean().mean(),
            "noise_level": self._noise(X)
        }

    def _noise(self, X):
        corr = X.corr(numeric_only=True).abs()
        if corr.empty:
            return "unknown"
        return "high" if corr.mean().mean() < 0.25 else "low"