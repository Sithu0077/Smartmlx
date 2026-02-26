class ComplexityScorer:
    def score(self, profile):
        return round(
            0.2 * min(profile["samples"] / 100000, 1) +
            0.2 * min(profile["imbalance_ratio"] / 20, 1) +
            0.2 * profile["sparsity"] +
            0.2 * (1 if profile["noise_level"] == "high" else 0.3) +
            0.2 * 0.5,
            3
        )