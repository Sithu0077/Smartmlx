def extract_meta_features(profile, complexity):
    return [
        profile["samples"],
        profile["features"],
        profile["imbalance_ratio"],
        profile["sparsity"],
        complexity
    ]