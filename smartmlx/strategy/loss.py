class LossStrategy:
    def decide(self, profile, log):
        if profile["imbalance_ratio"] > 10:
            log.add("Weighted loss selected")
            return "weighted"
        log.add("Standard loss selected")
        return "standard"