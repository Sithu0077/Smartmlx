import pandas as pd

from profiler.dataset_profiler import DatasetProfiler
from profiler.complexity import ComplexityScorer
from reasoning.decision_log import DecisionLog
from strategy.sampler import SamplerStrategy
from strategy.loss import LossStrategy
from strategy.model import ModelStrategy
from pipeline.trainer import Trainer
from report.explain import Explainer

class SmartMLX:
    def __init__(self, data, target):
        self.df = pd.read_csv(data)
        self.target = target

    def fit(self):
        log = DecisionLog()

        profile = DatasetProfiler(self.df, self.target).profile()
        log.add(f"Task detected: {profile['task']}")

        complexity = ComplexityScorer().score(profile)
        log.add(f"Dataset Complexity Score: {complexity}")

        X = self.df.drop(columns=[self.target])
        y = self.df[self.target]

        sampler = SamplerStrategy()
        strategy = sampler.decide(profile, log)
        X, y = sampler.apply(X, y, strategy)

        loss = LossStrategy().decide(profile, log)

        model_strategy = ModelStrategy()
        model_name = model_strategy.decide(profile, complexity, log)
        model = model_strategy.build(model_name)

        score = Trainer().train(model, X, y, profile["task"])

        Explainer().show(profile, log.dump(), score, profile["task"])