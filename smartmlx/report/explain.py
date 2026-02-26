class Explainer:
    def show(self, profile, decisions, score, task):
        print("\n📊 DATASET PROFILE")
        for k, v in profile.items():
            print(f"{k}: {v}")

        print("\n🧠 DECISION TRACE")
        print(decisions)

        metric = "Accuracy" if task == "classification" else "MSE"
        print(f"\n✅ Final {metric}: {round(score, 4)}")