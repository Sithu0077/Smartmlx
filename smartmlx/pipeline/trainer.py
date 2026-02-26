from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, mean_squared_error

class Trainer:
    def train(self, model, X, y, task):
        Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2)
        model.fit(Xtr, ytr)
        preds = model.predict(Xte)

        if task == "classification":
            return accuracy_score(yte, preds)
        return mean_squared_error(yte, preds)