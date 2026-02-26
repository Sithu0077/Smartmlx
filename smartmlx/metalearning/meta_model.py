from sklearn.ensemble import RandomForestClassifier

class MetaModel:
    def __init__(self):
        self.model = RandomForestClassifier()

    def train(self, X_meta, y_meta):
        self.model.fit(X_meta, y_meta)

    def predict(self, features):
        return self.model.predict([features])[0]