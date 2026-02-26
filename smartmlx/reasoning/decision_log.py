class DecisionLog:
    def __init__(self):
        self.logs = []

    def add(self, msg):
        self.logs.append(msg)

    def dump(self):
        return "\n".join(self.logs)