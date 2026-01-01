from sklearn.ensemble import IsolationForest
model = IsolationForest(contamination=0.1)

def train(data):
    model.fit(data)

def predict(sample):
    return model.decision_function([sample])[0]


