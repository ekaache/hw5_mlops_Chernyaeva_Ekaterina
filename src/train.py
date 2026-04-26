import pickle
import json
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import yaml

with open('params.yaml', 'r') as f:
    params = yaml.safe_load(f)

with open('data/processed/X_train.pkl', 'rb') as f:
    X_train = pickle.load(f)
with open('data/processed/X_test.pkl', 'rb') as f:
    X_test = pickle.load(f)
with open('data/processed/y_train.pkl', 'rb') as f:
    y_train = pickle.load(f)
with open('data/processed/y_test.pkl', 'rb') as f:
    y_test = pickle.load(f)

model = RandomForestClassifier(
    n_estimators=params['train']['n_estimators'],
    max_depth=params['train']['max_depth'],
    random_state=params['train']['random_state']
)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

with open('model.pkl', 'wb') as f:
    pickle.dump(model, f)

with open('metrics.json', 'w') as f:
    json.dump({"accuracy": accuracy}, f)

print(f"Model trained. Accuracy: {accuracy}")
