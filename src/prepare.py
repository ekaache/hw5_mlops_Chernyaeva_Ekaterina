import pandas as pd
from sklearn.model_selection import train_test_split
import pickle
import yaml
import os

os.makedirs('data/processed', exist_ok=True)

with open('params.yaml', 'r') as f:
    params = yaml.safe_load(f)

df = pd.read_csv('data/raw/iris.csv')
X = df.drop('variety', axis=1)
y = df['variety']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, 
    test_size=params['prepare']['test_size'], 
    random_state=params['prepare']['random_state']
)

with open('data/processed/X_train.pkl', 'wb') as f:
    pickle.dump(X_train, f)
with open('data/processed/X_test.pkl', 'wb') as f:
    pickle.dump(X_test, f)
with open('data/processed/y_train.pkl', 'wb') as f:
    pickle.dump(y_train, f)
with open('data/processed/y_test.pkl', 'wb') as f:
    pickle.dump(y_test, f)

print("Data preparation completed")
