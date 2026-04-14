import pandas as pd
from sklearn.ensemble import RandomForestClassifier
import pickle

data = {
    'income': [50000, 60000, 30000, 80000],
    'loan': [20000, 25000, 15000, 30000],
    'term': [12, 24, 12, 36],
    'credit': [750, 800, 650, 700],
    'status': [1, 1, 0, 1]
}

df = pd.DataFrame(data)

X = df[['income','loan','term','credit']]
y = df['status']

model = RandomForestClassifier()
model.fit(X, y)

pickle.dump(model, open("model.pkl", "wb"))

print("Model saved!")
