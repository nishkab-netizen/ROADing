import pandas as pd
import numpy as np

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
from sklearn.metrics import confusion_matrix
from sklearn.metrics import accuracy_score

import matplotlib.pyplot as plt

df = pd.read_csv(r"C:\Users\Nishka Bisht\Desktop\COLLEGE\Project\random_forest_dataset.csv")

X = df.drop(columns=['cluster', 'label'])
y = df['label']

split = int(0.8 * len(df))

X_train = X.iloc[:split]
X_test = X.iloc[split+4:]

y_train = y.iloc[:split]
y_test = y.iloc[split+4:]

print("Training labels:")
print(y_train.value_counts())

print("Testing labels:")
print(y_test.value_counts())

rf = RandomForestClassifier(
    n_estimators=300,
    max_depth=4,
    class_weight='balanced',
    random_state=42,
    n_jobs=-1
)

rf.fit(X_train, y_train)
print("Model trained successfully")

y_pred = rf.predict(X_test)
#print(y_pred)

print("Training Accuracy:", rf.score(X_train, y_train))
print("Testing Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:")
print(classification_report(y_test, y_pred, zero_division=0))
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred, labels=[0, 1]))

importance = pd.Series(
    rf.feature_importances_,
    index=X.columns
)

importance = importance.sort_values(ascending=False)

print(importance)

importance.plot(kind='bar', figsize=(12, 5))

plt.title("Random Forest Feature Importance")
plt.xlabel("Features")
plt.ylabel("Importance")
plt.tight_layout()
plt.show()