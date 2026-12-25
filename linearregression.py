import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import sklearn.linear_model as skl
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score

df = pd.read_csv(r"C:\Users\Nishka Bisht\Desktop\COLLEGE\Project\dummy.csv")
df = df.dropna(subset=["Radio", "Sales"])
x = df[["Radio"]]
y = df["Sales"]

x_train , x_test, y_train, y_test = train_test_split(x, y, test_size = 0.2, random_state =55)

model = skl.LinearRegression()

model.fit(x_train, y_train)

print("Slope:", model.coef_)
print("Intercept:", model.intercept_)

y_pred = model.predict(x_test)

#print("Actual values:", y_test.values)
#print("Predicted values:", y_pred)

mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("Mean Squared Error:", mse)
print("R2 Score:", r2)

plt.scatter(x["Radio"], y, color="blue", label="Actual data")

plt.plot(
    x["Radio"],
    model.predict(x),
    color="red",
    label="Regression line"
)

plt.xlabel("No. of Radios")
plt.ylabel("Sales")
plt.legend()
plt.show()