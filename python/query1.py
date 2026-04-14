import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error
import numpy as np

# loading dataset
df = pd.read_csv("C:\\Users\\shash\\Desktop\\Book1.csv")

print(df.head())

# Converting date
df["Timestamp"] = pd.to_datetime(df["Timestamp"], dayfirst=True)
df["Month"] = df["Timestamp"].dt.month
df = df.drop(columns=["Timestamp"])

# Encode categorical columns
df = pd.get_dummies(df, columns=["Plant","MachineID"])

# Split dataset
X = df.drop("EnergyConsumption", axis=1)
y = df["EnergyConsumption"]

X_train, X_test, y_train, y_test = train_test_split(X,y,test_size=0.2)

# Model 1
model1 = LinearRegression()
model1.fit(X_train,y_train)

# Model 2
model2 = RandomForestRegressor()
model2.fit(X_train,y_train)

# Predictions
pred1 = model1.predict(X_test)
pred2 = model2.predict(X_test)

# RMSE
rmse1 = np.sqrt(mean_squared_error(y_test,pred1))
rmse2 = np.sqrt(mean_squared_error(y_test,pred2))

print("Linear Regression RMSE:",rmse1)
print("Random Forest RMSE:",rmse2)


# plotting graph
import matplotlib.pyplot as plt

models = ["Linear Regression", "Random Forest"]
rmse_values = [rmse1, rmse2]

plt.bar(models, rmse_values)
plt.title("Model Comparison (RMSE)")
plt.ylabel("RMSE")
plt.xlabel("Models")
plt.show()