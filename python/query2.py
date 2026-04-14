import pandas as pd
from sklearn.ensemble import IsolationForest

# Loading dataset
df = pd.read_csv("C:\\Users\\shash\\Desktop\\Book1.csv")

# Convert timestamp
df["Timestamp"] = pd.to_datetime(df["Timestamp"], dayfirst=True)

# Create EnergyPerUnit
df["EnergyPerUnit"] = df["EnergyConsumption"] / df["ProductionUnits"]

# Select feature for anomaly detection
X = df[["EnergyPerUnit"]]

# Isolation Forest model (top 1% anomalies)
model = IsolationForest(contamination=0.01, random_state=42)

df["Anomaly"] = model.fit_predict(X)

# Extract anomalies
anomalies = df[df["Anomaly"] == -1]

print("Top Energy Anomalies:")
print(anomalies[["Timestamp","MachineID","Plant","EnergyPerUnit"]])

anomalies.to_csv("energy_anomalies.csv", index=False)

#plotting graph
import matplotlib.pyplot as plt

plt.scatter(df.index, df["EnergyPerUnit"], label="Normal")
plt.scatter(anomalies.index, anomalies["EnergyPerUnit"], color="red", label="Anomaly")

plt.title("Energy Spike Detection")
plt.xlabel("Index")
plt.ylabel("EnergyPerUnit")
plt.legend()

plt.show()