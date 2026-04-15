import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score

#Load
df = pd.read_csv("dataset\\HousingData.csv")
print("Shape:", df.shape)
print("\nMissing values:\n", df.isnull().sum())
print("\nDistribution summary:\n", df.describe())

#Handle missing data
df.fillna(df.median(), inplace=True)

#Split features
X = df.drop(columns="MEDV")
y = df["MEDV"]

#Normalize & train/test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test  = scaler.transform(X_test)

#Train
model = LinearRegression()
model.fit(X_train, y_train)

#Evaluate
y_pred = model.predict(X_test)
mse = mean_squared_error(y_test, y_pred)
r2  = r2_score(y_test, y_pred)

print(f"\nMSE : {mse:.2f}")
print(f"RMSE: {mse**0.5:.2f}")
print(f"R²  : {r2:.4f}")

#Predicted vs Actual plot
plt.figure(figsize=(7, 5))
plt.scatter(y_test, y_pred, alpha=0.7, edgecolors="k", linewidths=0.4)
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], "r--", lw=1.5, label="Perfect fit")
plt.xlabel("Actual Price (MEDV)")
plt.ylabel("Predicted Price (MEDV)")
plt.title(f"Predicted vs Actual  |  R²={r2:.3f}  MSE={mse:.2f}")
plt.legend()
plt.tight_layout()
plt.savefig("predicted_vs_actual.png", dpi=150)
plt.show()
