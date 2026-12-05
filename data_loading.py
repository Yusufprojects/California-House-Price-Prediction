from sklearn.datasets import fetch_california_housing
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
from sklearn.metrics import r2_score
from sklearn.metrics import mean_absolute_error
import pandas as pd


fch = fetch_california_housing(as_frame= True)
df = fch.frame


sns.histplot(df['MedHouseVal'],bins=30, kde=True)
plt.title("Distribution of MedHouseVal")
plt.show()

sns.scatterplot(data=df,x=df["MedInc"],y=df["MedHouseVal"],alpha=0.3)
plt.title('Median Income vs MedHouseVal')
plt.show()


corr_matrix = df.corr()
plt.figure(figsize=(10, 8))
sns.heatmap(corr_matrix,annot=True,cmap="coolwarm",fmt=".2f")
plt.title("Correlation Matrix")
plt.show()

X = df.drop('MedHouseVal', axis=1)
y = df['MedHouseVal']

print(X.head())
print(y.head())
print(X.shape)
print(y.shape)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print(X_train.head())
print(y_train.head())
print(X_test.head())

lr = LinearRegression()
lr.fit(X_train, y_train)
y_pred = lr.predict(X_test)
print(y_pred)

mse = mean_squared_error(y_test, y_pred)
print(mse)

r2 = r2_score(y_test, y_pred)
print(r2)
mae = mean_absolute_error(y_test, y_pred)
print(mae)

results = pd.DataFrame({"Actual": y_test,"Predicted": y_pred})

print(results.head(10))

sns.scatterplot(data=results,x="Actual",y="Predicted",alpha=0.3)

plt.plot([0, 5], [0, 5], 'r--', label="Perfect Prediction")
plt.xlabel("Actual Values")
plt.ylabel("Predicted Values")
plt.title("Actual vs Predicted")
plt.legend()
plt.show()

results = pd.DataFrame({"Actual": y_test,"Predicted": y_pred,"Residual":y_pred-y_test})
print(results.head(10))

sns.histplot(data=results["Residual"],bins=30, kde=True)
plt.axvline(color="r", label="Residual")
plt.title("Residual Distribution")
plt.show()

sns.scatterplot(data=results,x="Predicted",y="Residual",alpha=0.3)
plt.axhline(color="r", label="Residual",y=0)
plt.title("Residual vs Predicted")
plt.show()