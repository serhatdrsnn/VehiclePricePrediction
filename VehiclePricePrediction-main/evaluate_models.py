import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import lightgbm as lgb

from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.preprocessing import LabelEncoder

from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.svm import SVR
from catboost import CatBoostRegressor


print("WORKING DIRECTORY:", os.getcwd())
os.makedirs("results", exist_ok=True)


df = pd.read_csv("vehicleprice.csv")

df.drop(columns=["Car/Suv"], inplace=True, errors="ignore")
df.drop(["Location", "Title"], axis=1, inplace=True)

df.dropna(
    subset=["Brand","Model","Price","Year","Kilometres","Doors","Seats","BodyType"],
    inplace=True
)

df["UsedOrNew"] = df["UsedOrNew"].astype(str).str.strip().str.upper()
df = df[df["UsedOrNew"] != "DEMO"]

df["Kilometres"] = pd.to_numeric(df["Kilometres"], errors="coerce")
df["Price"] = pd.to_numeric(df["Price"], errors="coerce")
df.dropna(subset=["Kilometres","Price"], inplace=True)

df["FuelConsumption_new"] = df["FuelConsumption"].str.extract(r"(\d+\.?\d*)").astype(float)
df["Engine_new"] = df["Engine"].str.extract(r"(\d+\.?\d*)").astype(float)
df["Cylinders_new"] = df["CylindersinEngine"].str.extract(r"(\d+)").astype(float)
df["Doors_new"] = df["Doors"].str.extract(r"(\d+)").astype(float)
df["Seats_new"] = df["Seats"].str.extract(r"(\d+)").astype(float)

df["Car_Age"] = 2025 - df["Year"]
df["KM_per_Year"] = df["Kilometres"] / (df["Car_Age"] + 1)
df["log_KM"] = np.log1p(df["Kilometres"])
df["log_Engine"] = np.log1p(df["Engine_new"])
df["log_FuelCons"] = np.log1p(df["FuelConsumption_new"])

df.drop(
    ["FuelConsumption","Engine","CylindersinEngine","Doors","Seats"],
    axis=1,
    inplace=True
)

df.dropna(inplace=True)

cat_cols = [
    "Brand","Model","UsedOrNew",
    "DriveType","FuelType","ColourExtInt",
    "BodyType","Transmission"
]


y = np.log1p(df["Price"])
X = df.drop("Price", axis=1)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

y_true = np.expm1(y_test)


X_lgb = X.copy()
for col in cat_cols:
    X_lgb[col] = X_lgb[col].astype("category")

X_train_lgb, X_test_lgb, y_train_lgb, y_test_lgb = train_test_split(
    X_lgb, y, test_size=0.2, random_state=42
)

train_data = lgb.Dataset(
    X_train_lgb,
    label=y_train_lgb,
    categorical_feature=cat_cols,
    free_raw_data=False
)

val_data = lgb.Dataset(
    X_test_lgb,
    label=y_test_lgb,
    categorical_feature=cat_cols,
    reference=train_data,
    free_raw_data=False
)

params = {
    "objective": "regression",
    "metric": "mae",
    "learning_rate": 0.03,
    "num_leaves": 128,
    "verbosity": -1
}

lgb_model = lgb.train(
    params,
    train_data,
    num_boost_round=2000,
    valid_sets=[val_data],
    callbacks=[lgb.early_stopping(100)]
)

lgb_preds = np.expm1(lgb_model.predict(X_test_lgb))

df_enc = df.copy()
for col in cat_cols:
    le = LabelEncoder()
    df_enc[col] = le.fit_transform(df_enc[col].astype(str))

X_enc = df_enc.drop("Price", axis=1)
y_enc = np.log1p(df_enc["Price"])

X_train_e, X_test_e, y_train_e, y_test_e = train_test_split(
    X_enc, y_enc, test_size=0.2, random_state=42
)

y_true_e = np.expm1(y_test_e)

models = {
    "Linear Regression": LinearRegression(),
    "Decision Tree": DecisionTreeRegressor(random_state=42),
    "Random Forest": RandomForestRegressor(n_estimators=200, random_state=42),
    "Gradient Boosting": GradientBoostingRegressor(random_state=42),
    "SVR": SVR(),
    "CatBoost": CatBoostRegressor(
        iterations=600,
        learning_rate=0.05,
        depth=8,
        verbose=False
    )
}

results = []


results.append([
    "LightGBM",
    mean_absolute_error(y_true, lgb_preds),
    root_mean_squared_error(y_true, lgb_preds),
    r2_score(y_true, lgb_preds)
])


for name, model in models.items():
    model.fit(X_train_e, y_train_e)
    preds = np.expm1(model.predict(X_test_e))

    results.append([
        name,
        mean_absolute_error(y_true_e, preds),
        root_mean_squared_error(y_true_e, preds),
        r2_score(y_true_e, preds)
    ])


results_df = pd.DataFrame(
    results,
    columns=["Model", "MAE", "RMSE", "R2"]
).sort_values("MAE")

results_df.to_csv("results/model_metrics.csv", index=False)
print("\nMODEL METRICS:\n")
print(results_df)



def ieee_barh(x, y, xlabel, filename):
    plt.figure(figsize=(6.5, 3.5))
    plt.barh(x, y, color="gray")
    plt.xlabel(xlabel)
    plt.ylabel("Model")
    plt.gca().invert_yaxis()
    plt.grid(axis="x", linestyle="--", alpha=0.6)
    plt.tight_layout()
    plt.savefig(filename, dpi=300)
    plt.close()

ieee_barh(
    results_df["Model"],
    results_df["MAE"],
    "Mean Absolute Error ($)",
    "results/mae_comparison_ieee.png"
)

ieee_barh(
    results_df["Model"],
    results_df["RMSE"],
    "Root Mean Squared Error ($)",
    "results/rmse_comparison_ieee.png"
)

ieee_barh(
    results_df["Model"],
    results_df["R2"],
    "R² Score",
    "results/r2_comparison_ieee.png"
)
