import pandas as pd
import numpy as np
import io
import pickle
import xgboost as xgb
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, OneHotEncoder
from sklearn.metrics import mean_squared_error, r2_score, accuracy_score, f1_score
import plotly.express as px

class ModelingAgent:
    def __init__(self, df: pd.DataFrame, target_column: str, selected_features: list = None, task_type: str = None):
        self.df = df.copy()
        self.target = target_column
        self.features = selected_features or [col for col in df.columns if col != target_column]
        self.model = None
        self.task_type = task_type  # bisa "classification" / "regression" / None

    # 🔹 Preprocess automatically (encode categorical)
    def _preprocess(self):
        df = self.df[self.features + [self.target]].dropna()
        X = pd.get_dummies(df[self.features], drop_first=True)
        y = df[self.target]

        # --- Task detection logic ---
        if self.task_type not in ["classification", "regression"]:
            # Ambil unique non-null values
            unique_vals = pd.Series(y).dropna().unique()

            # 1️⃣ Explicit object/categorical → classification
            if y.dtype == "object" or y.dtype.name == "category":
                self.task_type = "classification"

            # 2️⃣ Numeric 0/1 → classification (even if int/float)
            elif np.array_equal(np.sort(unique_vals), np.array([0, 1])):
                self.task_type = "classification"

            # 3️⃣ Small integer set (e.g. 0,1,2,3) → classification
            elif all(isinstance(v, (int, np.integer)) for v in unique_vals) and len(unique_vals) <= 5:
                self.task_type = "classification"

            # 4️⃣ Default fallback → regression
            else:
                self.task_type = "regression"

        # --- Encode target if classification ---
        if self.task_type == "classification":
            y = LabelEncoder().fit_transform(y.astype(str))

        print(f"[DEBUG] Detected task_type = {self.task_type} "
              f"for target '{self.target}' | unique values = {pd.Series(y).unique()[:10]}")

        return X, y

    # 🔹 Train model automatically based on task type
    def train_model(self):
        X, y = self._preprocess()
        self.X_train = X 
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

        num_classes = len(np.unique(y))

        # ✅ Tentukan model sesuai task_type
        if self.task_type == "classification":
            if num_classes > 2:
                objective = "multi:softprob"
                eval_metric = "mlogloss"
                model = xgb.XGBClassifier(objective=objective, eval_metric=eval_metric)
            else:
                objective = "binary:logistic"
                eval_metric = "logloss"
                model = xgb.XGBClassifier(objective=objective, eval_metric=eval_metric)
        else:
            objective = "reg:squarederror"
            eval_metric = "rmse"
            model = xgb.XGBRegressor(objective=objective, eval_metric=eval_metric)

        model.fit(X_train, y_train)
        self.model = model
        y_pred = model.predict(X_test)

        # 🧮 Perhitungan metrik
        if self.task_type == "classification":
            # 🔹 Multi-class
            if num_classes > 2:
                acc = accuracy_score(y_test, y_pred)
                f1 = f1_score(y_test, y_pred, average="weighted")
            # 🔹 Binary classification
            else:
                acc = accuracy_score(y_test, y_pred)
                f1 = f1_score(y_test, y_pred)
            metrics = {"accuracy": round(acc, 4), "f1_score": round(f1, 4)}

        else:
            # 🔹 Regression
            rmse = np.sqrt(mean_squared_error(y_test, y_pred))
            r2 = r2_score(y_test, y_pred)
            metrics = {"rmse": round(rmse, 4), "r2": round(r2, 4)}

        return {"task_type": self.task_type, **metrics}

    # 🔹 Save model bytes (for DB or reuse)
    def get_model_bytes(self):
        buf = io.BytesIO()
        pickle.dump(self.model, buf)
        buf.seek(0)
        return buf.getvalue()

    # 🔹 Plot feature importance
    def feature_importance_plot_bytes(self):
        if hasattr(self.model, "feature_importances_"):
            importance = self.model.feature_importances_
            features = self.X_train.columns

            fig = px.bar(
                x=importance,
                y=features,
                orientation="h",
                title="Feature Importance (XGBoost)",
                color=importance,
                color_continuous_scale="Blues"
            )

            fig.update_layout(
                title_font=dict(size=18, color="#FFFFFF"),
                xaxis_title="Importance",
                yaxis_title="Features",
                plot_bgcolor="#121212",
                paper_bgcolor="#121212",
                font=dict(color="#FFFFFF"),
                coloraxis_showscale=False
            )
            return fig  # langsung return Plotly Figure
        return None
