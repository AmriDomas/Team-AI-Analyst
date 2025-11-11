# agents/eda_agent.py
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import io
import base64
from scipy import stats
import plotly.express as px

class EDAAgent:
    def __init__(self, df: pd.DataFrame):
        self.df = df.copy()

    # -----------------------------
    # 📊 1. Summary Stats
    # -----------------------------
    def summary_stats(self):
        """Return summary statistics as dictionary"""
        return self.df.describe(include='all').fillna("NaN").to_dict()

    # -----------------------------
    # 🔥 2. Numeric Correlation Heatmap
    # -----------------------------
    def correlation_plot(self):
        numeric_df = self.df.select_dtypes(include=["float", "int"])
        if numeric_df.shape[1] < 2:
            return None
        corr = numeric_df.corr()
        fig = px.imshow(
            corr,
            text_auto=".2f",
            color_continuous_scale="RdBu_r",
            title="Correlation Matrix"
        )
        return fig

    # -----------------------------
    # 📈 3. Numeric Distribution Plots
    # -----------------------------
    def distribution_plots(self):
        numeric_cols = self.df.select_dtypes(include=["float", "int"]).columns
        figs = {}
        for col in numeric_cols:
            fig = px.histogram(
                self.df,
                x=col,
                nbins=30,
                marginal="box",
                title=f"Distribution of {col}",
                opacity=0.8,
                color_discrete_sequence=["#3A86FF"]
            )
            figs[col] = fig
        return figs

    # -----------------------------
    # 🔤 4. Categorical Variable Analysis
    # -----------------------------
    def analyze_categorical(self):
        """Analyze categorical variables"""
        categorical_cols = self.df.select_dtypes(include=['object', 'category']).columns
        if len(categorical_cols) == 0:
            return None

        results = {}
        for col in categorical_cols:
            value_counts = self.df[col].value_counts(dropna=False)
            results[col] = {
                'value_counts': value_counts.to_dict(),
                'unique_count': self.df[col].nunique()
            }
        return results

    # -----------------------------
    # 🔗 5. Numeric–Categorical Correlation (ANOVA)
    # -----------------------------
    def analyze_numeric_categorical_corr(self):
        """Analyze correlation between numeric and categorical variables"""
        numeric_cols = self.df.select_dtypes(include=[np.number]).columns
        categorical_cols = self.df.select_dtypes(include=['object', 'category']).columns

        if len(numeric_cols) == 0 or len(categorical_cols) == 0:
            return None

        results = {}
        for cat_col in categorical_cols:
            for num_col in numeric_cols:
                groups = [group[num_col].dropna().values for _, group in self.df.groupby(cat_col)]
                if len(groups) >= 2:
                    try:
                        f_stat, p_value = stats.f_oneway(*groups)
                        results[f"{cat_col}_{num_col}"] = {
                            'f_statistic': float(f_stat),
                            'p_value': float(p_value)
                        }
                    except Exception:
                        continue
        return results

    # -----------------------------
    # 📦 6. Combined EDA summary
    # -----------------------------
    def full_eda_summary(self):
        """Run all EDA subroutines and return combined dictionary"""
        return {
            "summary_stats": self.summary_stats(),
            "categorical_analysis": self.analyze_categorical(),
            "num_cat_correlation": self.analyze_numeric_categorical_corr()
        }
