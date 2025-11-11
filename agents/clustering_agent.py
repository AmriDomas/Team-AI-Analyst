# agents/clustering_agent.py
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import io
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler
import json
import plotly.graph_objects as go
import plotly.express as px
from utils.style_utils import style_plot


class ClusteringAgent:
    def __init__(self, df: pd.DataFrame):
        self.df = df.copy()

    # ---------------------------------------------
    # 🔹 1. Find optimal number of clusters (Elbow)
    # ---------------------------------------------
    def _find_optimal_clusters(self, X, max_k=10):
        inertias, silhouettes = [], []
        K_range = range(2, max_k + 1)

        for k in K_range:
            kmeans = KMeans(n_clusters=k, random_state=42)
            labels = kmeans.fit_predict(X)
            inertias.append(kmeans.inertia_)
            silhouettes.append(silhouette_score(X, labels))

        # Plot interaktif pakai Plotly
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=list(K_range), y=inertias, mode='lines+markers',
            name="Inertia (Elbow)", line=dict(color="#0077b6", width=2)
        ))
        fig.add_trace(go.Scatter(
            x=list(K_range), y=silhouettes, mode='lines+markers',
            name="Silhouette Score", line=dict(color="#ef476f", width=2, dash='dot'),
            yaxis="y2"
        ))

        fig.update_layout(
            title="Optimal Cluster Evaluation (Elbow & Silhouette)",
            xaxis=dict(title="Number of Clusters (k)"),
            yaxis=dict(title="Inertia", color="#0077b6"),
            yaxis2=dict(title="Silhouette Score", overlaying="y", side="right", color="#ef476f"),
            legend=dict(orientation="h", yanchor="bottom", y=-0.25, xanchor="center", x=0.5)
        )

        fig = style_plot(fig)
        best_k = int(K_range[np.argmax(silhouettes)])
        return best_k, fig

    # ---------------------------------------------
    # 🔹 2. Plot cluster scatter (2D PCA reduction)
    # ---------------------------------------------
    def _plot_clusters(self, X_scaled, labels):
        from sklearn.decomposition import PCA
        pca = PCA(n_components=2, random_state=42)
        reduced = pca.fit_transform(X_scaled)
        df_plot = pd.DataFrame(reduced, columns=["PC1", "PC2"])
        df_plot["Cluster"] = labels

        fig = px.scatter(
            df_plot,
            x="PC1", y="PC2",
            color=df_plot["Cluster"].astype(str),
            color_discrete_sequence=px.colors.qualitative.Set2,
            title="Cluster Visualization (PCA 2D)",
            hover_data={"PC1": ':.2f', "PC2": ':.2f', "Cluster": True}
        )

        # Apply consistent style
        fig = style_plot(fig)
        return fig

    # ---------------------------------------------
    # 🔹 3. Plot distributions per cluster
    # ---------------------------------------------
    def _plot_distributions(self, df_clusters, features):
        plots = {}
        for feature in features:
            fig = px.histogram(
                df_clusters,
                x=feature,
                color=df_clusters["Cluster"].astype(str),
                nbins=30,
                barmode="overlay",
                opacity=0.6,
                color_discrete_sequence=px.colors.qualitative.Set2,
                title=f"Distribution of {feature} by Cluster",
                hover_data=[feature, "Cluster"]
            )
            fig.update_traces(
                hovertemplate="<b>Cluster %{customdata[1]}</b><br>%{x}: %{y}<extra></extra>"
            )
            fig = style_plot(fig)
            plots[feature] = fig
        return plots

    # ---------------------------------------------
    # 🔹 4. Analyze cluster profiles
    # ---------------------------------------------
    def _analyze_clusters(self, df_clusters, features):
        """Return mean/median summary per cluster"""
        profile = df_clusters.groupby("Cluster")[features].agg(["mean", "median"])
        return profile.to_dict()

    # ---------------------------------------------
    # 🚀 5. Main clustering method
    # ---------------------------------------------
    def cluster(self, features, n_clusters=None, max_k=10):
        X = self.df[features].dropna()
        if X.empty:
            return {"error": "No valid data for clustering."}

        # Standardize
        X_scaled = StandardScaler().fit_transform(X)

        # --- Find best k if not provided
        if n_clusters is None:
            optimal_k, elbow_plot = self._find_optimal_clusters(X_scaled, max_k=max_k)
        else:
            optimal_k = n_clusters
            elbow_plot = None

        # --- Train final model
        model = KMeans(n_clusters=optimal_k, random_state=42)
        labels = model.fit_predict(X_scaled)
        self.df["cluster_id"] = labels

        # --- Compute silhouette
        silhouette_avg = silhouette_score(X_scaled, labels)

        # --- Attach results
        df_clusters = X.copy()
        df_clusters["Cluster"] = labels

        # --- Plots
        cluster_scatter = self._plot_clusters(X_scaled, labels)
        dist_plots = self._plot_distributions(df_clusters, features)

        # --- Cluster profile
        profile_df = self.df.groupby("cluster_id")[features].agg(["mean", "std"])
        profile_df.columns = [
            f"{col[0]}_{col[1]}".lower() if isinstance(col, tuple) else str(col).lower()
            for col in profile_df.columns
        ]
        cluster_profile = profile_df.reset_index().to_dict(orient="records")

        # --- Package result
        return {
            "optimal_k": optimal_k,
            "silhouette_score": float(silhouette_avg),
            "elbow_plot": elbow_plot,
            "cluster_scatter": cluster_scatter,
            "distribution_plots": dist_plots,
            "cluster_profile": cluster_profile,
            "data": df_clusters.reset_index(drop=True),
            "centers": model.cluster_centers_.tolist()
        }
