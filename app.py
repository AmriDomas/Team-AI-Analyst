import streamlit as st
import pandas as pd
import os
from orchestration.coordinator_simple import run_pipeline
from db.db_utils import init_db
from agents.dispatcher_agent import DispatcherAgent
from agents.clustering_agent import ClusteringAgent
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas
from io import BytesIO
from agents.eda_agent import EDAAgent
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import io
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from utils.style_utils import style_plot
import plotly.io as pio
import json
import warnings
warnings.filterwarnings("ignore", category=UserWarning, module="matplotlib")


st.markdown(
    """
    <style>
    h3, h2, .stSubheader {
        font-size: 1.4rem !important;
        color: #222831;
        font-weight: 600;
    }
    .plot-container {
        border-radius: 12px;
        box-shadow: 0px 2px 10px rgba(0,0,0,0.05);
        padding: 10px;
        margin-bottom: 20px;
    }
    </style>
    """,
    unsafe_allow_html=True
)

st.set_page_config(page_title="Team of AI Analysts v3", layout="wide")
st.title("🤖 Team of AI Analysts — Advanced (FAISS + AutoGen-opt + Dispatcher)")

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
if not OPENAI_API_KEY:
    OPENAI_API_KEY = st.text_input("🔑 Enter your OpenAI API Key", type="password")

uploaded = st.file_uploader("Upload CSV", type=["csv"])
dataset_name = st.text_input("Dataset name", value="uploaded_dataset")

if uploaded and OPENAI_API_KEY:
    df = pd.read_csv(uploaded)
    st.write("✅ Data uploaded successfully!")
    st.subheader("Dataset preview")
    st.dataframe(df.head())

    dataset_name = uploaded.name

    tab_eda, tab_cluster, tab_pipeline, tab_ask, tab_report = st.tabs(
        ["📊 EDA", "🧩 Clustering", "🚀 Full Pipeline", "💬 Ask the AI Analyst", "📑 Executive Report"]
    )

    with tab_eda:
        st.header("🔍 Exploratory Data Analysis (EDA)")
        eda_agent = EDAAgent(df)

        # --- Column selection
        st.subheader("📊 Select Columns to Explore")
        cols_selected = st.multiselect(
            "Choose columns for analysis:",
            df.columns.tolist(),
            default=df.columns[:5] if len(df.columns) > 5 else df.columns.tolist()
        )

        if len(cols_selected) == 0:
            st.info("Please select at least one column to start EDA.")
        else:
            tab_summary, tab_distribution, tab_categorical, tab_correlation, tab_anova = st.tabs([
                "📋 Summary",
                "📈 Distribution",
                "🧮 Categorical",
                "📉 Correlation",
                "🔬 ANOVA"
            ])

            # 🔹 Initialize LLM (optional)
            llm = None
            if OPENAI_API_KEY:
                llm = ChatOpenAI(openai_api_key=OPENAI_API_KEY, model="gpt-4o-mini")

            # ------------------------
            # 1️⃣ Summary Tab
            # ------------------------
            with tab_summary:
                st.subheader("📋 Summary Statistics")
                summary = df[cols_selected].describe(include="all").fillna("NaN")
                st.dataframe(summary, use_container_width=True)

                if llm and st.button("💬 Explain this summary"):
                    with st.spinner("Generating insight..."):
                        prompt = f"""Analyze this summary statistics table and explain key insights.
                        Mention notable patterns (high mean, high std, or missing data).
                        Data summary: {summary.to_json()}"""
                        resp = llm.invoke([HumanMessage(content=prompt)])
                        st.markdown(f"**Insight:** {resp.content}")

            # ------------------------
            # 2️⃣ Distribution Tab
            # ------------------------
            with tab_distribution:
                st.subheader("📊 Distribution Analysis (Interactive)")

                numeric_cols = df.select_dtypes(include=["int", "float"]).columns.tolist()
                selected_col = st.selectbox("Select numeric column:", numeric_cols)

                if selected_col:
                    fig = px.histogram(
                        df, 
                        x=selected_col, 
                        nbins=30, 
                        marginal="box",
                        color_discrete_sequence=["#1f77b4"],
                        title=f"Distribution of {selected_col}",
                        opacity=0.8
                    )

                    # 💡 Hilangkan colorscale dari marker
                    fig.update_traces(
                        hovertemplate="<b>%{x}</b><br>Count: %{y}<extra></extra>",
                        marker=dict(color="#1f77b4"),  # gunakan warna solid biru
                    )

                    # 🧊 Styling boxplot
                    for trace in fig.data:
                        if trace.type == "box":
                            trace.marker.color = "#3A86FF"
                            trace.fillcolor = "rgba(58,134,255,0.3)"
                            trace.line.color = "#5DE0E6"
                            trace.line.width = 2

                    # 🌙 Dark theme
                    fig.update_layout(
                        title_font=dict(size=18, family="Arial", color="#FFFFFF"),
                        xaxis_title_font=dict(size=14, color="#FFFFFF"),
                        yaxis_title_font=dict(size=14, color="#FFFFFF"),
                        xaxis=dict(showgrid=False, color="#FFFFFF"),
                        yaxis=dict(showgrid=True, gridcolor="rgba(255,255,255,0.1)", color="#FFFFFF"),
                        hoverlabel=dict(bgcolor="#FFFFFF", font_color="#000000", font_size=13),
                        plot_bgcolor="#121212",
                        paper_bgcolor="#121212",
                        bargap=0.05,
                    )

                    st.plotly_chart(fig, use_container_width=True)

                    # GPT Explain button
                    if st.button(f"💬 Explain this plot ({selected_col})"):
                        llm = ChatOpenAI(openai_api_key=OPENAI_API_KEY, model="gpt-4o-mini")
                        prompt = f"Explain this histogram of '{selected_col}' in business terms. What insights can be drawn?"
                        explanation = llm.invoke([HumanMessage(content=prompt)]).content
                        st.info(explanation)

                # --- Pipeline distribution (if available) ---
                st.markdown("---")
                st.subheader("📊 Distribution Analysis")

            # ------------------------
            # 3️⃣ Categorical Tab
            # ------------------------
            with tab_categorical:
                st.subheader("🧮 Categorical Distributions")
                cat_cols = df[cols_selected].select_dtypes(include=["object", "category"]).columns
                if len(cat_cols) == 0:
                    st.info("No categorical columns selected.")
                else:
                    selected_cat = st.selectbox("Select categorical column", cat_cols)
                    vc = df[selected_cat].value_counts()
                    st.bar_chart(vc)
                    st.markdown(f"**Unique count:** {df[selected_cat].nunique()}")

                    if llm and st.button("💬 Explain this plot", key="cat_explain"):
                        with st.spinner("Interpreting categories..."):
                            prompt = f"Explain the category distribution for '{selected_cat}'. Which classes dominate, and what might that imply?"
                            resp = llm.invoke([HumanMessage(content=prompt)])
                            st.markdown(f"**Insight:** {resp.content}")

            # ------------------------
            # 4️⃣ Correlation Tab
            # ------------------------
            with tab_correlation:
                st.subheader("🔗 Correlation Matrix (Interactive)")

                # --- Local correlation (from current df) ---
                numeric_df = df.select_dtypes(include=["int", "float"])
                if numeric_df.shape[1] < 2:
                    st.warning("⚠️ Not enough numeric columns to compute correlation.")
                else:
                    corr = numeric_df.corr(numeric_only=True)

                    fig_local = px.imshow(
                        corr,
                        text_auto=".2f",
                        color_continuous_scale="RdBu_r",
                        title="Correlation Matrix (Hover for Details)",
                        aspect="auto"
                    )

                    fig_local.update_traces(
                        hovertemplate="<b>%{x}</b> vs <b>%{y}</b><br>Correlation: %{z:.2f}<extra></extra>",
                        selector=dict(type="heatmap")
                    )

                    fig_local.update_layout(
                        title_font=dict(size=18, color="#222831"),
                        hoverlabel=dict(
                            bgcolor="#222831",
                            font_color="white",
                            font_size=13,
                            font_family="Arial",
                            bordercolor="#FFD369"
                        ),
                        xaxis=dict(showgrid=False, tickfont=dict(size=12, color="#333")),
                        yaxis=dict(showgrid=False, tickfont=dict(size=12, color="#333")),
                        coloraxis_colorbar=dict(title="Correlation", tickfont=dict(size=11)),
                        template="plotly_white",
                        plot_bgcolor="#F8F9FA",
                        paper_bgcolor="#FFFFFF"
                    )

                    st.plotly_chart(fig_local, use_container_width=True)

                    # --- GPT explain button ---
                    st.markdown("### 💬 AI Explanation (Optional)")
                    if st.button("💬 Explain Top Correlations"):
                        corr_pairs = corr.unstack().sort_values(ascending=False)
                        top_corr = corr_pairs[(corr_pairs < 0.9999) & (corr_pairs > 0.7)].head(3)
                        low_corr = corr_pairs[corr_pairs < -0.7].head(3)

                        prompt = f"""
                        You are a data analyst. Interpret these strong correlations in the dataset:
                        Positive correlations: {top_corr.to_dict()}
                        Negative correlations: {low_corr.to_dict()}

                        Explain what these relationships might imply, and mention possible causes.
                        """

                        try:
                            from langchain_openai import ChatOpenAI
                            from langchain_core.messages import HumanMessage

                            if not OPENAI_API_KEY:
                                st.warning("⚠️ Missing OpenAI API key — please provide one in environment.")
                            else:
                                llm = ChatOpenAI(openai_api_key=OPENAI_API_KEY, model="gpt-4o-mini")
                                with st.spinner("Generating explanation using GPT..."):
                                    explanation = llm.invoke([HumanMessage(content=prompt)]).content
                                st.info(explanation)
                        except Exception as e:
                            st.error(f"⚠️ GPT Analysis failed: {e}")

            # ------------------------
            # 5️⃣ ANOVA Tab
            # ------------------------
            with tab_anova:
                st.subheader("🔬 Numeric-Categorical Correlation (ANOVA Test)")
                numeric_cols = df[cols_selected].select_dtypes(include=["int", "float"]).columns
                categorical_cols = df[cols_selected].select_dtypes(include=["object", "category"]).columns
                if len(numeric_cols) > 0 and len(categorical_cols) > 0:
                    results = []
                    for cat in categorical_cols:
                        for num in numeric_cols:
                            try:
                                groups = [group[num].values for _, group in df.groupby(cat)]
                                if len(groups) >= 2:
                                    f_stat, p_val = stats.f_oneway(*groups)
                                    results.append({
                                        "Categorical": cat,
                                        "Numeric": num,
                                        "F-stat": round(f_stat, 4),
                                        "p-value": round(p_val, 4)
                                    })
                            except Exception:
                                continue
                    if len(results) > 0:
                        result_df = pd.DataFrame(results)
                        st.dataframe(result_df, use_container_width=True)

                        if llm and st.button("💬 Explain this plot", key="anova_explain"):
                            with st.spinner("Analyzing ANOVA insights..."):
                                prompt = f"Interpret this ANOVA result: {result_df.to_dict(orient='records')}. Which variables are significantly correlated (p<0.05)?"
                                resp = llm.invoke([HumanMessage(content=prompt)])
                                st.markdown(f"**Insight:** {resp.content}")
                    else:
                        st.info("No valid ANOVA results found.")
                else:
                    st.info("Need both numeric and categorical columns to perform ANOVA.")

    with tab_cluster:
        st.header("🧩 Clustering Analysis (Optional)")
        
        with st.expander("🔧 Run Clustering Agent"):
            numeric_cols = df.select_dtypes(include=["float", "int"]).columns.tolist()
            features = st.multiselect(
                "Select numeric features for clustering",
                options=numeric_cols,
                default=numeric_cols[:3] if len(numeric_cols) >= 3 else numeric_cols
            )

            n_clusters = st.number_input(
                "Number of clusters (0 = auto-select by silhouette)",
                min_value=0, max_value=20, value=0
            )

            if st.button("🚀 Run Clustering Agent"):
                if len(features) < 2:
                    st.warning("Please select at least two numeric features for clustering.")
                else:
                    clustering_agent = ClusteringAgent(df)
                    with st.spinner("Running clustering analysis..."):
                        result = clustering_agent.cluster(
                            features=features,
                            n_clusters=n_clusters if n_clusters > 0 else None
                        )

                    # ✅ Summary info
                    st.success(
                        f"✅ Optimal Clusters: {result['optimal_k']} "
                        f"(Silhouette = {result['silhouette_score']:.3f})"
                    )

                    # 📈 Elbow & Silhouette Plot
                    if result.get("elbow_plot"):
                        st.subheader("📈 Elbow & Silhouette Evaluation")
                        st.plotly_chart(result["elbow_plot"], use_container_width=True)

                    # 🗺️ PCA Scatter Visualization
                    if result.get("cluster_scatter"):
                        st.subheader("🗺️ Cluster Scatter (2D PCA Projection)")
                        st.plotly_chart(result["cluster_scatter"], use_container_width=True)

                    # 📊 Distribution Plots
                    if result.get("distribution_plots"):
                        with st.expander("📊 Feature Distributions per Cluster"):
                            for feat, fig in result["distribution_plots"].items():
                                st.plotly_chart(fig, use_container_width=True)

                    # 📋 Cluster Profile (mean/std)
                    if result.get("cluster_profile"):
                        st.subheader("📋 Cluster Profile Summary (Mean & Std)")
                        st.dataframe(pd.DataFrame(result["cluster_profile"]))

                    # 📍 Cluster Centers
                    if result.get("centers"):
                        st.subheader("📍 Cluster Centers")
                        st.dataframe(pd.DataFrame(result["centers"], columns=features))

                    # 🧾 Downloadable Result
                    with st.expander("💾 Raw Clustered Data"):
                        clustered_df = result.get("data")
                        if clustered_df is not None:
                            st.dataframe(clustered_df.head(10))
                            csv = clustered_df.to_csv(index=False).encode("utf-8")
                            st.download_button(
                                "Download Clustered Dataset (CSV)",
                                data=csv,
                                file_name="clustered_data.csv",
                                mime="text/csv",
                            )

    with tab_pipeline:
        st.header("🚀 Multi-Agent Data Intelligence Pipeline")

        # --- Feature & Target Selection ---
        st.markdown("### 🎯 Select Columns for Modeling")
        col1, col2 = st.columns(2)

        with col1:
            target_col = st.selectbox(
                "Target column (to predict):",
                ["None"] + list(df.columns),
                help="Column you want the model to predict."
            )

        with col2:
            feature_cols = st.multiselect(
                "Feature columns (used as predictors):",
                options=list(df.columns),
                default=[
                    c for c in df.columns
                    if c != target_col
                ],
                help="Select both numeric and categorical columns."
            )

        st.divider()

        task_type = st.radio(
            "⚙️ Select Modeling Task Type",
            options=["Auto Detect", "Classification", "Regression"],
            horizontal=True,
            help="Auto Detect: based on data type of target column. Choose manually to override."
        )

        # --- Run full pipeline ---
        if st.button("🧠 Run Full Pipeline with Selected Columns"):
            with st.spinner("Running pipeline..."):
                subset_cols = feature_cols + ([target_col] if target_col not in [None, "None"] else [])
                df_subset = df[subset_cols].dropna()

                # Jalankan pipeline utama (pass task_type)
                outputs = run_pipeline(
                    df_subset,
                    dataset_name,
                    OPENAI_API_KEY,
                    target_column=(None if target_col in [None, "None"] else target_col),
                    save_to_db=True,
                    task_type=(None if task_type == "Auto Detect" else task_type.lower())
                )

                st.session_state["pipeline_outputs"] = outputs

            # ✅ Indikasi sukses
            st.success("✅ Pipeline executed successfully!")

            # ---------------------------------
            # 📊 EDA (from Pipeline)
            # ---------------------------------
            eda_outputs = outputs.get("eda", {})
            if eda_outputs:
                st.subheader("📊 EDA Visuals (from Pipeline)")

                # --- Correlation Plot ---
                if eda_outputs.get("corr_plot"):
                    corr_json = eda_outputs["corr_plot"]
                    try:
                        corr_fig = pio.from_json(corr_json)
                        st.plotly_chart(corr_fig, use_container_width=True)
                    except Exception as e:
                        st.warning(f"⚠️ Failed to render correlation plot: {e}")

                # --- Distribution Plots ---
                dist_jsons = eda_outputs.get("dist_plots", {})
                if dist_jsons:
                    st.markdown("### 📈 Distribution Plots")
                    for col, fig_json in dist_jsons.items():
                        try:
                            fig = pio.from_json(fig_json)
                            st.plotly_chart(fig, use_container_width=True)
                        except Exception:
                            st.warning(f"⚠️ Invalid plot for '{col}'")
                else:
                    st.info("ℹ️ No distribution plots generated.")

            # ---------------------------------
            # 💡 INSIGHTS
            # ---------------------------------
            st.subheader("💡 Insights")
            insights = outputs.get("insights")
            if insights:
                if "⚠️" in insights:
                    st.warning(insights)
                else:
                    st.write(insights)
            else:
                st.info("No insights generated.")

            # ---------------------------------
            # 🧾 REPORT
            # ---------------------------------
            st.markdown("### 🧾 Report Summary")

            report = outputs.get("report")
            if report:
                st.markdown(report)
                st.info("✅ Executive Summary generated successfully from InsightAgent.")
            else:
                st.warning("⚠️ Report generation incomplete or truncated.")

            # ---------------------------------
            # 📊 MODELING
            # ---------------------------------
            if outputs.get("modeling"):
                modeling = outputs["modeling"]

                st.subheader("📊 Model Metrics")
                if modeling.get("metrics"):
                    detected_type = modeling["metrics"].get("task_type", "unknown").upper()
                    st.markdown(f"**🧮 Detected Task Type:** `{detected_type}`")
                    if isinstance(modeling["metrics"], dict):
                        st.json(modeling["metrics"])
                    else:
                        st.write(modeling["metrics"])
                else:
                    st.warning("⚠️ No model metrics available.")

                st.subheader("⚙️ Features Used")
                st.write(modeling.get("features", []))

                if modeling.get("importance_img"):
                    st.subheader("🔥 Feature Importance")
                    try:
                        # Case 1: Plotly JSON
                        if isinstance(modeling["importance_img"], str):
                            fig = pio.from_json(modeling["importance_img"])
                            st.plotly_chart(fig, use_container_width=True)

                        # Case 2: Matplotlib PNG bytes
                        elif isinstance(modeling["importance_img"], (bytes, bytearray)):
                            import PIL.Image
                            from io import BytesIO
                            image = PIL.Image.open(BytesIO(modeling["importance_img"]))
                            st.image(image, use_container_width=True)

                        # Case 3: Already a Plotly figure object
                        else:
                            st.plotly_chart(modeling["importance_img"], use_container_width=True)

                    except Exception as e:
                        st.warning(f"⚠️ Failed to render feature importance plot: {e}")
                else:
                    st.info("No feature importance plot available.")

            # ---------------------------------
            # 🧩 CLUSTERING (from Pipeline)
            # ---------------------------------
            clustering = outputs.get("clustering")
            if clustering:
                st.subheader("🧩 Clustering from Pipeline")

                # --- Elbow & Silhouette Plot ---
                if clustering.get("elbow_plot"):
                    fig = (
                        pio.from_json(clustering["elbow_plot"])
                        if isinstance(clustering["elbow_plot"], str)
                        else clustering["elbow_plot"]
                    )
                    st.plotly_chart(fig, use_container_width=True)

                # --- PCA Scatter ---
                if clustering.get("cluster_scatter"):
                    try:
                        val = clustering["cluster_scatter"]
                        if isinstance(val, str):
                            fig = pio.from_json(val)
                            st.plotly_chart(fig, use_container_width=True)
                        elif hasattr(val, "to_plotly_json"):
                            st.plotly_chart(val, use_container_width=True)
                        elif isinstance(val, (bytes, bytearray)):
                            import PIL.Image
                            from io import BytesIO
                            st.image(PIL.Image.open(BytesIO(val)), use_container_width=True)
                        else:
                            st.warning("⚠️ Unsupported cluster scatter format.")
                    except Exception as e:
                        st.error(f"⚠️ Failed to render cluster scatter: {e}")

                # --- Cluster Profile ---
                if clustering.get("cluster_profile"):
                    st.markdown("### 📋 Cluster Profiles (Mean/Std)")
                    st.dataframe(pd.DataFrame(clustering["cluster_profile"]))

                # --- Error Fallback ---
                if "error" in clustering:
                    st.warning(clustering["error"])

            # ---------------------------------
            # 💬 SAVE SESSION (RAG Agent)
            # ---------------------------------
            st.session_state["rag_agent"] = outputs.get("rag_agent")
            st.session_state["df"] = df
            st.session_state["dataset_id"] = outputs.get("dataset_id")

    with tab_ask:
        st.header("💬 Ask the AI Analyst")
        question = st.text_area("Ask about your data, model, or clusters:")

        if st.button("Ask Agent"):
            if "rag_agent" not in st.session_state or "df" not in st.session_state:
                st.warning("⚠️ Please run the full pipeline first.")
            else:
                dispatcher = DispatcherAgent(
                    st.session_state["df"],
                    st.session_state["rag_agent"],
                    OPENAI_API_KEY
                )

                with st.spinner("🤔 Analyzing your question..."):
                    try:
                        answer = dispatcher.handle_query(question)
                        if isinstance(answer, dict):
                            st.write("### 🤖 Agent Response:")
                            st.json(answer)
                        else:
                            st.markdown(f"### 🤖 Agent Response:\n\n{answer}")
                    except Exception as e:
                        st.error(f"Error while processing: {e}")

    with tab_report:
        st.subheader("📑 Executive Report")

        st.write("View, generate, or download your report summary below.")
        if st.button("🧾 Generate PDF Report"):
            try:
                report_text = run_pipeline(
                    st.session_state["df"],
                    dataset_name,
                    OPENAI_API_KEY,
                    target_column=(target_col or None),
                    save_to_db=False
                )["report"]
            except Exception:
                report_text = "No report available."

            buffer = BytesIO()
            p = canvas.Canvas(buffer, pagesize=letter)
            width, height = letter
            p.setFont("Helvetica", 12)
            y = height - 72
            for line in report_text.split("\n"):
                p.drawString(72, y, line[:1000])
                y -= 14
                if y < 72:
                    p.showPage()
                    y = height - 72
            p.save()
            buffer.seek(0)

            st.download_button(
                "📥 Download PDF Report",
                data=buffer,
                file_name="executive_report.pdf",
                mime="application/pdf"
            )

else:
    st.info("Upload a CSV and provide your OpenAI API key (env var OPENAI_API_KEY or input).")
