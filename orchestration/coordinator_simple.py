# orchestration/coordinator_simple.py

from agents.eda_agent import EDAAgent
from agents.insight_agent import InsightAgent
from agents.report_agent import ReportAgent
from agents.modeling_agent import ModelingAgent
from agents.clustering_agent import ClusteringAgent
from agents.rag_agent import RAGAgent
from db.db_utils import save_pipeline_results
import json
import plotly.io as pio


def json_safe(data):
    """Convert non-serializable structures into JSON-safe dict."""
    try:
        return json.loads(json.dumps(data, default=str))
    except Exception:
        return str(data)


def run_pipeline(df, dataset_name, api_key, target_column=None, save_to_db=False, task_type=None):
    # -----------------------------
    # 1️⃣ EDA
    # -----------------------------
    try:
        eda_agent = EDAAgent(df)
        eda_summary = eda_agent.full_eda_summary()
        corr_fig = eda_agent.correlation_plot()
        dist_figs = eda_agent.distribution_plots()

        # Convert plotly figures to JSON for serialization
        corr_json = pio.to_json(corr_fig) if corr_fig else None
        dist_json = {col: pio.to_json(fig) for col, fig in dist_figs.items()}
    except Exception as e:
        eda_summary, corr_json, dist_json = {}, None, {}
        print(f"[EDA Agent] ⚠️ Failed: {e}")

    # -----------------------------
    # 2️⃣ Insight Agent
    # -----------------------------
    try:
        insight_agent = InsightAgent(api_key)
        insights = insight_agent.generate_insight(str(eda_summary))
    except Exception as e:
        insights = f"⚠️ Insight Agent failed: {e}"
        print(f"[Insight Agent] ⚠️ {e}")

    # -----------------------------
    # 3️⃣ Report Agent
    # -----------------------------
    try:
        report_agent = ReportAgent(api_key)
        report_text = report_agent.write_report(insights)
    except Exception as e:
        report_text = f"⚠️ Report Agent failed: {e}"
        print(f"[Report Agent] ⚠️ {e}")

    # -----------------------------
    # 4️⃣ Modeling Agent (optional)
    # -----------------------------
    modeling_output = None
    if target_column and target_column in df.columns:
        try:
            modeling_agent = ModelingAgent(df, target_column, task_type=task_type)
            metrics = modeling_agent.train_model()
            importance_img = modeling_agent.feature_importance_plot_bytes()

            # 🔹 Convert to Plotly JSON if possible
            try:
                if hasattr(importance_img, "to_plotly_json"):  # Plotly figure
                    importance_json = pio.to_json(importance_img)
                else:
                    importance_json = None  # fallback kalau masih Matplotlib
            except Exception:
                importance_json = None

            modeling_output = {
                "metrics": metrics,
                "features": df.drop(columns=[target_column]).columns.tolist(),
                "model_bytes": modeling_agent.get_model_bytes(),
                "importance_img": importance_json or importance_img,
            }
        except Exception as e:
            modeling_output = {"error": f"⚠️ Modeling Agent failed: {e}"}
            print(f"[Modeling Agent] ⚠️ {e}")

    # -----------------------------
    # 5️⃣ Clustering Agent (optional)
    # -----------------------------
    cluster_result = None
    try:
        numeric_features = df.select_dtypes(include=["float", "int"]).columns.tolist()
        if len(numeric_features) >= 2:
            clustering_agent = ClusteringAgent(df)
            raw_cluster = clustering_agent.cluster(
                features=numeric_features[:3],  # ambil 3 fitur pertama biar cepat
                n_clusters=3
            )

            # --- Convert Plotly figures to JSON if available ---
            cluster_result = {}
            for key, val in raw_cluster.items():
                if hasattr(val, "to_plotly_json"):  # figure object
                    cluster_result[key] = pio.to_json(val)
                elif isinstance(val, dict):
                    # nested dict (distribution_plots)
                    cluster_result[key] = {
                        sub_k: pio.to_json(sub_v)
                        if hasattr(sub_v, "to_plotly_json")
                        else sub_v
                        for sub_k, sub_v in val.items()
                    }
                else:
                    cluster_result[key] = val
    except Exception as e:
        cluster_result = {"error": f"⚠️ Clustering Agent failed: {e}"}
        print(f"[Clustering Agent] ⚠️ {e}")

    # -----------------------------
    # 6️⃣ RAG Agent (Ask about data)
    # -----------------------------
    try:
        rag_agent = RAGAgent(df, api_key)
        context_summary = {
            "eda_summary": eda_summary,
            "modeling_metrics": modeling_output.get("metrics") if modeling_output else None,
            "feature_importance": modeling_output.get("features") if modeling_output else None,
            "clustering": cluster_result.get("cluster_profile") if cluster_result else None,
            "aggregation": "Aggregations can be queried dynamically via DispatcherAgent."
        }
        rag_agent.build_index(
            docs=[{"text": f"Dataset Summary: {dataset_name}"}],
            context_dict=context_summary
        )
        dataset_id = rag_agent.index_data()
    except Exception as e:
        rag_agent = None
        dataset_id = None
        print(f"[RAG Agent] ⚠️ {e}")


    # -----------------------------
    # 7️⃣ Save results to DB (optional)
    # -----------------------------
    if save_to_db:
        try:
            save_pipeline_results(
                dataset_name=dataset_name,
                eda_summary=eda_summary,
                insights=insights,
                report=report_text,
                metrics=modeling_output.get("metrics") if modeling_output else None,
            )
        except Exception as e:
            print(f"[DB Save] ⚠️ Failed to save results: {e}")

    if modeling_output and "error" in modeling_output:
        print("[DEBUG] MODELING ERROR:", modeling_output["error"])
    else:
        print("[DEBUG] MODEL METRICS:", modeling_output)

    # -----------------------------
    # 8️⃣ Return structured result (JSON-safe)
    # -----------------------------
    return {
        "eda": {
            "summary": eda_summary,
            "corr_plot": corr_json,
            "dist_plots": dist_json,
        },
        "insights": insights,
        "report": report_text,
        "modeling": json_safe(modeling_output),
        "clustering": json_safe(cluster_result),
        "rag_agent": rag_agent,
        "dataset_id": dataset_id,
    }
