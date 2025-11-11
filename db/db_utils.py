import os
from sqlalchemy import create_engine, text
import pandas as pd
import json
import io
from pathlib import Path

DB_URL = os.getenv(
    "DATABASE_URL",
    "postgresql+psycopg2://postgres:postgres@db:5432/team_ai_db"
)
engine = create_engine(DB_URL, future=True)

def init_db():
    sql_path = Path(__file__).parent / "migrations.sql"
    sql = sql_path.read_text()
    with engine.begin() as conn:
        conn.execute(text(sql))

def save_dataset_meta(name: str, df: pd.DataFrame):
    with engine.begin() as conn:
        # sqlite may not support RETURNING, handle generically
        conn.execute(text("INSERT INTO datasets (name, row_count, col_count) VALUES (:name, :r, :c)"),
                     {"name": name, "r": len(df), "c": df.shape[1]})
        # fetch last inserted id
        if "sqlite" in DB_URL:
            res = conn.execute(text("SELECT last_insert_rowid() as id"))
            return res.first().id
        else:
            res = conn.execute(text("SELECT id FROM datasets ORDER BY uploaded_at DESC LIMIT 1"))
            return res.first().id

def save_eda(dataset_id: int, eda_dict: dict, heatmap_bytes: bytes, dist_images: dict):
    with engine.begin() as conn:
        conn.execute(text("INSERT INTO eda_results (dataset_id, eda_json, heatmap, dist_images) VALUES (:id, :j, :h, :d)"),
                     {"id": dataset_id, "j": json.dumps(eda_dict), "h": heatmap_bytes, "d": json.dumps({k: None for k in dist_images.keys()})})
        # sqlite fallback not returning id

def save_report(dataset_id: int, insights: str, report: str):
    with engine.begin() as conn:
        conn.execute(text("INSERT INTO reports (dataset_id, insights, report) VALUES (:id, :ins, :rep)"),
                     {"id": dataset_id, "ins": insights, "rep": report})

def save_model(dataset_id: int, target_column: str, task: str, metrics: dict, model_bytes: bytes):
    with engine.begin() as conn:
        conn.execute(text("INSERT INTO models (dataset_id, target_column, task, metrics, model) VALUES (:id, :tcol, :task, :metrics, :model)"),
                     {"id": dataset_id, "tcol": target_column, "task": task, "metrics": json.dumps(metrics), "model": model_bytes})

def fetch_latest_report(dataset_id: int):
    with engine.begin() as conn:
        r = conn.execute(text("SELECT * FROM reports WHERE dataset_id=:id ORDER BY created_at DESC LIMIT 1"), {"id": dataset_id})
        return r.mappings().first()

def fetch_dataset(dataset_id: int):
    with engine.begin() as conn:
        r = conn.execute(text("SELECT * FROM datasets WHERE id=:id"), {"id": dataset_id})
        return r.mappings().first()

def save_pipeline_results(dataset_name: str, eda_summary: dict, insights: str, report: str, metrics: dict = None):
    """
    High-level function to save all pipeline outputs:
    dataset → EDA → insights → report → model (optional)
    """
    import io
    import json

    # 1️⃣ Save dataset metadata
    df_info = pd.DataFrame.from_dict(eda_summary, orient="index")
    dataset_id = save_dataset_meta(dataset_name, df_info)

    # 2️⃣ Save EDA summary (no image bytes available here, but keep structure)
    heatmap_bytes = b""  # placeholder if you want to store actual plot images
    dist_images = {}     # placeholder
    save_eda(dataset_id, eda_summary, heatmap_bytes, dist_images)

    # 3️⃣ Save report and insights
    save_report(dataset_id, insights, report)

    # 4️⃣ Save model results if available
    if metrics is not None:
        save_model(
            dataset_id=dataset_id,
            target_column=metrics.get("target", "unknown"),
            task=metrics.get("task", "classification"),
            metrics=metrics,
            model_bytes=b"",
        )

    return dataset_id

