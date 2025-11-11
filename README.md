# Team of AI Analysts v3

## 🧠 Multi-Agent Data Intelligence Platform

An end-to-end intelligent data analysis system built with Streamlit, LangChain, and multiple specialized AI agents.
This platform automates EDA, modeling, clustering, and insight generation — fully explainable and interactive.

## 🚀 Features
🧩 1. Multi-Agent Architecture
       - EDA Agent — runs automatic data profiling, summary statistics, correlation, and distributions.
       - Insight Agent — uses LLM (GPT) to interpret dataset findings and summarize insights.
       - Report Agent — generates executive-level summaries with recommended actions.
       - Modeling Agent — trains an XGBoost model with automatic or manual task type detection (classification or regression).
       - Clustering Agent — performs unsupervised clustering with PCA, Elbow, and Silhouette visualizations.
       - RAG Agent — enables semantic querying of your dataset and analytical insights using vector retrieval.

## 🎨 Streamlit Dashboard

The user interface is divided into several interactive tabs:

| Tab               | Description                                                                                                                       |
| ----------------- | --------------------------------------------------------------------------------------------------------------------------------- |
| 🔍 **EDA**        | Explore summary statistics, distributions, correlations, categorical variables, and ANOVA tests — all in Plotly interactive mode. |
| 🧩 **Clustering** | Choose numeric features, run K-Means, view PCA scatter, Elbow, and Silhouette plots.                                              |
| 🚀 **Pipeline**   | Execute the full multi-agent workflow end-to-end (EDA → Modeling → Insights → Clustering → Report).                               |
| 💬 **Ask Agent**  | Query your dataset or modeling results via the integrated RAG + LLM dispatcher.                                                   |


## ⚙️ Modeling Agent Highlights

   - Automatic feature encoding (supports both numeric & categorical).
   - Intelligent target detection:
        - Object / string columns → classification.
        - Numeric 0/1 targets → auto-classification.
        - Continuous numeric targets → regression.
   - Manual override support via UI dropdown (optional).
   - Separate evaluation metrics:
        - Classification → Accuracy, F1-score.
        - Regression → RMSE, R².
   - Interactive Plotly-based feature importance visualization.

## 🧮 Updated Logic for Auto vs Manual Task Type

In the latest update, ModelingAgent automatically detects or respects user-defined task type:

```python
if self.task_type in ["classification", "regression"]:
    pass  # respect user override
else:
    if y.dtype == "object" or y.dtype.name == "category":
        self.task_type = "classification"
    elif set(y.unique()) <= {0, 1}:
        self.task_type = "classification"
    else:
        self.task_type = "regression"
```

Metrics are returned dynamically:

```python
return {"task_type": self.task_type, **metrics}
```

## 📊 Interactive Visuals

All visualizations (EDA + Clustering + Feature Importance) use Plotly for interactivity:
- Hover tooltips
- Dark & light theme support
- Auto-scaled labels and fonts
- Seamless integration with Streamlit st.plotly_chart()

## 🧱 Project Structure

```graphql
.
├── app.py                      # Main Streamlit dashboard
├── agents/
│   ├── eda_agent.py            # Exploratory Data Analysis Agent
│   ├── insight_agent.py        # GPT-based Insight generation
│   ├── report_agent.py         # Executive summary generator
│   ├── modeling_agent.py       # XGBoost model training (classification/regression)
│   ├── clustering_agent.py     # KMeans clustering with PCA visualization
│   ├── rag_agent.py            # Retrieval-Augmented Generation Agent
│   └── dispatcher_agent.py     # Coordinates agent responses for user queries
├── orchestration/
│   └── coordinator_simple.py   # Main pipeline orchestration (EDA → Model → Report)
├── db/
│   └── db_utils.py             # Optional result persistence
├── Dockerfile
├── docker-compose.yml
└── requirements.txt
```

## 🧩 Coordinator Logic (Simplified)

Each run of the pipeline (run_pipeline) executes in sequence:
 - EDA Agent → summary, correlation, distributions
 - Insight Agent → interpret EDA findings
 - Report Agent → generate executive summary
 - Modeling Agent → train + evaluate model
 - Clustering Agent → detect groups via KMeans
 - RAG Agent → store contextual embeddings for querying

All Plotly figures are serialized to JSON for pipeline compatibility:

```python
corr_json = pio.to_json(corr_fig)
dist_json = {col: pio.to_json(fig) for col, fig in dist_figs.items()}
```

## 🧰 Installation & Setup
🐳 Docker

```bash
docker compose build
docker compose up
```
🧩 Local Run

```bash
pip install -r requirements.txt
streamlit run app.py
```

Make sure your environment includes:

```ini
OPENAI_API_KEY=<your_api_key>
```

🧠 Example Output
Model Metrics (Classification)

```json
{
  "task_type": "classification",
  "accuracy": 0.942,
  "f1_score": 0.939
}
```
Model Metrics (Regression)

```json
{
  "task_type": "regression",
  "rmse": 0.102,
  "r2": 0.231
}
```

Executive Summary (Report Agent)
```markdown
**Executive Summary:**
This report analyzes employee trends across multiple HR dimensions.

**Key Findings:**
1. Average age 34.7 years.
2. Moderate satisfaction and uneven salary distribution.

**Recommended Actions:**
- Implement fair compensation policy.
- Strengthen engagement initiatives.
```

## 🧭 Future Enhancements

  - Add “Task Type Override” dropdown in Streamlit UI
  - Integrate SHAP explanations for model interpretability
  - Add export-to-PDF for executive summary
  - Persistent vector store for RAG context across sessions
  - Cloud-based deployment (GCP / AWS)
  - Feature engineering

## 🧑‍💻 Contributors

Project Lead:
Amri — Data Scientist & AI Engineer
   Focused on bridging data science automation and business insights.

