# Team of AI Analysts v3

Advanced multi-agent data analyst system:
- EDA, Insight, Report, Modeling
- Aggregation + Clustering agents
- FAISS RAG for memory + retrieval
- Dispatcher that decides which agent to call (aggregation/clustering/modeling/general)
- Optional persistent DB (SQLite default, PostgreSQL supported)
- Optional AutoGen integration (adapter template)

## Quick start (local)
1. Create virtualenv and install:
   python -m venv venv
   source venv/bin/activate
   pip install -r requirements.txt

2. Set OPENAI_API_KEY:
   export OPENAI_API_KEY="sk-..."

3. (Optional) set DB:
   export DATABASE_URL="postgresql+psycopg2://user:pass@host:5432/team_ai"

4. Initialize DB (creates tables):
   python -c "from db.db_utils import init_db; init_db()"

5. Run:
   streamlit run app.py

Notes:
- If you don't want to setup PostgreSQL, keep the default SQLite DB (team_ai.db).
- AutoGen adapter is a template: install and adapt to your autogen SDK if you want real AutoGen orchestration.
