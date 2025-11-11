from .aggregation_agent import AggregationAgent
from .clustering_agent import ClusteringAgent
from .modeling_agent import ModelingAgent
from .rag_agent import RAGAgent
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage
import json

class DispatcherAgent:
    def __init__(self, df, rag_agent: RAGAgent, api_key: str, llm_model: str = "gpt-4o-mini"):
        self.df = df
        self.rag = rag_agent
        self.api_key = api_key
        self.llm = ChatOpenAI(openai_api_key=api_key, model=llm_model)
        self.agg = AggregationAgent(df)
        self.clus = ClusteringAgent(df)
        self.model = ModelingAgent(df, target_column=df.columns[-1])  # default last col as target

    def classify_intent(self, question: str, context: str = ""):
        """Classify question intent (aggregation, clustering, modeling, eda, or general)."""
        prompt = f"""
You are an intent classifier for a data analysis assistant.
Given a user question and context, respond with EXACTLY ONE of:
'aggregation', 'clustering', 'modeling', 'eda', or 'general'.

Question:
{question}

Context:
{context}
"""
        resp = self.llm.invoke([HumanMessage(content=prompt)])
        return resp.content.strip().lower()

    def handle_query(self, question: str):
        """Route user question to the correct agent (or fallback to contextual RAG)."""
        # get context from RAG
        try:
            context = self.rag.query(question)
        except Exception:
            context = ""

        intent = self.classify_intent(question, context)

        # --- Aggregation ---
        if "aggreg" in intent:
            parse_prompt = f"Extract JSON: {{'group_by':[], 'agg_col':'', 'agg_func':'mean'}} from question: {question}"
            parsed = self.llm.invoke([HumanMessage(content=parse_prompt)]).content
            try:
                j = json.loads(parsed)
                gb, ac, af = j.get("group_by", []), j.get("agg_col"), j.get("agg_func", "mean")
            except Exception:
                gb = [self.df.columns[0]]
                ac = self.df.select_dtypes(include=['int', 'float']).columns[0]
                af = "mean"
            return self.agg.aggregate(gb, ac, af)

        # --- Clustering ---
        elif "cluster" in intent:
            parse_prompt = f"Extract JSON: {{'features':[], 'n_clusters':3}} from question: {question}"
            parsed = self.llm.invoke([HumanMessage(content=parse_prompt)]).content
            try:
                j = json.loads(parsed)
                features = j.get("features", [])
                n = int(j.get("n_clusters", 3))
            except Exception:
                features = list(self.df.select_dtypes(include=['int','float']).columns[:2])
                n = 3
            return self.clus.cluster(features, n)

        # --- Modeling ---
        elif "model" in intent or "predict" in intent or "feature" in intent:
            parse_prompt = f"Extract JSON: {{'target':'', 'features':null}} from: {question}"
            parsed = self.llm.invoke([HumanMessage(content=parse_prompt)]).content
            try:
                j = json.loads(parsed)
                target = j.get("target") or self.df.columns[-1]
                features = j.get("features") or list(self.df.columns[:-1])
            except Exception:
                target = self.df.columns[-1]
                features = list(self.df.columns[:-1])
            model_agent = ModelingAgent(self.df, target, selected_features=features)
            return model_agent.train_model()

        # --- EDA ---
        elif "eda" in intent or "distribution" in intent or "correlation" in intent:
            return "This question relates to EDA. You can view EDA visualizations in the Analysis Tools tab."

        # --- Fallback: use Contextual RAG ---
        else:
            return self.rag.query(question)
