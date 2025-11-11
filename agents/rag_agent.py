from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.messages import HumanMessage
from langchain_core.documents import Document
import pickle
import os

class RAGAgent:
    def __init__(self, api_key: str,
                 embeddings_model: str = "text-embedding-3-small",
                 llm_model: str = "gpt-4o-mini"):
        self.emb = OpenAIEmbeddings(openai_api_key=api_key, model=embeddings_model)
        self.llm = ChatOpenAI(openai_api_key=api_key, model=llm_model)
        self.index = None
        self.context_sources = {}  # store contextual knowledge: eda, modeling, etc.

    # -----------------------------------------
    # 🔹 Build FAISS Index (data + context)
    # -----------------------------------------
    def build_index(self, docs: list, index_path: str = None, context_dict: dict = None):
        """
        Build FAISS index from documents and optional context summaries.
        docs: list of strings or {'text': str, 'id': optional}
        context_dict: optional dict containing EDA / Clustering / Aggregation / Modeling summaries
        """
        documents = []

        # Base docs (from raw data or external text)
        for d in docs:
            text = d if isinstance(d, str) else d.get("text", "")
            meta = {"id": d.get("id")} if isinstance(d, dict) else {}
            documents.append(Document(page_content=text, metadata=meta))

        # Context documents (EDA, Modeling, etc.)
        if context_dict:
            self.context_sources = context_dict
            for key, val in context_dict.items():
                if val is None:
                    continue
                if isinstance(val, (dict, list)):
                    val = str(val)
                doc_text = f"{key.upper()} CONTEXT:\n{val}"
                documents.append(Document(page_content=doc_text, metadata={"source": key}))

        # Build FAISS index
        self.index = FAISS.from_documents(documents, self.emb)

        # Optionally save index
        if index_path:
            with open(index_path, "wb") as f:
                pickle.dump(self.index, f)

        return f"FAISS index built with {len(documents)} documents (including contextual summaries)."

    # -----------------------------------------
    # 🔹 Load saved FAISS Index
    # -----------------------------------------
    def load_index(self, index_path: str):
        with open(index_path, "rb") as f:
            self.index = pickle.load(f)
        return f"FAISS index loaded from {index_path}"

    # -----------------------------------------
    # 🔹 Query the RAG Agent
    # -----------------------------------------
    def query(self, question: str, k: int = 4):
        """
        Retrieve relevant context and use LLM to generate concise, context-aware answers.
        The answer combines indexed data, EDA, Modeling, Aggregation, and Clustering context.
        """
        if self.index is None:
            raise RuntimeError("Index not built or loaded. Please call build_index() first.")

        # Retrieve relevant docs
        docs = self.index.similarity_search(question, k=k)
        retrieved_context = "\n\n".join([d.page_content for d in docs])

        # Merge with cached summaries (if available)
        structured_context = ""
        if self.context_sources:
            for name, content in self.context_sources.items():
                if content:
                    structured_context += f"\n\n[{name.upper()}]\n{str(content)[:1500]}"

        # Combine prompt
        prompt = f"""
You are a data analysis assistant with access to EDA, Clustering, Aggregation, and Modeling insights.
Use both the retrieved FAISS context and structured summaries to answer the question precisely and analytically.

Question:
{question}

Retrieved Context:
{retrieved_context}

Analytical Summaries:
{structured_context}

Answer concisely and factually, based only on available data context.
"""

        resp = self.llm.invoke([HumanMessage(content=prompt)])
        return resp.content.strip()

    # -----------------------------------------
    # 🔹 Optional: Update context dynamically
    # -----------------------------------------
    def update_context(self, new_context: dict):
        """Add or update new summaries (EDA, Clustering, etc.) into the existing FAISS index."""
        if not self.index:
            return self.build_index([], context_dict=new_context)
        docs = []
        for key, val in new_context.items():
            if val is None:
                continue
            text = str(val)
            docs.append(Document(page_content=f"{key.upper()} CONTEXT:\n{text}", metadata={"source": key}))
        self.index.add_documents(docs)
        self.context_sources.update(new_context)
        return "RAG context updated successfully."
