from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage
from textwrap import shorten

class ReportAgent:
    def __init__(self, api_key: str, model: str = "gpt-4o-mini"):
        self.llm = ChatOpenAI(openai_api_key=api_key, model=model)

    def write_report(self, insights: str):
        prompt = f"""
        You are an AI business analyst. Write a concise, structured executive summary 
        based on these insights. Include:
        - **Executive Summary**
        - **Key Findings**
        - **Recommended Actions**
        - **Limitations**

        Each section should have 2–4 bullet points. Keep the total under 300 words.

        Insights:
        {shorten(insights, width=4000)}  # prevent token overflow
        """
        resp = self.llm.invoke([HumanMessage(content=prompt)])
        return resp.content.strip()

