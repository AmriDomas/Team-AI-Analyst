# agents/insight_agent.py — robust version with error handling
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage
from openai import RateLimitError, APIError, OpenAIError

class InsightAgent:
    def __init__(self, api_key: str):
        self.llm = ChatOpenAI(openai_api_key=api_key, model="gpt-4o-mini", temperature=0.3)

    def generate_insight(self, summary_text: str):
        prompt = f"""
You are a data analyst assistant. Interpret the following EDA summary and describe key findings, correlations, and outliers.

Focus on:
- Trends or patterns in numeric features
- Relationships between target and predictors
- Interesting anomalies or data quality issues

EDA Summary:
{summary_text}

Return only the insights (not explanations of the process).
"""

        try:
            resp = self.llm.invoke([HumanMessage(content=prompt)])
            return resp.content

        except RateLimitError:
            # ✅ Quota habis
            return "⚠️ OpenAI API quota exceeded — please check your billing or plan."
        except APIError as e:
            # ✅ API internal error
            return f"⚠️ OpenAI API error: {str(e)}"
        except OpenAIError as e:
            # ✅ Masalah koneksi / key invalid / service down
            return f"⚠️ OpenAI service unavailable or invalid key. Details: {str(e)}"
        except Exception as e:
            # ✅ Fallback umum agar pipeline tetap jalan
            return f"⚠️ Insight generation failed: {str(e)}"
