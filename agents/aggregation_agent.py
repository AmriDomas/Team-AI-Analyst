import pandas as pd

class AggregationAgent:
    def __init__(self, df: pd.DataFrame):
        self.df = df.copy()

    def aggregate(self, group_by_cols, agg_col, agg_func="mean"):
        try:
            grouped = self.df.groupby(group_by_cols)[agg_col].agg(agg_func).reset_index()
            return grouped
        except Exception as e:
            return {"error": str(e)}
