
import pandas as pd


def analyze_dataset(df):
    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")

    missing_table = df.isnull().sum().reset_index()
    missing_table.columns = ["Column", "Missing Values"]
    missing_table["Missing Percentage"] = (
        missing_table["Missing Values"] / max(len(df), 1) * 100
    )

    return {
        "rows": len(df),
        "columns": len(df.columns),
        "duplicates": int(df.duplicated().sum()),
        "missing_values": int(df.isnull().sum().sum()),
        "memory_usage": round(df.memory_usage(deep=True).sum() / 1024**2, 2),
        "numeric_columns": df.select_dtypes(include="number").columns.tolist(),
        "categorical_columns": df.select_dtypes(
            include=["object", "category", "bool"]
        ).columns.tolist(),
        "missing_table": missing_table,
        "data_types": df.dtypes.astype(str).reset_index().rename(
            columns={"index": "Column", 0: "Data Type"}
        ),
        "unique_values": df.nunique(dropna=False).reset_index().rename(
            columns={"index": "Column", 0: "Unique Values"}
        ),
    }
