
import pandas as pd


def clean_dataset(
    df,
    remove_duplicates=True,
    remove_empty_rows=True,
    remove_empty_columns=True
):
    """
    Clean a pandas DataFrame.

    Features:
    - Remove duplicate rows
    - Remove completely empty rows
    - Remove completely empty columns
    - Preserve partially missing values
    - Generate a detailed cleaning report

    Returns:
        cleaned_df, report
    """

    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")

    if df.empty:
        raise ValueError("Dataset is empty. Please upload a valid dataset.")

    cleaned = df.copy()

    # Original dataset information
    original_rows = len(cleaned)
    original_columns = len(cleaned.columns)

    missing_values_before = int(cleaned.isnull().sum().sum())

    # Track removed records
    duplicates_removed = 0
    empty_rows_removed = 0
    empty_columns_removed = 0

    # 1. Remove duplicate rows
    if remove_duplicates:
        duplicates_before = cleaned.duplicated().sum()

        cleaned = cleaned.drop_duplicates()

        duplicates_removed = int(duplicates_before)

    # 2. Remove completely empty rows
    if remove_empty_rows:
        empty_rows_before = cleaned.isnull().all(axis=1).sum()

        cleaned = cleaned.dropna(how="all")

        empty_rows_removed = int(empty_rows_before)

    # 3. Remove completely empty columns
    if remove_empty_columns and len(cleaned.columns) > 0:
        empty_columns = cleaned.columns[cleaned.isnull().all()].tolist()

        empty_columns_removed = len(empty_columns)

        cleaned = cleaned.drop(columns=empty_columns)

    # Final dataset information
    final_rows = len(cleaned)
    final_columns = len(cleaned.columns)

    missing_values_after = int(cleaned.isnull().sum().sum())

    # Detailed report
    report = {
        # App-compatible keys
        "original_rows": original_rows,
        "final_rows": final_rows,
        "duplicates_removed": duplicates_removed,
        "empty_rows_removed": empty_rows_removed,
        "empty_columns_removed": empty_columns_removed,

        # Additional information
        "original_columns": original_columns,
        "final_columns": final_columns,
        "cleaned_rows": final_rows,
        "removed_rows": original_rows - final_rows,
        "cleaned_columns": final_columns,
        "removed_columns": original_columns - final_columns,
        "missing_values_before": missing_values_before,
        "missing_values_after": missing_values_after,

        # Backward compatibility
        "cleaned_rows_count": final_rows,
        "duplicates_found": duplicates_removed
    }

    return cleaned, report
