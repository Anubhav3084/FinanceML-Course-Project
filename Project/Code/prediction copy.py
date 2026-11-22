from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_DIR = Path(__file__).resolve().parents[1]
ARTIFACT_DIR = PROJECT_DIR / "Artifacts" / "submission"
MODEL_FEATURES = [
    "net_loss_flag",
    "account_payables_to_assets",
    "st_debt_share",
    "receivables_to_assets",
    "nonpositive_ebitda_flag",
    "operating_loss_flag",
    "negative_equity_flag",
    "cash_to_assets",
    "equity_to_assets",
    "operating_margin",
    "net_profit_to_assets",
]

RAW_IMPUTE_COLS = [
    "asst_intang_fixed",
    "asst_tang_fixed",
    "asst_fixed_fin",
    "asst_current",
    "AR",
    "cash_and_equiv",
    "goodwill",
    "eqty_tot",
    "liab_lt",
    "liab_lt_emp",
    "debt_bank_st",
    "debt_bank_lt",
    "debt_fin_st",
    "debt_fin_lt",
    "AP_st",
    "AP_lt",
    "debt_st",
    "debt_lt",
    "rev_operating",
    "COGS",
    "prof_operations",
    "inc_financing",
    "exp_financing",
    "prof_financing",
    "inc_extraord",
    "taxes",
    "profit",
    "ebitda",
    "cf_operations",
]

ASSET_IMPUTE_COLS = [
    "asst_intang_fixed",
    "asst_tang_fixed",
    "asst_fixed_fin",
    "asst_current",
    "AR",
    "cash_and_equiv",
    "goodwill",
]
DEBT_IMPUTE_COLS = [
    "debt_bank_st",
    "debt_bank_lt",
    "debt_fin_st",
    "debt_fin_lt",
    "AP_st",
    "AP_lt",
    "debt_st",
    "debt_lt",
]
INCOME_IMPUTE_COLS = [
    "rev_operating",
    "COGS",
    "prof_operations",
    "inc_financing",
    "exp_financing",
    "prof_financing",
    "inc_extraord",
    "taxes",
    "profit",
]
RAW_REQUIRED_COLUMNS = sorted(
    set(
        RAW_IMPUTE_COLS
        + [
            "id",
            "stmt_date",
            "ateco_sector",
            "asst_tot",
            "legal_struct",
            "roa",
            "roe",
            "wc_net",
        ]
    )
)


def _require_columns(data: pd.DataFrame, columns: list[str], context: str) -> None:
    missing = sorted(set(columns) - set(data.columns))
    if missing:
        raise ValueError(f"{context} is missing required columns: {missing}")


def _numeric_columns(data: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    result = data.copy()
    for column in columns:
        result[column] = pd.to_numeric(result[column], errors="coerce")
    return result


def fit_raw_imputer(training_data: pd.DataFrame) -> pd.DataFrame:
    _require_columns(training_data, RAW_REQUIRED_COLUMNS, "Training data")
    numeric = _numeric_columns(
        training_data, RAW_IMPUTE_COLS + ["asst_tot"]
    )
    ratios = numeric[RAW_IMPUTE_COLS].div(numeric["asst_tot"], axis=0)
    ratios["asst_tot"] = numeric["asst_tot"]
    medians = ratios.groupby(numeric["ateco_sector"]).median()
    medians.loc["global"] = ratios.median()
    return medians.rename_axis("ateco_sector").reset_index()


def _fit_sector_medians(
    features: pd.DataFrame,
    columns: list[str],
    asset_column: str,
) -> pd.DataFrame:
    numeric = _numeric_columns(features, columns + [asset_column])
    ratios = numeric[columns].div(numeric[asset_column], axis=0)
    ratios[asset_column] = numeric[asset_column]
    medians = ratios.groupby(features["ateco_sector"]).median()
    medians.loc["global"] = ratios.median()
    return medians.rename_axis("ateco_sector").reset_index()


def _sector_medians_for_rows(
    data: pd.DataFrame, imputation_table: pd.DataFrame
) -> pd.DataFrame:
    global_rows = imputation_table["ateco_sector"].astype(str).eq("global")
    if global_rows.sum() != 1:
        raise ValueError("Imputation table must contain exactly one global row")

    # Preserve the global fallback used by the notebook-generated feature tables.
    global_medians = imputation_table.loc[global_rows].drop(
        columns="ateco_sector"
    ).iloc[0]
    return pd.DataFrame(
        {column: global_medians[column] for column in global_medians.index},
        index=data.index,
    )


def impute_raw_values(
    data: pd.DataFrame, imputation_table: pd.DataFrame
) -> pd.DataFrame:
    _require_columns(data, RAW_REQUIRED_COLUMNS, "Input data")
    result = _numeric_columns(
        data, RAW_IMPUTE_COLS + ["asst_tot", "roa", "roe", "wc_net"]
    )

    result["debt_cols_imputation_flag"] = (
        result[DEBT_IMPUTE_COLS].isna().any(axis=1).astype(int)
    )
    result["asset_cols_imputation_flag"] = (
        result[ASSET_IMPUTE_COLS].isna().any(axis=1).astype(int)
    )
    result["income_statement_cols_imputation_flag"] = (
        result[INCOME_IMPUTE_COLS].isna().any(axis=1).astype(int)
    )

    result["rev_operating"] = result["rev_operating"].fillna(
        result["prof_operations"] + result["COGS"]
    )
    result["COGS"] = result["COGS"].fillna(
        result["rev_operating"] - result["prof_operations"]
    )
    result["prof_operations"] = result["prof_operations"].fillna(
        result["rev_operating"] - result["COGS"]
    )

    row_medians = _sector_medians_for_rows(result, imputation_table)
    assets = result["asst_tot"].fillna(row_medians["asst_tot"])
    result[RAW_IMPUTE_COLS] = result[RAW_IMPUTE_COLS].fillna(
        row_medians[RAW_IMPUTE_COLS].mul(assets, axis=0)
    )
    if "margin_fin" in result.columns:
        result["margin_fin"] = result["margin_fin"].fillna(
            result["eqty_tot"]
            - result["asst_intang_fixed"]
            - result["asst_tang_fixed"]
            - result["asst_fixed_fin"]
        )
    result["wc_net"] = result["wc_net"].fillna(
        result["asst_current"] - result["debt_st"]
    )
    result["roa"] = result["roa"].fillna(
        result["prof_operations"] / result["asst_tot"] * 100
    )
    result["roe"] = result["roe"].fillna(
        result["profit"] / result["eqty_tot"] * 100
    )
    return result


def _divide_positive(
    numerator: pd.Series, denominator: pd.Series
) -> pd.Series:
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        ratio = numerator / denominator.where(denominator > 0)
    return ratio.replace([np.inf, -np.inf], np.nan)


def _flag(series: pd.Series, condition: pd.Series) -> pd.Series:
    return condition.astype(float).where(series.notna())


def build_features(raw_data: pd.DataFrame) -> pd.DataFrame:
    _require_columns(raw_data, RAW_REQUIRED_COLUMNS, "Imputed data")
    data = raw_data
    flag_columns = [column for column in data.columns if "flag" in column]
    identifier_columns = [
        column
        for column in [
            "id",
            "stmt_date",
            "data_type",
            "default",
            "ateco_sector",
        ]
        if column in data.columns
    ]
    features = data[identifier_columns + flag_columns].copy()

    features["log_assets"] = np.log(data["asst_tot"].where(data["asst_tot"] > 0))
    features["net_profit_to_assets"] = _divide_positive(
        data["profit"], data["asst_tot"]
    )
    features["operating_margin"] = _divide_positive(
        data["prof_operations"], data["rev_operating"]
    )
    features["ebitda_to_assets"] = _divide_positive(
        data["ebitda"], data["asst_tot"]
    )
    features["roa"] = data["roa"]
    features["roe"] = data["roe"]
    features["working_capital_to_assets"] = _divide_positive(
        data["wc_net"], data["asst_tot"]
    )
    features["cash_to_assets"] = _divide_positive(
        data["cash_and_equiv"], data["asst_tot"]
    )
    features["cash_to_debt_st"] = _divide_positive(
        data["cash_and_equiv"], data["debt_st"]
    )
    features["current_assets_to_asset_total"] = _divide_positive(
        data["asst_current"], data["asst_tot"]
    )
    features["current_assets_to_debt_st"] = _divide_positive(
        data["asst_current"], data["debt_st"]
    )

    debt = data["debt_st"] + data["debt_lt"]
    features["equity_to_assets"] = _divide_positive(
        data["eqty_tot"], data["asst_tot"]
    )
    features["debt_to_assets"] = _divide_positive(debt, data["asst_tot"])
    features["debt_st_to_assets"] = _divide_positive(
        data["debt_st"], data["asst_tot"]
    )
    features["st_debt_share"] = _divide_positive(data["debt_st"], debt)
    features["bank_debt_concentration"] = _divide_positive(
        data["debt_bank_st"] + data["debt_bank_lt"], debt
    )
    features["interest_coverage_proxy"] = _divide_positive(
        data["prof_operations"], data["exp_financing"]
    )
    features["cash_flow_to_debt"] = _divide_positive(data["cf_operations"], debt)
    features["debt_to_ebitda"] = _divide_positive(debt, data["ebitda"])

    liabilities_total = data["asst_tot"] - data["eqty_tot"]
    features["operating_cashflow_to_assets"] = _divide_positive(
        data["cf_operations"], data["asst_tot"]
    )
    features["operating_cashflow_to_liabilities"] = _divide_positive(
        data["cf_operations"], liabilities_total
    )
    features["cashflow_profit_gap_to_assets"] = _divide_positive(
        data["profit"] - data["cf_operations"], data["asst_tot"]
    )
    features["sales_to_assets"] = _divide_positive(
        data["rev_operating"], data["asst_tot"]
    )
    features["receivables_to_assets"] = _divide_positive(
        data["AR"], data["asst_tot"]
    )
    features["account_payables_to_assets"] = _divide_positive(
        data["AP_st"], data["asst_tot"]
    )

    features["negative_equity_flag"] = _flag(
        data["eqty_tot"], data["eqty_tot"] < 0
    )
    features["negative_debt_flag"] = _flag(debt, debt < 0)
    features["operating_loss_flag"] = _flag(
        data["prof_operations"], data["prof_operations"] < 0
    )
    features["net_loss_flag"] = _flag(data["profit"], data["profit"] < 0)
    features["nonpositive_revenue_flag"] = _flag(
        data["rev_operating"], data["rev_operating"] <= 0
    )
    features["zero_financing_expense_flag"] = _flag(
        data["exp_financing"], data["exp_financing"] == 0
    )
    features["nonpositive_ebitda_flag"] = _flag(
        data["ebitda"], data["ebitda"] <= 0
    )

    for category in ["SAA", "SAU", "SPA", "SRL", "SRS", "SRU"]:
        features[f"legal_struct_{category}"] = (
            data["legal_struct"] == category
        ).astype(int)
    return features


def fit_feature_imputer(training_features: pd.DataFrame) -> pd.DataFrame:
    excluded = {
        "id",
        "stmt_date",
        "data_type",
        "default",
        "ateco_sector",
    }
    columns = [
        column
        for column in training_features.columns
        if column not in excluded
        and "flag" not in column
        and not column.startswith("legal_struct_")
    ]
    return _fit_sector_medians(training_features, columns, "log_assets")


def fit_preprocessors(
    training_data: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    raw_imputer = fit_raw_imputer(training_data)
    raw_imputed = impute_raw_values(training_data, raw_imputer)
    engineered = build_features(raw_imputed)
    feature_imputer = fit_feature_imputer(engineered)
    return raw_imputer, feature_imputer


def prepare_features(
    data: pd.DataFrame,
    raw_imputer: pd.DataFrame,
    feature_imputer: pd.DataFrame,
    impute_engineered_features: bool = True,
) -> pd.DataFrame:
    raw_imputed = impute_raw_values(data, raw_imputer)
    features = build_features(raw_imputed)
    if impute_engineered_features:
        row_medians = _sector_medians_for_rows(features, feature_imputer)
        assets = features["log_assets"].fillna(row_medians["log_assets"])
        columns = [
            column
            for column in feature_imputer.columns
            if column not in {"ateco_sector", "log_assets"}
        ]
        features[columns] = features[columns].fillna(
            row_medians[columns].mul(assets, axis=0)
        )
    missing = sorted(set(MODEL_FEATURES) - set(features.columns))
    if missing:
        raise ValueError(f"Feature engineering did not create model features: {missing}")
    return features


def predict(
    input_data: pd.DataFrame,
    artifacts_dir: str | Path = ARTIFACT_DIR,
) -> pd.DataFrame:
    if not isinstance(input_data, pd.DataFrame):
        raise TypeError("input_data must be a pandas DataFrame")
    if "id" not in input_data.columns:
        raise ValueError("input_data must include an 'id' column")

    print(f"[predict] Received {len(input_data):,} rows.")
    artifacts = Path(artifacts_dir)
    model_path = artifacts / "xgb_model.pkl"
    raw_imputer_path = artifacts / "raw_data_imputer.csv"
    feature_imputer_path = artifacts / "feature_imputer.csv"
    required_artifacts = [
        path
        for path in [model_path, raw_imputer_path, feature_imputer_path]
        if not path.is_file()
    ]
    if required_artifacts:
        missing = ", ".join(str(path) for path in required_artifacts)
        raise FileNotFoundError(
            f"Missing fitted artifacts: {missing}. Run estimation.py first."
        )

    print(f"[predict] Loading model and imputers from {artifacts}.")
    with model_path.open("rb") as file:
        model = pickle.load(file)
    raw_imputer = pd.read_csv(raw_imputer_path)
    feature_imputer = pd.read_csv(feature_imputer_path)
    print("[predict] Applying saved preprocessing and engineering features.")
    features = prepare_features(
        input_data,
        raw_imputer,
        feature_imputer,
        impute_engineered_features=True,
    )
    print("[predict] Scoring rows with the imputed XGBoost model.")
    probabilities = model.predict_proba(features[MODEL_FEATURES])[:, 1]

    result_columns = ["id"]
    if "stmt_date" in input_data.columns:
        result_columns.append("stmt_date")
    result = input_data[result_columns].copy()
    result["prediction"] = probabilities
    result = result.reset_index(drop=True)
    print(f"[predict] Completed predictions for {len(result):,} rows.")
    return result
