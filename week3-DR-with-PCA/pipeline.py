"""Core data pipeline for the Steel Industry Energy Consumption project."""
import os
import pandas as pd

RAW_PATH = os.path.join(os.path.dirname(__file__), "data", "steel_industry_engineered.csv")

TARGET_COLUMN = "Usage_kWh"

LEAK_AND_REDUNDANT_COLS = ["date", "High_Load", "WeekStatus", "NSM"]

FEATURE_COLUMNS = [
    "Lagging_Current_Reactive.Power_kVarh",
    "Leading_Current_Reactive_Power_kVarh",
    "CO2(tCO2)",
    "Lagging_Current_Power_Factor",
    "Leading_Current_Power_Factor",
    "hour",
    "day_of_week_num",
    "month",
    "is_weekend",
    "Power_Factor_Ratio",
    "Load_Type_Light_Load",
    "Load_Type_Maximum_Load",
    "Load_Type_Medium_Load",
    "Day_of_week_Friday",
    "Day_of_week_Monday",
    "Day_of_week_Saturday",
    "Day_of_week_Sunday",
    "Day_of_week_Thursday",
    "Day_of_week_Tuesday",
    "Day_of_week_Wednesday",
]

LOAD_TYPES = ["Light_Load", "Medium_Load", "Maximum_Load"]
DAY_NAMES = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]


def load_raw(path: str = RAW_PATH) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["date"] = pd.to_datetime(df["date"])
    return df


def load_engineered(path: str = RAW_PATH) -> pd.DataFrame:
    df = load_raw(path)

    if df["Power_Factor_Ratio"].isnull().any():
        median_val = df["Power_Factor_Ratio"].median()
        df["Power_Factor_Ratio"] = df["Power_Factor_Ratio"].fillna(median_val)

    df_model = df.drop(columns=[c for c in LEAK_AND_REDUNDANT_COLS if c in df.columns])
    df_model = pd.get_dummies(
        df_model, columns=["Load_Type", "Day_of_week"],
        prefix=["Load_Type", "Day_of_week"], drop_first=False,
    )

    for col in FEATURE_COLUMNS:
        if col not in df_model.columns:
            df_model[col] = 0

    df_model = df_model.dropna()
    return df_model


def get_X_y(df: pd.DataFrame):
    X = df[FEATURE_COLUMNS].copy()
    y = df[TARGET_COLUMN].copy()
    return X, y


def encode_form_input(raw: dict) -> pd.DataFrame:
    hour = int(raw["hour"])
    day_name = raw["day_of_week"]
    month = int(raw["month"])
    load_type = raw["load_type"]
    lagging_kvarh = float(raw["lagging_reactive_power"])
    leading_kvarh = float(raw["leading_reactive_power"])
    co2 = float(raw["co2"])
    lagging_pf = float(raw["lagging_power_factor"])
    leading_pf = float(raw["leading_power_factor"])

    day_idx = DAY_NAMES.index(day_name)
    is_weekend = 1 if day_name in ("Saturday", "Sunday") else 0
    pf_ratio = leading_pf / lagging_pf if lagging_pf != 0 else 1.0

    row = {c: 0 for c in FEATURE_COLUMNS}
    row["Lagging_Current_Reactive.Power_kVarh"] = lagging_kvarh
    row["Leading_Current_Reactive_Power_kVarh"] = leading_kvarh
    row["CO2(tCO2)"] = co2
    row["Lagging_Current_Power_Factor"] = lagging_pf
    row["Leading_Current_Power_Factor"] = leading_pf
    row["hour"] = hour
    row["day_of_week_num"] = day_idx
    row["month"] = month
    row["is_weekend"] = is_weekend
    row["Power_Factor_Ratio"] = pf_ratio
    row[f"Load_Type_{load_type}"] = 1
    row[f"Day_of_week_{day_name}"] = 1

    return pd.DataFrame([row], columns=FEATURE_COLUMNS)

