"""Train DD model with standard 9 features."""

import pandas as pd
import lightgbm as lgb
from sklearn.model_selection import train_test_split
from pathlib import Path

# Load data
data_path = Path("/Users/bipinkumarrai/Downloads/dnddata (1).csv")
df = pd.read_csv(data_path)

# Clean numeric columns (remove commas)
numeric_cols = ['hourly_demand_met_mw', 'y_lag_1', 'y_lag_24h', 'y_lag_7d']
for col in numeric_cols:
    df[col] = df[col].astype(str).str.replace(',', '').astype(float)

# Define features
FEATURE_COLS = [
    "temp_weighted",
    "month",
    "holiday",
    "is_weekend",
    "hour",
    "minute",
    "y_lag_1",
    "y_lag_24h",
    "y_lag_7d",
]

# Prepare features and target
X = df[FEATURE_COLS]
y = df['hourly_demand_met_mw']

# Split data
X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

# Train LightGBM model
train_data = lgb.Dataset(X_train, label=y_train)
val_data = lgb.Dataset(X_val, label=y_val, reference=train_data)

params = {
    'objective': 'regression',
    'metric': 'rmse',
    'boosting_type': 'gbdt',
    'num_leaves': 31,
    'learning_rate': 0.05,
    'feature_fraction': 0.9,
    'verbose': -1,
}

model = lgb.train(
    params,
    train_data,
    num_boost_round=1000,
    valid_sets=[train_data, val_data],
    callbacks=[
        lgb.early_stopping(stopping_rounds=50, verbose=False),
        lgb.log_evaluation(period=100)
    ]
)

# Save model
model_path = Path("/Users/bipinkumarrai/Desktop/NTPC-NVVN-MP-58d91cda355f830afab6051a890f8bd0a4771368/models/dd")
model_path.mkdir(parents=True, exist_ok=True)
model.save_model(str(model_path / "lgbm_final.txt"))

print(f"Model saved to {model_path / 'lgbm_final.txt'}")
print(f"Feature names: {model.feature_name()}")
print(f"Number of features: {len(model.feature_name())}")
