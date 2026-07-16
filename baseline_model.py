import pandas as pd
import numpy as np
import lightgbm as lgb
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import LabelEncoder
import os
import warnings
warnings.filterwarnings('ignore')

def preprocess_and_engineer(data_path, event_log_path, attributes_path, is_train=True):
    print(f"Loading data from {data_path}...")
    df = pd.read_csv(data_path)
    
    print(f"Loading event log from {event_log_path}...")
    df_log = pd.read_csv(event_log_path)
    df_log['EventTimestamp'] = pd.to_datetime(df_log['EventTimestamp'], format='%m/%d/%Y %H:%M:%S')
    
    print(f"Loading attributes from {attributes_path}...")
    df_attr = pd.read_csv(attributes_path)
    
    # 1. Feature Engineering from Event Log
    print("Engineering features from event log...")
    # Group by TripID to get step counts and durations
    log_grouped = df_log.groupby('TripID')
    
    log_feats = pd.DataFrame(index=df['TripID'].unique())
    log_feats['num_steps'] = log_grouped.size()
    
    # Duration in hours
    log_times = log_grouped['EventTimestamp'].agg(['min', 'max'])
    log_feats['process_duration_hours'] = (log_times['max'] - log_times['min']).dt.total_seconds() / 3600.0
    
    # Flags and counts for specific event types
    special_events = [
        'Flight Cancellation', 'Flight Delay', 'Flight Change', 'Hotel Change',
        'Trip Extension', 'Itinerary Edit', 'Missed Flight', 'Travel Delay',
        'Rental Cancellation', 'Expense Request Denied', 'Train Delay',
        'Train Cancellation', 'Missed Train', 'Missed Pickup', 'Vehicle Change',
        'Ticket Reissued', 'Train Change'
    ]
    
    for event in special_events:
        event_col_name = event.replace(' ', '_').lower()
        # count occurrences
        event_counts = df_log[df_log['EventName'] == event].groupby('TripID').size()
        log_feats[f'count_{event_col_name}'] = event_counts
        log_feats[f'count_{event_col_name}'] = log_feats[f'count_{event_col_name}'].fillna(0).astype(int)
        log_feats[f'has_{event_col_name}'] = (log_feats[f'count_{event_col_name}'] > 0).astype(int)

    log_feats = log_feats.reset_index().rename(columns={'index': 'TripID'})
    
    # 2. Preprocess Attributes
    print("Processing event attributes...")
    # Fill NaN values in categorical columns and convert to categorical
    attr_cols_to_use = [
        'TripID', 'DaysPreapproved', 'ExtensionLength', 'TransportationPriceDifference',
        'ProcessCode', 'ExpenseDenialReason', 'ExpenseReimbursementReason',
        'ReasonForTransportCancellation', 'ReasonForNewTransport', 'ReasonForNewHotel',
        'NewModeOfTransportation', 'ReasonForTransportationChange', 'ReasonForDelay'
    ]
    df_attr_subset = df_attr[[c for c in attr_cols_to_use if c in df_attr.columns]]
    
    # Fill numeric NaNs
    if 'DaysPreapproved' in df_attr_subset.columns:
        df_attr_subset['DaysPreapproved'] = df_attr_subset['DaysPreapproved'].fillna(0)
    if 'ExtensionLength' in df_attr_subset.columns:
        df_attr_subset['ExtensionLength'] = df_attr_subset['ExtensionLength'].fillna(0)
    if 'TransportationPriceDifference' in df_attr_subset.columns:
        df_attr_subset['TransportationPriceDifference'] = df_attr_subset['TransportationPriceDifference'].fillna(0)
        
    # Indicator for NaN text reasons
    reason_cols = [c for c in df_attr_subset.columns if 'Reason' in c or 'Selection' in c or 'NewMode' in c or 'ProcessCode' in c or 'ReimbursementReason' in c or 'DenialReason' in c]
    for col in reason_cols:
        df_attr_subset[f'has_{col}'] = df_attr_subset[col].notna().astype(int)
        df_attr_subset[col] = df_attr_subset[col].fillna('None').astype(str)
        
    # Merge everything
    print("Merging datasets...")
    merged = df.merge(log_feats, on='TripID', how='left')
    merged = merged.merge(df_attr_subset, on='TripID', how='left')
    
    # Prohibited columns checklist
    prohibited = ['Departure_CO2e', 'Return_CO2e', 'Hotel_CO2e', 'Spend_CO2e', 'TotalCO2e']
    cols_to_drop = [c for c in prohibited if c in merged.columns]
    if cols_to_drop:
        print(f"Dropping prohibited columns: {cols_to_drop}")
        merged = merged.drop(columns=cols_to_drop)
        
    return merged

def run_model_training():
    train_data_path = 'Public Dataset/public_trip_data.csv'
    train_log_path = 'Public Dataset/public_trip_event_log.csv'
    train_attr_path = 'Public Dataset/public_trip_event_attributes.csv'
    
    train_df = preprocess_and_engineer(train_data_path, train_log_path, train_attr_path, is_train=True)
    
    # Separate features and target
    target_col = 'HighCarbon'
    y = train_df[target_col]
    X = train_df.drop(columns=['TripID', target_col])
    
    # Handle employee number and label encode all non-numeric columns
    categorical_cols = []
    for col in X.columns:
        if not pd.api.types.is_numeric_dtype(X[col]):
            X[col] = X[col].fillna('Missing').astype(str)
            le = LabelEncoder()
            X[col] = le.fit_transform(X[col])
            X[col] = X[col].astype(int)
            categorical_cols.append(col)
            
    print("\n--- Training Dataset Info ---")
    print(f"Shape: {X.shape}")
    print(f"Categorical features: {categorical_cols}")
    print(f"Target distribution: {y.value_counts(normalize=True).to_dict()}")
    
    # LightGBM CV
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = []
    
    params = {
        'objective': 'binary',
        'metric': 'auc',
        'boosting_type': 'gbdt',
        'learning_rate': 0.05,
        'num_leaves': 31,
        'max_depth': 6,
        'feature_fraction': 0.8,
        'bagging_fraction': 0.8,
        'bagging_freq': 1,
        'verbose': -1,
        'random_state': 42,
        'n_estimators': 1000
    }
    
    print("\nStarting 5-fold Cross-Validation...")
    for fold, (train_idx, val_idx) in enumerate(skf.split(X, y)):
        X_train, y_train = X.iloc[train_idx], y.iloc[train_idx]
        X_val, y_val = X.iloc[val_idx], y.iloc[val_idx]
        
        model = lgb.LGBMClassifier(**params)
        model.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            callbacks=[lgb.early_stopping(50, verbose=False)]
        )
        
        val_preds = model.predict_proba(X_val)[:, 1]
        score = roc_auc_score(y_val, val_preds)
        cv_scores.append(score)
        print(f"Fold {fold+1} ROC-AUC: {score:.5f}")
        
    print(f"\nMean CV ROC-AUC: {np.mean(cv_scores):.5f} (std: {np.std(cv_scores):.5f})")

if __name__ == '__main__':
    run_model_training()
