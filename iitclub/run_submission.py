import pandas as pd
import numpy as np
import lightgbm as lgb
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
        event_counts = df_log[df_log['EventName'] == event].groupby('TripID').size()
        log_feats[f'count_{event_col_name}'] = event_counts
        log_feats[f'count_{event_col_name}'] = log_feats[f'count_{event_col_name}'].fillna(0).astype(int)
        log_feats[f'has_{event_col_name}'] = (log_feats[f'count_{event_col_name}'] > 0).astype(int)

    log_feats = log_feats.reset_index().rename(columns={'index': 'TripID'})
    
    # 2. Preprocess Attributes
    print("Processing event attributes...")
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
    
    # Drop prohibited and EmployeeNumber
    prohibited = ['Departure_CO2e', 'Return_CO2e', 'Hotel_CO2e', 'Spend_CO2e', 'TotalCO2e', 'EmployeeNumber']
    cols_to_drop = [c for c in prohibited if c in merged.columns]
    if cols_to_drop:
        print(f"Dropping columns: {cols_to_drop}")
        merged = merged.drop(columns=cols_to_drop)
        
    return merged

def main():
    train_data_path = 'Public Dataset/public_trip_data.csv'
    train_log_path = 'Public Dataset/public_trip_event_log.csv'
    train_attr_path = 'Public Dataset/public_trip_event_attributes.csv'
    
    test_data_path = 'Private dataset/private_trip_data.csv'
    test_log_path = 'Private dataset/private_trip_event_log.csv'
    test_attr_path = 'Private dataset/private_trip_event_attributes.csv'
    
    # Process both
    train_df = preprocess_and_engineer(train_data_path, train_log_path, train_attr_path, is_train=True)
    test_df = preprocess_and_engineer(test_data_path, test_log_path, test_attr_path, is_train=False)
    
    y_train = train_df['HighCarbon']
    X_train = train_df.drop(columns=['TripID', 'HighCarbon'])
    X_test = test_df.drop(columns=['TripID'])
    
    # Ensure columns match
    assert list(X_train.columns) == list(X_test.columns), "Train and test feature columns do not match!"
    
    # Label encode categorical columns using values from both datasets to avoid unseen categories
    print("Encoding categorical features...")
    for col in X_train.columns:
        if not pd.api.types.is_numeric_dtype(X_train[col]):
            X_train[col] = X_train[col].fillna('Missing').astype(str)
            X_test[col] = X_test[col].fillna('Missing').astype(str)
            
            combined_series = pd.concat([X_train[col], X_test[col]], axis=0)
            le = LabelEncoder()
            le.fit(combined_series)
            
            X_train[col] = le.transform(X_train[col]).astype(int)
            X_test[col] = le.transform(X_test[col]).astype(int)
            
    # Train final model
    print("Training final LightGBM model on full training set...")
    params = {
        'objective': 'binary',
        'metric': 'auc',
        'learning_rate': 0.05,
        'num_leaves': 31,
        'max_depth': 6,
        'feature_fraction': 0.8,
        'bagging_fraction': 0.8,
        'bagging_freq': 1,
        'verbose': -1,
        'random_state': 42,
        'n_estimators': 350  # Chosen based on CV early stopping
    }
    
    model = lgb.LGBMClassifier(**params)
    model.fit(X_train, y_train)
    
    # Predict probabilities
    print("Generating predictions for the private test set...")
    probs = model.predict_proba(X_test)[:, 1]
    
    # Create submission file
    submission = pd.DataFrame({
        'TripID': test_df['TripID'],
        'HighCarbon': probs
    })
    
    # Verification
    print("Verifying submission file...")
    assert len(submission) == 21764, f"Submission row count {len(submission)} is incorrect (expected 21764)."
    assert list(submission.columns) == ['TripID', 'HighCarbon'], "Submission columns are incorrect."
    assert not submission['HighCarbon'].isna().any(), "Submission contains NaN values."
    assert (submission['HighCarbon'] >= 0).all() and (submission['HighCarbon'] <= 1).all(), "Predictions are outside [0, 1] range."
    
    output_filename = 'prediction.csv'
    submission.to_csv(output_filename, index=False)
    print(f"Submission saved successfully to '{output_filename}'!")
    
    # Print sample
    print("\n--- Submission Sample (First 5 rows) ---")
    print(submission.head())

if __name__ == '__main__':
    main()
