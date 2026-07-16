import json

notebook = {
    "cells": [
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "# GreenTravel Intelligence Challenge — Celonis Capstone Solution\n",
                "This notebook reproduces the complete pipeline for the Celonis Capstone project:\n",
                "1. **Exploratory Data Analysis (EDA)** and Process Mining via `pm4py`\n",
                "2. **Process Discovery**: Discovering the Directly Follows Graph (DFG), Petri Net, and Performance DFG\n",
                "3. **Feature Engineering**: Extracting metrics (steps, durations, events counts, attributes indicators) from event logs and tables\n",
                "4. **Predictive Modeling**: Training a LightGBM classifier with Stratified 5-Fold Cross-Validation to predict high-carbon trips\n",
                "5. **Inference**: Generating final predictions for the private test dataset."
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "### 1. Import Libraries"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "import os\n",
                "import pandas as pd\n",
                "import numpy as np\n",
                "import pm4py\n",
                "import matplotlib.pyplot as plt\n",
                "import seaborn as sns\n",
                "import lightgbm as lgb\n",
                "from sklearn.model_selection import StratifiedKFold\n",
                "from sklearn.metrics import roc_auc_score\n",
                "from sklearn.preprocessing import LabelEncoder\n",
                "import warnings\n",
                "warnings.filterwarnings('ignore')"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "### 2. Process Mining & Exploratory Data Analysis (EDA)\n",
                "We begin by analyzing the public event log, discovering process structures, variants, and bottlenecks."
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "log_path = 'Public Dataset/public_trip_event_log.csv'\n",
                "df_log = pd.read_csv(log_path)\n",
                "df_log['EventTimestamp'] = pd.to_datetime(df_log['EventTimestamp'], format='%m/%d/%Y %H:%M:%S')\n",
                "\n",
                "print(f\"Total unique trips in log: {df_log['TripID'].nunique()}\")\n",
                "print(f\"Total events in log: {len(df_log)}\")\n",
                "print(df_log['EventName'].value_counts().head(10))"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "### 3. Discover and Visualise Process Models\n",
                "We use PM4Py to build the Directly Follows Graph (DFG), Petri Net, and Performance DFG."
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "df_pm = pm4py.format_dataframe(df_log, case_id='TripID', activity_key='EventName', timestamp_key='EventTimestamp')\n",
                "\n",
                "# Discover DFG\n",
                "dfg, start_activities, end_activities = pm4py.discover_dfg(df_pm)\n",
                "pm4py.save_vis_dfg(dfg, start_activities, end_activities, 'process_dfg.png')\n",
                "\n",
                "# Discover Petri Net\n",
                "net, initial_marking, final_marking = pm4py.discover_petri_net_inductive(df_pm)\n",
                "pm4py.save_vis_petri_net(net, initial_marking, final_marking, 'process_petrinet.png')\n",
                "\n",
                "# Discover Performance DFG for Bottlenecks\n",
                "performance_dfg, start_activities, end_activities = pm4py.discover_performance_dfg(df_pm)\n",
                "pm4py.save_vis_performance_dfg(performance_dfg, start_activities, end_activities, 'process_bottlenecks.png')\n",
                "print(\"Process visualizations saved successfully!\")"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "### 4. Process Variant Analysis"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "variants = pm4py.get_variants_as_tuples(df_pm)\n",
                "sorted_variants = sorted(variants.items(), key=lambda x: x[1], reverse=True)\n",
                "print(f\"Total unique variants: {len(sorted_variants)}\")\n",
                "print(\"\\nTop 5 Process Variants:\")\n",
                "for idx, (var, count) in enumerate(sorted_variants[:5]):\n",
                "    pct = (count / df_log['TripID'].nunique()) * 100\n",
                "    print(f\"\\nVariant #{idx+1} (Count: {count}, Percentage: {pct:.2f}%):\")\n",
                "    print(\" -> \".join(var))"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "### 5. Feature Engineering Pipeline\n",
                "This function loads the datasets, extracts log-level features (step count, process duration, and individual event indicators), and joins them with attributes."
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "def preprocess_and_engineer(data_path, event_log_path, attributes_path):\n",
                "    df = pd.read_csv(data_path)\n",
                "    df_log = pd.read_csv(event_log_path)\n",
                "    df_log['EventTimestamp'] = pd.to_datetime(df_log['EventTimestamp'], format='%m/%d/%Y %H:%M:%S')\n",
                "    df_attr = pd.read_csv(attributes_path)\n",
                "    \n",
                "    # Log feature extraction\n",
                "    log_grouped = df_log.groupby('TripID')\n",
                "    log_feats = pd.DataFrame(index=df['TripID'].unique())\n",
                "    log_feats['num_steps'] = log_grouped.size()\n",
                "    \n",
                "    # Duration in hours\n",
                "    log_times = log_grouped['EventTimestamp'].agg(['min', 'max'])\n",
                "    log_feats['process_duration_hours'] = (log_times['max'] - log_times['min']).dt.total_seconds() / 3600.0\n",
                "    \n",
                "    special_events = [\n",
                "        'Flight Cancellation', 'Flight Delay', 'Flight Change', 'Hotel Change',\n",
                "        'Trip Extension', 'Itinerary Edit', 'Missed Flight', 'Travel Delay',\n",
                "        'Rental Cancellation', 'Expense Request Denied', 'Train Delay',\n",
                "        'Train Cancellation', 'Missed Train', 'Missed Pickup', 'Vehicle Change',\n",
                "        'Ticket Reissued', 'Train Change'\n",
                "    ]\n",
                "    for event in special_events:\n",
                "        event_col_name = event.replace(' ', '_').lower()\n",
                "        event_counts = df_log[df_log['EventName'] == event].groupby('TripID').size()\n",
                "        log_feats[f'count_{event_col_name}'] = event_counts\n",
                "        log_feats[f'count_{event_col_name}'] = log_feats[f'count_{event_col_name}'].fillna(0).astype(int)\n",
                "        log_feats[f'has_{event_col_name}'] = (log_feats[f'count_{event_col_name}'] > 0).astype(int)\n",
                "        \n",
                "    log_feats = log_feats.reset_index().rename(columns={'index': 'TripID'})\n",
                "    \n",
                "    # Process attributes\n",
                "    attr_cols_to_use = [\n",
                "        'TripID', 'DaysPreapproved', 'ExtensionLength', 'TransportationPriceDifference',\n",
                "        'ProcessCode', 'ExpenseDenialReason', 'ExpenseReimbursementReason',\n",
                "        'ReasonForTransportCancellation', 'ReasonForNewTransport', 'ReasonForNewHotel',\n",
                "        'NewModeOfTransportation', 'ReasonForTransportationChange', 'ReasonForDelay'\n",
                "    ]\n",
                "    df_attr_subset = df_attr[[c for c in attr_cols_to_use if c in df_attr.columns]]\n",
                "    \n",
                "    # Fill numeric NaNs\n",
                "    for col in ['DaysPreapproved', 'ExtensionLength', 'TransportationPriceDifference']:\n",
                "        if col in df_attr_subset.columns:\n",
                "            df_attr_subset[col] = df_attr_subset[col].fillna(0)\n",
                "            \n",
                "    # Categorical NaN handling\n",
                "    reason_cols = [c for c in df_attr_subset.columns if any(kw in c for kw in ['Reason', 'Selection', 'NewMode', 'ProcessCode', 'ReimbursementReason', 'DenialReason'])]\n",
                "    for col in reason_cols:\n",
                "        df_attr_subset[f'has_{col}'] = df_attr_subset[col].notna().astype(int)\n",
                "        df_attr_subset[col] = df_attr_subset[col].fillna('None').astype(str)\n",
                "        \n",
                "    # Merge all\n",
                "    merged = df.merge(log_feats, on='TripID', how='left')\n",
                "    merged = merged.merge(df_attr_subset, on='TripID', how='left')\n",
                "    \n",
                "    # Drop prohibited columns and ID components that are not in test set\n",
                "    prohibited = ['Departure_CO2e', 'Return_CO2e', 'Hotel_CO2e', 'Spend_CO2e', 'TotalCO2e', 'EmployeeNumber']\n",
                "    cols_to_drop = [c for c in prohibited if c in merged.columns]\n",
                "    if cols_to_drop:\n",
                "        merged = merged.drop(columns=cols_to_drop)\n",
                "        \n",
                "    return merged"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "### 6. Process Datasets"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "train_df = preprocess_and_engineer('Public Dataset/public_trip_data.csv', 'Public Dataset/public_trip_event_log.csv', 'Public Dataset/public_trip_event_attributes.csv')\n",
                "test_df = preprocess_and_engineer('Private dataset/private_trip_data.csv', 'Private dataset/private_trip_event_log.csv', 'Private dataset/private_trip_event_attributes.csv')\n",
                "\n",
                "y_train = train_df['HighCarbon']\n",
                "X_train = train_df.drop(columns=['TripID', 'HighCarbon'])\n",
                "X_test = test_df.drop(columns=['TripID'])\n",
                "\n",
                "print(f\"Train shape: {X_train.shape}\")\n",
                "print(f\"Test shape: {X_test.shape}\")"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "### 7. Label Encoding\n",
                "To prevent label encoding mismatches (like unseen categories in test), we combine both columns before fitting."
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "for col in X_train.columns:\n",
                "    if not pd.api.types.is_numeric_dtype(X_train[col]):\n",
                "        X_train[col] = X_train[col].fillna('Missing').astype(str)\n",
                "        X_test[col] = X_test[col].fillna('Missing').astype(str)\n",
                "        \n",
                "        combined_series = pd.concat([X_train[col], X_test[col]], axis=0)\n",
                "        le = LabelEncoder()\n",
                "        le.fit(combined_series)\n",
                "        \n",
                "        X_train[col] = le.transform(X_train[col]).astype(int)\n",
                "        X_test[col] = le.transform(X_test[col]).astype(int)\n",
                "print(\"Categorical encoding complete!\")"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "### 8. Cross-Validation and Model Performance\n",
                "We evaluate LightGBM performance using a 5-fold cross-validation scheme."
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)\n",
                "cv_scores = []\n",
                "\n",
                "params = {\n",
                "    'objective': 'binary',\n",
                "    'metric': 'auc',\n",
                "    'learning_rate': 0.05,\n",
                "    'num_leaves': 31,\n",
                "    'max_depth': 6,\n",
                "    'feature_fraction': 0.8,\n",
                "    'bagging_fraction': 0.8,\n",
                "    'bagging_freq': 1,\n",
                "    'verbose': -1,\n",
                "    'random_state': 42,\n",
                "    'n_estimators': 1000\n",
                "}\n",
                "\n",
                "for fold, (train_idx, val_idx) in enumerate(skf.split(X_train, y_train)):\n",
                "    X_tr, y_tr = X_train.iloc[train_idx], y_train.iloc[train_idx]\n",
                "    X_va, y_va = X_train.iloc[val_idx], y_train.iloc[val_idx]\n",
                "    \n",
                "    model = lgb.LGBMClassifier(**params)\n",
                "    model.fit(\n",
                "        X_tr, y_tr,\n",
                "        eval_set=[(X_va, y_va)],\n",
                "        callbacks=[lgb.early_stopping(50, verbose=False)]\n",
                "    )\n",
                "    \n",
                "    val_preds = model.predict_proba(X_va)[:, 1]\n",
                "    score = roc_auc_score(y_va, val_preds)\n",
                "    cv_scores.append(score)\n",
                "    print(f\"Fold {fold+1} ROC-AUC: {score:.5f}\")\n",
                "    \n",
                "print(f\"\\nMean CV ROC-AUC: {np.mean(cv_scores):.5f} (std: {np.std(cv_scores):.5f})\")"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "### 9. Train Final Model and Generate Predictions\n",
                "We retrain the model on the entire training set and generate predictions."
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "final_params = params.copy()\n",
                "final_params['n_estimators'] = 350 # chosen based on early stopping CV\n",
                "\n",
                "final_model = lgb.LGBMClassifier(**final_params)\n",
                "final_model.fit(X_train, y_train)\n",
                "\n",
                "test_preds = final_model.predict_proba(X_test)[:, 1]\n",
                "\n",
                "submission = pd.DataFrame({\n",
                "    'TripID': test_df['TripID'],\n",
                "    'HighCarbon': test_preds\n",
                "})\n",
                "\n",
                "# Validation Checks\n",
                "assert len(submission) == 21764\n",
                "assert list(submission.columns) == ['TripID', 'HighCarbon']\n",
                "assert not submission['HighCarbon'].isna().any()\n",
                "\n",
                "submission.to_csv('prediction.csv', index=False)\n",
                "print(\"Submission saved to prediction.csv!\")\n",
                "print(submission.head())"
            ]
        }
    ],
    "metadata": {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3"
        },
        "language_info": {
            "name": "python"
        }
    },
    "nbformat": 4,
    "nbformat_minor": 2
}

with open('/Users/sharma/.gemini/antigravity/scratch/celonis_capstone/solution.ipynb', 'w') as f:
    json.dump(notebook, f, indent=2)
print("solution.ipynb created successfully!")
