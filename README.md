# GreenTravel Intelligence Challenge — Celonis Capstone

This project is part of the **Summer Analytics 2026 × Celonis Sustainability Capstone** (Decarbonizing Travel). It combines **Process Mining** (to uncover workflow bottlenecks and policy deviations) and **Predictive Machine Learning** (to predict high-carbon trips before they are booked).

---

## 📂 Project Structure

Here is the manifest of the files in this directory:

*   **`solution.ipynb`**: The master Jupyter Notebook containing the full end-to-end pipeline (Process Mining, EDA, Feature Engineering, Model Training, Cross-Validation, and Submission Generation).
*   **`FINDINGS.md`**: Detailed process mining analysis report summarizing variant coverage, conformance checking scores, bottlenecks, and policy recommendations.
*   **`capstone_analysis.py`**: Python script containing the process mining pipeline (`pm4py`) to generate visualizations and compute conformance scores.
*   **`baseline_model.py`**: LightGBM model training script with 5-Fold Stratified Cross-Validation on the public training set.
*   **`run_submission.py`**: Final training and prediction script that trains a LightGBM classifier on the full public dataset and outputs `prediction.csv` for the private test set.
*   **`create_notebook.py`**: Helper script used to programmatically generate the notebook.
*   **`prediction.csv`**: Target probability predictions for the private test set (`private_trip_data.csv`).
*   **`submission.zip`**: Final submission package containing the prediction CSV, notebook, code files, findings report, and process visualizations.
*   **`Public Dataset/`**: Training data including trip info, event logs, and event attributes.
*   **`Private dataset/`**: Test data containing trip info (with labels hidden), event logs, and event attributes.
*   **`Part 1/` & `Part 2/`**: Problem statements, project outlines, and sample submission files.
*   **`case_duration_distribution.png`**: Histogram showing distribution of business trip durations.
*   **`process_dfg.png`**: Discovered Directly Follows Graph (DFG).
*   **`process_petrinet.png`**: Discovered Inductive Petri Net model.
*   **`process_bottlenecks.png`**: Performance DFG showing transition time bottlenecks.
*   **`.venv/`**: Pre-configured python virtual environment containing all required libraries.

---

## 🚀 Getting Started

### 1. Environment Activation
The project comes with a pre-configured Python virtual environment. You can activate it by running:
```bash
source .venv/bin/activate
```

### 2. Running Process Mining Analysis
To discover the process models, calculate conformance scores, and save the visualizations:
```bash
python3 capstone_analysis.py
```
This will generate `case_duration_distribution.png`, `process_dfg.png`, `process_petrinet.png`, and `process_bottlenecks.png`.

### 3. Training the Machine Learning Model
To train the LightGBM classifier with Stratified 5-Fold Cross-Validation:
```bash
python3 baseline_model.py
```

### 4. Generating Predictions
To train the final classifier on all training data and produce the submission prediction file:
```bash
python3 run_submission.py
```
This output is saved to `prediction.csv`.

### 5. Running the Jupyter Notebook
If you want to view, run, or modify the code interactively, start the Jupyter environment:
```bash
jupyter notebook solution.ipynb
```

---

## 📊 Summary of Results

### 1. Process Mining & Conformance Checking
*   **Discovered Variants**: 358 unique process variants.
    *   **Variant #1** (Standard Path): Covers **34.98%** of cases (`Book Trip` -> `Approve Trip` -> `Start Trip` -> `End Trip` -> `Submit Expenses` -> `Approve Expenses` -> `Reimburse Expenses`).
    *   **Variant #2** (Rework Loop): Covers **14.90%** of cases (`Book Trip` -> `Approve Trip` -> `Change Trip` -> `Approve Trip` -> `Start Trip` -> `End Trip` -> `Submit Expenses` -> `Approve Expenses` -> `Reimburse Expenses`).
*   **Conformance Scores**:
    *   **Average Trace Fitness**: `0.9841` (highly representative Petri Net model).
    *   **Log Precision**: `0.2829` (some behavior generalisation).
*   **Bottlenecks**: Post-trip expenses submission to reimbursement takes an average of **11.4 days** (median **4.4 days**), representing the longest process delay.

### 2. Predictive ML Model
*   **Model**: LightGBM Classifier
*   **Validation Scheme**: Stratified 5-Fold Cross-Validation
*   **Performance (ROC-AUC)**: **~0.9993** average score across folds.
*   **Key Features**: `NetCosts`, `HotelNights`, `ShippingTypeDescription` (transport category), and process features like the presence of a `Change Trip` activity or the number of events.
