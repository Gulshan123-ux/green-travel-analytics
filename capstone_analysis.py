import os
import pandas as pd
import pm4py
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

# ==========================================
# CONFIG SECTION
# ==========================================
DATA_PATH = "Public Dataset/public_trip_event_log.csv"
CASE_ID_COL = "TripID"
ACTIVITY_COL = "EventName"
TIMESTAMP_COL = "EventTimestamp"

def run_pipeline():
    print("==========================================")
    print("Process Mining Capstone Analysis Pipeline")
    print("==========================================")
    
    # 1. Load data
    print(f"Loading event log from {DATA_PATH}...")
    df = pd.read_csv(DATA_PATH)
    
    # 2. Preprocess dates
    print("Preprocessing timestamps...")
    df[TIMESTAMP_COL] = pd.to_datetime(df[TIMESTAMP_COL], format="%m/%d/%Y %H:%M:%S")
    
    # 3. Basic EDA
    print("\n--- Exploratory Data Analysis (EDA) ---")
    num_cases = df[CASE_ID_COL].nunique()
    num_events = len(df)
    activities = df[ACTIVITY_COL].value_counts()
    num_activities = len(activities)
    
    print(f"Total Cases (Unique Trips): {num_cases}")
    print(f"Total Events (Steps): {num_events}")
    print(f"Average Events per Case: {num_events / num_cases:.2f}")
    print(f"Unique Activities: {num_activities}")
    print("\nActivity Frequencies:")
    for act, freq in activities.items():
        print(f"  - {act}: {freq} ({freq/num_events*100:.2f}%)")
        
    # Calculate case durations
    case_durations = []
    grouped = df.groupby(CASE_ID_COL)[TIMESTAMP_COL]
    for case_id, group in grouped:
        start_time = group.min()
        end_time = group.max()
        duration_days = (end_time - start_time).total_seconds() / (24 * 3600)
        case_durations.append(duration_days)
        
    case_durations = pd.Series(case_durations)
    print("\nCase Duration Statistics (in days):")
    print(f"  Min:    {case_durations.min():.4f} days")
    print(f"  Max:    {case_durations.max():.4f} days")
    print(f"  Mean:   {case_durations.mean():.4f} days")
    print(f"  Median: {case_durations.median():.4f} days")
    
    # Save Case Duration Distribution Plot
    print("\nGenerating case duration distribution plot...")
    plt.figure(figsize=(10, 6))
    sns.histplot(case_durations, bins=30, kde=True, color="skyblue")
    plt.title("Distribution of Trip Durations (in days)", fontsize=14)
    plt.xlabel("Duration (Days)", fontsize=12)
    plt.ylabel("Frequency", fontsize=12)
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    plt.tight_layout()
    plt.savefig("case_duration_distribution.png", dpi=150)
    plt.close()
    print("Saved plot to 'case_duration_distribution.png'.")
    
    # 4. Process Discovery and Visualization using PM4Py
    print("\nFormatting dataframe for PM4Py...")
    df_pm = pm4py.format_dataframe(
        df, 
        case_id=CASE_ID_COL, 
        activity_key=ACTIVITY_COL, 
        timestamp_key=TIMESTAMP_COL
    )
    
    # Discover DFG
    print("Discovering and saving Directly Follows Graph (DFG)...")
    dfg, start_activities, end_activities = pm4py.discover_dfg(df_pm)
    pm4py.save_vis_dfg(dfg, start_activities, end_activities, "process_dfg.png")
    print("Saved DFG to 'process_dfg.png'.")
    
    # Discover Petri Net using Inductive Miner
    print("Discovering and saving Petri Net...")
    net, initial_marking, final_marking = pm4py.discover_petri_net_inductive(df_pm)
    pm4py.save_vis_petri_net(net, initial_marking, final_marking, "process_petrinet.png")
    print("Saved Petri Net to 'process_petrinet.png'.")
    
    # Discover Performance DFG for Bottleneck Analysis
    print("Discovering and saving Performance DFG...")
    performance_dfg, start_activities, end_activities = pm4py.discover_performance_dfg(df_pm)
    pm4py.save_vis_performance_dfg(performance_dfg, start_activities, end_activities, "process_bottlenecks.png")
    print("Saved Performance DFG to 'process_bottlenecks.png'.")
    
    # 5. Variant Analysis
    print("\n--- Process Variant Analysis ---")
    variants = pm4py.get_variants_as_tuples(df_pm)
    # Count frequencies of each variant (get_variants_as_tuples already returns dict of variant -> count)
    sorted_variants = sorted(variants.items(), key=lambda x: x[1], reverse=True)
    
    print(f"Total Unique Variants: {len(sorted_variants)}")
    print("\nTop 5 Process Variants:")
    for idx, (var, count) in enumerate(sorted_variants[:5]):
        pct = (count / num_cases) * 100
        path_str = " -> ".join(var)
        print(f"\nVariant #{idx+1} (Count: {count}, Percentage: {pct:.2f}%):")
        print(f"  {path_str}")
        
    # 6. Conformance Checking
    print("\n--- Conformance Checking ---")
    print("Running Token-Based Replay on the discovered Petri Net...")
    fitness = pm4py.fitness_token_based_replay(df_pm, net, initial_marking, final_marking)
    precision = pm4py.precision_token_based_replay(df_pm, net, initial_marking, final_marking)
    
    print("\nConformance Scores:")
    print(f"  Average Trace Fitness: {fitness.get('average_trace_fitness', 'N/A')}")
    print(f"  Log Fitness:           {fitness.get('log_fitness', 'N/A')}")
    print(f"  Percentage Fit Traces: {fitness.get('perc_fit_traces', 'N/A')}%")
    print(f"  Precision Score:       {precision:.4f}")
    
    print("\n==========================================")
    print("Pipeline Execution Completed Successfully!")
    print("==========================================")

if __name__ == "__main__":
    run_pipeline()
