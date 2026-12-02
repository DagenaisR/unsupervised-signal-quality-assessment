import pandas as pd
import numpy as np
import joblib

from pathlib import Path
from datetime import datetime
from src.preprocessing import process_entire_dataset
from src.visualization import interactive_keyboard_labeler, plot_probability_distribution
from src.clustering import run_clustering_pipeline
from src.sqa import ddtw_sqi, generate_pseudo_labels, train_rf_with_balancing, export_run_config_log
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

# =========================================================================
# USER CONFIGURATION
# =========================================================================
input_dir = 'data'               # Directory including csv files for training    
SIGNAL_COLUMN = ' PLETH'         # PPG signal column name
ONSET_COLUMN = None              # Triggers automatic segmentation if None
FS = 250                         # Sampling frequency (samples/sec)
DESIRED_LENGTH = 100             # Standardized pulse duration
TOP_PCT = 40                     # Percentage of top pseudo-labels for training
BOTTOM_PCT = 5                   # Percentage of bottom pseudo-labels for training

# --- Optional Onset Detector Configuration ---
WINDOW = 0.22
OVERLAP = 0.14
THRESHOLD = 1.5

# --- Optional Bandpass Filter Configuration ---
APPLY_FILTER = True              # Toggle to enable/disable filtering
FILTER_LOWCUT = 0.5              # Low cutoff frequency in Hz (removes baseline wander)
FILTER_HIGHCUT = 8              # High cutoff frequency in Hz (removes high-freq noise)

def main():
    script_dir = Path(__file__).resolve().parent
    
    run_timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")

    # Define target_dir as a Path object (fixes the TypeError bug) 
    target_dir = script_dir / input_dir


    out_dir = script_dir / 'out'
    out_dir.mkdir(parents=True, exist_ok=True)

    EVAL_MODE = "training"  
    print(f"--- Running SQA Pipeline in [{EVAL_MODE.upper()}] mode ---")
    print(f"Processing dataset from: {target_dir}")
    
    waveforms, metadata_df = process_entire_dataset(
        data_dir=str(target_dir),  # Converted to str only when passed to the function
        signal_col=SIGNAL_COLUMN,
        onset_col=ONSET_COLUMN,          
        target_length=DESIRED_LENGTH,
        fs=FS,
        apply_filter=APPLY_FILTER,
        lowcut=FILTER_LOWCUT,
        highcut=FILTER_HIGHCUT,
        threshold=THRESHOLD,           
        window=WINDOW,             
        overlap=OVERLAP
    )   

    if waveforms is not None:
        print(f"Processed {len(waveforms)} pulses successfully.")

        # 2. Run clustering and template extraction pipeline
        best_k, pulse_library, cluster_labels, latent_features = run_clustering_pipeline(waveforms)
        
        print(f"\nExtracted {len(pulse_library)} templates. Launching interactive labeler...")

        template_labels_dict = interactive_keyboard_labeler(pulse_library)
        library_labels = [template_labels_dict.get(i, 1) for i in range(len(pulse_library))]
        print("Template Labels Recorded:", library_labels)

        p_scores, feature_matrix = ddtw_sqi(pulse_library, waveforms, library_labels=library_labels)
        full_features = np.column_stack((p_scores, feature_matrix))

        print("Displaying probability distribution for confidence filtering...")
        plot_probability_distribution(p_scores)

        # Generate pseudo-labels (top 20% good, bottom 5% bad)
        labels, high_thresh, low_thresh = generate_pseudo_labels(full_features, top_pct=TOP_PCT/100, bottom_pct=BOTTOM_PCT/100)

        valid_indices = ~np.isnan(labels)
        X_filtered = full_features[valid_indices, 1:]  # Column 0 (p_scores) excluded
        y_filtered = labels[valid_indices]

        # Train / Validation Split
        X_train_sub, X_val_sub, y_train, y_val = train_test_split(
            X_filtered, y_filtered, test_size=0.25, stratify=y_filtered, random_state=42
        )

        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train_sub)
        X_val = scaler.transform(X_val_sub)

        model, training_history = train_rf_with_balancing(X_train, y_train, X_val, y_val, y_full_training=y_filtered)

        # Save model, scaler, and library assets
        joblib.dump(model, out_dir / f'rf_quality_classifier_{run_timestamp}.joblib')
        joblib.dump(scaler, out_dir / f'scaler_{run_timestamp}.joblib')
        np.savetxt(out_dir / f'pulse_library_{run_timestamp}.csv', pulse_library, delimiter=",")
        print(f"\nModel, scaler, and library saved successfully with identifier: _{run_timestamp}")

        
        # Compile all parameters into a dictionary for logging
        run_config = {
            "RUN_TIMESTAMP": run_timestamp,
            "EVAL_MODE": EVAL_MODE,
            "SIGNAL_COLUMN": SIGNAL_COLUMN,
            "ONSET_COLUMN": ONSET_COLUMN,
            "FS": FS,
            "DESIRED_LENGTH": DESIRED_LENGTH,
            "APPLY_FILTER": APPLY_FILTER,
            "FILTER_LOWCUT": FILTER_LOWCUT,
            "FILTER_HIGHCUT": FILTER_HIGHCUT,
            "ONSET_WINDOW": WINDOW,
            "ONSET_OVERLAP": OVERLAP,
            "ONSET_THRESHOLD": THRESHOLD,
            "LIBRARY_LABELS": library_labels,
            "PSEUDO_LABEL_TOP_PCT": TOP_PCT,
            "PSEUDO_LABEL_BOTTOM_PCT": BOTTOM_PCT,
            "RF_MAX_DEPTH": 10,
            "RF_MAX_FEATURES": 2
    }

    # Export the configuration log
    export_run_config_log(out_dir, run_config, timestamp=run_timestamp)

if __name__ == "__main__":
    main()