from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import ast
from src.sqa import evaluate_and_visualize_file, parse_run_log

def main():
    # ==========================================
    # USER CONFIGURATION FOR UNSEEN EVALUATION
    # ==========================================
    # Specify the run timestamp corresponding to your trained model and log file
    # and the file to classify
    run_timestamp = "2026-12-02_16-22-18" #Load Trained Model and Library Labels
    target_file = "test.csv"              #File to classify

    script_dir = Path(__file__).resolve().parent
    out_dir = script_dir / 'out'

    # Specify the target unseen CSV file to evaluate
    data_dir = script_dir / 'data' 
    unseen_file_path = data_dir / target_file
    
    log_filepath = out_dir / f"sqa_run_log_{run_timestamp}.txt"
    model_filepath = out_dir / f"rf_quality_classifier_{run_timestamp}.joblib"
    scaler_filepath = out_dir / f"scaler_{run_timestamp}.joblib"
    library_filepath = out_dir / f"pulse_library_{run_timestamp}.csv"

    print(f"--- Running Unseen SQA Evaluation ---")
    print(f"Target File: {unseen_file_path.name}")
    print(f"Using Run ID: {run_timestamp}")
    
    # 1. Parse hyperparameters from the log file
    config = parse_run_log(log_filepath)
    print(f"Loaded {len(config)} parameters from run log.")
    
    # Extract parameters for inference
    signal_column = config.get("SIGNAL_COLUMN", "PLETH")
    onset_column = config.get("ONSET_COLUMN", None)
    FS = config.get("FS", 250)
    desired_length = config.get("DESIRED_LENGTH", 100)
    apply_filter = config.get("APPLY_FILTER", False)
    lowcut = config.get("FILTER_LOWCUT", 0.5)
    highcut = config.get("FILTER_HIGHCUT", 10.0)
    onset_window = config.get("ONSET_WINDOW", 0.2)
    onset_overlap = config.get("ONSET_OVERLAP", 0.15)
    onset_threshold = config.get("ONSET_THRESHOLD", 1.0)

    raw_labels = config.get("LIBRARY_LABELS", None)
    library_labels = None
    if raw_labels is not None and str(raw_labels).lower() != 'none':
        if isinstance(raw_labels, str):
            try:
                evaluated = ast.literal_eval(raw_labels)
                if evaluated is not None:
                    library_labels = np.atleast_1d(evaluated)
            except (ValueError, SyntaxError):
                print("Warning: Could not parse LIBRARY_LABELS string from log. Defaulting to None.")
        else:
            library_labels = np.atleast_1d(raw_labels)

    # Ensure it's either None or a valid 1D array (never 0-dimensional)
    if library_labels is not None and library_labels.ndim == 0:
        library_labels = None

    print(f"Library labels loaded: None if missing, shape -> {None if library_labels is None else library_labels.shape}")
    
    # 2. Load trained model and scaler artifacts
    if not model_filepath.exists() or not scaler_filepath.exists():
        raise FileNotFoundError(f"Trained model or scaler not found for timestamp {run_timestamp} in {out_dir}")
        
    model = joblib.load(model_filepath)
    scaler = joblib.load(scaler_filepath)
    pulse_library =  pd.read_csv(library_filepath, header=None)
    print("Model and scaler loaded successfully.")
    
    # 3. Execute evaluation and visualization on the unseen file
    evaluate_and_visualize_file(
        target_file=unseen_file_path,
        pulse_library=pulse_library.to_numpy(),
        library_labels=library_labels,
        model=model,
        scaler=scaler,
        signal_column=signal_column,
        onset_column=onset_column,
        target_length=desired_length,
        fs=FS,
        apply_filter=apply_filter,
        lowcut=lowcut,
        highcut=highcut,
        window=onset_window,
        overlap=onset_overlap,
        threshold=onset_threshold,
        out_dir=out_dir
    )

if __name__ == "__main__":
    main()