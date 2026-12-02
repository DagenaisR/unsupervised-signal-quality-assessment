import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime
from scipy.stats import skew, kurtosis
from dtaidistance import dtw
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.utils.class_weight import compute_class_weight
from src.preprocessing import detect_onsets_automatically, apply_bandpass_filter, extract_pulses
from src.visualization import plot_file_sqa_results_from_metadata

def parse_run_log(log_filepath):
    """
    Parses an SQA run log text file and extracts configuration parameters into a dictionary,
    preserving intentional leading/trailing spaces in string values.
    """
    config = {}
    path = Path(log_filepath)
    if not path.exists():
        raise FileNotFoundError(f"Log file not found: {log_filepath}")
        
    with open(path, 'r') as f:
        for line in f:
            if ":" in line and "---" not in line and "====" not in line and "Execution Timestamp:" not in line:
                parts = line.split(":", 1)
                key = parts[0].strip()
                
                # Remove only the single separator space after the colon, then strip trailing newlines
                raw_val = parts[1][1:] if parts[1].startswith(' ') else parts[1]
                val_str = raw_val.rstrip('\r\n')
                
                # Type conversion
                if val_str.lower() == 'true':
                    val = True
                elif val_str.lower() == 'false':
                    val = False
                elif val_str.lower() == 'none':
                    val = None
                else:
                    try:
                        if '.' in val_str:
                            val = float(val_str)
                        else:
                            val = int(val_str)
                    except ValueError:
                        val = val_str  # Preserves exact string spacing (e.g., " PLETH")
                config[key] = val
    return config

def export_run_config_log(out_dir, config_dict, timestamp=None):
    """
    Gathers pipeline parameters and writes them to a timestamped configuration log text file.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    
    if timestamp is None:
        timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        
    log_filepath = out_dir / f"sqa_run_log_{timestamp}.txt"
    
    with open(log_filepath, 'w') as f:
        f.write("====================================================\n")
        f.write("          UNSUPERVISED SQA PIPELINE RUN LOG         \n")
        f.write("====================================================\n")
        f.write(f"Execution Timestamp: {timestamp}\n\n")
        
        f.write("--- CONFIGURATION PARAMETERS ---\n")
        for key, value in config_dict.items():
            f.write(f"  {key:<25} : {value}\n")
            
        f.write("\n====================================================\n")
        
    print(f"Run configuration successfully logged to: {log_filepath}")
    return log_filepath

def evaluate_and_visualize_file(target_file, model, scaler, pulse_library, library_labels,
                                signal_column='PLETH', onset_column=None, 
                                target_length=100, fs=250, apply_filter=False, lowcut=0.5, 
                                highcut=10.0, window=0.2, overlap=0.15, threshold=1.0, out_dir=None):
    """
    Loads an unseen CSV file, dynamically extracts waveforms and metadata, 
    applies scaling, runs Random Forest SQA prediction, and generates visualization & CSV results.
    """
    path = Path(target_file)
    if not path.exists():
        raise FileNotFoundError(f"Target unseen file not found: {target_file}")
        
    filename = path.name
    df = pd.read_csv(path)
    
    # 1. Resolve signal column
    if signal_column in df.columns:
        signal = df[signal_column].to_numpy()
    else:
        fallback_col = df.columns[0]
        print(f"Warning: Signal column '{signal_column}' not found in {filename}. Using '{fallback_col}' instead.")
        signal = df[fallback_col].to_numpy()

    if apply_filter:
        signal = apply_bandpass_filter(signal, lowcut=lowcut, highcut=highcut, fs=fs)
        
    # 2. Resolve onset column or detect automatically
    if onset_column and onset_column in df.columns:
        onsets = df[onset_column].to_numpy()
    else:
        onsets = detect_onsets_automatically(
            signal, fs=fs, window=window, overlap=overlap, 
            threshold=threshold
        )
        
    onset_indices = np.where(onsets == 1)[0]
    
    # 3. Dynamically extract waveforms and metadata for the unseen file
    waveforms, file_metadata = extract_pulses(
        signal=signal, 
        onset_indices=onset_indices, 
        target_length=target_length, 
        filename=filename
    )
    
    if len(waveforms) == 0:
        print(f"No valid pulses extracted from {filename}.")
        return

    # 4. Extract features (e.g., DD-TW or required feature engineering matching training)
    # Assuming your feature extraction function handles the waveforms array:
    p_scores, feature_matrix = ddtw_sqi(pulse_library, waveforms, library_labels=library_labels)
    full_features = np.column_stack((p_scores, feature_matrix))

    # 5. Scale features and run inference
    X_scaled = scaler.transform(full_features[:,1:])
    preds = model.predict(X_scaled)
    probs = model.predict_proba(X_scaled)
    
    # 6. Assemble results and export to CSV
    file_results_df = pd.DataFrame({
        'prediction': preds,
        'prob_good': probs[:, 0] if probs.shape[1] > 2 or True else probs[:, 0] # adjust based on class mapping
    })
    
    file_summary = pd.concat([file_metadata.reset_index(drop=True), file_results_df.reset_index(drop=True)], axis=1)
    
    if out_dir:
        out_path = Path(out_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        out_csv = out_path / f"{path.stem}_sqa_results.csv"
        file_summary.to_csv(out_csv, index=False)
        print(f"Saved evaluation results to {out_csv}")
        
    # 7. Generate Aligned Visualization
    plot_file_sqa_results_from_metadata(
        raw_signal=signal,
        file_metadata=file_metadata,
        predictions=preds,
        probabilities=probs,
        filename=filename,
        fs=fs
    )


def evaluate_pulses_with_rf(waveforms, pulse_library, library_labels, rf_model, scaler):
    """
    Extracts DDTW & statistical features for a set of standardized pulses,
    scales them, and runs Random Forest quality predictions.
    """
    # 1. Extract p_scores and feature_matrix (DDTW distances + statistical features)
    p_scores, feature_matrix = ddtw_sqi(pulse_library, waveforms, library_labels=library_labels)
    full_features = np.column_stack((p_scores, feature_matrix))

    # 2. Scale only the feature_matrix (matching X_train columns 1:L)
    X_scaled = scaler.transform(full_features[:,1:])
    
    # 3. Predict classes (0 = Good, 1 = Bad) and probabilities
    preds = rf_model.predict(X_scaled)
    probs = rf_model.predict_proba(X_scaled)
    
    results_df = pd.DataFrame({
        'ddtw_prob': p_scores,
        'rf_pred': preds,
        'prob_good': probs[:, 0],
        'prob_bad': probs[:, 1]
    })
    
    return preds, probs, results_df

def generate_pseudo_labels(feature_matrix, top_pct=0.10, bottom_pct=0.01):
    """
    Automatically calculates thresholds to label the top X% as Good (0) 
    and bottom Y% as Bad (1), leaving the middle as unlabeled gray area (NaN).
    """
    # Feature 0 is assumed to be the p_scores (or DDTW quality probability p(q))
    p_scores = feature_matrix[:, 0]
    
    high_threshold = np.percentile(p_scores, 100 * (1 - top_pct))
    low_threshold = np.percentile(p_scores, 100 * bottom_pct)
    
    print(f"Calculated Thresholds -> Top {top_pct*100}% (Good > {high_threshold:.4f}), Bottom {bottom_pct*100}% (Bad < {low_threshold:.4f})")
    
    labels = np.full(len(p_scores), np.nan)
    labels[p_scores >= high_threshold] = 0  # Good
    labels[p_scores <= low_threshold] = 1   # Bad
    
    return labels, high_threshold, low_threshold

def train_rf_with_balancing(X_train, y_train, X_val, y_val, y_full_training=None):
    """
    Trains a Random Forest classifier with class balancing, early stopping,
    and a restricted max_features parameter to ensure statistical features are utilized.
    """
    max_trees = 500
    step = 10
    patience = 10
    best_acc = 0
    no_improve_count = 0

    classes = np.unique(y_train)
    target_for_weights = y_full_training if y_full_training is not None else y_train
    computed_weights = compute_class_weight(class_weight='balanced', classes=classes, y=target_for_weights)
    class_weight_dict = dict(zip(classes, computed_weights))
    
    print(f"Pre-computed Balanced Class Weights: {class_weight_dict}")
    
    # Initialize RF with warm_start=True and class_weight='balanced' to handle imbalance
    clf = RandomForestClassifier(
        n_estimators=step,
        warm_start=True,
        n_jobs=-1,
        random_state=42,
        max_depth=10,
        max_features=2,          # Forces trees to evaluate statistical features
        class_weight=class_weight_dict  # Handles class imbalance so it doesn't over-accept
    )

    history = []
    print("Starting training with incremental tree growth and class balancing...")
    
    for n in range(step, max_trees + 1, step):
        clf.n_estimators = n
        clf.fit(X_train, y_train)
        
        val_preds = clf.predict(X_val)
        val_acc = accuracy_score(y_val, val_preds)
        history.append((n, val_acc))
        
        if val_acc > best_acc + 0.0001:
            best_acc = val_acc
            no_improve_count = 0
        else:
            no_improve_count += 1
            
        if no_improve_count >= patience:
            print(f"Early stopping triggered at {n} trees. Best Val Acc: {best_acc:.4f}")
            break
            
    return clf, history

def ddtw_sqi(library, pulses, library_labels=None):
    """
    Computes Derivative Dynamic Time Warping (DDTW) distances using dtaidistance, 
    quality probabilities (accounting for good/bad library templates), and statistical features.
    
    Parameters:
    - library: numpy array of shape (k, L) representing the template library waveforms.
    - pulses: numpy array of shape (N, L) representing the segmented dataset pulses.
    - library_labels: list or numpy array of length k indicating whether each template 
                      is good (1) or bad (0). Defaults to all 1s if None.
                      
    Returns:
    - p: numpy array of shape (N,) containing the probability Pi that each pulse is of good quality.
    - d: numpy array of shape (N, k + 3) containing DDTW distances to each template,
         followed by skewness, kurtosis, and zero-crossing rate of the derivative.
    """
    N = pulses.shape[0]
    L = pulses.shape[1]
    k = library.shape[0]
    
    if library_labels is None:
        library_labels = np.ones(k, dtype=int)
    else:
        library_labels = np.array(library_labels)
        
    # 1. Compute first temporal derivatives and ensure double precision as required by dtaidistance
    library_dt = np.asarray(np.diff(library, n=1, axis=1), dtype=np.double)
    pulses_dt = np.asarray(np.diff(pulses, n=1, axis=1), dtype=np.double)
    
    # 2. Compute scaling coefficient gamma 
    # (Mean DTW distance between library derivatives and a zero reference vector)
    zero_ref = np.zeros(L - 1, dtype=np.double)
    gamma_sum = 0.0
    for w in range(k):
        dist_gamma = dtw.distance_fast(library_dt[w], zero_ref)
        gamma_sum += dist_gamma
    gamma = gamma_sum / k
    
    # 3. Initialize outputs
    p = np.zeros(N)
    d = np.zeros((N, k + 3))
    
    # 4. Loop through each pulse in the dataset
    for q in range(N):
        pulse_deriv = pulses_dt[q]
        
        # Compute DTW distance to each library template derivative using dtaidistance
        min_dist = float('inf')
        best_k = 0
        for w in range(k):
            dist_val = dtw.distance_fast(library_dt[w], pulse_deriv)
            d[q, w] = dist_val
            if dist_val < min_dist:
                min_dist = dist_val
                best_k = w
                
        # Compute base probability score pi
        pi = np.exp(- (min_dist / gamma))
        
        # Adjust probability based on whether the closest template is good (1) or bad (0)
        if library_labels[best_k] == 1:
            p[q] = pi
        else:
            p[q] = 1.0 - pi
            
        # Statistical features on the pulse derivative
        d[q, k] = skew(pulse_deriv)
        d[q, k + 1] = kurtosis(pulse_deriv, fisher=True)  # Fisher definition matches MATLAB default
        d[q, k + 2] = np.sum(np.abs(np.diff(np.sign(pulse_deriv))))
        
    return p, d