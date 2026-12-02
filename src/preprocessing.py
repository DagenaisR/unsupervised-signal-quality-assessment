import numpy as np
import pandas as pd
import glob
import os

from scipy.signal import resample, butter, filtfilt

def extract_pulses(signal, onset_indices, target_length=100, filename="unseen_file.csv"):
    """
    Segments a single PPG signal into individual pulses identically to process_entire_dataset,
    incorporating baseline shift, amplitude normalization, and consistent metadata tracking.
    """
    pulses = []
    metadata_records = []
    
    # Replicate the exact slicing boundaries used in process_entire_dataset
    start_indices = np.concatenate(([0], onset_indices))
    end_indices = np.concatenate((onset_indices - 1, [len(signal) - 1]))
    
    for idx, (start, end) in enumerate(zip(start_indices, end_indices)):
        if start >= end:
            continue
            
        pulse = signal[start:end + 1]
        orig_length = len(pulse)
        initial_val = pulse[0]
        
        # Shift and normalize amplitude (onset at 0, max at 1) to match training
        pulse_shifted = pulse - initial_val
        max_val = np.max(pulse_shifted)
        
        if max_val > 0:
            pulse_normalized = pulse_shifted / max_val
        else:
            pulse_normalized = pulse_shifted
            max_val = 0.0
            
        max_location = int(np.argmax(pulse_normalized))
        
        # Resample to fixed target length
        pulse_resampled = resample(pulse_normalized, target_length)
        
        pulses.append(pulse_resampled)
        metadata_records.append({
            'filename': filename,
            'pulse_index': idx,
            'start_sample': start,
            'end_sample': end,
            'orig_length': orig_length,
            'max_amplitude': max_val,
            'max_location': max_location,
            'initial_value': initial_val
        })
        
    waveforms_array = np.array(pulses) if len(pulses) > 0 else np.empty((0, target_length))
    metadata_df = pd.DataFrame(metadata_records)
    
    return waveforms_array, metadata_df

def process_entire_dataset(data_dir, signal_col='Signal', onset_col='Onset', target_length=100, fs=250,
                           apply_filter=False, lowcut=0.5, highcut=10.0,
                           window=None, overlap=None, segments=None, threshold=1.0, 
                           window_sec=0.1, similarity_threshold=0.05):
    """
    Iterates through all subject files in a directory, segments and standardizes pulses,
    and extracts required waveform metrics and sample index information.
    """
    all_standardized_pulses = []
    all_metadata = []
    
    search_path = os.path.join(data_dir, "*Signals.csv")
    file_list = glob.glob(search_path)
    
    if not file_list:
        print(f"No CSV files found in {data_dir}. Please check your path.")
        return None, None
        
    for file_path in file_list:
        filename = os.path.basename(file_path)
        df = pd.read_csv(file_path)
        
        # 1. Resolve signal column
        if signal_col in df.columns:
            signal = df[signal_col].to_numpy()
        else:
            fallback_col = df.columns[0]
            print(f"Warning: Signal column '{signal_col}' not found in {filename}. Using '{fallback_col}' instead.")
            signal = df[fallback_col].to_numpy()

        if apply_filter:
            signal = apply_bandpass_filter(signal, lowcut=lowcut, highcut=highcut, fs=fs)
        
        # 2. Resolve onset column or run automatic detection if missing/None
        if onset_col and onset_col in df.columns:
            onsets = df[onset_col].to_numpy()
        else:
            print(f"Onset column '{onset_col}' not found in {filename}. Running automatic detection...")
            onsets = detect_onsets_automatically(
                signal, fs=fs, window=window, overlap=overlap, 
                segments=segments, threshold=threshold, 
                window_sec=window_sec, similarity_threshold=similarity_threshold
            )
            
        onset_indices = np.where(onsets == 1)[0]
        
        start_indices = np.concatenate(([0], onset_indices))
        end_indices = np.concatenate((onset_indices - 1, [len(signal) - 1]))
        
        for idx, (start, end) in enumerate(zip(start_indices, end_indices)):
            if start >= end:
                continue
                
            pulse = signal[start:end + 1]
            
            # Extract requested metrics
            orig_length = len(pulse)
            initial_val = pulse[0]
            
            # Shift and normalize amplitude (onset at 0, max at 1)
            pulse_shifted = pulse - initial_val
            max_val = np.max(pulse_shifted)
            
            if max_val > 0:
                pulse_normalized = pulse_shifted / max_val
            else:
                pulse_normalized = pulse_shifted
                max_val = 0.0
                
            # Locate the max within the normalized pulse
            max_location = int(np.argmax(pulse_normalized))
            
            # Resample to fixed target length
            pulse_resampled = resample(pulse_normalized, target_length)
            
            all_standardized_pulses.append(pulse_resampled)
            all_metadata.append({
                'filename': filename,
                'pulse_index': idx,
                'start_sample': start,
                'end_sample': end,
                'orig_length': orig_length,
                'max_amplitude': max_val,
                'max_location': max_location,
                'initial_value': initial_val
            })
            
    return np.array(all_standardized_pulses), pd.DataFrame(all_metadata)

def detect_onsets_automatically(signal, fs=250, window=None, overlap=None, segments=None, threshold=1.0, window_sec=0.1, similarity_threshold=0.1):
    """
    Automatic segmentation algorithm:
    1. Computes the first temporal derivative of the signal.
    2. Applies the PhysioPeakFinder sliding-window algorithm on the derivative to find systolic upstrokes.
    3. Searches a local window (~0.2s) preceding each detected derivative peak to find the pulse onset (local minimum).
    """
    if window is None:
        window = int(fs * 0.22)
    else:
        window = int(fs*window)

    if overlap is None:
        overlap = int(fs * 0.16)
    else:
        overlap = int(fs*overlap)
    if segments is None:
        segments = max(1, len(signal) // (20 * fs))

    # 1. Compute the first temporal derivative
    derivative = np.gradient(signal)
    n = len(derivative)
    
    # 2. Compute segment median for adaptive thresholding
    seg_dim = max(1, round(n / segments))
    baseline_seg = np.zeros(segments)
    for e in range(segments - 1):
        segment_data = derivative[1 + (seg_dim * e) : seg_dim * (e + 1)]
        baseline_seg[e] = np.median(segment_data) if len(segment_data) > 0 else 0
    last_seg = derivative[max(0, n - seg_dim):n]
    baseline_seg[-1] = np.median(last_seg) if len(last_seg) > 0 else 0
    
    deriv_peaks = []
    w = 0  # 0-indexed loop variable
    
    # 3. Sliding overlapping-window peak detection on the derivative
    while w <= n + overlap - 2 * window:
        if w + window >= n or w + 2 * window - overlap >= n:
            break
            
        s = min(segments - 1, int(w // seg_dim))
        
        w1_end = min(n, w + window)
        w2_start = max(0, w + window - overlap)
        w2_end = min(n, w + 2 * window - overlap)
        
        sub1 = derivative[w:w1_end]
        sub2 = derivative[w2_start:w2_end]
        
        if len(sub1) == 0 or len(sub2) == 0:
            w += 1
            continue
            
        max_1 = np.max(sub1)
        max_2 = np.max(sub2)

        local_min_sub1 = np.min(sub1)
        local_prominence = max_1 - local_min_sub1
        min_required_height = baseline_seg[s] + (threshold * np.std(sub1))

        if np.isclose(max_1, max_2, rtol=1e-3) and max_1 > min_required_height and local_prominence > (0.2 * np.ptp(derivative)):
            loc = np.where(sub1 == max_1)[0]
            if len(loc) > 1:
                chosen_loc = loc[len(loc) // 2]
            else:
                chosen_loc = loc[0]
                
            peak_idx = w + chosen_loc
            deriv_peaks.append(peak_idx)
            
            w += 2 * window - overlap
        else:
            w += 1
            
    # 4. For each derivative peak, locate the preceding local minimum (pulse onset)
    window_samples = int(window_sec * fs)
    onset_indices = []
    signal_range = np.ptp(signal) if np.ptp(signal) > 0 else 1.0
    
    for p in deriv_peaks:
        start_win = max(0, p - window_samples)
        sub_signal = signal[start_win:p]
        
        if len(sub_signal) == 0:
            continue
            
        # Find local minima in the preceding window
        sub_diff = np.diff(sub_signal)
        minima_local_indices = np.where((sub_diff[:-1] < 0) & (sub_diff[1:] >= 0))[0] + 1
        
        if len(minima_local_indices) == 0:
            onset_idx = start_win + np.argmin(sub_signal)
        elif len(minima_local_indices) == 1:
            onset_idx = start_win + minima_local_indices[0]
        else:
            minima_vals = sub_signal[minima_local_indices]
            min_val = np.min(minima_vals)
            max_val = np.max(minima_vals)
            amplitude_diff_ratio = (max_val - min_val) / signal_range
            
            if amplitude_diff_ratio < similarity_threshold:
                onset_idx = start_win + minima_local_indices[-1]
            else:
                best_min_idx = minima_local_indices[np.argmin(minima_vals)]
                onset_idx = start_win + best_min_idx
                
        onset_indices.append(onset_idx)
        
    # Create binary onset array matching signal length
    onsets = np.zeros_like(signal)
    onsets[onset_indices] = 1
    return onsets

def apply_bandpass_filter(signal, lowcut=0.5, highcut=8.0, fs=250, order=4):
    """
    Applies a zero-phase Butterworth bandpass filter to the PPG signal.
    """
    nyq = 0.5 * fs
    low = lowcut / nyq
    high = highcut / nyq
    b, a = butter(order, [low, high], btype='band')
    filtered_signal = filtfilt(b, a, signal)
    return filtered_signal

def standardize_quasiperiodic_signals(df, signal_col='signal', onset_col='onset', target_length=100):
    """
    Segments a continuous quasi-periodic signal into individual pulses using onset markers,
    normalizes each pulse (onset at 0, max at 1), and resamples to a fixed length.
    
    Parameters:
    - df: pandas DataFrame containing the signal and onset columns.
    - signal_col: Name of the column with the signal values.
    - onset_col: Name of the column with onset markers (1 at onset, 0 elsewhere).
    - target_length: Desired fixed number of samples per pulse (default: 100).
    
    Returns:
    - standardized_pulses: numpy array of shape (N_pulses, target_length)
    - original_durations: numpy array of original lengths for each pulse
    - original_amplitudes: numpy array of original perfusion amplitudes
    """
    signal = df[signal_col].to_numpy()
    onsets = df[onset_col].to_numpy()
    
    # 1. Find indices where pulse onsets are encoded as 1
    onset_indices = np.where(onsets == 1)[0]
    
    # Define start and end boundaries for every pulse, including clipped ends
    start_indices = np.concatenate(([0], onset_indices))
    end_indices = np.concatenate((onset_indices - 1, [len(signal) - 1]))
    
    standardized_pulses = []
    original_durations = []
    original_amplitudes = []
    
    # 2. Iterate through each segmented pulse
    for start, end in zip(start_indices, end_indices):
        if start >= end:
            continue  # Skip invalid or empty intervals
            
        pulse = signal[start:end + 1]
        
        # Store original features before normalization/resampling
        orig_duration = len(pulse)
        orig_amplitude = np.ptp(pulse)  # Peak-to-peak amplitude (max - min)
        
        # 3. Normalize amplitude: start at 0, max at 1
        # Shift so the onset (first sample) is at 0
        pulse_shifted = pulse - pulse[0]
        
        # Scale so the maximum value is 1
        max_val = np.max(pulse_shifted)
        if max_val > 0:
            pulse_normalized = pulse_shifted / max_val
        else:
            pulse_normalized = pulse_shifted  # Fallback for flatline/degenerate signals
            
        # 4. Resample to fixed length (e.g., 100 samples) using Fourier method
        pulse_resampled = resample(pulse_normalized, target_length)
        
        standardized_pulses.append(pulse_resampled)
        original_durations.append(orig_duration)
        original_amplitudes.append(orig_amplitude)
        
    return np.array(standardized_pulses), np.array(original_durations), np.array(original_amplitudes)

# ==========================================
# Example Usage:
# ==========================================
if __name__ == "__main__":
    # Assuming your data table is loaded into a pandas DataFrame named `df`
    # with columns named 'Signal' and 'Onset'
    # df = pd.read_csv('subject_data.csv')
    
    # target_samples = 100
    # waveforms, durations, amplitudes = standardize_quasiperiodic_signals(
    #     df, signal_col='Signal', onset_col='Onset', target_length=target_samples
    # )
    
    # print(f"Successfully processed {len(waveforms)} pulses.")
    # print(f"Waveforms shape: {waveforms.shape}") # Expected: (N_pulses, 100)
    pass