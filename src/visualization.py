import os
import math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def plot_file_sqa_results_from_metadata(raw_signal, file_metadata, predictions, probabilities, filename="bidmc01.csv", fs=250):
    """
    Plots the full recording trace color-coded by predicted pulse quality using exact metadata sample intervals.
    """
    time_axis = np.arange(len(raw_signal)) / fs
    
    # Extract exact intervals directly from metadata (guaranteed 1-to-1 alignment)
    valid_intervals = list(zip(file_metadata['start_sample'], file_metadata['end_sample']))
    
    n_good = np.sum(predictions == 0)
    n_bad = np.sum(predictions == 1)
    total = len(predictions)
    
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(15, 8), gridspec_kw={'height_ratios': [3, 1]}, sharex=True)
    
    # Top Plot: Full PPG Waveform color-coded by RF classification
    ax1.plot(time_axis, raw_signal, color='lightgray', linewidth=1, alpha=0.6)
    
    for idx, (start, end) in enumerate(valid_intervals):
        if idx >= len(predictions):
            break
        color = 'seagreen' if predictions[idx] == 0 else 'crimson'
        ax1.plot(time_axis[start:end+1], raw_signal[start:end+1], color=color, linewidth=1.5)
        
    ax1.set_title(
        f"SQA Results for {filename} | Good: {n_good}/{total} ({n_good/total*100:.1f}%) | Bad: {n_bad}/{total} ({n_bad/total*100:.1f}%)",
        fontsize=13, fontweight='bold'
    )
    ax1.set_ylabel("Amplitude")
    ax1.grid(True, alpha=0.3)
    
    from matplotlib.lines import Line2D
    legend_elements = [
        Line2D([0], [0], color='seagreen', lw=2, label='Good Quality (0)'),
        Line2D([0], [0], color='crimson', lw=2, label='Bad Quality (1)')
    ]
    ax1.legend(handles=legend_elements, loc='upper right')
    
    # Bottom Plot: Pulse-by-pulse Good Quality Probability
    pulse_times = np.array([time_axis[s] for s, e in valid_intervals[:len(predictions)]])
    probs_good = probabilities[:, 0]  # Class 0 = Good Quality
    
    # Structural assertion to verify perfect alignment
    assert len(pulse_times) == len(probs_good), (
        f"Alignment Error: pulse_times has {len(pulse_times)} elements, "
        f"but probs_good has {len(probs_good)} elements."
    )
    
    ax2.plot(pulse_times, probs_good, marker='o', markersize=3, linestyle='-', color='teal', alpha=0.8)
    ax2.axhline(0.5, color='gray', linestyle='--', linewidth=1)
    ax2.set_ylabel("Prob(Good)")
    ax2.set_xlabel("Time (seconds)")
    ax2.set_ylim(-0.05, 1.05)
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()

def plot_probability_distribution(p_scores):
    """
    Plots the distribution of the SQA probability scores p(q) across the dataset
    to help inspect and select confidence filtering thresholds.
    """
    plt.figure(figsize=(10, 5))
    plt.hist(p_scores, bins=50, color='teal', edgecolor='black', alpha=0.7)
    plt.axvline(x=0.90, color='green', linestyle='--', label='Default High Threshold (0.90)')
    plt.axvline(x=0.10, color='red', linestyle='--', label='Default Low Threshold (0.10)')
    plt.title("Distribution of Dataset SQA Probabilities p(q)", fontsize=14, fontweight='bold')
    plt.xlabel("Probability of Good Quality p(q)", fontsize=12)
    plt.ylabel("Pulse Count", fontsize=12)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()


def plot_signal_with_onsets(signal_data, onset_indices, title="Automatic Pulse Onset Detection"):
    """Plots a snippet of the raw signal with detected onsets."""
    plt.figure(figsize=(12, 4))
    snippet_len = min(10000, len(signal_data))
    plt.plot(signal_data[:snippet_len], label='Signal', color='black', alpha=0.7)
    
    # Filter onset indices within the snippet range
    valid_onsets = onset_indices[onset_indices < snippet_len]
    plt.scatter(valid_onsets, signal_data[valid_onsets], color='red', label='Detected Onsets', zorder=5)
    
    plt.title(title)
    plt.xlabel("Sample Index")
    plt.ylabel("Amplitude")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()

def plot_standardized_waveforms(waveforms, num_to_plot=8):
    """Plots a grid of standardized waveforms."""
    n_plot = min(num_to_plot, len(waveforms))
    fig, axes = plt.subplots(2, 4, figsize=(12, 6))
    axes_flat = axes.flatten()
    
    for i in range(n_plot):
        ax = axes_flat[i]
        ax.plot(waveforms[i], color='teal', linewidth=2)
        ax.set_title(f"Pulse {i+1}", fontsize=10)
        ax.set_ylim(-0.05, 1.05)
        ax.grid(alpha=0.2)
        
    plt.suptitle("Standardized Pulse Waveforms (Target Length = 100)", fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.show()

def plot_misclassified_mosaic(y_test, test_preds, test_probs, test_pulses, max_plots=12):
    """Plots misclassified pulses from the Random Forest classifier."""
    errors_idx = np.where(y_test != test_preds)[0]
    n_errors = len(errors_idx)
    if n_errors == 0:
        print("No misclassified pulses found! Great job.")
        return
        
    print(f"Total misclassified pulses: {n_errors}. Plotting first {min(n_errors, max_plots)}.")
    plot_idx = errors_idx[:max_plots]
    
    cols = 3
    rows = (len(plot_idx) + cols - 1) // cols
    plt.figure(figsize=(15, rows * 4))
    
    for i, idx in enumerate(plot_idx):
        ax = plt.subplot(rows, cols, i + 1)
        ax.plot(test_pulses[idx], color='firebrick', linewidth=2)
        
        actual = "Good" if y_test[idx] == 0 else "Bad"
        pred = "Good" if test_preds[idx] == 0 else "Bad"
        prob = test_probs[idx][int(test_preds[idx])] * 100
        
        ax.set_title(f"Actual: {actual}\nPred: {pred} ({prob:.1f}%)", color='red', fontsize=10, fontweight='bold')
        ax.set_ylim(-0.05, 1.05)
        ax.grid(alpha=0.3)
        
    plt.suptitle("Mislabeled Pulses (Failures in Classification)", fontsize=16, y=1.02)
    plt.tight_layout()
    plt.show()

def plot_quality_spectrum(model, scaler, gray_features_csv, gray_waveforms_csv, num_to_show=8):
    """Ranks and plots suboptimal pulses across a color spectrum."""
    base_dir = os.path.abspath('..')
    data_dir = os.path.join(base_dir, 'Data')
    
    df_features = pd.read_csv(os.path.join(data_dir, gray_features_csv), header=None)
    X_gray = df_features.iloc[:, 1:].values
    
    df_waveforms = pd.read_csv(os.path.join(data_dir, gray_waveforms_csv), header=None)
    pulses_gray = df_waveforms.values
    
    X_gray_scaled = scaler.transform(X_gray)
    probs_good = model.predict_proba(X_gray_scaled)[:, 0]
    sorted_idx = np.argsort(probs_good)
    
    selection_idx = np.linspace(0, len(sorted_idx) - 1, num_to_show).astype(int)
    display_idx = sorted_idx[selection_idx]
    
    cols = 2
    rows = (num_to_show + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(12, rows * 3))
    axes_flat = axes.flatten()
    
    print("Ranking 'Suboptimal' pulses...")
    for i, idx in enumerate(display_idx):
        ax = axes_flat[i]
        prob = probs_good[idx]
        color = (1-prob, prob, 0.2)
        
        ax.plot(pulses_gray[idx], color=color, linewidth=2)
        ax.set_title(f"Rank {i+1} | Prob(Good): {prob*100:.1f}%", fontsize=10)
        ax.set_ylim(-0.05, 1.05)
        ax.grid(alpha=0.2)
        
    plt.suptitle("Quality Spectrum: From Least Likely Good to Most Likely Good", fontsize=15, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.show()

def interactive_keyboard_labeler(pulse_library):
    """
    Interactively label extracted library waveforms using keyboard keys 
    '1' for Good and '0' for Bad.
    """
    labels = {}
    current_idx = [0]
    
    fig, ax = plt.subplots(figsize=(8, 4))
    
    def update_plot():
        ax.clear()
        idx = current_idx[0]
        if idx < len(pulse_library):
            ax.plot(pulse_library[idx], color='teal', linewidth=2)
            ax.set_title(
                f"Template {idx+1} of {len(pulse_library)}\n"
                f"Press '1' for Good (1) | Press '0' for Bad (0)", 
                fontsize=12, fontweight='bold'
            )
            ax.set_ylim(-0.1, 1.1)
            ax.grid(alpha=0.3)
            fig.canvas.draw()
        else:
            ax.clear()
            ax.text(0.5, 0.5, "Labeling Complete!", fontsize=16, ha='center', va='center', fontweight='bold')
            ax.axis('off')
            fig.canvas.draw()
            plt.close(fig)

    def on_key(event):
        idx = current_idx[0]
        if idx >= len(pulse_library):
            return
            
        if event.key == '1':
            labels[idx] = 1
            print(f"Template {idx+1}: Labeled as Good (1)")
            current_idx[0] += 1
            update_plot()
        elif event.key == '0':
            labels[idx] = 0
            print(f"Template {idx+1}: Labeled as Bad (0)")
            current_idx[0] += 1
            update_plot()

    fig.canvas.mpl_connect('key_press_event', on_key)
    update_plot()
    plt.show()
    
    return labels