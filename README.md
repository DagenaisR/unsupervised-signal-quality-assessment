# unsupervised-signal-quality-assessment
Unsupervised morphological library construction and self-supervised SQA for quasiperiodic signals using 1D CNN Autoencoders and Random Forests. Refer to:

 Dagenais, R., Sulkowska, J., Wang, J., Côté-Allard, U., & Mitsis, G. D. (2026, July). Unsupervised Morphological Library Construction for Scalable PPG Signal Quality Monitoring. In 2026 48th Annual International Conference of the IEEE Engineering in Medicine & Biology Society (EMBC) (pp. 1-6). IEEE.

# Project Structure
```text
unsupervised-signal-quality-assessment/
│
├── src/                # Core modular Python scripts and feature extraction logic
├── train_SQA.py        # Main training and library creation pipeline
├── run_SQA.py          # Execution script for scoring and evaluation
├── requirements.txt    # Project dependencies
└── README.md           # Project documentation
```

# Installation & Environment Setup
### 1.  Clone the repository:

```bash
git clone https://github.com/DagenaisR/unsupervised-signal-quality-assessment.git
cd unsupervised-signal-quality-assessment
```

### 2.  Create a virtual environment
```bash
python -m venv venv
# On Windows:
.\venv\Scripts\activate
# On macOS/Linux:
source venv/bin/activate
```

### 3.  Install dependencies
```bash
pip install -r requirements.txt
```
# Minimal How-to Use: Modifying Headers & Column Configuration
Both `train_SQA.py` and `run_SQA.py` allow you to configure the specific column names used to parse your raw data files. If your custom dataset uses different header names than the default BIDMC settings, you can easily modify these parameters at the top of the scripts or within your configuration files.

### 1. Training (`train_SQA.py`)
Open `train_SQA.py` and adjust the configuration variables near the top of the script to match your CSV file headers:
```python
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
```

### 2. SQA (`run_SQA.py`)
Open `run_SQA.py` and adjust the configuration variables near the top of the script to match the timestamp of the saved model and name of the file to assess:
```python
# ==========================================
# USER CONFIGURATION FOR UNSEEN EVALUATION
# ==========================================
# Specify the run timestamp corresponding to your trained model and log file
# and the file to classify
run_timestamp = "2026-12-02_16-22-18" #Load Trained Model and Library Labels
target_file = "test.csv"              #File to classify
```

# Testing Framework with BIDMC Dataset
To verify that the code runs smoothly, we suggest first running it on the BIDMC Dataset, which we tested ourselves.

#### 1.  Visit the official BIDMC webpage: https://physionet.org/content/bidmc/1.0.0/

#### 2.  Download the dataset files (recordings in .csv)

#### 3.  Configure Local Directories. Create a data directory in your project root workspace:
```bash
mkdir data
```

#### 4.  Place the downloaded BIDMC .csv file in ```data/```. We suggest only including the first 10 files to accelerate the testing phase.

#### 5.  Run train_sqa.py to parse the local BIDMC signals and generate library templates. You can modify the parameters at the top of the code.

#### 6.  Run run_sqa.py to perform the SQA. You can change which file is being assessed in the code.

# Requirements
The core dependencies required to run the pipeline are in requirements.txt




