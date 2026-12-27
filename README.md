# DeepAR Sales Forecasting

This application trains a DeepAR model to forecast 28 days of unit sales for 3,049 products at three Texas stores, then scores it against a seasonal naive baseline.

## Requirements

### Hardware

| Item | Requirement |
|---|---|
| RAM | 16 GB minimum, 32 GB recommended |
| GPU | NVIDIA GPU recommended. It will run on a CPU, only much slower |
| Disk space | 10 GB free |

The model was trained on an NVIDIA RTX 3080 Ti (12 GB VRAM) with 32 GB of RAM.

### Software

| Item | Requirement |
|---|---|
| Operating system | Ubuntu 24.04, macOS, or Windows with WSL (Windows Subsystem for Linux) |
| Python | 3.12 |
| Git | Any recent version |
| Python packages | Listed in `requirements.txt` and installed by `setup.sh` |

The processed dataset is included in `data/`. Thus, no data needs to be downloaded.

## Running the Application

### 1. Install Python 3.12

On Windows, run every command inside of WSL.

```bash
# Ubuntu or WSL
sudo apt update && sudo apt install python3.12 python3.12-venv

# macOS
brew install python@3.12
```

### 2. Clone and set up the project

```bash
# navigate to a directory of your choice
git clone https://gitlab.com/wgu-gitlab-environment/student-repos/sdaril2/d683-advanced-ai-and-ml.git
./setup.sh
source .venv/bin/activate
```

### 3. View the saved scores

```bash
python main.py score view
```

### 4. Train a model

```bash
python main.py train my_model full --weather observed --rnn-layers 2 --seed 42 --max-epochs 20
```

This will take roughly 15 minutes on the GPU listed above. The forecast is saved to the `outputs/` folder.

For a quick test, train on 10% of the products instead. However, a sample forecast cannot be scored, so delete it before the next step.

```bash
python main.py train quick_test sample --max-epochs 1 --batches-per-epoch 10
rm outputs/forecasts_deepar_no_weather_quick_test_CV3.parquet
```

### 5. Score the new model

```bash
python main.py score run
```

The new scores are added to `data/scores.csv`. A lower WRMSSE (weighted root mean squared scaled error) is better.

### Every option

```bash
python main.py train --help
python main.py score --help
```

```mermaid
gantt
    title Building Timeline, Dec 20 to 27
    dateFormat YYYY-MM-DD HH:mm
    axisFormat %b %d
    tickInterval 1day
    section B1
        Preprocessing finished :done, 2026-12-20 16:02, 2026-12-20 17:16
    section B4
        Baseline and metrics :done, 2026-12-20 17:21, 2026-12-20 19:01
    section B2
        dataset.py, train.py, smoke test :done, 2026-12-20 19:21, 2026-12-20 22:38
    section B3
        First full runs and scoring :done, 2026-12-21 19:53, 2026-12-21 21:14
    section Rebuild
        Data rebuild, overflow fix :done, 2026-12-21 23:38, 2026-12-22 01:53
    section B5
        CV1 to CV3, fc7 weather :done, 2026-12-22 20:03, 2026-12-22 22:57
    section Docs
        README and commit history :done, 2026-12-22 23:16, 2026-12-22 23:22
    section B6
        Logging, weather variants, new seed :done, 2026-12-23 19:12, 2026-12-23 23:03
        Hidden size and RNN layer tuning :done, 2026-12-24 20:10, 2026-12-24 21:24
        Final tuning on all inputs :done, 2026-12-25 08:44, 2026-12-25 10:15
    section Dashboard
        Streamlit trial, dropped :done, 2026-12-24 22:04, 2026-12-24 22:13
    section Submission
        main.py, renames, help text :done, 2026-12-27 11:38, 2026-12-27 15:27
    section C1 and C2
        README requirements and instructions :done, 2026-12-27 17:15, 2026-12-27 17:25
```