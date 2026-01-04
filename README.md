# Real-Time Violence Detection

**Status: Work in Progress**

This repository contains an ongoing research project focused on **real-time violence detection** using deep learning.  
At the current stage, **only the notebook-based experiments and prototyping are complete**. The script-based pipeline and deployment components are still under development.

---

## Project Overview

The objective of this project is to explore and develop a real-time violence detection system using:
- RGB-based visual features
- Motion-based features
- Feature fusion techniques

The current work emphasizes experimentation and analysis rather than production readiness.

---

## Current Progress

### Completed
- Data exploration and preprocessing
- RGB-based model experimentation
- Motion-based model experimentation
- Feature fusion experiments
- Preliminary evaluation and analysis

### In Progress / Planned
- Refactoring notebook code into reusable Python modules
- Training and evaluation scripts
- Dataset and transform standardization
- Fusion pipeline finalization
- ONNX export for real-time inference
- Real-time deployment pipeline
- Documentation cleanup

---

## Dataset

**The dataset is NOT included in this repository.**

This project uses the **RWF-2000** violence detection dataset.

**Download:**  
https://www.kaggle.com/datasets/vulamnguyen/rwf2000

**Reference paper:**  
https://arxiv.org/abs/1911.05913

After downloading:
- Create a `data` folder in the project root
- Extract the dataset into the `data` folder
- Ensure the dataset is available locally before running the project

Please comply with the dataset’s license and usage terms.

---
## Clone Repository

Clone the project using SSH:

```bash
git clone git@github.com:ejaj/real-time-violence-detection.git
cd real-time-violence-detection
```

---
## Environment Setup

### Ubuntu / Linux

```bash
python3 -m venv venv
source venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Windows (PowerShell)

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Windows (CMD)

```bat
python -m venv venv
venv\Scripts\activate.bat
python -m pip install --upgrade pip
pip install -r requirements.txt
```

---

## Notes

- This is an active research project
- The dataset must be downloaded manually and stored locally
- APIs and pipelines are subject to change
- The repository is not production-ready

---

## License

This project is intended for research and educational purposes only.  
Please verify dataset licenses before any commercial use.