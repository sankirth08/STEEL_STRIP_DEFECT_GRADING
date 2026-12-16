<<<<<<< HEAD
# SteelGuard AI

Streamlit dashboard for steel-strip defect inspection, grading, and validation analytics.

## Run on Windows

From the project root in PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
streamlit run dashboard/app.py
```

The same dashboard can be launched with `run_dashboard.bat`; it activates `.venv`
or `venv` when present. Streamlit opens the local dashboard in your browser.

Place the trained checkpoint at `models/best_model.pth`. Inspections use the
project's U-Net/ResNet34 model and preprocessing pipeline. Validation metrics and
training history are read from `reports/metrics/`.

The current `config/grading_rules.yaml` is empty, so the dashboard uses the
grading engine's illustrative defaults. Configure validated acceptance limits
before using recommendations operationally. Decision-cost outputs are scenario
units only; they are not currency or calibrated financial estimates.
=======
# STEEL_STRIP_DEFECT_GRADING
Steel_Strip_Defect_Grading
>>>>>>> 7a3b539d412eba7fc58cf0db3f7aded048eb9813
