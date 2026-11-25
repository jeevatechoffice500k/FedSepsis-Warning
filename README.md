# Federated Sepsis Warning and Tiered Inference (PhD project)

Research plan: `docs/Revised PhD Research Plan Federated Sepsis Warning and Tiered Inference.docx`

## Folders

| Folder | Purpose |
|---|---|
| `data/raw` | Downloaded datasets (CinC 2019, later MIMIC-IV / eICU). Not shared. |
| `data/processed` | Cleaned, windowed data per hospital client |
| `src/data` | Loading, cleaning, leakage-safe splits |
| `src/models` | BiLSTM / light Transformer |
| `src/federated` | Flower server and clients, FedAvg / FedProx, differential privacy |
| `src/calibration` | Federated conformal calibration |
| `src/tiered` | J2: quantized bedside model, cloud endpoint, deferral policy |
| `src/eval` | Metrics: alarms per patient-day, hours of early warning, subgroups |
| `configs` | Experiment settings (YAML) |
| `experiments` | Run outputs, checkpoints, logs |
| `results` | Final tables and figures for papers |
| `notebooks` | Exploration |
| `scripts` | Helper scripts |

## Environment

Python 3.11 virtual environment in `.venv` with PyTorch 2.14 (CUDA 12.6) on the RTX 3050.

Activate (PowerShell):

```powershell
.\.venv\Scripts\Activate.ps1
```

Check that everything works (GPU, libraries, a tiny differentially private BiLSTM step):

```powershell
python scripts\check_env.py
```

Rebuild from scratch:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Keep the pip cache on D (C: has little space): `$env:PIP_CACHE_DIR = 'D:\trail3\pip-cache'`

## Data pipeline (CinC 2019)

```powershell
python scripts\download_cinc2019.py      # ~40k files, ~320 MB, resumable (~40 min)
python scripts\prepare_cinc2019.py       # ~2.5 min -> data/processed/cinc2019/
```

Outputs in `data/processed/cinc2019/`:
- `windows_ready.parquet`: one row per patient-hour, 109 cleaned and normalised features, split, targets
- `patients.csv`: one row per patient with hospital, split, sepsis flag and onset hour
- `normaliser.json`: per-hospital mean/std fitted on training patients only
- `summary.csv`: patient and sepsis counts per hospital and split

Use `src.data.dataset.SepsisWindows` to load 48-hour windows for a hospital and split.

Leakage safeguards: patient-level splits per hospital (60/20/20 train/calibration/test,
stratified by sepsis), causal forward fill only, fixed clipping ranges, train-only
normalisation, and a target defined from onset time (onset within the next 6 h).

## Data notes

- PhysioNet/CinC 2019 (ODbL licence): training_setA = hospital A, training_setB = hospital B.
- MIMIC-IV / eICU: apply for credentialing now. Follow the data use agreement; never send this data to public cloud endpoints.
