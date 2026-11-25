"""Build the processed CinC 2019 dataset.

Steps: load raw .psv -> patient table and onset hours -> patient-level splits per
hospital -> causal cleaning -> targets -> per-hospital normalisation fitted on train
patients only -> save parquet files and a summary.

Usage:  python scripts/prepare_cinc2019.py [--config configs/data_cinc2019.yaml]
"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.cinc2019 import FEATURES, NORMALISE, clean, load_raw, patient_table  # noqa: E402
from src.data.splits import apply_normaliser, fit_normaliser, make_splits, make_targets  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs" / "data_cinc2019.yaml"))
    cfg = yaml.safe_load(open(ap.parse_args().config))
    raw_dir, out_dir = ROOT / cfg["raw_dir"], ROOT / cfg["out_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Loading raw files ...", flush=True)
    raw = load_raw(raw_dir)
    raw.to_parquet(out_dir / "raw_long.parquet", index=False)

    pt = patient_table(raw)
    pt["split"] = make_splits(pt, tuple(cfg["split_fractions"]), cfg["seed"])
    pt.to_csv(out_dir / "patients.csv")

    print("Cleaning (causal forward fill, masks, time since measured) ...", flush=True)
    df = clean(raw)
    df = pd.concat([df, make_targets(df, pt, cfg["horizon_h"])], axis=1)
    df["split"] = df["patient_id"].map(pt["split"])

    print("Normalising per hospital with train-only statistics ...", flush=True)
    parts, norm = [], {}
    for hosp, g in df.groupby("hospital"):
        stats = fit_normaliser(g[g["split"] == "train"], NORMALISE)
        norm[hosp] = stats.to_dict(orient="index")
        parts.append(apply_normaliser(g, stats))
    df = pd.concat(parts).sort_values(["patient_id", "hour"]).reset_index(drop=True)

    meta = ["patient_id", "hospital", "split", "hour", "SepsisLabel",
            "target", "pre_onset", "hours_to_onset"]
    df = df[meta + FEATURES]
    df[FEATURES] = df[FEATURES].astype("float32")
    df.to_parquet(out_dir / "windows_ready.parquet", index=False)
    json.dump(norm, open(out_dir / "normaliser.json", "w"), indent=1)

    # ---- summary -------------------------------------------------------------
    summ = (pt.groupby(["hospital", "split"])
              .agg(patients=("sepsis", "size"), septic=("sepsis", "sum"),
                   septic_on_arrival=("septic_on_arrival", "sum"), hours=("n_hours", "sum"))
              .assign(sepsis_rate=lambda d: (d.septic / d.patients).round(4)))
    print(summ.to_string())
    hrs = df.groupby("hospital").agg(hours=("hour", "size"),
                                     target_pos=("target", "sum"),
                                     label_pos=("SepsisLabel", "sum"))
    print(hrs.to_string())
    print(f"features: {len(FEATURES)}  | saved to {out_dir}")
    summ.to_csv(out_dir / "summary.csv")

    # ---- leakage checks --------------------------------------------------------
    assert df.groupby("patient_id")["split"].nunique().max() == 1, "patient in two splits"
    assert df[FEATURES].isna().sum().sum() == 0, "NaNs left after cleaning"
    print("Leakage checks passed: patient-level splits, no NaNs.")


if __name__ == "__main__":
    main()
