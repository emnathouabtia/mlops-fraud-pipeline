"""Compare un nouveau lot de transactions aux données d'entraînement et signale la dérive.

Exemples :
    python src/03_drift_check.py                       # référence = train, lot courant = test
    python src/03_drift_check.py --simulate-shift 2    # simule des montants 2 fois plus élevés
    python src/03_drift_check.py --current data/new_batch.csv

Code de sortie 1 si au moins une variable dérive : un orchestrateur (CI, Airflow)
peut s'en servir pour déclencher un réentraînement.
"""
import argparse
import json
import sys
from pathlib import Path

import mlflow
import pandas as pd
from sklearn.model_selection import train_test_split

from drift import PSI_DRIFT, drift_report

parser = argparse.ArgumentParser()
parser.add_argument("--current", help="CSV du nouveau lot (par défaut : le jeu de test)")
parser.add_argument("--simulate-shift", type=float, default=None,
                    help="multiplie Amount du lot courant pour simuler une dérive")
args = parser.parse_args()

df = pd.read_csv("data/creditcard.csv")
X = df.drop(columns=["Class"])
# Même découpage que 02_train_mlflow.py : la référence = les données d'entraînement
X_train, X_test = train_test_split(X, test_size=0.2, stratify=df["Class"], random_state=42)

current = pd.read_csv(args.current).drop(columns=["Class"], errors="ignore") if args.current else X_test.copy()
if args.simulate_shift:
    current["Amount"] = current["Amount"] * args.simulate_shift

report = drift_report(X_train, current)
drifted = report[report["psi"] >= PSI_DRIFT]

print(report.head(10).to_string(index=False))
print(f"\nVariables en dérive (PSI >= {PSI_DRIFT}) : {len(drifted)}")

Path("results").mkdir(exist_ok=True)
report_path = Path("results/drift_report.json")
report_path.write_text(json.dumps(report.to_dict(orient="records"), indent=2))

mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("drift-monitoring")
with mlflow.start_run(run_name="drift_check"):
    mlflow.log_param("current_rows", len(current))
    mlflow.log_param("simulated_shift", args.simulate_shift)
    mlflow.log_metric("max_psi", float(report["psi"].max()))
    mlflow.log_metric("drifted_features", len(drifted))
    mlflow.log_artifact(str(report_path))

sys.exit(1 if len(drifted) else 0)