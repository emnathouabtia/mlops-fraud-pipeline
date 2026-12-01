"""Détection de dérive des données avec le PSI (Population Stability Index)."""
import numpy as np
import pandas as pd

# Seuils usuels du PSI
PSI_WARNING = 0.1   # dérive modérée : à surveiller
PSI_DRIFT = 0.2     # dérive significative : réentraînement conseillé


def psi(reference, current, bins=10, eps=1e-6):
    """PSI d'une variable : compare la répartition de `current` à celle de `reference`.

    Les intervalles sont les quantiles de la référence, pour que chacun
    contienne à peu près la même part des données de référence.
    """
    reference = np.asarray(reference, dtype=float)
    current = np.asarray(current, dtype=float)

    edges = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf

    ref_share = np.histogram(reference, bins=edges)[0] / len(reference)
    cur_share = np.histogram(current, bins=edges)[0] / len(current)

    ref_share = np.clip(ref_share, eps, None)
    cur_share = np.clip(cur_share, eps, None)
    return float(np.sum((cur_share - ref_share) * np.log(cur_share / ref_share)))


def drift_report(reference: pd.DataFrame, current: pd.DataFrame, bins=10) -> pd.DataFrame:
    """PSI de chaque variable commune, trié du plus fort au plus faible."""
    rows = []
    for col in reference.columns.intersection(current.columns):
        value = psi(reference[col], current[col], bins=bins)
        status = "drift" if value >= PSI_DRIFT else "warning" if value >= PSI_WARNING else "ok"
        rows.append({"feature": col, "psi": round(value, 4), "status": status})
    return pd.DataFrame(rows).sort_values("psi", ascending=False).reset_index(drop=True)