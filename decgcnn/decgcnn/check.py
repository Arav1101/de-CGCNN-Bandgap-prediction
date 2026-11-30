from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[1]

target_path = ROOT / "bandgap_test_cifs" / "id_prop_full.csv"

targets = pd.read_csv(
    target_path,
    header=None,
    names=["material_id", "target"]
)

targets["target"] = pd.to_numeric(
    targets["target"], errors="coerce"
)

valid = targets["target"].dropna()

mad = np.mean(np.abs(valid - valid.mean()))

print("Band-gap target file:", target_path)
print("Total records:", len(targets))
print("Valid targets:", len(valid))
print("Missing/non-numeric targets:", targets["target"].isna().sum())
print(f"Mean band gap: {valid.mean():.6f} eV")
print(f"MAD: {mad:.6f} eV")
print(f"Range: {valid.min():.6f} to {valid.max():.6f} eV")