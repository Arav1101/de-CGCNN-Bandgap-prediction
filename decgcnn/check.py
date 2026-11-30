from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path(r"P:\PROJECTS (VIT)\PROJECT\learning_hybridizing_descriptors_upload")
target_path = ROOT / "bandgap_test_cifs" / "id_prop_full.csv"

targets = pd.read_csv(
    target_path,
    header=None,
    names=["material_id", "target"]
)

targets["target"] = pd.to_numeric(targets["target"], errors="coerce")
y = targets["target"].dropna().to_numpy()

mad = np.mean(np.abs(y - np.mean(y)))

print("\n--- BAND GAP TARGET CHECK ---")
print("File:", target_path)
print("Total records:", len(targets))
print("Valid targets:", len(y))
print("Missing targets:", targets["target"].isna().sum())
print(f"Mean band gap: {np.mean(y):.6f} eV")
print(f"MAD: {mad:.6f} eV")
print(f"Range: {np.min(y):.6f} to {np.max(y):.6f} eV")
