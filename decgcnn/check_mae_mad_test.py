
import pandas as pd
import numpy as np

path = "datasets/test_decgcnn_band_gap.csv"

df = pd.read_csv(
    path,
    header=None,
    names=["ID", "target", "prediction"]
)

df["target"] = pd.to_numeric(df["target"], errors="coerce")
df["prediction"] = pd.to_numeric(df["prediction"], errors="coerce")
df = df.dropna(subset=["target", "prediction"])

errors = np.abs(df["target"] - df["prediction"])
mae = errors.mean()
mad = np.abs(df["target"] - df["target"].mean()).mean()

print("Number of test samples:", len(df))
print("MAE:", mae)
print("MAD:", mad)
print("MAE/MAD ratio:", mae / mad if mad != 0 else float("nan"))
print("\nFirst five rows:")
print(df.head().to_string(index=False))
