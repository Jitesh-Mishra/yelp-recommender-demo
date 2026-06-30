"""
csv_to_parquet.py — Run this in your 3.12 env (the one with streamlit/pyarrow).
Converts the CSV lookups from precompute.py into Parquet for the final repo.
"""

import os
import pandas as pd

DEMO_DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "demo_data")

files = ["users", "businesses", "predictions", "top10_recs", "error_distribution"]

for name in files:
    csv_path = os.path.join(DEMO_DATA, name + ".csv")
    pq_path = os.path.join(DEMO_DATA, name + ".parquet")
    df = pd.read_csv(csv_path)
    df.to_parquet(pq_path, index=False)
    print("{:25s} {} rows -> {:.2f} MB".format(name, len(df), os.path.getsize(pq_path) / 1e6))
    os.remove(csv_path)

print("\nDone. CSVs removed, Parquet files in /demo_data.")