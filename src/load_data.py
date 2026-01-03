import pandas as pd
from pathlib import Path


def load_kdd_data(data_path, names_path):
    
    with open(names_path, "r") as f:
        lines = f.readlines()

    feature_names = []
    for line in lines:
        if ":" in line:
            feature_names.append(line.split(":")[0])

    feature_names.append("label")

    
    df = pd.read_csv(
        data_path,
        names=feature_names,
        header=None,
        engine="python",
        on_bad_lines="skip"
    )

    return df
