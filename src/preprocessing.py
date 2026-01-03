import pandas as pd
from pathlib import Path
from load_data import load_kdd_data


def preprocess_kdd():
    PROJECT_ROOT = Path(__file__).resolve().parents[1]

    data_path = PROJECT_ROOT / "data" / "raw" / "kddcup_data.txt"
    names_path = PROJECT_ROOT / "data" / "raw" / "kddcup_names.txt"
    attack_path = PROJECT_ROOT / "data" / "raw" / "training_attack_types.txt"
    output_path = PROJECT_ROOT / "data" / "processed" / "kdd99_processed.csv"

    # Load raw data
    df = load_kdd_data(data_path, names_path)

    
    attack_map = {}
    with open(attack_path) as f:
        for line in f:
            line = line.strip()

            # Skip empty lines and comments
            if not line or line.startswith("#"):
                continue

            parts = line.split()
            if len(parts) != 2:
                continue

            attack, category = parts
            attack_map[attack + "."] = category

    # Map labels to attack categories
    df["attack_category"] = df["label"].map(
        lambda x: "Normal" if x == "normal." else attack_map.get(x, "Other")
    )

    
    df = df.drop(columns=["label"])

    # Remove constant columns
    nunique = df.nunique()
    constant_cols = nunique[nunique <= 1].index
    df = df.drop(columns=constant_cols)

    
    df.to_csv(output_path, index=False)
    print(f"Saved processed data to {output_path}")

    return df


if __name__ == "__main__":
    preprocess_kdd()
