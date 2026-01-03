import pandas as pd
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from train_models import get_models


def evaluate_models():
    PROJECT_ROOT = Path(__file__).resolve().parents[1]
    data_path = PROJECT_ROOT / "data" / "processed" / "kdd99_processed.csv"

    # Load processed data
    df = pd.read_csv(data_path)
    df = df.sample(
    n=200000,
    random_state=42,
)


    X = df.drop(columns=["attack_category"])
    y = df["attack_category"]

   
    categorical_cols = X.select_dtypes(include="object").columns
    numeric_cols = X.select_dtypes(exclude="object").columns

    # Preprocessing pipeline
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols),
        ]
    )

    # Train / test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    results = []

    # Train and evaluate models
    for name, model in get_models().items():
        pipeline = Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("model", model),
            ]
        )

        pipeline.fit(X_train, y_train)
        preds = pipeline.predict(X_test)

        results.append({
            "Model": name,
            "Accuracy": accuracy_score(y_test, preds),
            "Precision": precision_score(y_test, preds, average="weighted"),
            "Recall": recall_score(y_test, preds, average="weighted"),
            "F1": f1_score(y_test, preds, average="weighted")
        })

    # Save results
    results_df = pd.DataFrame(results)
    results_df.to_csv(PROJECT_ROOT / "results" / "metrics_comparison.csv", index=False)

    print(results_df)


if __name__ == "__main__":
    evaluate_models()
