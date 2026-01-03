# Intrusion Detection using KDD Cup 99 Dataset

## Project Overview
This project implements a complete **machine learning pipeline for network intrusion detection** using the **KDD Cup 1999** dataset. The objective is to classify network traffic into **normal activity** or various **attack categories** by comparing the effectiveness of multiple machine learning models.

The project emphasizes:
- Real-world data preprocessing
- Handling mixed categorical and numerical features
- Model comparison under severe class imbalance
- Reproducible and modular ML workflows

---

## Dataset Description
The **KDD Cup 99** dataset contains simulated network traffic records labeled as either **normal** or one of several attack types.

### Target Classes
Raw attack labels are mapped into standardized categories:
- **Normal**
- **DoS** (Denial of Service)
- **Probe**
- **R2L** (Remote to Local)
- **U2R** (User to Root)

The dataset is **highly imbalanced**, with very few samples for R2L and U2R attacks.

### Raw Data Files
The following raw files are required and should be placed in `data/raw/`:

- **`kddcup_data.txt`**  
  Contains the full network traffic records. Each row represents a network connection described by 41 features and a corresponding attack label.

- **`kddcup_names.txt`**  
  Defines the feature names, data types, and target label structure used to parse `kddcup_data.txt`.

- **`training_attack_types.txt`**  
  Maps individual attack names to broader attack categories such as DoS, Probe, R2L, and U2R.

These files can be downloaded from the official KDD Cup 1999 repository:
https://kdd.ics.uci.edu/databases/kddcup99/kddcup99.html

NOTE: The processed csv file has not been included in this repository as well due to large file size.

---

## Methodology

### Data Preprocessing
- Parsed feature definitions from `kddcup_names.txt`
- Handled malformed rows in raw data files
- Mapped raw attack labels into standardized attack categories
- Removed constant and redundant features
- Exported a clean, processed dataset

### Feature Engineering
- Numerical features scaled using `StandardScaler`
- Categorical features encoded using `OneHotEncoder`
- Transformations combined using `ColumnTransformer`
- All preprocessing wrapped in sklearn `Pipeline` objects to prevent data leakage

### Models Evaluated
The following models were trained and evaluated:

- Logistic Regression  
- Naive Bayes  
- Decision Tree (ID3)  
- Random Forest  
- Support Vector Machine (RBF kernel)

Due to dataset size and memory constraints, models were trained on a **random subsample of 200,000 records**, while preserving class distribution during train-test splitting.

---

## Evaluation Metrics
Models were evaluated using:
- Accuracy
- Precision (weighted)
- Recall (weighted)
- F1-score (weighted)

Both **aggregate metrics** and **class-level reports** were analyzed to highlight the impact of class imbalance.

---

## Results Summary

| Model               | Accuracy | Precision | Recall  | F1      |
|---------------------|----------|-----------|---------|---------|
| Logistic Regression | 0.99928  | 0.99917   | 0.99928 | 0.99921 |
| Naive Bayes         | 0.7519   | 0.99023   | 0.7519  | 0.84918 |
| Decision Trees      | 0.99968  | 0.99964   | 0.99983 | 0.9998  |
| Random Forest       | 0.99983  | 0.9998    | 0.99983 | 0.9998  |
| SVM                 | 0.9995   | 0.99947   | 0.9995  | 0.99944 |

### Key Observations
- Tree-based models perform exceptionally well on this dataset
- Naive Bayes underperforms due to strong independence assumptions
- Logistic Regression achieves high overall accuracy but struggles with rare attack classes
- High accuracy is consistent with known properties of the KDD Cup 99 dataset

---

##  Limitations
- Severe class imbalance affects minority attack detection (R2L, U2R)
- High performance is partly due to duplicated and easily separable patterns in the dataset
- RBF SVM is computationally expensive and was evaluated on a subset

---


