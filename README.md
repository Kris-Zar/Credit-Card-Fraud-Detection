# 💳 Credit Card Fraud Detection

A machine learning project that detects fraudulent credit card transactions using a **Random Forest Classifier**. Built to handle the real-world challenge of highly imbalanced financial data, with a comprehensive evaluation suite beyond simple accuracy.

---

## 📌 Repository Description

> Detects fraudulent credit card transactions using a Random Forest Classifier — featuring class imbalance analysis, correlation heatmap, and a full evaluation suite including Precision, Recall, F1-Score, MCC, Average Precision, a precision–recall curve, and a Confusion Matrix.

---

## 📁 Project Structure

```
credit-card-fraud-detection/
│
├── Credit Card Fraud Detection.ipynb   # Main Jupyter Notebook
├── creditcard.csv                    # Download separately (not tracked)
├── tests/                           # Synthetic notebook regression tests
└── README.md                           # Project documentation
```

---

## 📊 Dataset

The dataset (`creditcard.csv`) contains anonymized credit card transactions labeled as fraudulent or legitimate.

| Feature | Description |
|---|---|
| `Time` | Seconds elapsed since the first recorded transaction |
| `V1` – `V28` | PCA-transformed features (anonymized for confidentiality) |
| `Amount` | Transaction amount in currency units |
| `Class` | **Target variable** — `1` = Fraud, `0` = Normal |

> ⚠️ **Class Imbalance:** Fraudulent transactions make up a very small fraction of all records. The notebook computes the outlier fraction (`len(fraud) / len(valid)`) to quantify this imbalance.

### ⬇️ Download the Dataset

The dataset is not included in this repository. Download it from the link below and place it in the project root directory:

**[📥 Download creditcard.csv](https://media.geeksforgeeks.org/wp-content/uploads/20240904104950/creditcard.csv)**

Or via the terminal:

```bash
wget -O creditcard.csv "https://media.geeksforgeeks.org/wp-content/uploads/20240904104950/creditcard.csv"
```

---

## ⚙️ Workflow

### 1. Data Loading & Exploration
- Dataset loaded using `pandas`; validates the expected 31 numeric columns and binary labels before analysis (extra columns are not used as features)
- `.head()` and `.describe()` used for initial inspection

### 2. Class Distribution Analysis
- Fraud vs. valid transaction counts printed explicitly
- Outlier fraction (fraud ratio) computed
- Amount statistics compared separately for fraud and valid transactions

### 3. Correlation Analysis
- Full feature correlation matrix computed
- Visualized as a heatmap using `seaborn` (12×9 figure)

### 4. Feature & Target Separation
- Features `X`: all columns except `Class`
- Target `Y`: the `Class` column
- Data converted to NumPy arrays for model compatibility

### 5. Train-Test Split
- 80% training / 20% testing
- `random_state=42` with `stratify=yData` to preserve the rare fraud-class proportion; checks that both classes appear in both partitions

### 6. Model Training
- **Algorithm:** `RandomForestClassifier(random_state=42)` (other hyperparameters use library defaults)
- Trained directly on the raw split without scaling

### 7. Evaluation
A comprehensive set of metrics is reported. Undefined precision, recall or F1 is represented as zero, and the confusion matrix always uses labels `[0, 1]` (Normal, Fraud). The fixed seeds make repeat runs comparable within the same library environment.

| Metric | Why It Matters for Fraud Detection |
|---|---|
| **Accuracy** | Overall correctness (misleading on imbalanced data) |
| **Precision** | Of predicted frauds, how many are real? |
| **Recall** | Of actual frauds, how many were caught? |
| **F1-Score** | Harmonic mean of Precision and Recall |
| **MCC** | A useful correlation-based metric incorporating all four confusion-matrix outcomes |
| **Average Precision (AP)** | Summarizes precision–recall ranking quality across thresholds; compare against holdout fraud prevalence |
| **Precision–Recall Curve** | Shows the trade-off between finding more fraud and generating more false alerts |
| **Confusion Matrix** | Visual breakdown of TP, FP, TN, FN |

---

## 🧰 Tech Stack

| Library | Purpose |
|---|---|
| `pandas` | Data loading and manipulation |
| `numpy` | Array operations |
| `matplotlib` | Plotting and grid layouts |
| `seaborn` | Heatmaps (correlation + confusion matrix) |
| `scikit-learn` | Train-test split, model, and all evaluation metrics |

---

## 🚀 Getting Started

### Prerequisites

```bash
python -m pip install notebook pandas numpy matplotlib seaborn scikit-learn
```

### Run the Notebook

```bash
jupyter notebook "Credit Card Fraud Detection.ipynb"
```

Run from the repository root with `creditcard.csv` in the notebook working directory. The loading cell uses a relative path and explains how to obtain the dataset if it is missing.

---

## Run the regression tests

After installing the notebook dependencies, run:

```bash
python -m unittest discover -s tests -v
```

The tests execute the actual notebook cells against temporary synthetic transactions using a headless plot backend. They cover rare-class splitting, positive-class scores and metrics, and clear failures for missing or invalid input. No real transaction data or external download is needed.

---

## 📈 Results

Earlier data exploration recorded 284,807 records: 492 fraudulent and 284,315 legitimate (about 0.173% fraud). Predicting every record as legitimate would get about 99.83% accuracy on that full dataset, so accuracy alone is not informative.

The notebook defines test accuracy, precision, recall, F1, MCC, average precision and confusion-matrix and precision–recall plots. AP and the curve use the forest's positive-class scores rather than its hard labels; the no-skill reference is the actual holdout fraud fraction. AP is a ranking metric, not calibrated fraud probability. These cells have no saved numerical results; run them before claiming any model performance. The notebook is an educational experiment, distinct from the [interactive FraudLens Streamlit prototype](https://github.com/Kris-Zar/FraudLens).

---

## 🔮 Possible Improvements

- Handle class imbalance using **SMOTE**, **undersampling**, or `class_weight='balanced'`
- Tune `RandomForestClassifier` hyperparameters with `GridSearchCV`
- Compare with other algorithms: XGBoost, Isolation Forest, Logistic Regression
- Add **ROC-AUC** alongside precision–recall analysis; choose operational thresholds using validation data, not the final holdout
- Use **cross-validation** for more robust evaluation
- Compare scaling within a training-only preprocessing pipeline for scale-sensitive alternatives such as Logistic Regression (the Random Forest does not require it)

---

## Scope

This is a learning project, not a production fraud-detection system. The dataset is supplied separately; check its terms before redistributing it.
