# Credit Card Approval Prediction (`ML_Project-RF`)

A machine learning classification project using a **Random Forest Classifier** on `CreditCard.csv` to predict whether a credit card application is approved (`card`: `1` = Yes, `0` = No) based on applicant demographics, financial indicators, and credit history.

## Dataset Overview
- **Source:** `CreditCard.csv`
- **Shape:** `1,319` records and `12` columns (`11` features + `1` target column `card`), with `0` missing values across all columns
- **Target Variable:** `card` (`yes` mapped to `1`, `no` mapped to `0`)
- **Features:**
  - **Numerical (`int64` / `float64`):** `reports`, `age`, `income`, `share`, `expenditure`, `dependents`, `months`, `majorcards`, `active`
  - **Binary Categorical (mapped `yes` -> `1`, `no` -> `0`):** `owner`, `selfemp`

## Workflow & Key Steps
1. **Data Exploration & Cleaning:**
   - Inspected dataset shape (`.shape`), schema (`.info()`), summary statistics (`.describe()`), and missing values (`.isnull().sum()`).
   - Mapped binary string columns (`card`, `owner`, `selfemp`) to `1` (`yes`) and `0` (`no`).
2. **Exploratory Data Analysis (EDA) & Visualizations:**
   - Plotted target distribution (`card`) using a count plot.
   - Plotted histograms with KDE for numerical features (`age`, `income`, `share`, `expenditure`, `reports`, `dependents`, `months`, `active`) and a correlation matrix heatmap (`df[numerical_features].corr()`).
   - Inspected top influential features via `model.feature_importances_` and visualized top features against `card` using box plots, alongside count plots for `owner` and `selfemp` by approval status.
3. **Train-Test Split & Baseline Model:**
   - Split data with `train_test_split(..., test_size=0.2, random_state=42)` (`1,055` training samples and `264` test samples).
   - Trained a baseline `RandomForestClassifier(n_estimators=50, random_state=42)` and evaluated accuracy, confusion matrix, classification report, and F1-score.
4. **Hyperparameter Tuning & Model Saving:**
   - Tuned `n_estimators` over `range(50, 500, 50)` using `ParameterGrid` (`random_state=1502`), optimizing for F1-score on the test split.
   - Saved the final model to `credit_card_prj.sav` using `joblib`.

## Results & Model Performance

### Hold-Out Test Set (`test_size = 0.2`, 264 samples)
- **Test Accuracy:** **97.73%** (`0.9772727272727273`)
- **F1-Score:** **0.9849** (`0.9849246231155779`)

#### Confusion Matrix
| Actual \ Predicted | Rejected (`0`) | Approved (`1`) |
| :--- | :---: | :---: |
| **Rejected (`0`)** | `62` (True Negative) | `0` (False Positive) |
| **Approved (`1`)** | `6` (False Negative) | `196` (True Positive) |

#### Classification Report
| Class | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| **Rejected (`0`)** | `0.91` | `1.00` | `0.95` | `62` |
| **Approved (`1`)** | `1.00` | `0.97` | `0.98` | `202` |
| **Accuracy** | | | `0.98` | `264` |
| **Macro Avg** | `0.96` | `0.99` | `0.97` | `264` |
| **Weighted Avg** | `0.98` | `0.98` | `0.98` | `264` |

### Parameter Tuning (`n_estimators` Grid)
- **Tested Values:** `50` to `450` in steps of `50` (`range(50, 500, 50)`)
- **Best Parameters:** `{'n_estimators': 50}`
- **Best F1-Score:** **0.9849** (`0.9849246231155779`)

## Tech Stack
- **Language:** Python 3
- **Libraries:** `pandas`, `numpy`, `matplotlib`, `seaborn`, `scikit-learn`, `joblib`
