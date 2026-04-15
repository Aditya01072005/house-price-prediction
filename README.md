# House Price Prediction

A beginner-friendly machine learning project that predicts median house prices using the **Boston Housing dataset** and a **Linear Regression** model.

---

## Objective

Predict the median value of owner-occupied homes (`MEDV`) based on 13 numeric features such as crime rate, number of rooms, property tax rate, and more.

---

## Dataset

**File:** `dataset/HousingData.csv`  
**Source:** Boston Housing Dataset  
**Rows:** 506  &nbsp;|&nbsp; **Columns:** 14

| Column  | Description |
|---------|-------------|
| CRIM    | Per capita crime rate by town |
| ZN      | Proportion of residential land zoned for large lots |
| INDUS   | Proportion of non-retail business acres per town |
| CHAS    | Charles River dummy variable (1 if tract bounds river, else 0) |
| NOX     | Nitric oxide concentration |
| RM      | Average number of rooms per dwelling |
| AGE     | Proportion of owner-occupied units built before 1940 |
| DIS     | Weighted distances to employment centres |
| RAD     | Index of accessibility to radial highways |
| TAX     | Full-value property tax rate per $10,000 |
| PTRATIO | Pupil-teacher ratio by town |
| B       | Proportion of residents of African American descent |
| LSTAT   | % lower status of the population |
| **MEDV**| **Target — Median value of homes in $1000s** |

> The dataset contains missing values (`NA`) across several columns, handled via median imputation.

---

## Folder Architecture

```
House Price Prediction/
│
├── dataset/
│   └── HousingData.csv          # Raw dataset with NA values
│
├── src/
│   └── house_price_prediction.py  # Main script (load → preprocess → train → evaluate → plot)
│
├── predicted_vs_actual.png      # Output plot generated after running the script
├── requirements.txt             # Python dependencies
└── README.md                    # Project documentation
```

---

## Pipeline Overview

```
Load CSV  →  Explore distributions  →  Median imputation (missing values)
    →  Train/Test split (80/20)  →  StandardScaler normalization
        →  Linear Regression  →  MSE / RMSE / R² evaluation  →  Plot
```

---

## Setup & Installation

### Prerequisites
- Python 3.8 or higher
- pip

### 1. Clone or download the project

```bash
git clone <your-repo-url>
cd "House Price Prediction"
```

### 2. (Optional) Create a virtual environment

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

**`requirements.txt` contains:**
```
pandas
matplotlib
scikit-learn
```

---

## How to Run

Run the script from the **project root** (not inside `src/`):

```bash
python src/house_price_prediction.py
```

---

## Expected Output

**Console:**
```
Shape: (506, 14)

Missing values:
 CRIM       20
 ZN         20
 INDUS      20
 ...

Distribution summary:
        CRIM         ZN      INDUS  ...

MSE : 24.29
RMSE: 4.93
R²  : 0.6687
```

**Plot:** A scatter plot (`predicted_vs_actual.png`) comparing actual vs predicted house prices with a red dashed perfect-fit line, saved in the project root.

---

## Key Implementation Details

| Step | Detail |
|------|--------|
| Missing values | Filled with column-wise **median** |
| Train/Test split | 80% train, 20% test (`random_state=42`) |
| Normalization | `StandardScaler` — fit on train, transform both sets |
| Model | `LinearRegression` (scikit-learn) |
| Metrics | MSE, RMSE, R² score |
| Output plot | Saved as `predicted_vs_actual.png` |

---

## Dependencies

| Library | Purpose |
|---------|---------|
| `pandas` | Data loading and preprocessing |
| `scikit-learn` | Model training, scaling, and evaluation |
| `matplotlib` | Visualization |
