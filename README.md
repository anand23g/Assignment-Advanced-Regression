# Surprise Housing Australia: Ridge & Lasso Regression

## Project Overview
Surprise Housing (a US-based housing company) wants to enter the Australian market.  
The company uses data analytics to purchase houses below their actual value and sell them at a higher price.

In this project, we build **regularised regression models (Ridge and Lasso)** to predict house prices based on multiple independent variables. The model helps the business understand which features strongly influence house pricing and supports better investment decisions.

---

## Business Goal
The objective is to model house prices using available independent variables so that management can:
1. Understand how house prices vary based on property characteristics.
2. Identify key drivers of price (significant variables).
3. Predict house price for prospective properties and decide whether to invest.

---

## Dataset Details
The dataset contains housing sale records and includes:
- Numerical features (e.g., `LotArea`, `GrLivArea`, `TotalBsmtSF`, etc.)
- Categorical features (e.g., `Neighborhood`, `GarageType`, `HouseStyle`, etc.)
- Target column: **SalePrice**

---

## Tools and Libraries Used
- Python
- Pandas, NumPy
- Matplotlib, Seaborn
- Scikit-learn (Ridge, Lasso, GridSearchCV, StandardScaler)

---

## Workflow / Methodology

### 1. Data Understanding and Quality Checks
- Checked dataset shape, datatypes, and summary statistics.
- Performed missing value analysis.
- Dropped columns with very high missing percentage (>40%).
- Imputed missing values:
  - Numerical columns → Median
  - Categorical columns → Mode
- Removed duplicate rows (if any).

### 2. Exploratory Data Analysis (EDA)
- Analysed target variable distribution (`SalePrice`).
- Correlation heatmap for numeric variables.
- Visualised top correlated features with `SalePrice`.

### 3. Feature Engineering
- Created a new feature:
  - `TotalArea = GrLivArea + TotalBsmtSF + GarageArea`
  - This metric helps capture overall property size impact on price.

### 4. Dummy Variable Creation
- Converted categorical variables into dummy variables using:
  - `pd.get_dummies(drop_first=True)`
- This ensures the dataset is fully numeric and avoids multicollinearity.

### 5. Train-Test Split and Scaling
- Split data into:
  - 70% Training
  - 30% Testing
- Standardised features using `StandardScaler` since Ridge and Lasso depend on regularisation penalties.

### 6. Ridge Regression
- Used `GridSearchCV` to tune alpha (`lambda`) over a wide search space (`logspace`).
- Evaluated model using:
  - RMSE
  - R² Score
- Extracted most important predictors using ridge coefficients.

### 7. Lasso Regression
- Tuned alpha using `GridSearchCV`.
- Evaluated model using:
  - RMSE
  - R² Score
- Extracted key predictors using non-zero coefficients (feature selection).

### 8. Model Comparison
- Compared Ridge and Lasso performance using test RMSE and R².
- Identified which regularised model performs better.

---

## Key Outputs
This notebook provides:
- Optimal alpha (`lambda`) values for Ridge and Lasso regression.
- Model evaluation metrics: RMSE and R².
- Top important predictor variables.
- Business insight on which features drive house prices.

---

## Files in this Repository
- `AdvanceLinearRegression.ipynb` → Main notebook with full solution
- `train.csv` → Dataset (if shared)
- `README.md` → Project documentation
- `SubjectiveAssignment.pdf` → Subjective Assignment Q & A

---

## How to Run the Notebook
1. Clone the repository:
   ```bash
   git clone <repo-url>
   cd <repo-folder>
   ```

2. Install dependencies:
   ```bash
   pip install numpy pandas matplotlib seaborn scikit-learn
   ```

3. Run the notebook:
   ```bash
   jupyter notebook
   ```

4. Open:
   `AdvanceLinearRegression.ipynb`

---

## Conclusion
This project successfully builds Ridge and Lasso regression models to predict housing prices and identifies significant features affecting price. The final model can be used by Surprise Housing management to support investment decisions and understand key pricing drivers in the Australian housing market.
