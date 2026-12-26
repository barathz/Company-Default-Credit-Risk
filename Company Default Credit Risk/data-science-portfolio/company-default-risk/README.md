# Company Default Credit Risk Prediction

Predicting which companies are likely to default next year, using logistic regression, tree ensembles and gradient descent models.

## Problem
About one in fifteen companies (6.9%) defaults, defined here as having net worth of zero or less next year. The goal is to find what drives default and help a lender decide which companies to review first.

![Default status](images/default_status.png)

## Data
3,541 companies with 52 columns (balance sheet, income, profitability, liquidity, turnover and share data). No duplicate rows, but 18,533 values are missing.

File: [`data/Company data.csv`](data/Company%20data.csv)

| Column | Description |
|---|---|
| `Num` | Company number |
| `Networth Next Year` | Net worth next year, used only to create the target |
| `Total assets`, `Net worth`, `Total capital`, `Reserves and funds`, `Shareholders funds`, `Capital employed`, `Cumulative retained profits` | Size and capital |
| `Total income`, `Sales`, `Income from financial services`, `Other income`, `Change in stock`, `Total expenses` | Income and expenses |
| `Profit after tax`, `PBDITA`, `PBT`, `Cash profit` | Profit measures |
| `PBDITA`, `PBT`, `PAT` and `Cash profit` as % of total income, `PAT as % of net worth` | Profitability ratios |
| `Borrowings`, `Deposits (accepted by commercial banks)`, `Current liabilities & provisions`, `Deferred tax liability`, `Contingent liabilities`, `Total liabilities` | Liabilities |
| `TOL/TNW`, `Total term liabilities / tangible net worth`, `Contingent liabilities / Net worth (%)`, `Debt to equity ratio (times)` | Leverage ratios |
| `Net fixed assets`, `Investments`, `Current assets`, `Net working capital` | Asset breakdown |
| `Quick ratio`, `Current ratio`, `Cash to current liabilities` (times), `Cash to average cost of sales per day` | Liquidity ratios |
| `Creditors`, `Debtors`, `Finished goods`, `WIP` and `Raw material` turnover | Turnover ratios |
| `Shares outstanding`, `Equity face value`, `EPS`, `Adjusted EPS`, `PE on BSE` | Share data |

## Approach
1. Exploratory data analysis, and a baseline logistic regression with KNN imputation, SMOTE and recursive feature elimination
2. Leakage check on the baseline, then ratios to total assets and a count of missing fields as new features
3. Advanced models: SVM, decision tree, Random Forest, Extra Trees, XGBoost and LightGBM
4. Gradient descent, momentum and Adam written from scratch for logistic regression and a neural network
5. Randomised search tuning, calibration of the final model and a 70/30 train-test split throughout

PR-AUC in cross-validation was the main metric for choosing the model, because defaults are rare. Cut-offs were set to favour recall, to miss fewer defaults.

## Results (test set)
| Model | Accuracy | Recall | Precision | F1 | PR-AUC |
|---|---|---|---|---|---|
| Baseline logistic regression (SMOTE) | 0.811 | 0.853 | 0.233 | 0.366 | 0.336 |
| Logistic regression (L-BFGS, tuned) | 0.922 | 0.765 | 0.437 | 0.556 | 0.558 |
| Logistic regression (gradient descent, tuned) | 0.907 | 0.794 | 0.388 | 0.522 | 0.550 |
| Neural network (gradient descent, tuned) | 0.912 | 0.750 | 0.398 | 0.520 | 0.535 |
| Random Forest (tuned) | 0.935 | 0.618 | 0.494 | 0.549 | 0.560 |
| LightGBM (tuned) | 0.925 | 0.706 | 0.444 | 0.545 | 0.556 |
| Voting: Random Forest, XGBoost, LightGBM | 0.925 | 0.735 | 0.446 | 0.556 | 0.559 |
| Voting: XGBoost and neural network | 0.932 | 0.676 | 0.479 | 0.561 | 0.560 |
| **XGBoost (tuned and calibrated, final)** | **0.916** | **0.735** | **0.413** | **0.529** | **0.566** |

XGBoost was chosen for its cross-validated PR-AUC (0.716), before looking at the test set. It flags 121 companies for review instead of the baseline's 249, but catches 50 of the 68 defaults instead of 58. The tuned models score too closely to separate with this much data, and logistic regression is a credible simpler choice.

## Key findings
The strongest predictors in the final model are net worth after a repeat of this year's profit or loss (as a share of assets), contingent liabilities, net worth, and net worth as a share of assets.

![Feature importance](images/feature_importance.png)

- Companies with net worth under 5% of assets default 67% of the time, against 2% of those above 40%.
- Loss-making companies with net worth under 10% of assets default 75% of the time.
- Default rates stay near 3% until outside liabilities reach about 4 times tangible net worth, then rise to 16%, and to 45% above 8 times.
- Companies with more than 20 missing fields default 23% of the time, against 3% with 0 to 2.

![Default rates by indicator](images/default_rates_by_indicator.png)

## Suggested actions
- Review the riskiest companies first. The model's top two risk bands hold 11% of test companies and 74% of defaults.
- Use a simple early warning: net worth under 10% of assets, or a loss in the year. It covers 81% of defaults.
- Set covenants at outside liabilities of no more than 4 times tangible net worth, and a current ratio of at least 1.
- Ask for missing figures before approving credit.

## Limitations
"Default" here stands for net worth of zero or less, not a missed payment. The test set has only 68 defaults, so recall could plausibly be anywhere from 62% to 84%. The data has no dates, so checking the model on a later year is the next improvement.

## Repository contents
- `company_default_risk.ipynb`: analysis and models
- `data/Company data.csv`: dataset
- `results/default_risk_model.joblib`: trained model
- `results/test_set_scored.csv`: default probability and risk band for each test company
- `images/`: charts used in this README

## How to run
```bash
pip install -r requirements.txt
jupyter notebook company_default_risk.ipynb
```
