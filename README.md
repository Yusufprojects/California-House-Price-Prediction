# California Housing Price Prediction

A machine learning portfolio project focused on exploring California housing data and predicting median house values using Linear Regression.

## Project Status

In progress – Exploratory Data Analysis, Linear Regression training, model evaluation, and residual analysis have been completed.

## Completed Workflow

1. Loaded the California Housing dataset using Scikit-learn.
2. Inspected dataset structure, data types, and statistical summaries.
3. Checked missing values and duplicate records.
4. Performed Exploratory Data Analysis (EDA).
5. Visualized target distribution and feature relationships.
6. Analyzed feature correlations.
7. Split the dataset into training and testing sets.
8. Trained a Linear Regression model.
9. Evaluated model performance using MAE, MSE, RMSE, and R².
10. Compared actual and predicted values.
11. Performed residual analysis using residual distribution and residual vs. predicted plots.

## Model

**Linear Regression**

### Model Performance

| Metric | Result |
|---|---:|
| MAE | 0.5332 |
| MSE | 0.5559 |
| RMSE | 0.7456 |
| R² Score | 0.5758 |

*Note: The target variable is measured in units of $100,000.*

## Key Findings

- Median income has the strongest positive correlation with median house value.
- The target distribution is right-skewed and contains a noticeable upper-value cap.
- The Linear Regression model achieved an R² score of approximately 0.576.
- Residual analysis suggests that prediction errors become more spread out at higher predicted values.

## Project Structure

- `data/raw/`: Original dataset
- `data/processed/`: Cleaned and processed data
- `notebooks/`: Data exploration and visualizations
- `src/`: Reusable Python scripts
- `results/figures/`: Exported charts and figures

## Tools

Python, Pandas, NumPy, Matplotlib, Seaborn, Scikit-learn, Git, GitHub
