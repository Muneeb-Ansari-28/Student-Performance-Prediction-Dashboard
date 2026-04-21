# GradeCast: Student Marks Prediction Dashboard

A data science project that predicts student performance across three academic stages (`S_I`, `S_II`, and `Final`) using coursework and exam history.

The project includes:
- End-to-end data preparation from a multi-sheet Excel file
- Exploratory data analysis (EDA)
- Regression modeling with baselines
- Bootstrap-based uncertainty estimates (95% CI for MAE)
- A Streamlit dashboard for interactive evaluation and result visualization

## Project Name

**Recommended name:** **GradeCast**

Alternative names:
- MarksMind
- ScoreSight
- ExamPulse

## Problem Statement

Given student marks data, build models to answer three research questions:
- RQ1: Predict `S_I` from `assignments_sum` and `quizzes_sum`
- RQ2: Predict `S_II` from `assignments_sum`, `quizzes_sum`, and `S_I`
- RQ3: Predict `Final` from `assignments_sum`, `quizzes_sum`, `S_I`, and `S_II`

This feature setup is time-aware and helps avoid target leakage.

## Repository Structure

- `marks_dataset.xlsx` - Original multi-sheet dataset
- `solution.ipynb` - Full analysis notebook (cleaning, EDA, modeling, bootstrapping)
- `cleaned_marks_dataset_updated.csv` - Final cleaned dataset used by dashboard/models
- `model_results_summary.csv` - Evaluation summary across models and RQs
- `streamlit.py` - Interactive dashboard app

## Data Snapshot

Main fields in the cleaned dataset:
- `assignments_sum`
- `quizzes_sum`
- `S_I`
- `S_II`
- `Final`
- `student_id`

## Modeling Approach

Models compared for each research question:
- Linear Regression (with StandardScaler pipeline)
- Random Forest Regressor
- Dummy Regressor (mean baseline)

Evaluation metrics:
- MAE
- RMSE
- R2
- Train R2
- Bootstrapped MAE mean + 95% confidence interval (500 bootstrap samples)

## Results Summary

From `model_results_summary.csv`:
- Best for `S_I` (by R2): **Linear Regression** (`R2 = 0.331`, `MAE = 4.814`)
- Best for `S_II` (by R2): **Linear Regression** (`R2 = 0.194`, `MAE = 5.235`)
- Best for `Final` (by R2): **Random Forest** (`R2 = 0.287`, `MAE = 6.449`)

## Dashboard Features

The Streamlit app provides:
- RQ selector (`S_I`, `S_II`, `Final`)
- On-the-fly training and evaluation for selected target
- Actual vs predicted trend chart
- Styled full model comparison table from `model_results_summary.csv`
- A separate page to display generated diagrams/plots

## How To Run

## 1) Install dependencies

```bash
pip install pandas numpy matplotlib seaborn scikit-learn streamlit openpyxl
```

## 2) Reproduce analysis (optional but recommended)

Run the notebook:
- Open `solution.ipynb`
- Execute all cells to regenerate cleaned data and result summary

## 3) Launch dashboard

```bash
streamlit run streamlit.py
```

## Expected Generated Outputs

During/after notebook execution, the following visual artifacts may be produced and used by the dashboard if present:
- `results.png`
- `cor-matrix.png`
- `actvspreds1linear.png`
- `actvspreds2linear.png`
- `actvspredfinalrandom.png`
- `process.png`

## Notes

- If `cleaned_marks_dataset_updated.csv` or `model_results_summary.csv` are missing, run the notebook first.
- Some train vs test differences (especially Random Forest) suggest possible overfitting in certain tasks.

## Author

BSCS Data Science Assignment 4 project.