# Ensemble Model Selector for Any Uploaded CSV

**Case Study No. 112** · Machine Learning Fundamentals, Semester III · Module VIII: Dimensionality Reduction & Ensembles · CO5
**Aaryan Keni** · B.Tech CSE 2025-29 · ITM Skills University

A Streamlit app: upload a CSV with a category target, explore the data (EDA), choose one of four ensemble models, and see accuracy, confusion matrix, classification report and feature importance. All four models can also be compared side by side.

## Run it

```
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

Tested on Linux with Python 3.10, 3.11, 3.13 and 3.14.

## Files

| File | Purpose |
|---|---|
| `app.py` | The application |
| `requirements.txt` | Libraries and version ranges |
| `employee_data.csv` | 500 synthetic employees with the target `Left` |
| `faulty_employee_data.csv` | The same rows with `Left` removed |

## How it works

1. **Read** the CSV with Pandas and check for empty, binary or badly formed files.
2. **Check the target:** 2 to 20 classes, at least 20 rows, not a continuous number.
3. **Explore the data (EDA):** key observations worked out from the file, a summary table, class balance, correlation, and each feature compared with the target.
4. **Split** 80:20, stratified when every class has at least 2 rows (`random_state=42`).
5. **Preprocess inside a scikit-learn Pipeline**, fitted on training rows only: median for missing numbers, a "Missing" category for missing text, one-hot encoding with `handle_unknown="ignore"` (at most 30 columns per text column).
6. **Train** the chosen ensemble and **evaluate** it on the test rows.

Rows with no target value are removed. Entirely empty, constant and ID-like columns are left out of the features by default.

**Note on the case study wording:** it lists one-hot encoding and missing values under Pandas. Pandas reads, inspects and cleans the data and shows a one-hot example with `get_dummies`. For the model itself, scikit-learn's `SimpleImputer` and `OneHotEncoder` do the work, because they remember what was learned from the training rows and so prevent data leakage.

## Technical justification

**Why an 80:20 split?** It gives most rows to learning while keeping enough unseen rows to judge the model. With 500 rows that is 400 for training and 100 for testing. It is a convention, not a law: with few rows, cross-validation is more reliable.

**Why one-hot encoding?** The models need numbers. Writing Sales=1, HR=2, Finance=3 would invent an order between departments. One column of 0s and 1s per department does not.

**Why handle missing values?** Not every scikit-learn step accepts blanks, and dropping every incomplete row wastes data. The median is used for numbers because a few extreme values barely move it. "Missing" keeps the fact that a text value was absent.

**Why ensemble learning?** One decision tree changes a lot when the data changes a little. Combining many trees usually reduces that instability (bagging) or corrects systematic errors step by step (boosting).

**How the four differ**

| Model | Trees trained | Each tree | Mainly reduces |
|---|---|---|---|
| Bagging | Independently | Deep, random rows, all features | Variance |
| Random Forest | Independently | Deep, random rows, random features per split | Variance, with less similar trees |
| AdaBoost | One after another | A stump; misclassified rows gain weight | Bias |
| Gradient Boosting | One after another | Shallow; fits the remaining error (gradient) | Bias |

**Why is accuracy not enough?** It counts all mistakes as equal and hides the rare class. Precision, recall and F1-score show what kind of mistakes happen. The app reports macro averages, so each class counts equally.

**Why confusion matrices and feature importance?** The matrix shows exactly which classes are confused. Importance shows which columns the model relied on, which helps spot leakage or irrelevant columns. It does not show cause.

## Sample data

The data is synthetic and was generated with a fixed random seed. The chance of leaving was made higher for low ratings, tenure under 2 years, Sales and Support staff and people under 29, and lower for high ratings, long tenure and Engineering, with random noise. Between 3.6% and 5% of the values in each feature column were then blanked. It does not describe any real company.

## Limitations

- One train-test split; scores move by several points with a different split.
- Models use fixed settings; there is no hyperparameter tuning.
- Date columns are not parsed as dates. A date written as text is treated as a category or left out.
- Numbers written with a decimal comma (`3,5`) are read as text.
- Files with tens of thousands of rows or very many columns train slowly.

## Deploy on Streamlit Community Cloud

1. Keep `app.py`, `requirements.txt` and `employee_data.csv` in this repository.
2. Sign in at [share.streamlit.io](https://share.streamlit.io) with GitHub and create an app from this repository, main file `app.py`.
3. Under **Advanced settings**, choose Python 3.13 (the version this app was tested on) before deploying. Community Cloud ignores `runtime.txt`, and the version cannot be changed later without redeploying.
4. Upload `employee_data.csv` in the deployed app to demonstrate it.

Not yet tested on Community Cloud itself; it was tested locally with `streamlit run app.py`.
