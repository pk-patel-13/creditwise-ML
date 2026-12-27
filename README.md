# CreditWise: loan approval prediction

A learning project that predicts whether a loan application is approved, comparing three classifiers in scikit-learn on 1,000 applications from a fictional bank.

## Result

Tested once on 190 applications the model had never seen:

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| Always reject (reference) | 68.4% | n/a | 0% | 0% |
| **Logistic Regression, engineered features** | **88.9%** | 85.5% | 78.3% | 81.7% |

It found 47 of the 60 approvals and wrongly approved 8 of the 130 rejections.

## How the model was chosen

Five-fold cross-validation on the training data (mean ± standard deviation):

| Features | Model | Accuracy | F1 |
|---|---|---|---|
| Baseline | Logistic Regression | 85.8% ± 1.9 | 76.2% ± 3.6 |
| Baseline | KNN (K=7) | 83.2% ± 2.4 | 71.8% ± 3.8 |
| Baseline | Gaussian Naive Bayes | 86.6% ± 1.2 | 76.5% ± 2.7 |
| Engineered | **Logistic Regression** | **88.6% ± 0.9** | **81.4% ± 1.4** |
| Engineered | KNN (K=7) | 84.9% ± 1.4 | 75.1% ± 1.8 |
| Engineered | Gaussian Naive Bayes | 87.8% ± 0.9 | 79.1% ± 1.2 |

The engineered features add the log of applicant income, and use the squares of credit score and debt-to-income ratio in place of the originals. All three models scored higher with them.

## Steps

1. Drop the 50 rows with no loan decision, and the applicant ID.
2. Explore the data with histograms, box plots and a correlation heatmap.
3. Split 80/20, keeping the approval rate the same on both sides.
4. Fill missing values, scale and encode inside a pipeline fitted on training data only.
5. Compare the models by cross-validation, then test the best one once.

## Corrections to the first version

- Missing loan decisions were filled in as "No". Those rows are now dropped.
- The applicant ID was left in the inputs. It is now removed.
- Missing values were filled before the split, which leaked test data into training. This now happens inside the pipeline.
- The README had the baseline and engineered results swapped.

## Limitations

- The dataset is small, and its original source is not recorded here.
- The earlier version was scored on a similar test split, so the choice of engineered features was not completely blind.
- Gender and marital status are inputs, and fairness has not been checked. This is not suitable for real credit decisions.

## Run it

```bash
git clone https://github.com/pk-patel-13/creditwise-ML.git
cd creditwise-ML
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
jupyter notebook main.ipynb
```

## Author

Param Patel, B.S. Data Science and Artificial Intelligence, Florida International University
