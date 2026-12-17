# T5: Apply explainable AI techniques to understand model predictions and potential bias

- **Intern:** Krishnan S
- **Domain:** Data Science with Python (26T-M2-DSP)
- **Project:** 26T-M2-DSP-P02, Lead Conversion Prediction
- **Main output:** Model interpretability report

## Goal
Understand which inputs drive the tuned model and check whether it treats groups of people fairly.

## What was done
- Permutation importance: how much the test AUC drops when each column is shuffled.
- SHAP values on a sample of 500 test rows: does each input push towards yes or no?
- Bias check: compared actual yes rate, predicted yes rate, recall and false alarm rate by age group and by marital status.

## Dataset
Public [UCI Bank Marketing](https://archive.ics.uci.edu/dataset/222/bank+marketing) data (bank-additional-full.csv) from a Portuguese bank's phone campaigns. It is not company data.

## Results
The number of people employed in the economy (nr.employed) is by far the most important input. Permutation importance ranked nr.employed, consumer price index, euribor3m, mobile contact and consumer confidence highest. SHAP showed that low nr.employed and mobile contact push towards yes, while many calls and an earlier failed campaign push towards no.

![Figure 1: Permutation importance (top 10). A longer bar means the model relies more on that input.](images/importance.png)
*Figure 1: Permutation importance (top 10). A longer bar means the model relies more on that input.*

![Figure 2: SHAP values. Points to the right of zero push towards yes; colour shows whether the input value is high or low.](images/shap.png)
*Figure 2: SHAP values. Points to the right of zero push towards yes; colour shows whether the input value is high or low.*

| Age group | People tested | Actual yes | Predicted yes | Recall | False alarm rate |
|---|---|---|---|---|---|
| Young | 1,434 | 15.0% | 29.6% | 74.9% | 21.7% |
| Adult | 6,635 | 9.6% | 13.6% | 57.1% | 9.0% |
| Senior | 167 | 47.3% | 99.4% | 100% | 98.9% |

| Marital status | People tested | Actual yes | Predicted yes | Recall | False alarm rate |
|---|---|---|---|---|---|
| Divorced | 911 | 11.4% | 15.1% | 55.8% | 9.9% |
| Married | 5,006 | 9.8% | 15.0% | 61.9% | 9.9% |
| Single | 2,307 | 14.3% | 26.0% | 72.4% | 18.2% |
| Unknown | 12 | 8.3% | 8.3% | 0% | 9.1% |

Finding: the model is unreliable for seniors. It predicts yes for almost every senior (99.4%), so 98.9% of seniors who would say no are wrongly flagged. Single clients also had a higher false alarm rate (18.2%) than married or divorced clients (9.9%). Senior scores should be reviewed by a person. The group of seniors is small (167 people), and only 12 clients had an unknown marital status, so those figures are rough.

## Files
- `T5_Explainable_AI.ipynb`
- `T5_Report.pdf`
- `images/importance.png`
- `images/shap.png`
- `requirements.txt`

Data files that are not stored here: features.csv and best_model.pkl, from the Colab file panel.

## How to run
1. Open the notebook in Google Colab (or Jupyter).
2. Run all cells from top to bottom. The Setup cell rebuilds the files from earlier tasks if they are missing, and downloads the dataset if needed.
3. Install the packages in `requirements.txt` first if you run it on your own computer: `pip install -r requirements.txt`.

## Notes
- Everything is for learning and the internship; the model should support decisions, not make them alone.
- The data is from 2008 to 2010, so a real use would need retraining on current company data.
