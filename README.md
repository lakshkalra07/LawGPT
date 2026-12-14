# ⚖️ LawGPT — ML-based Contract Draft Analyser

**Live Demo:** [lawgpt-aibot.streamlit.app](https://lawgpt-aibot.streamlit.app)


LawGPT reads a contract draft and, for every clause:

1. **identifies the clause type** (10 trained classes, e.g. Termination, Confidentiality, Payment, plus heading-assisted and secondary categories),
2. **predicts an ML risk score (0–100) and produces a final risk score and level** (Low / Medium / High) using contextual review rules and completeness checks,
3. **flags one-sided wording and contextual risks** ("sole discretion", uncapped indemnity, fee forfeiture, unilateral arbitrator appointment, …),
4. **suggests revision guidance and screened candidate alternatives** from a bank of low-risk clauses, when sufficiently relevant,
5. **recommends potentially missing clauses** using association rules and a contract-type checklist (e.g. in the synthetic corpus, 82% of contracts with Indemnification + Payment also contain Limitation of Liability). Secondary recognised categories help avoid false missing-clause suggestions.

It uses **classical machine learning from the AIML syllabus plus deterministic review heuristics**: no deep learning, no GPT, no external AI APIs or API keys. Models are trained from the included dataset. Local inference can run offline after installation; the hosted Streamlit demo requires internet access. LawGPT is a first-pass decision-support tool, not legal advice.

> There is no GPT inside. The "GPT" here is a set of models you trained yourself.

---

## 1. Project structure

```
lawgpt/
├── data/
│   ├── raw/legal_clauses_raw.csv        ← messy dataset (5,650 rows)
│   └── processed/clauses_clean.csv      ← created by notebook 01 (5,346 rows)
├── notebooks/
│   ├── 01_data_cleaning.ipynb           ← cleaning + EDA
│   ├── 02_clause_classification.ipynb   ← LR, KNN, DT, RF, Naive Bayes, SVM
│   ├── 03_risk_prediction.ipynb         ← Linear / Multiple / Polynomial regression + risk classifier
│   ├── 04_clustering_pca.ipynb          ← PCA, K-Means, Hierarchical, DBSCAN, Silhouette
│   └── 05_association_rules_recommender.ipynb ← Apriori, FP-Growth, recommendation
├── src/
│   ├── generate_dataset.py              ← builds the raw dataset (reproducible, seed 42)
│   ├── features.py                      ← feature extraction (shared by notebooks + app)
│   └── analyser.py                      ← the analyser engine used by the app
├── models/                              ← four saved artifacts, created by notebooks 02, 03, 05
│   ├── clause_classifier.joblib
│   ├── risk_regressor.joblib
│   ├── risk_classifier.joblib
│   └── recommender.joblib
├── tests/
│   └── test_vendor_review.py            ← regression and saved-model integration tests
├── sample_contracts/                    ← 2 demo drafts (one risky, one balanced)
├── analyse.py                           ← command-line analyser
├── app.py                               ← Streamlit web app
└── requirements.txt
```

## 2. How to run

```bash
pip install -r requirements.txt

# (optional) regenerate the raw dataset from scratch
python src/generate_dataset.py

# train: open Jupyter and run the notebooks IN ORDER 01 → 05 (Kernel ▸ Restart & Run All)
jupyter notebook notebooks/

# demo 1: command line
python analyse.py sample_contracts/service_agreement_risky.txt

# demo 2: web app (opens in the browser)
streamlit run app.py

# run regression tests from the repository root
python -m unittest discover -s tests -v
```

The notebooks already contain their outputs (graphs and tables) from a full run, and `models/` already holds trained models, so the app works immediately. Re-running the notebooks retrains everything and overwrites the models. That retraining is the step you should show at the evaluation (prefer a separate copy if you need to preserve the supplied artifacts). The current contextual review updates do not require retraining.

**Live demo during evaluation:** Paste a draft or upload a TXT, PDF or DOCX document, then select **Analyse draft**. The application enforces a 20 MiB upload limit and a 200-page PDF limit. Encrypted PDFs are unsupported; scanned PDFs require OCR before upload, and DOCX tables must be pasted separately. Show the overall risk, colour-coded clause chart, priority warning, original ML score, final risk, recognised categories, contextual flags, revision guidance and missing-clause suggestions. Use fictional contracts for the hosted demo.

## 3. About the dataset (be ready to explain this)

Because suitable annotated Indian contract data are difficult to obtain, the dataset is **synthetically generated** by `src/generate_dataset.py` from 124 clause templates written in the style of Indian commercial contracts (INR amounts in lakh format, the Arbitration and Conciliation Act 1996, Indian cities and courts). These are combined with:

* 6 contract types (Employment, NDA, Service, Software Licence, Lease, Vendor Supply), each with realistic clause probabilities, so association rules have real patterns to find,
* paraphrasing, plain-English versions, borrowed sentences from related clause types and boilerplate, so classification is *not* trivially 100%,
* a hidden risk-scoring rule plus noise, which the regression models must learn,
* ~2.5% annotator label mistakes and ~4% noisy risk labels (as in real annotated data).

Then **dirt is injected on purpose**, which is what notebook 01 cleans:

| Problem in raw data | Example | Fix in notebook 01 |
|---|---|---|
| Duplicate rows | 191 duplicates identified during cleaning | `drop_duplicates()` |
| Junk columns | `Unnamed: 0`, `reviewer_notes` | dropped |
| HTML / OCR noise in text | `<p>…</p>`, `Page 3 of 12`, `[Scanned copy…]` | regex cleaning |
| 43 spellings of 10 labels | `Termnation`, `LoL`, `IPR`, `NDA/Confidentiality` | mapping dictionary |
| Inconsistent risk labels | `H`, `med`, ` Low` | mapping dictionary |
| Mixed money formats | `Rs. 5,00,000`, `5 lakh`, `₹50,000`, `nil` | regex parser |
| Mixed period formats | `thirty (30) days`, `2 months`, `N/A` | regex parser |
| 5 date formats | `09/11/2023`, `July 24, 2017`, `12.11.24` | `pd.to_datetime(format="mixed")` |
| Impossible values | risk score 999 / −5, word count 99999 | set to NaN, recomputed or imputed |
| Missing values | text, risk, contract type | drop / impute by group / fill from same contract |

**Important limitation:** synthetic labels are intentionally noisy. A stored risk tier may disagree with the corresponding numeric risk score. The historical metrics are based on the original dataset and splits; they do not establish accuracy on independently annotated real contracts.

**If the examiner asks "why not real data?":** collecting and labelling real contracts needs lawyers, and real contracts are confidential. The pipeline is data-agnostic, so you could swap in a public dataset such as CUAD (Contract Understanding Atticus Dataset, real US contracts with clause annotations) by producing the same columns (`clause_text`, `clause_type`, …).

## 4. Syllabus coverage

| Syllabus topic | Where |
|---|---|
| Linear Regression | NB 03: `risk_score` vs `one_sided_count` |
| Multiple Linear Regression | NB 03: all 8 features, coefficient chart |
| Polynomial Regression | NB 03: degrees 2–5; degree 3 used in the app |
| MAE, MSE, RMSE, R² | NB 03: results table |
| Logistic Regression | NB 02 (clause type, used in app), NB 03 (risk level) |
| KNN | NB 02 (with k-selection curve), NB 05 (original 1-NN recommender); app screens up to 20 same-category neighbours |
| Decision Tree | NB 02 (depth curve), NB 03 |
| Random Forest | NB 02, NB 03 (risk level, used in app, feature importance) |
| Naïve Bayes | NB 02 (Multinomial NB, best CV F1) |
| SVM | NB 02 (linear SVM) |
| Train-test split | NB 02, 03 (80/20, stratified) |
| Cross-validation | NB 02 (5-fold stratified), NB 03 (5-fold KFold) |
| Overfitting / underfitting, bias–variance | NB 02 (tree depth, KNN k), NB 03 (polynomial degree) |
| Confusion matrix, accuracy, precision, recall, F1 | NB 02, NB 03 |
| K-Means (elbow + silhouette) | NB 04 |
| Hierarchical clustering (dendrogram) | NB 04 |
| DBSCAN (k-distance plot) | NB 04: identifies noise points in the clustering experiment, not in live inference |
| Silhouette score | NB 04 |
| PCA | NB 04: explained variance, 2-D projection, 50-D for clustering |
| Frequent itemsets, Apriori, FP-Growth | NB 05: same itemsets from both, runtime comparison |
| Market basket analysis | NB 05: contract = basket, clause types = items |
| Recommendation systems | NB 05 + app: missing-clause (rules) and screened candidate clauses (content-based) |
| Applications / ethics / future trends | Section 7 below (for the PPT) |
| AI fundamentals / well-posed learning problem | Narrow AI; task = clause classification and risk prediction; experience = labelled synthetic clauses; performance = F1, accuracy, MAE, RMSE and R² |
| Data preprocessing / feature engineering / scaling | NB 01–03: cleaning, encoding, TF-IDF, eight numerical features and scaling where appropriate |
| Reinforcement learning | Not implemented; discussed as future scope in Section 7 |
| Generative AI | Not implemented; optional future extension |

TF-IDF is used only as the step that turns text into numbers, so the syllabus models can work on it. The six contract types are dataset groupings, not a separate deployed contract classifier. PCA and clustering are notebook experiments; the app loads four saved artifacts for clause classification, regression, risk-tier classification and recommendations.

### Current inference workflow (explain during the demo)

```text
Text / TXT / PDF / DOCX
  -> clean draft, split clauses, skip non-clause introduction where detected
  -> TF-IDF + Logistic Regression (type and ML confidence)
  -> 8 numerical features + Polynomial Regression / Random Forest
  -> heading-assisted and secondary category recognition
  -> contextual risk floors, completeness and cross-clause checks
  -> final clause scores + aggregate score
  -> screened KNN alternatives, revision guidance and missing-clause suggestions
```

**Trained features:** `word_count`, `shall_count`, `days_period`, `duration_months`, `log_penalty`, `one_sided_count`, `is_mutual`, `has_cap`. The existing models retain these eight inputs. `log_penalty` is actually the log10 of the largest stated INR amount plus one, not necessarily a penalty; `one_sided_count` counts a fixed phrase list. The review layer additionally reports all month/year durations, their maximum in months and the largest stated rupee amount. These extra fields are **not** newly trained features. For example, an 18-month restriction and a five-year restriction give review durations `[18, 60]` and maximum 60 months, while the legacy duration feature can remain 18.

**Current final risk bands** (shared by clauses and aggregate):

| Level | Final score |
|---|---|
| Low | 0 to <40 |
| Medium | 40 to <70 |
| High | 70 to 100 |

The original model training labels used cutoffs of 35 and 60. The app exposes the trained Random Forest tier separately from the final assessment. Contextual rules raise the score to a severity floor when triggered (e.g. uncapped indemnity 90, fee forfeiture 85, unilateral policy changes without notice 80); completeness checks may also raise scores. The aggregate is `0.5 * mean(clause_scores) + 0.5 * max(clause_scores)`, rounded to one decimal place. It is a heuristic index, not a calibrated probability or legal finding.

**Recommendations:** the deployed `main` code searches up to 20 cosine nearest neighbours of the same category with a minimum similarity of 0.40, rejects candidates with detected review flags or risky phrases, and requires a Low trained RF tier, regression score below 35 and matching predicted type. An alternative is not guaranteed to resolve the original legal defect; if none qualifies, the app displays a warning and available revision guidance. The missing-clause checker uses the union of recognised categories, including liability caps embedded in indemnity clauses. Rule confidence reflects historical synthetic co-occurrences, not a legal requirement.

## 5. Results (from the included run)

**Historical training results:** the following tables are from the original saved notebook run and are unchanged by the recent application-layer fixes. They are not metrics for newly retrained models or the hybrid final risk labels.

**Clause type classification** (1,070 test clauses, 10 classes)

| Model | Train acc | Test acc | Macro F1 | 5-fold CV F1 |
|---|---|---|---|---|
| Naïve Bayes | 0.973 | 0.967 | 0.970 | **0.972** |
| Random Forest | 1.000 | 0.966 | 0.970 | 0.971 |
| Logistic Regression | 0.976 | 0.965 | 0.968 | 0.968 |
| SVM (linear) | 0.975 | 0.965 | 0.968 | 0.970 |
| KNN (k=7) | 0.971 | 0.965 | 0.967 | 0.969 |
| Decision Tree | 1.000 | 0.932 | 0.934 | 0.927 |

The Decision Tree gets 100% on train but 93% on test, which is **overfitting**. Logistic Regression is used in the app because it outputs probabilities (shown as "confidence").

**Risk score regression**

| Model | MAE | RMSE | R² (test) | CV R² |
|---|---|---|---|---|
| Simple Linear | 8.00 | 9.88 | 0.816 | – |
| Multiple Linear | 4.95 | 6.40 | 0.923 | 0.920 |
| Polynomial deg 2 | 4.72 | 6.05 | 0.931 | 0.931 |
| **Polynomial deg 3** | 4.63 | 5.84 | 0.936 | **0.934** |
| Polynomial deg 5 | – | 81.7 (test) | – | overfits badly |

**Risk level classification:** Random Forest, test accuracy 0.85, 5-fold F1 0.876. Only 10 of 1,070 test clauses were confused between Low and High.

**Clustering (no labels used):** K-Means k=10 has silhouette 0.21 and **97% purity** against the true types. Agglomerative is at 93%. DBSCAN finds dense groups and marks 812 unusual clauses as noise.

**Association rules:** Apriori and FP-Growth return the same 335 frequent itemsets. Strongest rules: *Non-Compete → Confidentiality* (conf 0.94), *Indemnification + Payment → Limitation of Liability* (conf 0.82).

**Original demo on unseen drafts** (written by hand, not from the dataset): the risky service agreement scored **68/100 (High under the original bands)** and the balanced employment agreement **30/100 (Low)**. Re-run these drafts for current scores and labels; under the new bands a score of 68 alone is Medium.

### Application-level stress tests (separate from notebook metrics)

| Manually prepared draft | Observed historical result | What it demonstrated |
|---|---|---|
| Master Services Agreement | 10 clauses, 5 High, 74.8/100 overall | Contextual rules raised uncapped indemnity from 28.4 to 90; cross-clause and data-protection review |
| Vendor and Data Processing Agreement (before latest fixes) | 8 clauses, 1 High, 60.1/100 overall (High under old bands) | Missed forfeiture/no-notice modification, heading gaps and a false missing liability-cap suggestion |

The latest `main` updates address those vendor-test issues with new contextual rules, expanded heading recognition, multiple-duration telemetry, secondary category checks and shared 40/70 final thresholds. For the **same old scores**, 60.1 is now Medium; actual re-analysis can change the numerical aggregate. Eight regression test methods are included in `tests/test_vendor_review.py`, including a saved-model integration test. Run the command in Section 2 before claiming they pass. These changes have been committed; a fresh test run and live deployment validation are not established here.

## 6. Viva cheat-sheet

* **Why TF-IDF?** ML models need numbers. TF-IDF gives a word a high weight if it is frequent in this clause but rare across all clauses, so words like "arbitrator" matter and words like "agreement" don't.
* **Why did Naïve Bayes do so well?** Text features are many and sparse. NB's independence assumption is "wrong" but works well for word counts, and it is fast.
* **Why does Random Forest overfit less than a Decision Tree?** It averages many trees, each trained on a bootstrap sample with random feature subsets. Averaging reduces variance.
* **Why stratified split?** Non-Compete is only 3% of the data. Stratifying keeps that share the same in train and test.
* **Why polynomial regression?** Risk rises faster than linearly: 3 one-sided phrases is much worse than 3 × one. Degree 3 captures that. Degree 5 memorises noise.
* **Precision vs recall here?** For High-risk clauses, recall matters more. Missing a dangerous clause is worse than a false alarm.
* **Silhouette is only 0.2. Is that bad?** Text clusters overlap (clauses share legal vocabulary). Purity of 97% measures agreement with known synthetic types, while silhouette indicates modest geometric separation. Both must be reported; neither proves real-world performance.
* **Apriori vs FP-Growth?** Apriori generates candidates level by level and rescans the data. FP-Growth builds a compressed FP-tree and needs no candidate generation, so it scales better. On 900 contracts both are milliseconds.
* **Support / confidence / lift?** Support = how often a set appears. Confidence = P(B | A). Lift > 1 means A and B appear together more than chance.
* **Why use contextual rules with ML?** A sparse numerical feature vector can miss severe contractual language. The review layer applies transparent severity floors and shows the original model output separately. Rules may still miss paraphrases or flag benign text.
* **Why separate original and final risk labels?** The original RF was trained on the historical 35/60 bands; the current final labels use 40/70. Changing display thresholds does not retrain or validate the model.
* **Why preserve the eight inputs?** Changing the meaning of an existing feature (for example first duration to maximum duration) without retraining may introduce training-serving skew. Additional review telemetry is kept separate.
* **Why can a category confidence be low even when a heading is recognised?** Heading-assisted and contextual labels are heuristic, not new trained classes; the ML confidence is still reported separately. If evidence is insufficient, the category may remain Uncertain.
* **Limitations:** synthetic/template-generated data, label noise, possible template overlap between training and testing, incomplete regex coverage, feature-definition limitations, imperfect clause splitting and candidate screening; not legal advice. Some live duration parsing was improved after the original training run; retraining and independent validation remain future work.

## 7. For the PPT: applications, ethics, future scope

* **Applications:** first-pass contract review for startups and freelancers, legal-tech triage, compliance checks, teaching law students to spot one-sided terms.
* **Ethics:** it must not be presented as legal advice. Bias: it learns whatever "risky" meant to the synthetic annotators, and risk may differ by party. Contracts are confidential: local offline processing is preferable for sensitive documents, and the hosted demo sends uploaded content to the hosting server for processing. Use fictional or redacted examples unless authorised. Explainability: show the original ML output, feature values, detected phrases and contextual triggers; they are not proof of enforceability.
* **Future scope:** train on independently annotated contracts (e.g. adapt CUAD to the relevant jurisdiction); expand commercial and employment clause coverage, improve features and retrain with contract/template-grouped splits; test on real clauses and across party roles; improve defect-specific recommendation screening; support Indian regional languages; optionally use generative AI for drafting explanations with privacy consent and verified citations; explore a reinforcement learning agent that learns which suggested rewrite a lawyer accepts (state = clause review context, action = proposed edit, reward = useful accepted edit). Neither generative AI nor RL is implemented in the current app.

Suggested slide order: Problem → Dataset & cleaning → Features → Classification results → Risk regression → Clustering + PCA → Association rules & recommender → Live demo → Ethics & limitations → Future scope.
