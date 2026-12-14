# ⚖️ LawGPT — ML-based Contract Draft Analyser

**Live Demo:** [lawgpt-aibot.streamlit.app](https://lawgpt-aibot.streamlit.app)


LawGPT reads a contract draft and, for every clause:

1. **identifies the clause type** (Termination, Confidentiality, Payment, … 10 types),
2. **predicts a risk score (0–100) and a risk level** (Low / Medium / High) for the signing party,
3. **flags one-sided wording** ("sole discretion", "without prior notice", "unlimited liability", …),
4. **suggests a safer alternative clause** from a bank of low-risk clauses,
5. **recommends clauses that are missing** (e.g. "82% of contracts with Indemnification + Payment also have a Limitation of Liability clause").

It uses **only classical machine learning from the AIML syllabus**: no deep learning, no GPT, no API keys, no internet. Everything is trained by you, from the included dataset.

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
├── models/                              ← trained models (.joblib), created by notebooks 02, 03, 05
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
```

The notebooks already contain their outputs (graphs and tables) from a full run, and `models/` already holds trained models, so the app works immediately. Re-running the notebooks retrains everything and overwrites the models. That retraining is the step you should show at the evaluation.

## 3. About the dataset (be ready to explain this)

Real annotated Indian contract datasets are not freely available. So the dataset is **synthetically generated** by `src/generate_dataset.py` from 124 clause templates written in the style of Indian commercial contracts (INR amounts in lakh format, the Arbitration and Conciliation Act 1996, Indian cities and courts). These are combined with:

* 6 contract types (Employment, NDA, Service, Software Licence, Lease, Vendor Supply), each with realistic clause probabilities, so association rules have real patterns to find,
* paraphrasing, plain-English versions, borrowed sentences from related clause types and boilerplate, so classification is *not* trivially 100%,
* a hidden risk-scoring rule plus noise, which the regression models must learn,
* ~2.5% annotator label mistakes and ~4% noisy risk labels (as in real annotated data).

Then **dirt is injected on purpose**, which is what notebook 01 cleans:

| Problem in raw data | Example | Fix in notebook 01 |
|---|---|---|
| Duplicate rows | 191 exact duplicates | `drop_duplicates()` |
| Junk columns | `Unnamed: 0`, `reviewer_notes` | dropped |
| HTML / OCR noise in text | `<p>…</p>`, `Page 3 of 12`, `[Scanned copy…]` | regex cleaning |
| 43 spellings of 10 labels | `Termnation`, `LoL`, `IPR`, `NDA/Confidentiality` | mapping dictionary |
| Inconsistent risk labels | `H`, `med`, ` Low` | mapping dictionary |
| Mixed money formats | `Rs. 5,00,000`, `5 lakh`, `₹50,000`, `nil` | regex parser |
| Mixed period formats | `thirty (30) days`, `2 months`, `N/A` | regex parser |
| 5 date formats | `09/11/2023`, `July 24, 2017`, `12.11.24` | `pd.to_datetime(format="mixed")` |
| Impossible values | risk score 999 / −5, word count 99999 | set to NaN, recomputed or imputed |
| Missing values | text, risk, contract type | drop / impute by group / fill from same contract |

**If the examiner asks "why not real data?":** collecting and labelling real contracts needs lawyers, and real contracts are confidential. The pipeline is data-agnostic, so you could swap in a public dataset such as CUAD (Contract Understanding Atticus Dataset, real US contracts with clause annotations) by producing the same columns (`clause_text`, `clause_type`, …).

## 4. Syllabus coverage

| Syllabus topic | Where |
|---|---|
| Linear Regression | NB 03: `risk_score` vs `one_sided_count` |
| Multiple Linear Regression | NB 03: all 8 features, coefficient chart |
| Polynomial Regression | NB 03: degrees 2–5; degree 3 used in the app |
| MAE, MSE, RMSE, R² | NB 03: results table |
| Logistic Regression | NB 02 (clause type, used in app), NB 03 (risk level) |
| KNN | NB 02 (with k-selection curve), NB 05 (safer-clause recommender = 1-NN) |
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
| DBSCAN (k-distance plot) | NB 04: also flags unusual clauses as noise |
| Silhouette score | NB 04 |
| PCA | NB 04: explained variance, 2-D projection, 50-D for clustering |
| Frequent itemsets, Apriori, FP-Growth | NB 05: same itemsets from both, runtime comparison |
| Market basket analysis | NB 05: contract = basket, clause types = items |
| Recommendation systems | NB 05 + app: missing-clause (rules) and safer-clause (content-based) |
| Applications / ethics / future trends | Section 7 below (for the PPT) |
| Reinforcement learning | Not implemented (no natural RL task here); discussed as future scope in Section 7 |

TF-IDF is used only as the step that turns text into numbers, so the syllabus models can work on it.

## 5. Results (from the included run)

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

**Demo on unseen drafts** (written by hand, not from the dataset): the risky service agreement scores **68/100 (High)** and the balanced employment agreement **30/100 (Low)**.

## 6. Viva cheat-sheet

* **Why TF-IDF?** ML models need numbers. TF-IDF gives a word a high weight if it is frequent in this clause but rare across all clauses, so words like "arbitrator" matter and words like "agreement" don't.
* **Why did Naïve Bayes do so well?** Text features are many and sparse. NB's independence assumption is "wrong" but works well for word counts, and it is fast.
* **Why does Random Forest overfit less than a Decision Tree?** It averages many trees, each trained on a bootstrap sample with random feature subsets. Averaging reduces variance.
* **Why stratified split?** Non-Compete is only 3% of the data. Stratifying keeps that share the same in train and test.
* **Why polynomial regression?** Risk rises faster than linearly: 3 one-sided phrases is much worse than 3 × one. Degree 3 captures that. Degree 5 memorises noise.
* **Precision vs recall here?** For High-risk clauses, recall matters more. Missing a dangerous clause is worse than a false alarm.
* **Silhouette is only 0.2. Is that bad?** Text clusters overlap (clauses share legal vocabulary), so silhouette is naturally modest. Purity of 97% shows the clusters still match real clause types.
* **Apriori vs FP-Growth?** Apriori generates candidates level by level and rescans the data. FP-Growth builds a compressed FP-tree and needs no candidate generation, so it scales better. On 900 contracts both are milliseconds.
* **Support / confidence / lift?** Support = how often a set appears. Confidence = P(B | A). Lift > 1 means A and B appear together more than chance.
* **Limitations:** synthetic data; rule-based features (a new risky phrase not in the list is only caught through text similarity); clause splitting relies on numbering or blank lines; not legal advice.

## 7. For the PPT: applications, ethics, future scope

* **Applications:** first-pass contract review for startups and freelancers, legal-tech triage, compliance checks, teaching law students to spot one-sided terms.
* **Ethics:** it must not be presented as legal advice. Bias: it learns whatever "risky" meant to the annotators. Contracts are confidential, so offline processing (as here) protects privacy. Explainability: flagged phrases and feature contributions show *why* a clause is risky.
* **Future scope:** train on real annotated contracts (e.g. CUAD); support Indian regional languages; a reinforcement learning agent that learns which suggested rewrite a lawyer accepts (reward = accepted edit); transformer models once allowed beyond the syllabus.

Suggested slide order: Problem → Dataset & cleaning → Features → Classification results → Risk regression → Clustering + PCA → Association rules & recommender → Live demo → Ethics & limitations → Future scope.
