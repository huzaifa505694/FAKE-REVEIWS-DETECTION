# Fake Product Review Detection Using Machine Learning

**CL3001 – Machine Learning Lab · Semester Project (Spring 2026)**
National University of Computer and Emerging Sciences (FAST-NUCES), Chiniot–Faisalabad Campus

> Reproduction of **"Automated Detection of Deceptive Online Product Reviews Using Supervised Learning Techniques"** (Gupta et al., IRE Journals, vol. 9, issue 10, Apr. 2026), with a model comparison, a Bag-of-Words supplementary experiment and an MLP neural network as a bonus improvement.

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [Headline Results](#2-headline-results)
3. [The Paper We Reproduced](#3-the-paper-we-reproduced)
4. [Dataset](#4-dataset)
5. [Methodology](#5-methodology)
6. [Feature Extraction: Bag of Words vs TF-IDF](#6-feature-extraction-bag-of-words-vs-tf-idf)
7. [Models and Hyperparameters](#7-models-and-hyperparameters)
8. [Evaluation Metrics](#8-evaluation-metrics)
9. [Results](#9-results)
10. [Comparison with the Paper](#10-comparison-with-the-paper)
11. [Bonus: Neural Network (MLP)](#11-bonus-neural-network-mlp)
12. [Key Findings](#12-key-findings)
13. [Assumptions and Design Decisions](#13-assumptions-and-design-decisions)
14. [Limitations](#14-limitations)
15. [Future Work](#15-future-work)
16. [Repository Structure](#16-repository-structure)
17. [Installation and Usage](#17-installation-and-usage)
18. [Reproducibility](#18-reproducibility)
19. [Team](#19-team)
20. [References](#20-references)
21. [Academic Integrity](#21-academic-integrity)

---

## 1. Project Overview

Online shopping platforms depend on customer reviews. Fake or deceptive reviews can inflate a product's reputation or damage a competitor, and they are cheap to produce at scale. Manual moderation cannot keep up, so automatic detection with machine learning is a practical alternative.

**Task:** binary text classification. Given the text of a product review, predict whether it is **genuine** or **fake**.

**What this project does:**

- Re-implements the experiments of a published 2026 paper on its own dataset.
- Trains and compares **six classifiers**: Logistic Regression, Random Forest, Decision Tree, Multinomial Naive Bayes, KNN (k = 5) and a linear SVM.
- Evaluates every model with accuracy, precision, recall, F1-score and ROC-AUC, plus confusion matrices.
- Runs a **supplementary Bag-of-Words experiment**, because the paper does not state which feature type produced its results.
- Compares measured scores with the published scores and analyses where and why they differ.
- Adds an **MLP neural network** as the optional bonus improvement.

Two error types matter in a real moderation system: wrongly flagging a genuine reviewer, and letting a fake review through. For this reason both are reported through confusion matrices in addition to accuracy.

---

## 2. Headline Results

| Item | Result |
|---|---|
| Best paper model (ours) | **SVM**: accuracy 86.51%, F1 86.49% |
| Published SVM result | 88.5% accuracy |
| Gap to the paper | −1.99 percentage points |
| Model ranking vs paper | **Identical**: SVM > LR > RF > NB > DT > KNN |
| Closest match to the paper | Logistic Regression (+0.42 pp accuracy) |
| Bonus MLP | **87.40% accuracy, 0.9462 ROC-AUC** (best of all our models) |
| MLP vs SVM training time | 83 s vs 1,102 s (about 13× faster) |

---

## 3. The Paper We Reproduced

> A. Gupta, A. Kumar, M. Danish and S. Pachauri, "Automated Detection of Deceptive Online Product Reviews Using Supervised Learning Techniques," *IRE Journals*, vol. 9, issue 10, Apr. 2026. DOI: [10.64388/IREV9I10-1716505](https://doi.org/10.64388/IREV9I10-1716505)

The paper asks which standard supervised classifiers, trained on classical text features, best separate genuine and deceptive reviews. It reports that a linear SVM reaches **88.5% accuracy**.

**What the paper specifies:** the NLTK preprocessing steps, Bag-of-Words and TF-IDF features, six classifiers, KNN with k = 5, a linear SVM kernel, a stratified 80:20 split (32,345 train / 8,087 test), and accuracy/precision/recall/F1 as metrics.

**What the paper leaves unspecified:** vectorizer settings, most model hyperparameters, which feature type produced each result row, whether precision/recall/F1 are binary or macro averages, the random seed and the hardware. These gaps shaped our replication choices (see [Section 13](#13-assumptions-and-design-decisions)).

---

## 4. Dataset

We used the same fake-reviews dataset as the paper (`fake reviews dataset.csv`, Amazon reviews, available on Kaggle). Our checks confirmed every property the paper states.

| Property | Value |
|---|---|
| Rows × columns | 40,432 × 4 |
| Columns | `category`, `rating`, `label`, `text_` |
| Target classes | CG: 20,216 · OR: 20,216 (exactly balanced) |
| Product categories | 10 |
| Rating range | 1.0 to 5.0 |
| Missing values | 0 in every column |
| Duplicate rows | 12 (kept, see [Section 14](#14-limitations)) |
| Rows removed in validation | 0 |

**Features and target:** the input feature is the review text (`text_`). The target is `label`, where **OR is treated as the positive (fake) class** and CG as the other class, following the paper's description. `category` and `rating` were used only for exploration, not as model inputs.

### Exploratory data analysis

The two classes are perfectly balanced, so accuracy is a fair headline metric and no resampling was needed. OR reviews are longer on average than CG reviews:

| Class | Mean words | Std | Min | Median | 75% | Max |
|---|---|---|---|---|---|---|
| CG | 61.29 | 61.80 | 1 | 35 | 77 | 318 |
| OR | 73.64 | 76.08 | 5 | 42 | 93 | 373 |

Kindle Store (4,730), Books (4,370) and Pet Supplies (4,254) are the largest categories and Movies and TV (3,588) is the smallest, so no single category dominates.

---

## 5. Methodology

```mermaid
flowchart LR
    A[Raw reviews<br/>40,432] --> B[Text preprocessing]
    B --> C[Stratified 80:20 split<br/>seed = 42]
    C --> D[Feature extraction<br/>TF-IDF / BoW<br/>fit on train only]
    D --> E[Train 6 classifiers<br/>+ MLP bonus]
    E --> F[Evaluate on 8,087<br/>test reviews]
    F --> G[Compare with paper]
```

### 5.1 Text preprocessing

Each review goes through the same pipeline, in the order the paper states:

1. Lowercase the text.
2. Tokenise with NLTK `word_tokenize`.
3. Drop tokens that are not purely alphabetic (removes punctuation and numbers).
4. Remove English stop-words.
5. Apply the **Porter stemmer**.
6. Apply the **WordNet lemmatiser**.

Preprocessing the full dataset took about 0.75 minutes.

| Original review (shortened) | Processed text | Label |
|---|---|---|
| Love this! Well made, sturdy, and very comfortable … | `love well made sturdi comfort love pretti` | CG |
| love it, a great upgrade from the original … | `love great upgrad origin mine coupl year` | CG |
| This pillow saved my back. I love the look and feel … | `pillow save back love look feel pillow` | CG |

### 5.2 Train/test split

- 80:20 **stratified** split with `random_state = 42`.
- **32,345** training and **8,087** test reviews.
- Class proportions stay at 50% in both parts (train: OR 0.500015, CG 0.499985; test: CG 0.500062, OR 0.499938).

### 5.3 Evaluation protocol

Hold-out evaluation on the 8,087-review test set. Metrics are accuracy, precision, recall, F1 (binary, OR as positive class) and ROC-AUC from predicted probabilities or the decision function. Confusion matrices and per-class classification reports are produced for every model. For the primary comparison, all six models use **TF-IDF** features.

---

## 6. Feature Extraction: Bag of Words vs TF-IDF

Each unique term in the training vocabulary becomes one feature (one column). Each review becomes one row of numbers. Both vectorizers are **fitted on the training text only** and then applied to the test text, which avoids data leakage. The paper gives no vectorizer settings, so scikit-learn defaults were used.

| | Bag of Words | TF-IDF |
|---|---|---|
| scikit-learn class | `CountVectorizer` | `TfidfVectorizer` |
| Value for a word | Raw count in the review | Count × IDF, then L2-normalised |
| Common words | Count as much as rare words | Down-weighted |
| Vocabulary in our run | 22,807 terms | 22,807 terms |
| Matrix shape (train / test) | 32,345 × 22,807 / 8,087 × 22,807 | 32,345 × 22,807 / 8,087 × 22,807 |
| Role in this project | Supplementary experiment | Primary comparison |

**TF-IDF formula (scikit-learn default):**

$$\text{TF-IDF}(t,d) = \text{TF}(t,d) \times \text{IDF}(t), \qquad \text{IDF}(t) = \ln\frac{1+N}{1+\text{df}(t)} + 1$$

where `N` is the number of training reviews and `df(t)` the number of reviews containing term `t`. Each review vector is then divided by its L2 length.

**Worked example.** Four training reviews (N = 4); "love" appears in 3 and "battery" in 1. For the review *"love love battery"*:

| Step | love | battery |
|---|---|---|
| TF | 2 | 1 |
| IDF | ln(5/4) + 1 = 1.2231 | ln(5/2) + 1 = 1.9163 |
| TF × IDF | 2.4463 | 1.9163 |
| After L2 normalisation (length 3.1075) | **0.787** | **0.617** |

Bag of Words would give the vector (2, 1). TF-IDF gives (0.787, 0.617), because "love" is common and "battery" is rare.

---

## 7. Models and Hyperparameters

| Model | Configuration used | Source of setting |
|---|---|---|
| Logistic Regression | `max_iter=1000`, `random_state=42` | Assumption |
| Random Forest | 100 trees, `random_state=42` | Assumption |
| Decision Tree | `criterion="entropy"`, `random_state=42` | Assumption (information gain, as the paper describes) |
| Naive Bayes | `MultinomialNB`, default smoothing | Assumption |
| KNN | `n_neighbors=5` | **Stated in paper** |
| SVM | `SVC`, `kernel="linear"`, `probability=True`, `random_state=42` | Linear kernel **stated in paper** |
| MLP (bonus) | 1 hidden layer of 64 ReLU neurons, Adam, `alpha=0.0001`, batch size 256, learning rate 0.001, early stopping | Our own choice |

### Why these choices?

- **Decision Tree uses entropy, not Gini.** The paper describes splits "based on information gain criteria", and information gain is computed from entropy. Gini gives almost the same tree in practice. The Decision Tree's low score comes mainly from having no depth limit on 22,807 sparse features, not from the criterion.
- **SVM uses a linear kernel, not RBF.** The paper specifies a linear kernel. Text with tens of thousands of features is usually close to linearly separable, and RBF adds a second parameter (γ) that must be tuned together with C and is slow on this much data.
- **SVM is a soft-margin SVM.** C is not set, so scikit-learn's default `C = 1.0` applies. A finite C allows slack variables ξᵢ, which suits noisy review text: minimise ½‖w‖² + C·Σξᵢ subject to yᵢ(w·xᵢ + b) ≥ 1 − ξᵢ.
- **Naive Bayes is the Multinomial variant.** The paper specifies it, and it models word counts or frequencies per class, which matches the features. It uses Bayes' theorem with an independence assumption and Laplace smoothing: P(w | class) = (count(w, class) + α) / (total words in class + α·V).
- **KNN uses k = 5** as stated in the paper, with Euclidean distance.

---

## 8. Evaluation Metrics

OR is the positive class. TP = fake correctly caught, FP = genuine flagged as fake, FN = fake missed, TN = genuine correctly kept.

| Metric | Formula | Meaning |
|---|---|---|
| Accuracy | (TP + TN) / total | Share of all predictions that are correct |
| Precision | TP / (TP + FP) | Of reviews flagged fake, how many really are |
| Recall | TP / (TP + FN) | Of all fake reviews, how many were caught |
| F1-score | 2PR / (P + R) | Balance of precision and recall |
| ROC-AUC | Area under the TPR-vs-FPR curve | 0.5 is random, 1.0 is perfect |

**Worked example (SVM):** TN = 3,505, FP = 539, FN = 552, TP = 3,491.

- Accuracy = (3,491 + 3,505) / 8,087 = **86.51%**
- Precision = 3,491 / 4,030 = **86.63%**
- Recall = 3,491 / 4,043 = **86.35%**
- F1 = 6,982 / 8,073 = **86.49%**

---

## 9. Results

### 9.1 Six paper classifiers on TF-IDF features (test set, OR = positive)

| Model | Acc. (%) | Prec. (%) | Recall (%) | F1 (%) | ROC-AUC | Time (s) |
|---|---|---|---|---|---|---|
| **Support Vector Machine** | **86.51** | 86.63 | 86.35 | 86.49 | 0.9392 | 1102.27 |
| Logistic Regression | 86.42 | 85.70 | 87.44 | 86.56 | 0.9356 | 0.49 |
| Random Forest | 84.60 | 89.01 | 78.95 | 83.68 | 0.9265 | 22.53 |
| Naive Bayes | 83.96 | 88.16 | 78.46 | 83.03 | 0.9263 | 0.20 |
| Decision Tree | 73.56 | 73.71 | 73.24 | 73.47 | 0.7356 | 12.44 |
| KNN (k = 5) | 58.41 | 87.86 | 19.52 | 31.94 | 0.7569 | 7.17 |

### 9.2 Confusion matrices

| Model | True CG | Genuine flagged as OR (FP) | Fake missed as CG (FN) | True OR |
|---|---|---|---|---|
| SVM | 3,505 | 539 | 552 | 3,491 |
| Logistic Regression | 3,454 | 590 | 508 | 3,535 |
| Random Forest | 3,650 | 394 | 851 | 3,192 |
| Naive Bayes | 3,618 | 426 | 871 | 3,172 |
| Decision Tree | 2,988 | 1,056 | 1,082 | 2,961 |
| KNN | 3,935 | 109 | 3,254 | 789 |

- SVM and Logistic Regression make **balanced** errors.
- Random Forest and Naive Bayes are more cautious about accusing genuine reviews but miss more fake ones.
- **KNN is the extreme case:** it labels almost everything as CG and catches only 789 of 4,043 OR reviews (recall 19.52%). Its 87.86% precision looks good, which is why accuracy and precision alone can hide a failing model.

### 9.3 Supplementary Bag-of-Words experiment

| Model | Acc. | Prec. | Recall | F1 | Time (s) |
|---|---|---|---|---|---|
| Logistic Regression | 0.8640 | 0.8745 | 0.8499 | 0.8620 | 1.02 |
| SVM | 0.8520 | 0.8687 | 0.8293 | 0.8485 | 2962.10 |
| Random Forest | 0.8368 | 0.9001 | 0.7576 | 0.8227 | 23.72 |
| Naive Bayes | 0.8277 | 0.8681 | 0.7729 | 0.8177 | 0.19 |
| Decision Tree | 0.7191 | 0.7368 | 0.6814 | 0.7080 | 11.34 |
| KNN | 0.5997 | 0.7512 | 0.2980 | 0.4268 | 3.46 |

TF-IDF was better than Bag of Words for SVM (86.51% vs 85.20%) and gave essentially identical accuracy for Logistic Regression (86.42% vs 86.40%). Logistic Regression was the best BoW model and was far faster than the SVM (about 1 second versus almost 50 minutes).

> **Note:** the paper reports a single set of results and does not state which feature type produced them, so this table is **not** a one-to-one reproduction of the paper's Table 2.

### 9.4 Error analysis

The SVM misclassified **1,091 of 8,087** test reviews (13.49%): 539 genuine reviews flagged as fake and 552 fake reviews missed. Sampled errors show two patterns: short reviews with generic wording that were predicted as fake, and fluent, enthusiastic fake reviews that read like genuine ones. Labels and review language can be noisy, so not every error is necessarily a model fault.

---

## 10. Comparison with the Paper

Difference = our result − paper result, in percentage points (pp). Negative means our score is lower.

### Best model (SVM)

| Metric | Paper (%) | Ours (%) | Difference (pp) |
|---|---|---|---|
| Accuracy | 88.50 | 86.51 | −1.99 |
| Precision | 88.20 | 86.63 | −1.57 |
| Recall | 88.70 | 86.35 | −2.35 |
| F1-score | 88.40 | 86.49 | −1.91 |

### All six models

| Model | Paper Acc. | Our Acc. | Diff (pp) | Paper F1 | Our F1 | Diff (pp) |
|---|---|---|---|---|---|---|
| SVM | 88.5 | 86.51 | −1.99 | 88.4 | 86.49 | −1.91 |
| Logistic Regression | 86.0 | 86.42 | +0.42 | 86.0 | 86.56 | +0.56 |
| Random Forest | 85.4 | 84.60 | −0.80 | 85.4 | 83.68 | −1.72 |
| Naive Bayes | 85.0 | 83.96 | −1.04 | 85.0 | 83.03 | −1.97 |
| Decision Tree | 82.3 | 73.56 | −8.74 | 82.3 | 73.47 | −8.83 |
| KNN | 79.1 | 58.41 | −20.69 | 79.1 | 31.94 | −47.16 |

### Did we match the paper?

**Partly.** Logistic Regression matched closely, the SVM was 1.99 pp lower, and Random Forest and Naive Bayes were within about 1 pp. Decision Tree and KNN were far lower. Importantly, **the ranking of the six models is exactly the same as the paper's.**

### Possible reasons for the differences

We cannot prove any single cause, but these are plausible:

1. The paper does not state most hyperparameters, so our assumed settings can differ.
2. Different vectorizer settings and tokenisation: our vocabulary is 22,807 terms versus about 47,000 in the paper.
3. The paper does not say which feature representation produced each table row.
4. Different train/test split and random seed.
5. Different library versions.
6. Our Decision Tree was unrestricted and can overfit; a tuned depth could score higher.
7. KNN with Euclidean distance on high-dimensional sparse TF-IDF vectors is known to work poorly.
8. Random Forest, Naive Bayes and KNN show a clear precision/recall imbalance in our run, whereas the paper's precision and recall are almost equal for every model, which suggests a different configuration or averaging method.

### Weaknesses noticed in the paper

- Only one dataset and one split, with no standard deviation or repeated runs.
- Missing details prevent exact replication.
- Reported precision and recall are very close for all models, which is unusual and unexplained.
- The dataset is perfectly balanced, which is not what a real marketplace looks like.

---

## 11. Bonus: Neural Network (MLP)

As the optional improvement, we trained a feed-forward MLP: one hidden layer of 64 ReLU neurons, Adam optimiser, early stopping on a 10% validation split, with its own TF-IDF vectorizer limited to 20,000 features with `min_df = 2` (12,328 input features). The six baseline models were not changed.

- Training stopped after **10 iterations**; the best validation score was 0.8822 (at iteration 4) and the final loss was about 0.174.
- The validation score peaked early while the training loss kept falling, which indicates over-fitting after a few epochs, so early stopping was useful.

| Model | Acc. (%) | Prec. (%) | Recall (%) | F1 (%) | ROC-AUC | Time (s) |
|---|---|---|---|---|---|---|
| **MLP (bonus)** | **87.40** | 88.01 | 86.59 | 87.30 | **0.9462** | 83.47 |
| SVM (our best baseline) | 86.51 | 86.63 | 86.35 | 86.49 | 0.9392 | 1102.27 |
| SVM (paper) | 88.50 | 88.20 | 88.70 | 88.40 | – | – |

The MLP achieved the highest accuracy, F1 and ROC-AUC of every model we trained: **+0.89 pp accuracy and +0.81 pp F1 over our SVM**, while still 1.10 pp below the paper's SVM accuracy. It also trained about **13× faster** than our SVM. Because the MLP uses a different vocabulary from the baselines, this comparison is indicative rather than strictly controlled.

---

## 12. Key Findings

1. **Linear models are strong baselines for review text.** SVM and Logistic Regression lead, and Logistic Regression is nearly as accurate as the SVM at a tiny fraction of the training time (0.49 s vs 1,102 s).
2. **Reproducing a paper depends on details that are often left out.** Missing hyperparameters and vectorizer settings are the most likely cause of the gaps, especially for Decision Tree and KNN.
3. **Accuracy alone can hide failures.** KNN has 87.86% precision but only 19.52% recall.
4. **TF-IDF beat Bag of Words for most models**, notably the SVM.
5. **A small neural network can beat the SVM** here at a fraction of the training cost.

---

## 13. Assumptions and Design Decisions

- scikit-learn default vectorizer settings, since the paper gives none (vocabulary 22,807 terms vs about 47,000 in the paper).
- Model hyperparameters marked "Assumption" in [Section 7](#7-models-and-hyperparameters) are our own choices.
- All six main models use TF-IDF; Bag of Words is a supplementary experiment.
- Precision, recall and F1 are **binary scores for the OR class**.
- The 12 duplicate rows were kept so the dataset size matches the paper (40,432).
- The MLP uses its own TF-IDF vectorizer (20,000 max features, `min_df = 2`).
- Seed 42 was used everywhere (NumPy, train/test split and all models). The paper does not state its seed.

---

## 14. Limitations

- **Single split, single seed.** All results come from one 80:20 split with seed 42, so run-to-run variation cannot be quantified. The paper also reports one split.
- **No hyperparameter tuning.** Models use default or assumed settings, which probably under-serves Decision Tree and KNN.
- **Label meaning needs verification.** The paper and our notebook treat CG as genuine and OR as deceptive. Public documentation of this widely used dataset, as we understand it, describes CG as *computer-generated* and OR as *original (human-written)*, which would reverse the positive class. We did not verify this against the dataset card. Accuracy and ROC-AUC would not change, but fake-class precision, recall and F1 would swap with the genuine-class values in the classification reports. This should be checked before drawing real-world conclusions.
- **Duplicates.** 12 exact duplicate rows were kept and could slightly inflate scores if they fall in both splits.
- **Dataset realism.** A balanced, curated dataset may not represent real marketplace data and may not generalise to other platforms or newer text-generation methods.
- **Compute.** The linear SVM took about 18 minutes on TF-IDF and about 49 minutes on Bag of Words, which limits repeated experiments.

---

## 15. Future Work

- Run 3–5 seeds or k-fold cross-validation and report mean ± standard deviation.
- Tune key hyperparameters (SVM `C`, tree depth, KNN distance metric, n-gram range, max features) with grid or random search.
- Compare `criterion="gini"` for the Decision Tree and an RBF kernel for the SVM.
- Try faster linear SVM implementations (for example `LinearSVC`) and class-weighting or threshold tuning to control false accusations of genuine reviewers.
- Add word embeddings or transformer features, and test on a second, imbalanced and more recent dataset.

---

## 16. Repository Structure

```text
.
├── README.md
├── ML_PROJECT.ipynb              # Full notebook: preprocessing, features, models, evaluation
├── ML_Project_Report.docx        # Full semester project report
├── fake reviews dataset.csv      # Dataset (download from Kaggle, see below)
└── requirements.txt              # Python dependencies (optional, see Section 17)
```

Adjust this tree to match the files you actually commit.

---

## 17. Installation and Usage

### Requirements

- Python 3.x
- Libraries: `pandas`, `numpy`, `matplotlib`, `seaborn`, `scikit-learn`, `nltk`, `jupyter`

```bash
# 1. Clone the repository
git clone <your-repository-url>
cd <your-repository-folder>

# 2. (Optional) create a virtual environment
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install pandas numpy matplotlib seaborn scikit-learn nltk jupyter

# 4. Download the NLTK resources
python -c "import nltk; [nltk.download(r) for r in ['punkt','punkt_tab','stopwords','wordnet','omw-1.4']]"
```

### Dataset

Download the fake reviews dataset (the Amazon reviews file used by the paper, named `fake reviews dataset.csv`) from Kaggle and place it in the project root next to the notebook.

### Run

```bash
jupyter notebook ML_PROJECT.ipynb
```

Run all cells in order. Note that the **linear SVM is slow** (about 18 minutes on TF-IDF and about 49 minutes on Bag of Words in our run, mainly because `probability=True` triggers internal cross-validation). The other models finish in seconds to under a minute.

---

## 18. Reproducibility

| Item | Details |
|---|---|
| Language / environment | Python, Jupyter notebook (`ML_PROJECT.ipynb`) |
| Libraries | pandas, NumPy, matplotlib, seaborn, scikit-learn, NLTK |
| NLTK resources | punkt, punkt_tab, stopwords, wordnet, omw-1.4 |
| Random seed | 42 (NumPy, train/test split and all models) |
| Split | Stratified 80:20 → 32,345 train / 8,087 test |
| Fitting rule | Vectorizers fitted on training text only |
| Hardware | Not recorded in the notebook log; timings are for reference only |

Results may differ slightly with other library versions or hardware.

---

## 19. Team

| No. | Student Name | Roll Number |
|---|---|---|
| 1 | Aairus Irfan | 24F-0043 |
| 2 | Huzaifa Waqar | 24F-0013 |
| 3 | Shiraz Ahmad | 23F-0001 |

**Instructor:** Ms. Esha Iftikhar
**Course:** CL3001 – Machine Learning Lab
**Submission date:** 29 November 2026

---

## 20. References

1. A. Gupta, A. Kumar, M. Danish and S. Pachauri, "Automated Detection of Deceptive Online Product Reviews Using Supervised Learning Techniques," *IRE Journals*, vol. 9, issue 10, Apr. 2026. DOI: 10.64388/IREV9I10-1716505.
2. F. Pedregosa et al., "Scikit-learn: Machine Learning in Python," *Journal of Machine Learning Research*, 12, 2825–2830, 2011. https://scikit-learn.org
3. S. Bird, E. Klein and E. Loper, *Natural Language Processing with Python*, O'Reilly Media, 2009. NLTK: https://www.nltk.org

---

## 21. Academic Integrity

This project was completed as coursework for CL3001. The reported numbers are honest measurements from a single run of our own code. Where our results differ from the published paper, the differences are reported and analysed rather than adjusted.
