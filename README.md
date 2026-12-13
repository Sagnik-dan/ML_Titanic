# Titanic Survival Prediction — Machine Learning Journey

A hands-on machine learning project using the Titanic dataset to explore data analysis, preprocessing, feature engineering, classification algorithms, model evaluation, and hyperparameter tuning.

The primary objective is to predict whether a passenger survived the Titanic disaster using passenger attributes such as age, gender, passenger class, fare, and family information.

This project focuses not only on building predictive models but also on understanding the reasoning behind each step, experimenting with different approaches, and evaluating their impact on model performance.

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [Dataset Exploration and Understanding](#2-dataset-exploration-and-understanding)
3. [Missing Value Analysis](#3-missing-value-analysis)
4. [Feature Engineering](#4-feature-engineering)
5. [Exploratory Data Analysis and Survival Patterns](#5-exploratory-data-analysis-and-survival-patterns)
6. [Feature Selection](#6-feature-selection)
7. [Train-Test Split](#7-train-test-split)
8. [Data Preprocessing](#8-data-preprocessing)
9. [Logistic Regression](#9-logistic-regression)
10. [Classification Threshold Experimentation](#10-classification-threshold-experimentation)
11. [Decision Tree Classifier](#11-decision-tree-classifier)
12. [Decision Tree Hyperparameter Experiments](#12-decision-tree-hyperparameter-experiments)
13. [Cross-Validation](#13-cross-validation)
14. [Random Forest Classifier](#14-random-forest-classifier)
15. [Random Forest Hyperparameter Experiments](#15-random-forest-hyperparameter-experiments)
16. [Model Performance Comparison](#16-model-performance-comparison)
17. [Current Best Result](#17-current-best-result)
18. [Future Improvements](#18-future-improvements)

---

## 1. Project Overview

The project follows an incremental machine learning workflow:

- Understand the dataset before modifying it.
- Investigate missing values and their potential implications.
- Engineer useful features from existing columns.
- Explore relationships between passenger attributes and survival.
- Prepare data for machine learning algorithms.
- Train multiple classification models.
- Evaluate models using several performance metrics.
- Experiment with hyperparameters and understand their effects.

The three primary algorithms explored are:

- Logistic Regression
- Decision Tree Classifier
- Random Forest Classifier

**Dataset:** Titanic dataset from Seaborn.

**Libraries used:**
- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn

---

## 2. Dataset Exploration and Understanding

The initial dataset contains:

- **891 observations**
- **22 features**

The first step was understanding what each column represented and identifying the different types of variables.

The dataset contains numerical, categorical, and Boolean features.

Some important observations:

- `survived` is the target variable.
- `pclass` represents passenger class.
- `sex` represents passenger gender.
- `sibsp` represents siblings and spouses aboard.
- `parch` represents parents and children aboard.
- `fare` represents the passenger fare.
- `embarked` represents the port of embarkation.

We also identified columns that contained overlapping information, such as `class` and `pclass`, and `embark_town` and `embarked`.

**Conclusion:** Understanding the meaning and relationships between features is essential before deciding how to preprocess or use them.

---

## 3. Missing Value Analysis

We investigated missing values in the dataset.

| Feature | Missing values | Percentage |
|---|---:|---:|
| Age | 177 | 19.85% |
| Deck | 688 | 77.21% |
| Embarked | 2 | 0.22% |
| Embark_town | 2 | 0.22% |

### Age

Age had approximately 20% missing values.

We investigated age distributions across passenger classes and gender.

Median age by passenger class:

| Passenger class | Median age |
|---|---:|
| First | 37 |
| Second | 29 |
| Third | 24 |

We further investigated median age by passenger class and gender and used group-wise median imputation.

This allowed missing ages to be filled using the median of passengers belonging to the same passenger class and gender group.

### Deck

Deck had approximately 77% missing values.

We investigated its relationship with passenger class and survival.

The missingness was heavily concentrated in second and third class passengers.

Rather than assuming that missing deck information had a particular cause, we treated missingness itself as potentially informative.

### Embarked

Only two values were missing, so this feature required minimal preprocessing.

**Conclusion:** Missing values should not be handled uniformly. The appropriate strategy depends on the feature, its distribution, and the amount and pattern of missingness.

---

## 4. Feature Engineering

We investigated whether existing features could be combined to produce more useful information.

### Family Members

Created a new feature:

`familyMembers = sibsp + parch`

This represents the number of relatives accompanying a passenger, excluding the passenger themselves.

### Alone

Investigated the relationship between `alone`, `sibsp`, and `parch`.

We found that:

- `sibsp = 0` and `parch = 0` corresponded to travelling alone.
- A positive sum of `sibsp + parch` corresponded to travelling with family.

This revealed that `alone` is derivable from the other two features.

### Age Groups

Investigated grouping age into intervals to understand how survival rates varied across different age ranges.

**Conclusion:** Feature engineering can expose patterns that are not immediately obvious from individual columns. However, derived and redundant features should be evaluated carefully before including them in a model.

---

## 5. Exploratory Data Analysis and Survival Patterns

We explored the relationships between different passenger attributes and survival.

### Gender and Survival

| Gender | Passengers | Survivors | Survival rate |
|---|---:|---:|---:|
| Male | 577 | 109 | 18.89% |
| Female | 314 | 233 | 74.20% |

Gender showed a particularly strong relationship with survival.

We also examined survival rates across passenger classes and observed that the difference between male and female survival rates persisted within each class.

### Age and Survival

We grouped passengers into age intervals and compared their survival rates.

Children generally showed higher survival rates than many adult age groups, although survival also varied with gender and passenger class.

### Family Size and Survival

We investigated the number of relatives accompanying each passenger.

Passengers travelling with smaller families generally showed higher survival rates than passengers travelling alone or with larger families in this dataset.

However, some family-size groups had very few observations, so their survival rates should be interpreted cautiously.

### Deck Information and Survival

We compared survival rates between passengers with known and missing deck information.

We also investigated this relationship within passenger classes to avoid relying exclusively on potentially misleading aggregate comparisons.

### Fare and Survival

Fare showed a strongly right-skewed distribution.

Important statistics:

| Statistic | Value |
|---|---:|
| Mean | 32.20 |
| Median | 14.45 |
| Standard deviation | 49.69 |
| Minimum | 0 |
| Maximum | 512.33 |
| Q1 | 7.91 |
| Q3 | 31.00 |
| IQR | 23.09 |
| Number of outliers | 116 |

We investigated fare distributions across passenger classes and gender.

Higher fares were associated with different survival patterns, but fare was not treated as a replacement for passenger class.

**Conclusion:** Exploratory analysis helped identify potentially useful predictive features and understand interactions between variables. Observed associations were not automatically interpreted as causal relationships.

---

## 6. Feature Selection

After exploring the dataset, we selected an initial set of candidate features.

The selected features were:

- `pclass`
- `sex`
- `age`
- `sibsp`
- `parch`
- `fare`
- `embarked`
- `alone`
- `deckMissing`
- `familyMembers`

Some columns were excluded because they were redundant or unsuitable:

- `class`: duplicate representation of passenger class.
- `embark_town`: duplicate representation of embarkation port.
- `alive`: directly represents the target and would cause data leakage.
- `deckInformation`: redundant with the `deckMissing` indicator.

The target variable was:

`survived`

**Conclusion:** Feature selection should consider predictive relevance, redundancy, and data leakage rather than simply including every available column.

---

## 7. Train-Test Split

We split the dataset into training and testing sets using an 80:20 ratio.

Stratification was applied using the target variable to preserve the survival distribution in both sets.

| Dataset | Observations |
|---|---:|
| Training | 712 |
| Testing | 179 |
| Total | 891 |

The original survival distribution was approximately:

- Did not survive: 61.62%
- Survived: 38.38%

The training and testing sets maintained similar proportions.

**Conclusion:** Stratified splitting helps ensure that both datasets represent the target distribution reasonably well.

---

## 8. Data Preprocessing

Before training the models, we converted the selected features into numerical representations.

### Binary Encoding

The `sex` feature was converted into a binary feature:

- Male = 1
- Female = 0

Boolean features were converted into integer representations.

### One-Hot Encoding

The `embarked` feature was one-hot encoded into:

- `embarked_S`
- `embarked_C`
- `embarked_Q`

### Standardization

We applied `StandardScaler` to the following numerical features:

- `age`
- `fare`
- `sibsp`
- `parch`
- `familyMembers`

The scaler was fitted on the training data and then applied to the testing data.

The final feature matrix contained 12 numerical features.

**Conclusion:** Encoding converts categorical variables into numerical representations, while standardization helps numerical features operate on comparable scales. Transformations must be learned from training data and consistently applied to testing data.

---

## 9. Logistic Regression

Logistic Regression was our first classification model.

We trained the model using the preprocessed training dataset and generated both:

- Class predictions using `predict()`.
- Survival probabilities using `predict_proba()`.

We evaluated the model using:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion matrix

### Results

| Metric | Score |
|---|---:|
| Accuracy | 80.45% |
| Precision | 75.76% |
| Recall | 72.46% |
| F1-score | 74.07% |

Confusion matrix:

| | Predicted died | Predicted survived |
|---|---:|---:|
| Actual died | 94 | 16 |
| Actual survived | 19 | 50 |

**Conclusion:** Logistic Regression provided a useful baseline and achieved balanced performance across precision and recall.

---

## 10. Classification Threshold Experimentation

Instead of relying exclusively on the default classification threshold of 0.5, we experimented with different thresholds using the predicted survival probabilities.

We tested thresholds ranging from 0.2 to 0.8.

Important observations:

- Lower thresholds increased recall but generally reduced precision.
- Higher thresholds increased precision but generally reduced recall.
- The default threshold of 0.5 achieved the highest F1-score among the tested thresholds.
- A threshold of 0.6 achieved the highest accuracy among the tested thresholds.

This demonstrated that the classification threshold influences the balance between false positives and false negatives without retraining the model.

**Conclusion:** Threshold selection should depend on the objective of the classification task, rather than assuming that 0.5 is always optimal.

---

## 11. Decision Tree Classifier

We then introduced Decision Trees.

A Decision Tree makes predictions by recursively splitting observations according to feature values.

We explored Gini impurity:

\[
Gini = 1-\sum_{i=1}^{n}p_i^2
\]

Gini impurity measures how mixed the classes are within a node.

We trained an initial Decision Tree without restricting its depth.

### Baseline Results

| Metric | Score |
|---|---:|
| Accuracy | 72.07% |
| Precision | 64.18% |
| Recall | 62.32% |
| F1-score | 63.24% |

The initial tree had:

- Depth: 18
- Leaves: 167
- Nodes: 333

We also examined feature importance.

Gender, age, and fare were among the most important features in this particular tree.

**Conclusion:** An unrestricted Decision Tree can become complex and may not generalize as well as expected.

---

## 12. Decision Tree Hyperparameter Experiments

We investigated how restricting tree complexity affects performance.

### Maximum Depth

Tested different values of `max_depth`.

The best test accuracy among the tested configurations was achieved at:

`max_depth = 3`

Accuracy: **80.45%**

This demonstrated that restricting tree depth could improve generalization compared with the unrestricted baseline.

### Minimum Samples Split

Investigated `min_samples_split`, which controls the minimum number of observations required for a node to be eligible for splitting.

Increasing this parameter reduced tree complexity, but did not consistently improve test performance.

### Minimum Samples Leaf

Investigated `min_samples_leaf`, which controls the minimum number of observations required in a leaf node.

Larger values restricted the creation of very small leaves.

**Conclusion:** Tree complexity needs to be controlled carefully. A more restrictive tree is not automatically a better tree; the optimal configuration depends on the dataset.

---

## 13. Cross-Validation

We introduced Stratified K-Fold Cross-Validation to evaluate Decision Tree configurations more reliably.

We used five folds.

Each iteration trained on approximately 80% of the training data and validated on the remaining 20%, maintaining class proportions.

We compared different maximum depths.

The best mean cross-validation accuracy among the tested depths was achieved at:

`max_depth = 6`

Mean accuracy: **81.60%**

This was different from the depth that performed best on our single test split.

**Conclusion:** Cross-validation provides a more reliable basis for model selection than repeatedly relying on a single validation split. It also highlights how model performance can vary depending on the particular observations used for validation.

---

## 14. Random Forest Classifier

We moved from a single Decision Tree to Random Forest.

Random Forest is an ensemble learning algorithm that combines predictions from multiple Decision Trees.

We explored two important sources of randomness:

### Bootstrap Sampling

Each tree receives a randomly sampled training dataset, with replacement.

For a training set of 712 observations, a bootstrap sample of 712 draws contains approximately 63.2% unique observations on average.

### Random Feature Selection

At each split, the algorithm considers a randomly selected subset of features.

This helps introduce diversity between trees and reduces the correlation between individual tree predictions.

### Out-of-Bag Evaluation

We enabled:

`oob_score=True`

Observations excluded from a particular tree's bootstrap sample can be used to evaluate that tree's predictions.

Combining these predictions produces the Out-of-Bag (OOB) score.

### Initial Random Forest Results

We trained a Random Forest with 100 trees.

| Metric | Score |
|---|---:|
| OOB Accuracy | 80.90% |
| Test Accuracy | 78.21% |
| Precision | 72.06% |
| Recall | 71.01% |
| F1-score | 71.53% |

**Conclusion:** Random Forest introduced ensemble learning, bootstrap sampling, feature randomness, and OOB evaluation.

---

## 15. Random Forest Hyperparameter Experiments

We experimented with several Random Forest hyperparameters to understand their influence on model performance.

### 15.1 Number of Estimators (`n_estimators`)

Tested:

`[50, 100, 200, 300, 500]`

Increasing the number of trees generally improved the stability of the ensemble, although test accuracy did not increase monotonically.

The highest test accuracy among these configurations was 78.77%, achieved at 300 and 500 trees.

### 15.2 Maximum Features (`max_features`)

Tested:

`[2, 3, 4, 6, 8, 10, 12]`

We investigated the trade-off between individual tree strength and ensemble diversity.

Interestingly, increasing the number of features considered at each split improved performance in our experiment.

The best result was achieved with:

`max_features = 12`

Test accuracy: **79.89%**

This showed that greater feature randomness does not necessarily guarantee better performance.

### 15.3 Maximum Depth (`max_depth`)

Tested:

`[2, 3, 4, 5, 6, 8, 10, 12, None]`

We observed that training accuracy increased as tree depth increased, while test accuracy fluctuated.

The best test accuracy was achieved at:

`max_depth = 4`

Test accuracy: **80.45%**

This illustrated the effect of tree complexity and the potential for overfitting.

### 15.4 Minimum Samples Leaf (`min_samples_leaf`)

Tested:

`[1, 2, 3, 5, 8, 10, 15, 20, 25, 30]`

Increasing the minimum leaf size generally reduced training accuracy.

However, test accuracy did not improve consistently.

The highest test accuracy was 80.45%, achieved at:

`min_samples_leaf = 1, 15, 20`

### 15.5 Minimum Samples Split (`min_samples_split`)

Tested:

`[2, 5, 10, 15, 20, 30, 40, 50, 60]`

Increasing this parameter reduced training accuracy, but did not improve test accuracy.

The highest test accuracy was 80.45%, achieved at:

`min_samples_split = 2, 5`

**Overall conclusion:** Hyperparameter tuning is an empirical process. The effect of a parameter depends on the other parameters, the dataset, and the evaluation method. A theoretically reasonable change does not necessarily improve actual model performance.

---

## 16. Model Performance Comparison

The three primary models produced the following results:

| Model | Accuracy | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|
| Logistic Regression | 80.45% | 75.76% | 72.46% | **74.07%** |
| Decision Tree (depth 3) | 80.45% | **80.36%** | 65.22% | 72.00% |
| Random Forest (initial, 100 trees) | 78.21% | 72.06% | 71.01% | 71.53% |

The initial Random Forest did not outperform Logistic Regression or the tuned Decision Tree.

However, after experimenting with its hyperparameters, we achieved a Random Forest configuration with 80.45% test accuracy.

---

## 17. Current Best Result

Our best observed test accuracy so far is:

**80.45%**

This was achieved by multiple configurations, including:

- Decision Tree with `max_depth=3`.
- Random Forest with `n_estimators=300`, `max_features=12`, `max_depth=4`, `min_samples_leaf=1`, and `min_samples_split=2`.

For the Random Forest configuration above:

| Metric | Score |
|---|---:|
| Accuracy | **80.45%** |
| Precision | 85.42% |
| Recall | 59.42% |
| F1-score | 70.09% |
| OOB Accuracy | 82.16% |

Although this configuration achieved the highest observed accuracy, its recall is relatively low.

Logistic Regression currently has the highest F1-score among the three primary models, at 74.07%.

Therefore, the best model depends on which evaluation metric is prioritized.

**Important evaluation note:** The test set was used repeatedly during experimentation and hyperparameter selection. Its results should therefore be treated as exploratory rather than as an unbiased final estimate of generalization performance.

---

## 18. Future Improvements

The project is still ongoing. The next steps include:

### 1. Systematic Hyperparameter Tuning

Use `GridSearchCV` to evaluate combinations of Random Forest hyperparameters using cross-validation.

This will help identify configurations that perform consistently across different data splits.

### 2. Improved Preprocessing Pipeline

Move preprocessing into Scikit-learn pipelines using `Pipeline` and `ColumnTransformer`.

This will ensure that imputation, encoding, and scaling are fitted independently within each cross-validation training fold, preventing data leakage.

### 3. Additional Classification Algorithms

Explore other classification algorithms, such as:

- Support Vector Machines (SVM)
- K-Nearest Neighbors (KNN)
- Gradient Boosting
- XGBoost

### 4. Feature Selection and Feature Importance

Investigate:

- Permutation importance
- Feature correlation
- Recursive Feature Elimination
- The effect of removing redundant features

### 5. Class Imbalance and Threshold Optimization

Explore class weighting and threshold selection using validation data rather than the test set.

### 6. More Reliable Final Evaluation

Reserve an untouched final test set and use cross-validation on the training data for model selection.

Evaluate the final model only after the experimentation and tuning process is complete.

---

## Final Note

This project is an ongoing learning exercise focused on understanding the machine learning workflow rather than simply maximizing a leaderboard score.

The notebook documents the experiments, observations, mathematical concepts, and decisions made throughout the process.

The emphasis is on understanding **why a model behaves the way it does**, how preprocessing and feature engineering affect predictions, and how model complexity influences generalization.

