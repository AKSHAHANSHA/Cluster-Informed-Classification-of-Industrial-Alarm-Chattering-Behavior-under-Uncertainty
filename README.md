# Alarm Chattering Behavior Classification System
### RDMU Group Project 2 — Technical Documentation

---

## Table of Contents

1. [Project Description](#1-project-description)
2. [Objectives](#2-objectives)
3. [System Architecture Overview](#3-system-architecture-overview)
4. [Dataset Specification](#4-dataset-specification)
5. [Feature Engineering Pipeline](#5-feature-engineering-pipeline)
6. [Methodology](#6-methodology)
   - 6.1 [Data Preprocessing & Encoding](#61-data-preprocessing--encoding)
   - 6.2 [Class Imbalance Handling](#62-class-imbalance-handling)
   - 6.3 [Model Training](#63-model-training)
   - 6.4 [Hyperparameter Optimization](#64-hyperparameter-optimization)
7. [Evaluation Framework](#7-evaluation-framework)
8. [Results Summary](#8-results-summary)
9. [Interactive Decision Support System](#9-interactive-decision-support-system)
10. [Project Structure](#10-project-structure)
11. [Dependencies & Environment](#11-dependencies--environment)
12. [Execution Workflow](#12-execution-workflow)
13. [Key Findings & Technical Insights](#13-key-findings--technical-insights)
14. [Recommendations for Extension](#14-recommendations-for-extension)

---

## 1. Project Description

This project develops a machine learning-based **Alarm Chattering Behavior (CHB) Classification System** for industrial alarm management. Alarm chattering — defined as an alarm activating and deactivating repeatedly within a short time window — is a critical operational problem in process industries. It masks genuine fault signals, induces operator fatigue, and degrades system reliability.

The system ingests structured alarm log data, engineers temporal and statistical features, handles severe class imbalance through cluster-based resampling, and trains multiple classification models to predict whether a given alarm event constitutes chattering behavior. The final deliverable includes an interactive dashboard enabling decision-makers to tune prediction thresholds and evaluate precision-recall trade-offs in real time.

> **Domain:** Industrial Alarm Management, Fault Detection, Predictive Maintenance
> **Scope:** Binary classification of alarm events into chattering (`CHB = 1`) vs. normal (`CHB = 0`)
> **Data Scale:** 5,000 synthetic alarm records spanning approximately 150 days

---

## 2. Objectives

| # | Objective | Description |
|---|-----------|-------------|
| 1 | **Predictive Classification** | Build a robust model to classify alarm chattering events with high recall on the minority class |
| 2 | **Imbalance Mitigation** | Address severe class imbalance (84.4% vs. 15.6%) using cluster-informed resampling strategies |
| 3 | **Multi-Model Benchmarking** | Train and compare five classification algorithms under standardized evaluation conditions |
| 4 | **Threshold Optimization** | Enable decision-makers to tune the decision boundary to align with operational risk tolerance |
| 5 | **Decision Support Interface** | Deliver an interactive, browser-based dashboard for real-time model evaluation and threshold exploration |
| 6 | **Reproducibility** | Ensure deterministic outputs through fixed random seeds and documented pipelines |

---

## 3. System Architecture Overview

```
┌─────────────────────────────────────────────────────────────────────────┐
│                         RAW ALARM DATA                                  │
│                   RDMU_Dataset.csv (5,000 records)                      │
└────────────────────────────┬────────────────────────────────────────────┘
                             │
                             ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                   FEATURE ENGINEERING LAYER                             │
│  • Rolling Window Statistics (1min, 5min, 10min, 30min)                 │
│  • Interaction Features (Severity × Rolling Counts)                     │
│  • Cyclic Temporal Encoding (Hour → sin/cos)                            │
│  • Tag-Level Aggregations (avg ATD, time since last alarm)              │
└────────────────────────────┬────────────────────────────────────────────┘
                             │
                             ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                   PREPROCESSING LAYER                                   │
│  • One-Hot Encoding for Categorical Features                            │
│  • Stratified Train/Test Split (80% / 20%)                              │
│  • Final Feature Matrix: ~90+ encoded dimensions                        │
└──────────────┬──────────────────────────────┬───────────────────────────┘
               │                              │
               ▼                              ▼
┌──────────────────────────┐    ┌─────────────────────────────┐
│   APPROACH A             │    │   APPROACH B                │
│   3-Cluster KMeans       │    │   2-Cluster KMeans          │
│   Cluster-wise           │    │   Overlapping Region        │
│   Undersampling          │    │   Selective Resampling      │
└──────────────┬───────────┘    └───────────────┬─────────────┘
               │                                │
               └─────────────┬──────────────────┘
                             │
                             ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                   MODEL TRAINING LAYER                                  │
│  Decision Tree │ Logistic Regression │ Random Forest                   │
│  Gradient Boosting │ XGBoost                                            │
│  RandomizedSearchCV — 5-Fold Cross-Validation                           │
└────────────────────────────┬────────────────────────────────────────────┘
                             │
                             ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                   EVALUATION & DECISION SUPPORT                         │
│  • Classification Reports & Confusion Matrices                          │
│  • Probability Extraction & Threshold Tuning                            │
│  • Interactive Jupyter Dashboard (IPyWidgets + Plotly)                  │
│  • Web Application Dashboard (Jupyter-Dash + Bootstrap)                 │
│  • Results Persistence (SQLite)                                         │
└─────────────────────────────────────────────────────────────────────────┘
```

---

## 4. Dataset Specification

### 4.1 Overview

| Parameter | Value |
|-----------|-------|
| File | `RDMU_Dataset.csv` |
| Records | 5,000 |
| Features | 21 columns (20 features + 1 target) |
| Target Variable | `CHB` (Binary: 0 = Normal, 1 = Chattering) |
| Time Range | 2024-01-01 to 2024-05-29 (~150 days) |
| Data Type | Synthetically generated with domain-informed probability functions |

### 4.2 Class Distribution

| Class | Label | Count | Proportion |
|-------|-------|-------|------------|
| 0 | Normal (No CHB) | 4,222 | 84.44% |
| 1 | Chattering (CHB) | 778 | 15.56% |

> **Note:** The class imbalance ratio of approximately 5.4:1 introduces significant bias risk in naive classifiers and necessitates dedicated resampling strategies.

### 4.3 Feature Reference

| # | Feature | Type | Description |
|---|---------|------|-------------|
| 1 | `TagName` | Categorical | Alarm tag identifier (TAG001–TAG030) |
| 2 | `Severity` | Numerical | Alarm severity level (scale: 1–4) |
| 3 | `AlarmTagType` | Categorical | Alarm category (L = Level, P = Pressure, T = Temperature, F = Flow) |
| 4 | `GroupingOfAlarms` | Categorical | Subsystem grouping (Evap2, Evap3, Evap4, Evap3&4, Miscellaneous) |
| 5 | `ATD` | Numerical | Active Time Duration in minutes (range: 0.1–20.0) |
| 6 | `Month` | Categorical | Calendar month of event occurrence (1–12) |
| 7 | `Hour` | Categorical | Hour bin (0–6, 7–12, 13–18, 19–24) |
| 8 | `Week` | Categorical | Week of month (1–4) |
| 9 | `timestamp` | DateTime | Full event timestamp (YYYY-MM-DD HH:MM:SS) |
| 10 | `roll_count_30min` | Numerical | Rolling alarm count within 30-minute window |
| 11 | `roll_count_5min` | Numerical | Rolling alarm count within 5-minute window |
| 12 | `Severity_roll5` | Numerical | Interaction: Severity × roll_count_5min |
| 13 | `HourNumeric` | Numerical | Numeric hour midpoint (3, 9, 15, 21) |
| 14 | `Hour_sin` | Numerical | Sine-transformed hour (cyclic feature) |
| 15 | `Hour_cos` | Numerical | Cosine-transformed hour (cyclic feature) |
| 16 | `roll_count_1min` | Numerical | Rolling alarm count within 1-minute window |
| 17 | `roll_count_10min` | Numerical | Rolling alarm count within 10-minute window |
| 18 | `Severity_logRoll5` | Numerical | Interaction: Severity × log(roll_count_5min + 1) |
| 19 | `time_since_last` | Numerical | Minutes elapsed since last alarm per TagName |
| 20 | `avg_ATD_10min` | Numerical | Rolling average ATD in 10-minute window per TagName |
| **21** | **`CHB`** | **Binary Target** | **Chattering Behavior flag (0 = Normal, 1 = CHB)** |

---

## 5. Feature Engineering Pipeline

### 5.1 Synthetic Data Generation

The dataset was generated programmatically using a domain-informed CHB probability function:

- **Base CHB probability:** 5%
- **Severity modifier:** Higher severity increases CHB likelihood
- **Grouping modifier:** Evaporator subsystems (Evap2–Evap4) exhibit elevated CHB rates
- **Temporal modifiers:** Time-of-day and day-of-week influence applied

### 5.2 Rolling Window Statistics

Four rolling window aggregations are computed per alarm event to capture temporal alarm density:

| Window | Feature Name | Purpose |
|--------|-------------|---------|
| 1 minute | `roll_count_1min` | Ultra-short burst detection |
| 5 minutes | `roll_count_5min` | Chattering pattern detection |
| 10 minutes | `roll_count_10min` | Short-term flood detection |
| 30 minutes | `roll_count_30min` | Medium-term trend analysis |

### 5.3 Interaction Features

| Feature | Formula | Rationale |
|---------|---------|-----------|
| `Severity_roll5` | Severity × roll_count_5min | Captures high-severity alarm bursts |
| `Severity_logRoll5` | Severity × log(roll_count_5min + 1) | Log-dampened interaction for non-linear severity-frequency coupling |

### 5.4 Cyclic Temporal Encoding

Hour bins are encoded as sine/cosine pairs to preserve cyclic continuity (hour 23 is close to hour 0):

```
HourNumeric → {3, 9, 15, 21}
Hour_sin = sin(2π × HourNumeric / 24)
Hour_cos = cos(2π × HourNumeric / 24)
```

### 5.5 Tag-Level Aggregations

| Feature | Description |
|---------|-------------|
| `time_since_last` | Minutes since the previous alarm event for the same `TagName` |
| `avg_ATD_10min` | Rolling mean of ATD within a 10-minute window per `TagName` |

### 5.6 Categorical Encoding

One-hot encoding is applied to: `TagName`, `AlarmTagType`, `GroupingOfAlarms`, and `Hour`.
Post-encoding, the feature matrix expands to approximately **90+ dimensions**.

---

## 6. Methodology

### 6.1 Data Preprocessing & Encoding

1. Load raw CSV dataset
2. Parse `timestamp` field to datetime
3. Apply feature engineering (Section 5)
4. Apply one-hot encoding to categorical columns
5. Separate features (`X`) and target (`y = CHB`)
6. Stratified train/test split: **80% training (4,000)** / **20% test (1,000)**
   `random_state=42` for reproducibility

### 6.2 Class Imbalance Handling

Two independent cluster-based resampling strategies are evaluated:

#### Approach A — 3-Cluster KMeans Undersampling

1. Apply KMeans clustering (`k=3`, `random_state=42`) on training features
2. Compute per-cluster minority class ratio
3. Undersample the majority class within each cluster to match the minority count
4. Concatenate balanced cluster subsets into the final training set

**Pre-balancing Cluster Distribution:**

| Cluster | Total Samples | Minority (CHB=1) | Majority (CHB=0) | Minority Ratio |
|---------|--------------|------------------|------------------|----------------|
| 0 | 3,851 | 598 | 3,253 | 15.5% |
| 1 | 2 | 0 | 2 | 0.0% |
| 2 | 147 | 24 | 123 | 16.3% |

Post-balancing: Approximately **50/50** minority-majority split in training data.

#### Approach B — 2-Cluster Overlapping Region Resampling

1. Apply KMeans clustering (`k=2`)
2. Identify **overlapping clusters** — clusters where minority class ratio falls between 0.3 and 0.7
3. Apply selective undersampling only within overlapping regions
4. Preserves a higher volume of training data compared to Approach A

> Approach B is designed for scenarios where aggressive undersampling in Approach A results in excessive information loss.

### 6.3 Model Training

Five classifiers are trained on the balanced training set:

| Model | Algorithm Family | Key Characteristics |
|-------|-----------------|---------------------|
| **Decision Tree** | Single tree | Interpretable, prone to overfitting |
| **Logistic Regression** | Linear | Fast baseline, assumes linear separability |
| **Random Forest** | Bagging ensemble | Robust, handles non-linearity, resistant to overfitting |
| **Gradient Boosting** | Sequential ensemble | Strong performance on imbalanced data |
| **XGBoost** | Regularized boosting | State-of-the-art gradient boosting with regularization |

### 6.4 Hyperparameter Optimization

**Method:** `RandomizedSearchCV` with stratified 5-fold cross-validation

**Scoring Metric:** F1-score computed exclusively on the **minority class (CHB=1)**

```python
scorer = make_scorer(f1_score, pos_label=1)
```

**Search Configuration:**
- Iterations per model: 20
- Cross-validation folds: 5
- Total model fits: 5 models × 20 iterations × 5 folds = **500 training runs**

**Hyperparameter Search Spaces:**

| Model | Parameters Searched |
|-------|-------------------|
| Decision Tree | `max_depth`, `min_samples_split`, `min_samples_leaf` |
| Logistic Regression | `C`, `solver` |
| Random Forest | `n_estimators`, `max_depth`, `min_samples_split` |
| Gradient Boosting | `learning_rate`, `n_estimators`, `max_depth` |
| XGBoost | `max_depth`, `learning_rate`, `subsample`, `colsample_bytree` |

---

## 7. Evaluation Framework

### 7.1 Primary Metrics

| Metric | Rationale |
|--------|-----------|
| **F1-Score (Minority Class)** | Primary metric — balances precision and recall for CHB class |
| **Recall (Minority Class)** | Minimizes missed chattering events (false negatives) |
| **Precision (Minority Class)** | Minimizes false alarms (false positives) |
| **Accuracy** | Secondary — misleading under class imbalance |
| **Confusion Matrix** | Full breakdown of TP, TN, FP, FN |

### 7.2 Validation Strategy

- **Hyperparameter selection:** 5-fold cross-validation on training set
- **Final evaluation:** Held-out test set (1,000 records, never seen during training or tuning)
- **Threshold analysis:** Probability outputs used to sweep decision boundaries from 0.0 to 1.0

---

## 8. Results Summary

### 8.1 Model Performance Comparison

| Model | Best CV F1 (Minority) | Test Accuracy | Notes |
|-------|-----------------------|---------------|-------|
| Decision Tree | 0.5263 | 0.5430 | Lowest minority recall |
| Logistic Regression | 0.5842 | 0.6130 | Conservative predictions |
| Random Forest | 0.6189 | 0.5810 | Balanced generalization |
| Gradient Boosting | 0.6250 | 0.5610 | Strong minority class performance |
| **XGBoost** | **0.6678** | 0.1870 | Highest F1; requires threshold calibration |

> **Interpretation:** XGBoost achieves the highest minority F1 in cross-validation, indicating superior sensitivity to chattering patterns. The lower test accuracy reflects the model's tendency to predict CHB more aggressively; default 0.5 threshold is suboptimal — threshold tuning is essential.

### 8.2 Clustering Effectiveness

- **Approach A (k=3):** Successfully transforms 15.6% → ~50% minority representation in training data. Clean cluster separation.
- **Approach B (k=2):** Provides an alternative when preserving training data volume is prioritized over strict balance.

---

## 9. Interactive Decision Support System

The notebook implements a multi-layer interactive decision support interface:

### 9.1 IPyWidgets Dashboard

An in-notebook interactive control panel providing:
- **Dropdown selector:** Choose from 5 trained models
- **Threshold slider:** Continuously adjustable from 0.0 to 1.0
- **Dynamic output:** Confusion matrix and classification report update in real time upon parameter change

### 9.2 Plotly Visualizations

- Confusion matrix heatmaps
- Predicted class distribution plots
- Precision-Recall curve overlays
- Threshold sweep performance analysis

### 9.3 SQLite Results Database

A lightweight in-memory SQLite database stores model evaluation results, enabling:
- Structured query-based result retrieval
- Cross-model comparison via SQL
- Prototype for production result persistence

### 9.4 Jupyter-Dash Web Application

A full browser-based dashboard built with Jupyter-Dash and Dash Bootstrap Components:
- Tabbed interface for multi-model navigation
- Bootstrap-styled data tables
- Real-time threshold impact visualization
- Professional UI suitable for stakeholder demonstration

---

## 10. Project Structure

```
GRP2_RDMU_Project/
│
├── RDMU_Group_Project2.ipynb           # Main analysis notebook (23 code cells)
├── RDMU_Dataset.csv                    # Source dataset (5,000 records, ~872 KB)
├── RDMU_Software Requirements Specification.pdf   # Project requirements document
├── RDMU_GRP2_PPT.pptx                  # Project presentation slides
└── README.md                           # This document
```

### Notebook Cell Organization

| Cells | Section | Description |
|-------|---------|-------------|
| 1 | Data Generation | Synthetic dataset creation with domain-informed CHB probability |
| 2 | Preprocessing | Encoding, train/test split |
| 3 | Approach A — Clustering | 3-cluster KMeans + undersampling |
| 4 | Initial Model Training | Baseline models without tuning |
| 5 | Hyperparameter Tuning | RandomizedSearchCV for all 5 models |
| 6–8 | Approach B — Clustering | 2-cluster overlapping region resampling |
| 9–11 | Model Training (Approach B) | Training + tuning on 2-cluster balanced set |
| 12–15 | Probability & Threshold Analysis | Probability extraction + interactive threshold tuning |
| 16–23 | Interactive Dashboards | IPyWidgets, Plotly, SQLite, Jupyter-Dash application |

---

## 11. Dependencies & Environment

### 11.1 Runtime Environment

| Parameter | Specification |
|-----------|--------------|
| Language | Python 3.x |
| Interface | Jupyter Notebook (compatible with Google Colab) |
| Platform | Google Colab / Local Jupyter Lab |

### 11.2 Library Dependencies

```python
# Core Scientific Computing
numpy
pandas

# Machine Learning
scikit-learn          # Preprocessing, clustering, classifiers, model selection
xgboost               # XGBoost classifier

# Visualization
matplotlib
plotly

# Interactive Dashboard
ipywidgets
jupyter_dash
dash
dash-bootstrap-components
dash-table

# Database
sqlite3               # Python standard library

# Utilities
warnings
datetime
```

### 11.3 Installation

```bash
pip install numpy pandas scikit-learn xgboost matplotlib plotly \
            ipywidgets jupyter-dash dash dash-bootstrap-components
```

---

## 12. Execution Workflow

The following flowchart represents the end-to-end execution sequence within the notebook:

```
[START]
   │
   ├─ Load RDMU_Dataset.csv
   ├─ Parse timestamps & validate data integrity
   │
   ├─ FEATURE ENGINEERING
   │    ├─ Compute rolling window counts (1, 5, 10, 30 min)
   │    ├─ Compute interaction features
   │    ├─ Apply cyclic hour encoding
   │    └─ Compute tag-level aggregations
   │
   ├─ PREPROCESSING
   │    ├─ One-hot encode categorical variables
   │    └─ Stratified train/test split (80/20)
   │
   ├─ APPROACH A: 3-CLUSTER BALANCING
   │    ├─ KMeans (k=3) on training set
   │    ├─ Analyze per-cluster class ratios
   │    ├─ Cluster-wise majority undersampling
   │    └─ Construct balanced training set
   │
   ├─ APPROACH B: 2-CLUSTER OVERLAPPING RESAMPLING
   │    ├─ KMeans (k=2) on training set
   │    ├─ Identify overlapping clusters (0.3 < minority ratio < 0.7)
   │    └─ Selective undersampling in overlap zones
   │
   ├─ MODEL TRAINING (Both Approaches)
   │    ├─ Decision Tree
   │    ├─ Logistic Regression
   │    ├─ Random Forest
   │    ├─ Gradient Boosting
   │    └─ XGBoost
   │
   ├─ HYPERPARAMETER TUNING
   │    └─ RandomizedSearchCV (20 iter, 5-fold CV, F1 minority scorer)
   │
   ├─ EVALUATION
   │    ├─ Classification reports on test set
   │    ├─ Confusion matrices
   │    └─ Cross-validation F1 comparison
   │
   ├─ PROBABILITY ANALYSIS & THRESHOLD TUNING
   │    ├─ Extract predict_proba from all models
   │    └─ Interactive threshold exploration via IPyWidgets
   │
   ├─ INTERACTIVE DASHBOARDS
   │    ├─ Plotly confusion matrix heatmaps
   │    ├─ Pandas-styled comparison tables
   │    ├─ SQLite results storage & querying
   │    └─ Jupyter-Dash web application
   │
[END]
```

---

## 13. Key Findings & Technical Insights

1. **Class Imbalance is the Dominant Challenge**
   With a 5.4:1 majority-to-minority ratio, naive classifiers achieve high accuracy by predicting all events as normal. F1-score on the minority class is the only meaningful optimization target.

2. **Cluster-Based Undersampling Outperforms Naive Resampling**
   Balancing within identified clusters preserves the local feature distribution and avoids introducing artificial boundary distortions that plague naive random undersampling.

3. **XGBoost Delivers the Highest Sensitivity to CHB**
   Achieving a cross-validated minority F1 of **0.6678**, XGBoost demonstrates superior pattern recognition in imbalanced high-dimensional feature spaces. However, its default 0.5 classification threshold is not aligned with the operational CHB base rate.

4. **Gradient Boosting Offers the Best Accuracy-Recall Trade-off**
   With F1 = 0.6250 and test accuracy = 0.5610, Gradient Boosting provides a more stable balance between correctly identifying CHB events and minimizing false alarms.

5. **Threshold Calibration is Non-Negotiable in Production**
   The decision threshold directly controls the precision-recall trade-off. A threshold lowered below 0.5 increases recall (fewer missed CHB events) at the cost of precision (more false alarms). Operational risk tolerance should dictate the selected threshold.

6. **Cyclic Feature Encoding Improves Temporal Generalization**
   Encoding hours as sine/cosine pairs rather than ordinal integers ensures the model correctly perceives hour 23 and hour 0 as proximate — critical for capturing overnight alarm patterns.

---

## 14. Recommendations for Extension

| Priority | Recommendation | Rationale |
|----------|---------------|-----------|
| High | **Integrate Real Operational Data** | Replace synthetic dataset with production alarm historian data for deployment-ready models |
| High | **Threshold Optimization via PR Curves** | Apply Precision-Recall curve analysis to select the operationally optimal threshold rather than the default 0.5 |
| High | **SHAP Feature Importance Analysis** | Identify which features most strongly drive CHB predictions to support model explainability and operator trust |
| Medium | **Ensemble Stacking** | Combine XGBoost and Gradient Boosting outputs through a meta-learner for further minority class F1 improvement |
| Medium | **Cost-Sensitive Learning** | Assign asymmetric misclassification costs (false negatives more costly than false positives) via `class_weight` parameters |
| Medium | **Real-Time Prediction API** | Wrap the best model in a REST API (FastAPI or Flask) for integration with SCADA/DCS alarm management systems |
| Low | **Model Drift Monitoring** | Implement data drift detection to flag when incoming alarm patterns deviate significantly from training distribution |
| Low | **Multi-Tag Correlation Analysis** | Incorporate cross-tag correlation features to capture cascade alarm patterns |

---

## Authors

**Group 2 — RDMU Project Team**
Master's Program — Term 2
Course: Reasoning and Decision Making under Uncertainty

---

*This documentation is intended for technical and operational stakeholders involved in alarm management system design, machine learning deployment, and industrial process optimization.*
