# DA5401 Assignment 8 – Ensemble Learning for Complex Regression on Bike Share Data

**Course:** DA5401 – Machine Learning for Data Analytics  
**Title:** Ensemble Learning for Complex Regression Modeling on Bike Share Data  
**Dataset:** [UCI Machine Learning Repository – Bike Sharing Dataset (hour.csv)](https://archive.ics.uci.edu/ml/datasets/bike+sharing+dataset)  
**Student Name:** _Athira _ /ce25d015 
**Submission Date:** November 10, 2025  

---

## 🎯 Objective
To implement and compare **three major ensemble learning techniques** — **Bagging**, **Boosting**, and **Stacking** — for predicting hourly bike-rental counts (`cnt`) using the **Bike Sharing Demand** dataset.  
The task demonstrates how ensemble methods balance **bias** and **variance**, and how combining diverse models can outperform any single regressor.

---

## 🧩 Tasks Overview

### **Part A – Data Preprocessing & Baseline (10 marks)**
1. Load `hour.csv`; target variable = `cnt`.  
2. Drop irrelevant columns: `instant`, `dteday`, `casual`, `registered`.  
3. Convert categorical features (`season`, `weathersit`, `mnth`, `hr`, etc.) to numerical form via **One-Hot Encoding**.  
4. Split data into train and test sets (time-based split, 80/20).  
5. Train two baseline models:  
   - **Decision Tree Regressor (max_depth = 6)**  
   - **Linear Regression**  
6. Evaluate RMSE on test set and choose the better model as the baseline.

---

### **Part B – Ensemble Techniques for Bias & Variance Reduction (20 marks)**

#### 🔹 Bagging (Variance Reduction)
- Base estimator: Decision Tree (max_depth = 6)  
- Use `BaggingRegressor` with ≥ 50 estimators.  
- Compute RMSE and compare with baseline to verify variance reduction.

#### 🔹 Boosting (Bias Reduction)
- Use `GradientBoostingRegressor` (robust boosting method).  
- Evaluate RMSE and discuss whether bias was reduced compared to baseline and bagging.

---

### **Part C – Stacking for Optimal Performance (10 marks)**
- Base learners (Level-0):  
  1. `KNeighborsRegressor`  
  2. `BaggingRegressor` (from Part B)  
  3. `GradientBoostingRegressor` (from Part B)  
- Meta-learner (Level-1): `RidgeRegression`  
- Combine via `StackingRegressor` and report test RMSE.

---

### **Part D – Final Analysis (10 marks)**
- Create a comparative RMSE table for:  
  1. Baseline (Decision Tree / Linear Regression)  
  2. Bagging Regressor  
  3. Gradient Boosting Regressor  
  4. Stacking Regressor  
- Identify the best performing model and explain results using the **bias–variance trade-off** and **model diversity** principles.

---

## ⚙️ Execution Guide

### **1️⃣ Environment Setup**
Install dependencies:
```bash
pip install pandas numpy scikit-learn matplotlib
