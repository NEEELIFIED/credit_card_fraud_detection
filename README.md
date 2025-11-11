# credit_card_fraud_detection
credit card fraud detection  using machine learning is a brilliant project for classifying whether a particular transaction is legit or not, it can be tricky based on imbalanced dataset but it is quite powerful when you grasp the content of it

🧠 Credit Card Fraud Detection using Machine Learning (LightGBM + Logistic Regression)

This project focuses on detecting fraudulent credit card transactions using **Machine Learning**.  
Given the highly imbalanced nature of real-world financial data, this project demonstrates how to preprocess, balance, and train models that can effectively detect frauds with high recall and minimal false alarms.

---

 📊 Dataset Overview

**Source:** https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud?resource=download

- **Total transactions:** 284,807  
- **Fraudulent transactions:** 492  
- **Legitimate transactions:** 284,315  
- **Imbalance ratio:** ~0.17% fraud  
- **Features:** 30 numerical features (V1–V28 from PCA, plus `Amount` and `Time`)  
- **Target:** `Class` → `0` for Legitimate, `1` for Fraudulent  

---

 ⚙️ Project Workflow

 1️⃣ Data Preprocessing
- Verified there were **no missing values** in the dataset.  
- Separated legitimate and fraudulent transactions for initial analysis.  
- Created a small **undersampled dataset** for baseline training and comparison.  
- Switched to using the **entire dataset** for realistic evaluation with class imbalance handling via LightGBM.  
- Used **StandardScaler** for models like Logistic Regression.

---

 2️⃣ Exploratory Data Analysis
- Compared transaction **amounts** and **statistical distributions** for legit vs fraudulent transactions.  
- Observed that **fraud transactions** typically involve smaller amounts and distinct PCA patterns.  
- Visualized the class imbalance to understand the challenge of detecting rare frauds.

---

 3️⃣ Model Training

 🧩 Logistic Regression (Baseline)
- Implemented Logistic Regression with:
  ```python
  LightGBM Classifier (Final Model)
To handle full data scale and extreme imbalance, **LightGBM** was used due to its speed and accuracy.

**Key Hyperparameters:**
```python
model = lgb.LGBMClassifier(
    n_estimators=500,
    learning_rate=0.05,
    num_leaves=32,
    subsample=0.8,
    colsample_bytree=0.8,
    scale_pos_weight=(len(Y[Y==0]) / len(Y[Y==1])),
    objective='binary',
    random_state=42
)
  LogisticRegression(solver='liblinear', class_weight='balanced', max_iter=1000)
  Got the best resukt using LightGBM and tuned some hyper parameters according to the dataset
https://colab.research.google.com/drive/1SulT24GqNsSmVkB03VVc0cHQU0g0bUsB?usp=drive_link
link to my notebook
