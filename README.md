#  Heart Disease Prediction

This project predicts the likelihood of heart disease using **Machine Learning** models   
It also provides an **interactive Streamlit Web App** for real-time predictions and data visualization.

---

📌 Project Overview

📊 Dataset: UCI Heart Disease Dataset

🧼 Preprocessing: Handling missing values, encoding categorical features, scaling

📉 Dimensionality Reduction: PCA for variance retention

🧠 Feature Selection: RFE, Chi-Square, Random Forest importance

🔍 Models Used: Logistic Regression, Decision Tree, Random Forest, SVM

🧪 Evaluation: Accuracy, Precision, Recall, F1-Score, ROC-AUC

🧬 Clustering: K-Means, Hierarchical for pattern discovery

💾 Deployment: Final model saved using joblib

## 📂 Project Structure
```

Heart_Disease_Project/

├── data/

├── models/

├── notebooks/

│   ├── 01_data_preprocessing.ipynb

│   ├── 02_pca_analysis.ipynb

│   ├── 03_feature_selection.ipynb

│   ├── 04_supervised_learning.ipynb

│   ├── 05_unsupervised_learning.ipynb

│   └── 06_hyperparameter_tuning.ipynb

├── ui/

│   └── streamlit_app.py

├── .gitignore

└── README.md


---


## 🧠 Machine Learning Workflow

1. **Data Preprocessing**  
   - Handling missing values  
   - Feature scaling  
   - Train-test split  

2. **Supervised Learning**  
   - Baseline Logistic Regression  
   - Hyperparameter tuning using **GridSearchCV** and **RandomizedSearchCV**  
   - Best model saved as `.pkl`  

3. **Unsupervised Learning **  
   - KMeans clustering with Elbow method  
   - Hierarchical clustering (dendrogram analysis)    

5. **Streamlit UI**  
   - Collects patient health data via sidebar inputs  
   - Provides **real-time prediction**  
   - Displays **data visualizations** for trends  


## 📊 Features of the Web App
- User-friendly interface for entering patient details  
- Instant prediction: **Heart Disease (Yes/No)**  
- Data visualization of heart disease trends  
- Model trained with **Logistic Regression + Hyperparameter Tuning**  

---

## 📌 Requirements
- Python
- scikit-learn
- pandas
- numpy
- matplotlib / seaborn
- streamlit
- joblib

---

## 👩‍💻 Author
Developed by **Nouran Mousa** 
