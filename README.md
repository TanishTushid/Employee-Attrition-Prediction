# 👨‍💼 Employee Attrition Prediction using Machine Learning

## 📌 Project Overview

Employee attrition is a major challenge for organizations. High employee turnover leads to increased recruitment costs, loss of experienced employees, and reduced productivity.

This project uses Machine Learning algorithms to predict whether an employee is likely to leave the company based on various HR-related features.

The application includes a Streamlit web interface where users can enter employee information and receive an attrition prediction in real time.

---

# 🚀 Features

- Employee Attrition Prediction
- Interactive Streamlit Dashboard
- Multiple Machine Learning Models
- Model Accuracy Comparison
- Feature Importance Visualization
- Prediction Probability
- User-friendly Interface
- Data Visualization
- Model Performance Metrics

---

# 📂 Dataset

**Dataset:** IBM HR Analytics Employee Attrition Dataset

Target Variable:

- Attrition
  - Yes
  - No

---

# 🧠 Machine Learning Models

The following classification algorithms were trained and evaluated:

- Logistic Regression
- XGBoost
- Support Vector Machine (SVM)
- Random Forest
- K-Nearest Neighbors (KNN)
- Gaussian Naive Bayes

---

# 📊 Model Performance

| Model | Accuracy |
|--------|----------|
| Logistic Regression | **87.76%** |
| XGBoost | **87.07%** |
| SVM | **85.37%** |
| Random Forest | **84.35%** |
| KNN | **83.33%** |
| Naive Bayes | **77.21%** |

---

# 📈 Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-Learn
- XGBoost
- Streamlit
- Joblib

---

# 📁 Project Structure

```text
Employee-Attrition-Prediction/
│
├── app.py
├── train_model.py
├── requirements.txt
├── README.md
│
├── data/
│   └── WA_Fn-UseC_-HR-Employee-Attrition.csv
│
├── models/
│   ├── logistic_regression.pkl
│   ├── random_forest.pkl
│   ├── svm.pkl
│   ├── xgboost.pkl
│   ├── knn.pkl
│   ├── naive_bayes.pkl
│   ├── scaler.pkl
│   ├── onehot_encoder.pkl
│   ├── gender_encoder.pkl
│   ├── overtime_encoder.pkl
│   ├── feature_columns.pkl
│   ├── model_results.csv
│   └── feature_importance.csv
│
└── assets/
```

---

# ⚙️ Installation

## Clone the Repository

```bash
git clone https://github.com/your-username/Employee-Attrition-Prediction.git
```

## Navigate to Project Folder

```bash
cd Employee-Attrition-Prediction
```

## Install Dependencies

```bash
pip install -r requirements.txt
```

---

# ▶️ Run the Application

```bash
streamlit run app.py
```

The application will open automatically in your browser.

---

# 📊 Workflow

1. Load Dataset
2. Data Cleaning
3. Exploratory Data Analysis (EDA)
4. Feature Encoding
5. Train-Test Split
6. Feature Scaling
7. Model Training
8. Model Evaluation
9. Save Trained Models
10. Deploy using Streamlit

---

# 📈 Evaluation Metrics

The models were evaluated using:

- Accuracy
- Confusion Matrix
- Classification Report
- ROC-AUC Score
- Feature Importance

---

# 🎯 Future Improvements

- Hyperparameter Tuning (Optuna/GridSearchCV)
- Cross Validation
- SHAP Explainability
- Docker Deployment
- CI/CD Pipeline
- MLflow Experiment Tracking
- Cloud Deployment (AWS, Azure, GCP)

---

# 📷 Application Preview

Add screenshots of your Streamlit dashboard here.

Example:

```
assets/dashboard.png
```

---

# 🤝 Contributing

Contributions, issues, and feature requests are welcome.

Feel free to fork this repository and submit a pull request.

---

# 📄 License

This project is licensed under the MIT License.

---

# 👨‍💻 Author

**Tanish**

- GitHub: https://github.com/your-username
- LinkedIn: https://linkedin.com/in/your-profile

---

⭐ If you found this project useful, please consider giving it a star on GitHub.
