# Paisabazaar Credit Score Prediction

A Machine Learning-based Credit Score Prediction system developed using Python, Data Science, and Explainable AI concepts. This project predicts a customer's credit score category as **Good, Standard, or Poor** using financial and credit-related information.

## Project Overview

The project uses machine learning techniques to analyze customer financial behaviour and predict credit score categories. It provides two prediction options:

- **New Customer Prediction:** Predicts a credit score using the customer's current financial and credit-related details.
- **Existing Customer Prediction:** Predicts the next recorded credit score category using the customer's previous financial and credit information.

A Random Forest classification model is used because it can capture complex relationships between financial features and credit score categories.

## Objectives

- Analyze customer financial and credit-related information.
- Perform data cleaning and preprocessing.
- Apply feature engineering and categorical encoding.
- Train and evaluate multiple machine learning algorithms.
- Build separate prediction workflows for new and existing customers.
- Develop a Flask-based web application for interactive predictions.

## Technologies Used

- **Programming Language:** Python
- **Data Analysis:** Pandas, NumPy
- **Data Visualization:** Matplotlib, Seaborn
- **Machine Learning:** Scikit-learn
- **Model Storage:** Joblib
- **Web Framework:** Flask
- **Development Environment:** Jupyter Notebook, VS Code

## Machine Learning Workflow

1. Data Collection and Understanding
2. Exploratory Data Analysis (EDA)
3. Data Cleaning and Preprocessing
4. Feature Engineering
5. Encoding Categorical Variables
6. Model Training
7. Model Evaluation and Hyperparameter Tuning
8. Model Saving using Joblib
9. Flask Web Application Development
10. Credit Score Prediction

## Machine Learning Algorithms

The following algorithms were evaluated:

- Logistic Regression
- Decision Tree Classifier
- Random Forest Classifier

Random Forest was selected as the final model after comparing model performance. Hyperparameter tuning was performed using RandomizedSearchCV.

## Model Performance

The final models were evaluated using held-out test datasets.

### New Customer Model

| Evaluation Metric | Score |
| --- | ---: |
| Accuracy | 70.00% |
| Macro Precision | 67.86% |
| Macro Recall | 72.36% |
| Macro F1-Score | 68.99% |

### Existing Customer Model

| Evaluation Metric | Score |
| --- | ---: |
| Accuracy | 68.56% |
| Macro Precision | 66.29% |
| Macro Recall | 69.94% |
| Macro F1-Score | 67.44% |

The existing-customer model uses a customer-grouped random holdout for evaluation. It is not a chronological future-period validation.

## Project Structure

```text
Paisabazaar-Credit-Score-Prediction/
│
├── DATA/
│   ├── RAW/
│   └── PROCESSED/
│
├── NOTEBOOKS/
│   └── Paisabazaar_Credit_Score_Prediction.ipynb
│
├── MODEL/
│   ├── new_customer_credit_score_model.joblib
│   └── existing_customer_next_month_model.joblib
│
├── REPORTS/
│   └── FIGURES/
│
├── SRC/
│
├── STATIC/
│
├── TEMPLATES/
│
├── app.py
├── requirements.txt
├── .gitignore
└── README.md
```

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/Ashwaniansh/Paisabazaar-Credit-Score-Prediction.git
```

### 2. Navigate to the Project Directory

```bash
cd Paisabazaar-Credit-Score-Prediction
```

### 3. Create a Virtual Environment

```bash
python -m venv Credit_score
```

### 4. Activate the Virtual Environment

For Windows PowerShell:

```bash
Credit_score\Scripts\Activate
```

### 5. Install Dependencies

```bash
pip install -r requirements.txt
```

### 6. Run the Flask Application

```bash
python app.py
```

Open the following address in your browser:

```text
http://127.0.0.1:5000/
```

## Application Features

- User-friendly web interface.
- Separate prediction forms for new and existing customers.
- Financial and credit information input validation.
- Machine learning-based credit score classification.
- Prediction probability display.
- Interactive Flask application.

## Limitations

- Predictions depend on the quality and characteristics of the training dataset.
- The model predicts a credit score category, not an official credit bureau score.
- Model performance may vary for customers whose financial profiles differ significantly from the training data.
- The existing-customer evaluation does not establish performance on a completely unseen future calendar period.

## Future Enhancements

- Improve prediction performance with additional data.
- Add more explainability techniques such as SHAP.
- Develop a customer dashboard with prediction history.
- Deploy the application on a cloud platform.
- Evaluate the existing-customer model using chronological validation.

## Author

### Ashwani Kumar

Developed as part of the **LABMENTIX Data Science with AI Internship**.

## Disclaimer

This project is developed for educational and machine learning demonstration purposes. It is not an official credit scoring service and should not be used as the sole basis for financial or lending decisions.
