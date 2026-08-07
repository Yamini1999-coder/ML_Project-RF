# Credit Card Approval Prediction using Random Forest

This project focuses on building a predictive model to determine credit card approval based on various applicant attributes. Leveraging a dataset containing financial and personal information, the goal is to develop a robust classification model that can accurately predict whether a credit card application will be approved.

**Methodology**:

**Data Loading and Initial Exploration:** The project begins by loading the CreditCard.csv dataset and performing initial data exploration to understand its structure, identify missing values, and examine descriptive statistics.

**Data Preprocessing:** Categorical features (card, owner, selfemp) are converted into numerical representations (0 and 1) to prepare the data for machine learning algorithms. The target variable (card) is then separated from the features (X).

**Train-Test Split:** The dataset is split into training and testing sets to evaluate the model's performance on unseen data.

**Model Development (Random Forest Classifier):** A Random Forest Classifier, a powerful ensemble learning method, is chosen for the prediction task. An initial model is trained and its performance is evaluated using metrics such as accuracy, confusion matrix, classification report, and F1-score.

**Feature Importance Analysis:** The importance of each feature in predicting credit card approval is analyzed and visualized, highlighting the most influential factors.

**Exploratory Data Analysis (EDA):** Further EDA is conducted to visualize the distribution of the target variable and numerical features. Correlation matrices are used to understand relationships between numerical variables, and box plots and count plots illustrate the relationship between key features and credit card approval.

**Model Optimization (Hyperparameter Tuning):** A grid search approach is implemented to find the optimal n_estimators hyperparameter for the Random Forest Classifier, aiming to maximize the model's F1-score.

**Model Saving:** The best performing model is saved using joblib for future use and deployment.
Key Findings & Results:

The Random Forest Classifier achieved a high F1-score of {best_f1_score} with {best_params}. This indicates a strong predictive capability for credit card approval.
Feature importance analysis revealed that share and expenditure are among the most critical factors influencing credit card approval decisions.
Visualizations provided insights into the distribution of features and their relationships with credit card approval, supporting the model's decisions.
This project demonstrates a complete workflow for building, optimizing, and evaluating a machine learning model for credit card approval prediction, from data preprocessing to model deployment readiness.
