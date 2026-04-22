
# AI-Powered Health Support System
Gdrive:https://drive.google.com/file/d/1dR5MmqZqpku7SnIpFtWe5BLIFZZGEglY/view?usp=sharing

colab:  https://colab.research.google.com/drive/1v0LgGwZX5-TWpdQSiMetKd_T8-XLR0tO?usp=sharing


This notebook presents a comprehensive AI-powered system designed to provide holistic health insights and recommendations. It integrates several modules:

1.  **Health Score Prediction**: A model to assess overall health based on various lifestyle and physiological indicators.
2.  **Anemia Prediction**: A classification model to identify the risk of anemia.
3.  **Food Recommendation System**: A personalized dietary recommendation tool that suggests food items based on individual health profiles.

## Table of Contents

- [Project Overview](#project-overview)
- [Setup and Data Loading](#setup-and-data-loading)
- [Health Score Prediction Module](#health-score-prediction-module)
- [Anemia Prediction Module](#anemia-prediction-module)
- [Food Recommendation Module](#food-recommendation-module)
- [Usage and Model Deployment](#usage-and-model-deployment)

## Project Overview

The goal of this project is to create an integrated system that can:
- Quantify a user's health status into a single 'Health Score'.
- Predict the likelihood of certain health conditions like Anemia.
- Offer tailored food recommendations to maintain or improve health.

## Setup and Data Loading

This section handles the initial environment setup, including library installations and data acquisition.

### Dependencies

The following Python libraries are required:
- `pandas`
- `numpy`
- `scikit-learn`
- `requests`
- `kagglehub`
- `joblib`
- `matplotlib`
- `seaborn`

These can be installed via `pip`:
`pip install pandas numpy scikit-learn requests kagglehub matplotlib seaborn`

### Data Sources

1.  **Holistic Health and Lifestyle Score Dataset**: Downloaded directly from KaggleHub (`miadul/holistic-health-and-lifestyle-score-dataset`). This dataset is used to train the Health Score prediction model.
2.  **`food.csv`**: An external CSV file containing nutritional information for various food items. This file is assumed to be present in the working directory for the Food Recommendation System.

## Health Score Prediction Module

This module calculates a custom 'HealthScore' for individuals and trains a machine learning model to predict it.

### Key Features Considered:
- `Footsteps` (physical activity)
- `Nutrition` (nutrition score)
- `Sleep` (sleep hours)
- `HeartRate` (synthetic)
- `Hemoglobin` (synthetic)
- `BP` (Blood Pressure, synthetic)

### Process:
1.  **Data Preprocessing**: Initial data cleaning, renaming columns, and generating synthetic features (`HeartRate`, `Hemoglobin`, `BP`) to enrich the dataset.
2.  **Custom Health Score Calculation**: A rule-based function (`calculate_health_score`) assigns a score based on thresholds for `Footsteps`, `Nutrition`, `Sleep`, `HeartRate`, `Hemoglobin`, and `BP`.
3.  **Model Training**: A `RandomForestRegressor` is trained using the generated health scores as the target variable and the physiological/lifestyle features as input.
4.  **Model Saving**: The trained `RandomForestRegressor` model and the list of features are saved as `health_model.pkl` and `features.pkl` respectively, using `joblib`.

## Anemia Prediction Module

This module focuses on building and evaluating a classification model to predict the presence of anemia.

### Process:
1.  **Synthetic Dataset Generation**: A realistic synthetic dataset is created with features like age, gender, heart rate, SpO2, activity level, sleep hours, iron intake, protein intake, vitamin B12, history of anemia, chronic disease, and fatigue level.
2.  **Target Variable Creation**: An 'anaemia' target variable is synthetically generated based on a risk score derived from key nutritional and health indicators.
3.  **Data Splitting and Scaling**: The dataset is split into training and testing sets, and numerical features are scaled using `StandardScaler`.
4.  **Model Training**: A `RandomForestClassifier` is trained on the scaled training data.
5.  **Evaluation**: The model's performance is evaluated using accuracy and a classification report.
6.  **Model Saving**: The trained `RandomForestClassifier` model and the `StandardScaler` are saved as `anaemia_model.pkl` and `scaler.pkl` using `joblib`.

## Food Recommendation Module

This module provides personalized food recommendations based on a user's health profile and nutritional data.

### Process:
1.  **Data Loading**: Nutritional data for various food items is loaded from `food.csv`.
2.  **Dataset Enrichment**: Additional Indian healthy food items are added to the dataset to diversify recommendations.
3.  **User Profiling**: A function `get_user_profile` captures user details such as age, gender, BMI, and existing diseases (e.g., diabetes, hypertension, obesity, anemia).
4.  **Scoring Logic**: 
    - `disease_penalty`: Applies penalties or benefits to food items based on the user's diseases (e.g., high sugar penalty for diabetes, iron benefit for anemia).
    - `bmi_score`: Adjusts scores based on the user's BMI, prioritizing calories/protein for underweight, and fiber/reduced calories for overweight/obese.
    - `final_score`: Combines BMI score and disease penalties to calculate an overall health score for each food item.
5.  **Recommendation Generation**: The `recommend_food` function takes user profile details, calculates scores for all food items, and returns the top `n` recommendations, categorized as 'Highly Recommended', 'Recommended', 'Limit Consumption', or 'Avoid'.

## Usage and Model Deployment

After running the notebook, trained models (`health_model.pkl`, `features.pkl`, `anaemia_model.pkl`, `scaler.pkl`) will be available in the environment. These models can be loaded and used for inference in new applications. The food recommendation system can be directly used by calling the `recommend_food` function with appropriate user parameters.
