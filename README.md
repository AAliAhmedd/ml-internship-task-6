# California Housing Price Prediction

## 📌 Project Overview

This project implements a complete machine learning regression pipeline using the California Housing dataset provided by Scikit-learn. The objective is to predict the median house value of California districts using multiple regression models and evaluate their performance.

The project follows a modular structure and demonstrates the complete workflow from data loading to model evaluation, residual analysis, and prediction interval estimation.

---

## 📂 Dataset

**Dataset:** California Housing Dataset

Source:
- Built-in dataset available in Scikit-learn
- Number of samples: **20,640**
- Number of features: **8**
- Target variable: **MedHouseVal**

Features:

- MedInc
- HouseAge
- AveRooms
- AveBedrms
- Population
- AveOccup
- Latitude
- Longitude

Target:

- Median House Value (MedHouseVal)

---

## 🎯 Objective

Develop and compare multiple regression models to accurately predict house prices while following best practices for machine learning pipeline development.

---

## 🛠 Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Scikit-learn

---

## 📁 Project Structure

```
Task 6/
│
├── main.py
├── requirements.txt
├── README.md
├── .gitignore
│
├── outputs/
│   ├── actual_vs_predicted.png
│   ├── residual_plot.png
│   └── residual_distribution.png
│
└── src/
    ├── __init__.py
    ├── data_loader.py
    ├── preprocessing.py
    ├── models.py
    ├── evaluation.py
    ├── visualization.py
    └── utils.py
```

---

## ⚙️ Data Processing

The following preprocessing steps were performed:

- Loaded California Housing dataset
- Checked dataset dimensions
- Inspected data types
- Verified missing values
- Checked duplicate records
- Generated summary statistics
- Performed train-test split (80%-20%)

No missing values or duplicate records were found in the dataset.

---

## 🤖 Models Implemented

The following regression models were trained and compared:

- Dummy Regressor (Baseline)
- Linear Regression
- Ridge Regression
- Random Forest Regressor

---

## 📊 Model Evaluation

The models were evaluated using:

- Mean Absolute Error (MAE)
- Mean Squared Error (MSE)
- Root Mean Squared Error (RMSE)
- R² Score

### Results

| Model | MAE | RMSE | R² Score |
|------|------:|------:|------:|
| Baseline | 0.9061 | 1.1449 | -0.0002 |
| Linear Regression | 0.5332 | 0.7456 | 0.5758 |
| Ridge Regression | 0.5332 | 0.7455 | 0.5759 |
| Random Forest | **0.3275** | **0.5053** | **0.8051** |

The Random Forest Regressor achieved the best performance among all evaluated models.

---

## 📈 Visualizations

The project generates the following visualizations:

- Actual vs Predicted Values
- Residual Plot
- Residual Distribution

These plots help analyze prediction quality and model performance.

---

## 📦 Prediction Intervals

A simple prediction interval calculator was implemented using the model RMSE to estimate approximate 95% prediction intervals.

Example:

```
Prediction: 2.530

95% Interval:
[1.539, 3.520]
```

---

## ▶️ How to Run

### 1. Clone the repository

```bash
git clone https://github.com/AAliAhmedd/ml-internship-task-6.git
```

### 2. Navigate to the project

```bash
cd Task6
```

### 3. Create a virtual environment

```bash
python -m venv .venv
```

### 4. Activate the environment

Windows:

```bash
.venv\Scripts\activate
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

### 6. Run the project

```bash
python main.py
```

---

## 📌 Key Learning Outcomes

- Data preprocessing
- Regression modeling
- Baseline model comparison
- Model evaluation
- Residual analysis
- Prediction interval estimation
- Modular project organization
- Reproducible machine learning workflow

---

## 👨‍💻 Author

**Ali Ahmad**

Machine Learning Internship – Task 6

California Housing Price Prediction