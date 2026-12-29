# Student Performance Analysis and Prediction

## Project Overview

This project analyses student performance using the UCI Student Performance Mathematics dataset. It explores how factors such as study time, absences and previous grades relate to students' final academic grades.

A Linear Regression machine learning model is developed using Python and Scikit-learn to predict students' final grades.

## Technologies Used

- Python
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn

## Dataset

- **Dataset:** UCI Student Performance (Mathematics)
- **Total records:** 395 students
- **Total columns:** 33
- **Target variable:** G3 (final grade)

## Project Workflow

### 1. Data Exploration

- Loaded the dataset using Pandas.
- Examined dataset dimensions and column names.
- Checked for missing values.
- Generated statistical summaries.

### 2. Exploratory Data Analysis (EDA)

- Analysed average final grades across study-time categories.
- Explored the relationship between absences and final grades.
- Created bar charts and scatter plots using Matplotlib and Seaborn.

### 3. Machine Learning

Used Linear Regression to predict final grades.

**Input features:**
- Age
- Study time
- Previous failures
- Absences
- First-period grade (G1)
- Second-period grade (G2)

**Target variable:** Final grade (G3)

The dataset was divided into:
- 80% training data
- 20% testing data

The model was trained using the training data and evaluated using the testing data.

### 4. Model Evaluation

The model was evaluated using three regression metrics:

| Metric | Result |
|---|---:|
| Mean Absolute Error (MAE) | 1.334 |
| Mean Squared Error (MSE) | 4.462 |
| R² Score | 0.782 |

The model explains approximately 78.2% of the variation in final grades in the test dataset.

## Limitations

- The model uses only six input features.
- The dataset contains 395 student records.
- Predictions depend partly on earlier academic grades (G1 and G2).
- The model is intended for learning and experimentation, not real-world academic decisions.

## How to Run the Project

1. Clone or download this repository.
2. Install the required dependencies:

   `pip install -r requirements.txt`

3. Make sure `student-mat.csv` is in the project folder.
4. Run the Python file:

   `python main.py`

## Conclusion

This project provided practical experience in data analysis, data visualisation and basic machine learning. It demonstrates the use of Python libraries to explore a dataset, train a Linear Regression model and evaluate its predictions.