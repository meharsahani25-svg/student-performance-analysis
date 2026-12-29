import pandas as pd

# Load the student dataset
data = pd.read_csv("student-mat.csv", sep=";")

# Display the first five rows
print(data.head())
print("Dataset dimensions:")
print(data.shape)
print("\nColumn names:")
print(data.columns.tolist())
print("\nDataset information:")
data.info()
print("\nMissing values in each column:")
print(data.isnull().sum())
print("\nStatistical summary:")
print(data.describe())
print("\nFinal grade statistics:")
print("Average:", data["G3"].mean())
print("Highest:", data["G3"].max())
print("Lowest:", data["G3"].min())
print("Median:", data["G3"].median())
print("\nAverage final grade by study time:")

study_analysis = data.groupby("studytime")["G3"].mean()

print(study_analysis)
import matplotlib.pyplot as plt

study_analysis.plot(kind="bar")
plt.xticks(
    ticks=[0, 1, 2, 3],
    labels=["Less than 2", "2-5 hours", "5-10 hours", "More than 10"],
    rotation=0
)

plt.title("Study Time vs Average Final Grade")
plt.xlabel("Study Time Category")
plt.ylabel("Average Final Grade")

plt.show()
import seaborn as sns

sns.barplot(x="studytime", y="G3", data=data)

plt.title("Study Time vs Final Grade")
plt.xlabel("Study Time Category")
plt.ylabel("Average Final Grade")

plt.show()
print("\nAverage final grade by number of absences:")

absence_analysis = data.groupby("absences")["G3"].mean()

print(absence_analysis)
print("\nNumber of students by absences:")

absence_counts = data.groupby("absences")["G3"].count()

print(absence_counts)
sns.scatterplot(x="absences", y="G3", data=data)

plt.title("Student Absences vs Final Grades")
plt.xlabel("Number of Absences")
plt.ylabel("Final Grade")

plt.show()
# Select features for machine learning
X = data[["age", "studytime", "failures", "absences", "G1", "G2"]]

# Select the target variable
y = data["G3"]

print("\nFeatures:")
print(X.head())

print("\nTarget:")
print(y.head())
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("\nTraining data shape:", X_train.shape)
print("Testing data shape:", X_test.shape)
from sklearn.linear_model import LinearRegression

# Create the model
model = LinearRegression()

# Train the model
model.fit(X_train, y_train)

print("\nModel training completed!")
# Make predictions using testing data
y_pred = model.predict(X_test)

print("\nPredicted grades:")
print(y_pred[:10])

print("\nActual grades:")
print(y_test.head(10).values)
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Calculate model performance
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("\nModel Evaluation:")
print("Mean Absolute Error:", mae)
print("Mean Squared Error:", mse)
print("R2 Score:", r2)
# Compare actual and predicted grades

plt.scatter(y_test, y_pred)

plt.xlabel("Actual Grades")
plt.ylabel("Predicted Grades")
plt.title("Actual vs Predicted Student Grades")
plt.plot([0, 20], [0, 20], "r--")
plt.show()