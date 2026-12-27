"""
24CS386: Machine Learning Algorithms Lab (VI Semester)
Experiment 1 — task4_sonar_and_iris_exploration.py
Reg. No.: 24EU04226
"""


# ============================================================
# Task 4: Load Sonar Dataset
# ============================================================

import pandas as pd

print("24EU04226")

# Load Sonar Dataset from GitHub
url = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/sonar.csv"
df = pd.read_csv(url, header=None)

# Rename the last column as Target
df.rename(columns={60: "Target"}, inplace=True)

print(df.head())


# ============================================================
# Task 4: Sonar Dataset — Statistical Insights
# ============================================================

print("24EU04226")

# Shape of dataset
print("Shape:", df.shape)

# Data types
print("\nData Types:")
print(df.dtypes)

# Summary statistics
print("\nStatistical Summary:")
print(df.describe())

# Missing values
print("\nMissing Values:")
print(df.isnull().sum())

# Duplicate rows
print("\nDuplicate Rows:")
print(df.duplicated().sum())

# Class distribution
print("\nClass Distribution:")
print(df["Target"].value_counts())


# ============================================================
# Task 4: Sonar Dataset — Correlation Analysis Heatmap
# ============================================================

import matplotlib.pyplot as plt
import seaborn as sns

# Correlation matrix
corr = df.iloc[:, :-1].corr()

plt.figure(figsize=(10, 8))
sns.heatmap(corr, cmap="coolwarm")
plt.title("Correlation Matrix(24EU04226)")
plt.tight_layout()
plt.show()


# ============================================================
# Task 4: Identify Significant Features (Correlation with Feature 0)
# ============================================================

print("24EU04226")

# Correlation of features with Feature 0
print(df.corr(numeric_only=True)[0].sort_values(ascending=False))


# ============================================================
# Task 4: Python Environment Verification
# ============================================================

import sys
import numpy

print("24EU04226")
print(sys.executable)
print(numpy.__version__)


# ============================================================
# Task 4: Iris Dataset — Basic Exploration Summary
# ============================================================

# ==========================================
# Iris Dataset - Basic Exploration
# ==========================================
import pandas as pd
from sklearn.datasets import load_iris

print("24EU04226")

# Load Iris dataset
iris = load_iris()
df = pd.DataFrame(iris.data, columns=iris.feature_names)

# Add target column
df['Species'] = iris.target
df['Species'] = df['Species'].map({
    0: 'Setosa',
    1: 'Versicolor',
    2: 'Virginica'
})

# Display first 5 rows
print("\n===== First 5 Rows =====")
print(df.head())

# Display last 5 rows
print("\n===== Last 5 Rows =====")
print(df.tail())

# Dataset shape
print("\n===== Dataset Shape =====")
print(df.shape)

# Number of rows and columns
print("\nRows :", df.shape[0])
print("Columns :", df.shape[1])

# Column names
print("\n===== Column Names =====")
print(df.columns.tolist())

# Data types
print("\n===== Data Types =====")
print(df.dtypes)

# Dataset information
print("\n===== Dataset Information =====")
df.info()

# Statistical summary
print("\n===== Statistical Description =====")
print(df.describe())

# Missing values
print("\n===== Missing Values =====")
print(df.isnull().sum())

# Duplicate records
print("\n===== Duplicate Records =====")
print(df.duplicated().sum())

# Random 5 samples
print("\n===== Random 5 Samples =====")
print(df.sample(5))

# Unique values
print("\n===== Unique Values =====")
print(df.nunique())

# Target class distribution
print("\n===== Species Distribution =====")
print(df['Species'].value_counts())
