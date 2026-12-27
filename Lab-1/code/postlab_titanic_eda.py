"""
24CS386: Machine Learning Algorithms Lab (VI Semester)
Experiment 1 — postlab_titanic_eda.py
Reg. No.: 24EU04226
"""


# ============================================================
# Post Lab Task: Exploratory Data Analysis on Titanic Dataset
# ============================================================

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

print("24EU04226")

# Load dataset
url = "https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv"
df = pd.read_csv(url)

## Statistical Insights

# First five rows
print("First 5 Rows:")
print(df.head())

# Shape of dataset
print("\nShape:", df.shape)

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
print(df["Survived"].value_counts())

## Visualizations

# Survival count
plt.figure(figsize=(6, 4))
sns.countplot(data=df, x="Survived")
plt.title("Survival Count(24EU04226)")
plt.tight_layout()
plt.show()

# Survival by gender
plt.figure(figsize=(6, 4))
sns.countplot(data=df, x="Sex", hue="Survived")
plt.title("Survival by Gender(24EU04226)")
plt.tight_layout()
plt.show()

# Survival by passenger class
plt.figure(figsize=(6, 4))
sns.countplot(data=df, x="Pclass", hue="Survived")
plt.title("Survival by Passenger Class(24EU04226)")
plt.tight_layout()
plt.show()

# Age distribution
plt.figure(figsize=(6, 4))
sns.histplot(data=df, x="Age", bins=20)
plt.title("Age Distribution(24EU04226)")
plt.tight_layout()
plt.show()

# Correlation heatmap
plt.figure(figsize=(7, 5))
sns.heatmap(df.corr(numeric_only=True), annot=True, cmap="coolwarm")
plt.title("Correlation Heatmap(24EU04226)")
plt.tight_layout()
plt.show()
