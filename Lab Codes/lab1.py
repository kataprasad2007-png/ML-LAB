"""
24CS387: Machine Learning Algorithms Lab (VI Semester)
Lab 1 — Data Acquisition, Exploration, and Statistical Analysis
Reg. No.: 24EU04226
"""


# ==============================================================
# Task 1: NumPy Basics — Array Creation, Properties, Mathematical & Statistical Operations
# ==============================================================

import numpy as np

print("24EU04226")

# ===========================
# Creating Arrays
# ===========================
arr1 = np.array([10, 20, 30, 40, 50])
print("1D Array:", arr1)

arr2 = np.array([[1, 2, 3],
                 [4, 5, 6]])
print("\n2D Array:\n", arr2)

# ===========================
# Special Arrays
# ===========================
print("\nZeros Array:")
print(np.zeros((2, 3)))

print("\nOnes Array:")
print(np.ones((3, 3)))

print("\nIdentity Matrix:")
print(np.eye(4))

print("\nArray with Range:")
print(np.arange(1, 11))

print("\nEven Numbers:")
print(np.arange(2, 21, 2))

print("\nLinearly Spaced Values:")
print(np.linspace(0, 10, 5))

# ===========================
# Array Properties
# ===========================
print("\nShape:", arr2.shape)
print("Size:", arr2.size)
print("Dimensions:", arr2.ndim)
print("Data Type:", arr2.dtype)

# ===========================
# Mathematical Operations
# ===========================
print("\nAddition:", arr1 + 5)
print("Subtraction:", arr1 - 5)
print("Multiplication:", arr1 * 2)
print("Division:", arr1 / 2)
print("Square:", arr1 ** 2)
print("Square Root:", np.sqrt(arr1))

# ===========================
# Statistical Functions
# ===========================
print("\nSum:", np.sum(arr1))
print("Mean:", np.mean(arr1))
print("Median:", np.median(arr1))
print("Maximum:", np.max(arr1))
print("Minimum:", np.min(arr1))
print("Standard Deviation:", np.std(arr1))
print("Variance:", np.var(arr1))


# ==============================================================
# Task 1: NumPy Basics — Indexing, Slicing, Reshaping, Concatenation, Sorting, Random, Matrix & Logical Operations
# ==============================================================

print("24EU04226")

# ===========================
# Indexing and Slicing
# ===========================
print("\nFirst Element:", arr1[0])
print("Last Element:", arr1[-1])
print("Elements from Index 1 to 3:", arr1[1:4])

# ===========================
# Reshaping Arrays
# ===========================
a = np.arange(1, 13)
print("\nOriginal Array:")
print(a)

print("\nReshaped to 3x4:")
print(a.reshape(3, 4))

# ===========================
# Array Concatenation
# ===========================
a = np.array([1, 2, 3])
b = np.array([4, 5, 6])
print("\nConcatenated Array:")
print(np.concatenate((a, b)))

# ===========================
# Sorting
# ===========================
arr = np.array([8, 3, 9, 1, 5])
print("\nOriginal:", arr)
print("Sorted:", np.sort(arr))

# ===========================
# Random Numbers
# ===========================
print("\nRandom Integers:")
print(np.random.randint(1, 100, 5))

print("\nRandom Decimal Numbers:")
print(np.random.rand(3))

# ===========================
# Matrix Operations
# ===========================
A = np.array([[1, 2],
              [3, 4]])
B = np.array([[5, 6],
              [7, 8]])

print("\nMatrix Addition:")
print(A + B)

print("\nMatrix Subtraction:")
print(A - B)

print("\nMatrix Multiplication:")
print(np.dot(A, B))

print("\nTranspose of Matrix A:")
print(A.T)

# ===========================
# Logical Operations
# ===========================
print("\nElements Greater Than 25:")
print(arr1 > 25)

print("\nElements Greater Than 25:")
print(arr1[arr1 > 25])

# ===========================
# Aggregate Operations
# ===========================
matrix = np.array([[2, 4, 6],
                   [8, 10, 12]])

print("\nRow-wise Sum:")
print(np.sum(matrix, axis=1))

print("\nColumn-wise Sum:")
print(np.sum(matrix, axis=0))


# ==============================================================
# Task 1: Pandas Basics — Exploring the Titanic Dataset
# ==============================================================

import pandas as pd
import seaborn as sns

print("24EU04226")

# Load Titanic Dataset
df = sns.load_dataset("titanic")

# Display Data
print("First 5 Rows:")
print(df.head())

print("\nLast 5 Rows:")
print(df.tail())

print("\nRandom 5 Rows:")
print(df.sample(5))

# Dataset Information
print("\nShape of Dataset:")
print(df.shape)

print("\nNumber of Rows:")
print(df.shape[0])

print("\nNumber of Columns:")
print(df.shape[1])

print("\nColumn Names:")
print(df.columns)

print("\nData Types:")
print(df.dtypes)

print("\nDataset Information:")
df.info()

# Statistical Summary
print("\nStatistical Summary:")
print(df.describe())

print("\nSummary Including Categorical Columns:")
print(df.describe(include='all'))

# Missing Values
print("\nMissing Values:")
print(df.isnull().sum())

# Duplicate Values
print("\nDuplicate Rows:")
print(df.duplicated().sum())

# Unique Values
print("\nUnique Values in Each Column:")
print(df.nunique())

print("\nUnique Passenger Classes:")
print(df["class"].unique())


# ==============================================================
# Task 2: Iris Dataset — Central Tendency, Dispersion, Skewness & Kurtosis
# ==============================================================

import pandas as pd
from sklearn.datasets import load_iris

print("24EU04226")

# Load Iris dataset from sklearn
iris_raw = load_iris()
iris_df = pd.DataFrame(data=iris_raw.data, columns=iris_raw.feature_names)

# Map numeric targets to taxonomic species names
iris_df['species_id'] = iris_raw.target
species_mapping = {i: name for i, name in enumerate(iris_raw.target_names)}
iris_df['species_name'] = iris_df['species_id'].map(species_mapping)

print("Iris dimensions:", iris_df.shape)
print("Missing entries checking:\n", iris_df.isnull().sum())
print(iris_df.head(3))

# Calculating central tendency across variables
for col in iris_raw.feature_names:
    mean_val = iris_df[col].mean()
    median_val = iris_df[col].median()
    mode_val = iris_df[col].mode()[0]
    print(f"Feature: {col}")
    print(f"  Mean:   {mean_val:.4f} cm")
    print(f"  Median: {median_val:.4f} cm")
    print(f"  Mode:   {mode_val:.4f} cm")
    print("-" * 40)

# Calculating dispersion characteristics
for col in iris_raw.feature_names:
    variance = iris_df[col].var()
    std_dev = iris_df[col].std()
    data_range = iris_df[col].max() - iris_df[col].min()
    q1 = iris_df[col].quantile(0.25)
    q3 = iris_df[col].quantile(0.75)
    print(f"Feature: {col}")
    print(f"  Variance:           {variance:.4f}")
    print(f"  Std Deviation:      {std_dev:.4f}")
    print(f"  Range (Max - Min):  {data_range:.4f}")
    print(f"  IQR (Q3 - Q1):      {q3 - q1:.4f}")
    print("-" * 40)

# Evaluating distribution moments
for col in iris_raw.feature_names:
    skewness = iris_df[col].skew()
    kurtosis = iris_df[col].kurt()
    print(f"Feature: {col}")
    print(f"  Skewness (Asymmetry): {skewness:.4f}")
    print(f"  Kurtosis (Tails):     {kurtosis:.4f}")
    print("-" * 40)


# ==============================================================
# Task 2: Iris Dataset — Group-Wise Statistics by Species
# ==============================================================

print("24EU04226")

# Segmenting by class species using groupby
grouped_species = iris_df.groupby('species_name')

print("--- Group-Wise Mean Values ---")
print(grouped_species[iris_raw.feature_names].mean())

print("\n--- Group-Wise Standard Deviation Profiles ---")
print(grouped_species[iris_raw.feature_names].std())

aggregated_stats = iris_df.groupby('species_name')['petal length (cm)'].agg(['mean', 'median', 'std', 'skew'])
print("Aggregated Statistics (Petal Length):\n", aggregated_stats)


# ==============================================================
# Task 3: Load Iris Dataset via Seaborn
# ==============================================================

import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

print("24EU04226")

# Load Iris Dataset
df = sns.load_dataset("iris")

# Display first five rows
print(df.head())


# ==============================================================
# Task 3: Univariate Visualizations — Histogram, Count Plot, Box Plot, Violin Plot & Density Plot
# ==============================================================

# Histogram
plt.figure(figsize=(6, 4))
sns.histplot(df["sepal_length"], bins=15, kde=True)
plt.title("Histogram of Sepal Length(24EU04226)")
plt.tight_layout()
plt.show()

# Count Plot
plt.figure(figsize=(6, 4))
sns.countplot(x="species", data=df)
plt.title("Species Count(24EU04226)")
plt.tight_layout()
plt.show()

# Box Plot
plt.figure(figsize=(6, 4))
sns.boxplot(y="petal_length", data=df)
plt.title("Box Plot of Petal Length(24EU04226)")
plt.tight_layout()
plt.show()

# Violin Plot
plt.figure(figsize=(6, 4))
sns.violinplot(y="petal_width", data=df)
plt.title("Violin Plot of Petal Width(24EU04226)")
plt.tight_layout()
plt.show()

# Density Plot
plt.figure(figsize=(6, 4))
sns.kdeplot(df["sepal_width"], fill=True)
plt.title("Density Plot of Sepal Width(24EU04226)")
plt.tight_layout()
plt.show()


# ==============================================================
# Task 3: Multivariate Visualizations — Scatter Plot, Pair Plot, Heatmap, Box Plot, Violin Plot & Bar Plot
# ==============================================================

# Scatter Plot
plt.figure(figsize=(6, 4))
sns.scatterplot(x="sepal_length", y="petal_length",
                hue="species", data=df)
plt.title("Sepal Length vs Petal Length(24EU04226)")
plt.tight_layout()
plt.show()

# Pair Plot
g = sns.pairplot(df, hue="species")
g.fig.suptitle("Pair Plot of Iris Dataset(24EU04226)", y=1.02)
plt.show()

# Correlation Heatmap
plt.figure(figsize=(7, 5))
sns.heatmap(df.corr(numeric_only=True),
            annot=True,
            cmap="coolwarm")
plt.title("Correlation Heatmap(24EU04226)")
plt.tight_layout()
plt.show()

# Box Plot by Species
plt.figure(figsize=(6, 4))
sns.boxplot(x="species", y="petal_length", data=df)
plt.title("Petal Length by Species(24EU04226)")
plt.tight_layout()
plt.show()

# Violin Plot by Species
plt.figure(figsize=(6, 4))
sns.violinplot(x="species", y="sepal_width", data=df)
plt.title("Sepal Width by Species(24EU04226)")
plt.tight_layout()
plt.show()

# Bar Plot
plt.figure(figsize=(6, 4))
sns.barplot(x="species", y="petal_width", data=df)
plt.title("Average Petal Width by Species(24EU04226)")
plt.tight_layout()
plt.show()


# ==============================================================
# Task 4: Load Sonar Dataset
# ==============================================================

import pandas as pd

print("24EU04226")

# Load Sonar Dataset from GitHub
url = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/sonar.csv"
df = pd.read_csv(url, header=None)

# Rename the last column as Target
df.rename(columns={60: "Target"}, inplace=True)

print(df.head())


# ==============================================================
# Task 4: Sonar Dataset — Statistical Insights
# ==============================================================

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


# ==============================================================
# Task 4: Sonar Dataset — Correlation Analysis Heatmap
# ==============================================================

import matplotlib.pyplot as plt
import seaborn as sns

# Correlation matrix
corr = df.iloc[:, :-1].corr()

plt.figure(figsize=(10, 8))
sns.heatmap(corr, cmap="coolwarm")
plt.title("Correlation Matrix(24EU04226)")
plt.tight_layout()
plt.show()


# ==============================================================
# Task 4: Identify Significant Features (Correlation with Feature 0)
# ==============================================================

print("24EU04226")

# Correlation of features with Feature 0
print(df.corr(numeric_only=True)[0].sort_values(ascending=False))


# ==============================================================
# Task 4: Python Environment Verification
# ==============================================================

import sys
import numpy

print("24EU04226")
print(sys.executable)
print(numpy.__version__)


# ==============================================================
# Task 4: Iris Dataset — Basic Exploration Summary
# ==============================================================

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


# ==============================================================
# Post Lab Task: Exploratory Data Analysis on Titanic Dataset
# ==============================================================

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
