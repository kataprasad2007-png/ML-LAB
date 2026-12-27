"""
24CS386: Machine Learning Algorithms Lab (VI Semester)
Experiment 1 — task3_iris_visualizations.py
Reg. No.: 24EU04226
"""


# ============================================================
# Task 3: Load Iris Dataset via Seaborn
# ============================================================

import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

print("24EU04226")

# Load Iris Dataset
df = sns.load_dataset("iris")

# Display first five rows
print(df.head())


# ============================================================
# Task 3: Univariate Visualizations — Histogram, Count Plot, Box Plot, Violin Plot & Density Plot
# ============================================================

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


# ============================================================
# Task 3: Multivariate Visualizations — Scatter Plot, Pair Plot, Heatmap, Box Plot, Violin Plot & Bar Plot
# ============================================================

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
