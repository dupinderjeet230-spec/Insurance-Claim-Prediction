import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Create images folder automatically
os.makedirs("static/images", exist_ok=True)

# Load dataset
df = pd.read_csv("train.csv")

# Set style
sns.set_style("whitegrid")

# ---------------------------
# 1. Target Distribution
# ---------------------------
plt.figure(figsize=(6,4))
sns.countplot(x="Response", data=df)
plt.title("Target Distribution")
plt.savefig("static/images/target_distribution.png")
plt.close()

# ---------------------------
# 2. Gender Distribution
# ---------------------------
plt.figure(figsize=(6,4))
sns.countplot(x="Gender", data=df)
plt.title("Gender Distribution")
plt.savefig("static/images/gender_distribution.png")
plt.close()

# ---------------------------
# 3. Age Distribution
# ---------------------------
plt.figure(figsize=(8,5))
sns.histplot(df["Age"], bins=30, kde=True)
plt.title("Age Distribution")
plt.savefig("static/images/age_distribution.png")
plt.close()

# ---------------------------
# 4. Vehicle Age Distribution
# ---------------------------
plt.figure(figsize=(6,4))
sns.countplot(x="Vehicle_Age", data=df)
plt.title("Vehicle Age Distribution")
plt.savefig("static/images/vehicle_age_distribution.png")
plt.close()

# ---------------------------
# 5. Vehicle Damage Distribution
# ---------------------------
plt.figure(figsize=(6,4))
sns.countplot(x="Vehicle_Damage", data=df)
plt.title("Vehicle Damage Distribution")
plt.savefig("static/images/vehicle_damage_distribution.png")
plt.close()

# ---------------------------
# 6. Previously Insured
# ---------------------------
plt.figure(figsize=(6,4))
sns.countplot(x="Previously_Insured", data=df)
plt.title("Previously Insured")
plt.savefig("static/images/previously_insured.png")
plt.close()

# ---------------------------
# 7. Annual Premium Distribution
# ---------------------------
plt.figure(figsize=(8,5))
sns.histplot(df["Annual_Premium"], bins=40, kde=True)
plt.title("Annual Premium Distribution")
plt.savefig("static/images/annual_premium_distribution.png")
plt.close()

# ---------------------------
# 8. Correlation Heatmap
# ---------------------------
plt.figure(figsize=(10,8))
sns.heatmap(
    df.select_dtypes(include="number").corr(),
    annot=True,
    cmap="coolwarm"
)
plt.title("Correlation Heatmap")
plt.savefig("static/images/correlation_heatmap.png")
plt.close()

# ---------------------------
# 9. Age vs Response
# ---------------------------
plt.figure(figsize=(8,5))
sns.boxplot(x="Response", y="Age", data=df)
plt.title("Age vs Response")
plt.savefig("static/images/age_vs_response.png")
plt.close()

# ---------------------------
# 10. Annual Premium vs Response
# ---------------------------
plt.figure(figsize=(8,5))
sns.boxplot(x="Response", y="Annual_Premium", data=df)
plt.title("Annual Premium vs Response")
plt.savefig("static/images/premium_vs_response.png")
plt.close()

print("✅ All graphs have been generated successfully!")