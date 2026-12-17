import pandas as pd
from sklearn.model_selection import train_test_split

df = pd.read_csv("tourism_project/data/tourism.csv")

# Drop identifier and redundant index columns
df.drop(columns=["Unnamed: 0", "CustomerID"], inplace=True, errors="ignore")
# converting unmarried as Single
df["MaritalStatus"] = df["MaritalStatus"].replace("Unmarried", "Single")
# Standardize inconsistent category labels
df["Gender"] = df["Gender"].replace("Fe Male", "Female")

# NOTE: Categorical columns (like TypeofContact, Occupation, Gender,
# ProductPitched, MaritalStatus, Designation) are raw strings.
# The training pipeline one-hot-encodes them, and the deployed app also sends
# raw string values. Encoding them here (e.g. LabelEncoder) would make training
# and serving use different representations, silently breaking predictions.

X = df.drop(columns=["ProdTaken"])
y = df["ProdTaken"]

# stratify=y keeps the (imbalanced) ProdTaken ratio consistent across splits
Xtrain, Xtest, ytrain, ytest = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

Xtrain.to_csv("Xtrain.csv", index=False)
Xtest.to_csv("Xtest.csv", index=False)
ytrain.to_csv("ytrain.csv", index=False)
ytest.to_csv("ytest.csv", index=False)

print("Data prepared: train/test splits written.")
print(f"Xtrain shape: {Xtrain.shape}, Xtest shape: {Xtest.shape}")
