import pandas as pd

df = pd.read_csv("data/raw/telco_churn.csv")

print("Dataset loaded successfully!")

print("\nDataset shape:")
print(df.shape)

print("\nFirst five records:")
print(df.head())

print("\nColumn names:")
print(df.columns.tolist())

print("\nDataset information:")
df.info()

print("\nChurn distribution:")
print(df["Churn"].value_counts())