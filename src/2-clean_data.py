import pandas as pd
from dateutil import parser

# Load original dataset
df = pd.read_csv("../data/raw/phishing_dataset.csv")

print("Original dataset shape:", df.shape)

# Remove whitespace from text columns
for column in df.select_dtypes(include="str").columns:
    df[column] = df[column].str.strip()

# Replace empty strings with missing values
df = df.replace(r"^\s*$", pd.NA, regex=True)

# Remove email_id as it is just a dataset identifier
df = df.drop(columns=["email_id"])

# Remove duplicate records after dropping email_id as some records may differ by
# only the email_id, meaning new duplicate records may be created after dropping
original_rows = len(df)
df = df.drop_duplicates()
duplicates_removed = original_rows - len(df)
print("Duplicate rows removed:", duplicates_removed)

# Standardise classification labels
df["label"] = df["label"].str.lower()
label_mapping = {
    "legit": 0,
    "legitimate": 0,
    "safe": 0,
    "ham": 0,
    "0": 0,
    "phish": 1,
    "phishing": 1,
    "spam/phishing": 1,
    "1": 1
}
df["label"] = df["label"].map(label_mapping)
df["label"] = df["label"].astype("Int64")

# Standardise attachment indicators
attachment_mapping = {
    "y": 1,
    "yes": 1,
    "1": 1,
    "true": 1,
    "n": 0,
    "no": 0,
    "0": 0,
    "false": 0
}
df["has_attachment"] = (
    df["has_attachment"]
    .str.lower()
    .map(attachment_mapping)
)
df["has_attachment"] = df["has_attachment"].astype("Int64")

# Standardise categorical columns
categorical_columns = [
    "attachment_type",
    "spf_result",
    "dkim_result",
    "language"
]
for column in categorical_columns:
    df[column] = df[column].str.lower()


# Convert numerical columns to numeric data types
# Integer columns
integer_columns = [
    "num_links",
    "received_hops",
    "send_hour"
]
for column in integer_columns:
    df[column] = pd.to_numeric(df[column], errors="coerce")
    # Replace decimal values with missing values
    df.loc[
        df[column].notna() & (df[column] % 1 != 0),
        column
    ] = pd.NA
    df[column] = df[column].astype("Int64")
# Decimal columns
decimal_columns = [
    "email_size_kb",
    "spam_score"
]
for column in decimal_columns:
    df[column] = pd.to_numeric(df[column], errors="coerce")

# Replace invalid negative values with missing values
invalid_columns = [
    "num_links",
    "email_size_kb",
    "received_hops",
    "spam_score"
]
for column in invalid_columns:
    df.loc[df[column] < 0, column] = pd.NA

# Check send_hour values
df.loc[
    (df["send_hour"] < 0) | (df["send_hour"] > 23),
    "send_hour"
] = pd.NA

# Convert integer columns to nullable integer types
for column in integer_columns:
    df[column] = df[column].astype("Int64")

# Standardise dates while keeping timezone information
def standardise_date(value):
    if pd.isna(value):
        return pd.NA
    try:
        date = parser.parse(
            str(value),
            dayfirst="/" in str(value)
        )
        return date.isoformat(sep=" ")
    except (ValueError, TypeError, OverflowError):
        return pd.NA

df["date"] = df["date"].apply(standardise_date)

# Display cleaning results
print("\nCLEANING RESULTS")
print("-" * 60)

print("Duplicate rows removed:", duplicates_removed)
print("Final dataset shape:", df.shape)

print("\nData types:")
print(df.dtypes)

print("\nMissing values:")
print(df.isna().sum())

print("\nLabel distribution:")
print(df["label"].value_counts(dropna=False))

print("\nRemaining duplicate rows:")
print(df.duplicated().sum())

# Save cleaned dataset
df.to_csv(
    r"../data\processed\phishing_cleaned.csv",
    index=False
)
print("\nCleaned dataset saved as phishing_cleaned.csv")
