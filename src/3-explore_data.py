import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load cleaned dataset
df = pd.read_csv(r"C:\Users\44792\PycharmProjects\COM624_Assessment\data\processed\phishing_cleaned.csv")

print("DATASET EXPLORATION")
print("==============================")
print("Dataset shape:", df.shape)

# 1. Class distribution
print("\nLabel distribution:")
print(df["label"].value_counts())
"""
sns.countplot(data=df, x="label")
plt.title("Distribution of Email Classes")
plt.xlabel("Email Class")
plt.ylabel("Number of Emails")
plt.tight_layout()
plt.show()

# 2. Missing values
missing = df.isna().sum()
missing = missing[missing > 0].sort_values(ascending=False)

print("\nMissing values:")
print(missing)

missing.plot(kind="bar")
plt.title("Missing Values by Column")
plt.xlabel("Column")
plt.ylabel("Number of Missing Values")
plt.xticks(rotation=45, ha="right")
plt.tight_layout()
plt.show()

# 3. Number of links by email class
sns.boxplot(data=df, x="label", y="num_links")
plt.title("Number of Links by Email Class")
plt.xlabel("Email Class")
plt.ylabel("Number of Links")
plt.tight_layout()
plt.show()

# 4. Email size by email class
sns.boxplot(data=df, x="label", y="email_size_kb")
plt.title("Email Size by Email Class")
plt.xlabel("Email Class")
plt.ylabel("Email Size (KB)")
plt.tight_layout()
plt.show()

# 5. SPF results by email class
sns.countplot(data=df, x="spf_result", hue="label")
plt.title("SPF Results by Email Class")
plt.xlabel("SPF Result")
plt.ylabel("Number of Emails")
plt.tight_layout()
plt.show()

# 6. DKIM results by email class
sns.countplot(data=df, x="dkim_result", hue="label")
plt.title("DKIM Results by Email Class")
plt.xlabel("DKIM Result")
plt.ylabel("Number of Emails")
plt.tight_layout()
plt.show()

# 7. Correlation heatmap
numerical_columns = [
    "num_links",
    "email_size_kb",
    "spam_score",
    "received_hops",
    "send_hour"
]

correlation = df[numerical_columns].corr()

sns.heatmap(correlation, annot=True, cmap="coolwarm", fmt=".2f")
plt.title("Correlation Between Numerical Features")
plt.tight_layout()
plt.show()"""

print("\nDATASET EXPLORATION COMPLETE")

print("\nEMAIL SIZE INVESTIGATION")

print("Minimum email size:")
print(df["email_size_kb"].min())

print("\nMaximum email size:")
print(df["email_size_kb"].max())

print("\nNegative email sizes:")
print((df["email_size_kb"] < 0).sum())

print("\nEmail size statistics:")
print(df["email_size_kb"].describe())

print("\nEXTREME EMAIL SIZE INVESTIGATION")

# Count negative values
print("Negative values:")
print((df["email_size_kb"] < 0).sum())

# Count values above 1000 KB
print("\nValues above 1000 KB:")
print((df["email_size_kb"] > 1000).sum())

# Count values above 10000 KB
print("\nValues above 10000 KB:")
print((df["email_size_kb"] > 10000).sum())

# Display largest email sizes
print("\n10 largest email sizes:")
print(
    df["email_size_kb"]
    .nlargest(10)
)

# Display email size percentiles
print("\nEmail size percentiles:")
print(
    df["email_size_kb"].quantile(
        [0.50, 0.75, 0.90, 0.95, 0.99, 0.999]
    )
)

print("\nINVESTIGATING LARGE EMAILS")

# Select emails larger than 10,000 KB
large_emails = df[df["email_size_kb"] > 10000]

print("Number of large emails:", len(large_emails))

# Display relevant information
print("\nLarge email details:")

print(
    large_emails[
        [
            "email_size_kb",
            "label",
            "has_attachment",
            "attachment_type",
            "num_links"
        ]
    ].head(20)
)

# Compare email sizes by class
print("\nLarge emails by class:")
print(large_emails["label"].value_counts())

# Compare attachment types
print("\nAttachment types:")
print(large_emails["attachment_type"].value_counts(dropna=False))

print("\nSPAM SCORE INVESTIGATION")

print("\nSpam score statistics:")
print(df["spam_score"].describe())

print("\nSpam score by email class:")
print(
    df.groupby("label")["spam_score"].describe()
)

# Visualise spam score by email class
sns.boxplot(data=df, x="label", y="spam_score")

plt.title("Spam Score by Email Class")
plt.xlabel("Email Class")
plt.ylabel("Spam Score")
plt.tight_layout()
plt.show()