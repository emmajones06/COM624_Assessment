import pandas as pd
from pathlib import Path

# Load privacy-processed dataset
project_folder = Path(__file__).resolve().parent.parent
input_file = project_folder / "data" / "processed" / "phishing_private.csv"
output_file = project_folder / "data" / "processed" / "phishing_features.csv"

df = pd.read_csv(input_file)

# Remove records without a classification label
df = df.dropna(subset=["label"]).copy()
df["label"] = df["label"].astype(int)

# Replace name hashes with [NAME]
for column in ["subject", "body"]:
    df[column] = [
        str(text).replace(str(sender), "[NAME]").replace(str(receiver), "[NAME]")
        if pd.notna(text) else text
        for text, sender, receiver in zip(
            df[column], df["sender_name"], df["receiver_name"]
        )
    ]

# Create sender and reply-to features
df["has_sender_email"] = df["sender_email"].notna().astype(int)
df["has_reply_to"] = df["reply_to"].notna().astype(int)

df["sender_domain"] = (
    df["sender_email"].astype("string").str.lower()
    .str.extract(r"@([^@\s]+)$", expand=False)
)

df["sender_tld"] = df["sender_domain"].str.rsplit(".", n=1).str[-1]

df["reply_to_domain"] = (
    df["reply_to"].astype("string").str.lower()
    .str.extract(r"@([^@\s]+)$", expand=False)
)

df["reply_to_tld"] = df["reply_to_domain"].str.rsplit(".", n=1).str[-1]

df["reply_domain_match"] = pd.Series(
    pd.NA, index=df.index, dtype="Int64"
)

both_domains = df["sender_domain"].notna() & df["reply_to_domain"].notna()

df.loc[both_domains, "reply_domain_match"] = (
    df.loc[both_domains, "sender_domain"] ==
    df.loc[both_domains, "reply_to_domain"]
).astype(int)

# Create subject and body length features
df["subject_length"] = df["subject"].str.len().fillna(0)
df["subject_word_count"] = df["subject"].str.split().str.len().fillna(0)
df["body_length"] = df["body"].str.len().fillna(0)
df["body_word_count"] = df["body"].str.split().str.len().fillna(0)

# Create language frequency features
word_groups = {
    "urgency": ["urgent", "immediately", "asap", "now", "deadline", "today", "soon"],
    "threat": ["suspend", "suspended", "blocked", "expire", "expired", "disabled", "locked", "penalty", "warning"],
    "reward": ["prize", "reward", "refund", "bonus", "gift", "winnings", "claim", "£", "$"],
    "authority": ["security", "administrator", "admin", "official", "department", "compliance", "support"],
    "action": ["click", "verify", "confirm", "update", "reset", "submit", "login", "provide"],
    "politeness": ["please", "kindly", "thank", "thanks", "appreciate", "regards", "sincerely"]
}

for column in ["subject", "body"]:
    text = df[column].fillna("").astype(str).str.lower()
    text = text.str.replace(r"<[^>]*>", " ", regex=True)
    text = text.str.replace("[name]", " ", regex=False)

    total_words = text.str.findall(r"\b[a-z]+\b").str.len()

    for group, words in word_groups.items():
        if column == "subject" and group == "action":
            continue

        pattern = r"\b(?:" + "|".join(words) + r")\b"
        word_count = text.str.count(pattern)

        df[f"{column}_{group}"] = (
            word_count / total_words.replace(0, pd.NA) * 100
        ).fillna(0)

# Remove unnecessary columns
df = df.drop(columns=[
    "date",
    "sender_name",
    "sender_email",
    "reply_to",
    "receiver_name",
    "receiver_email",
    "send_hour",
    "spam_score",
    "language"
], errors="ignore")

# Save feature-engineered dataset
df.to_csv(output_file, index=False)

# Display results
print("Feature engineering complete.")
print("Final dataset shape:", df.shape)

print("\nFinal columns:")
print(df.columns.tolist())

print("\nClass distribution:")
print(df["label"].value_counts())

print("\nMissing values:")
print(df.isna().sum())

print("\nSaved to:", output_file)
