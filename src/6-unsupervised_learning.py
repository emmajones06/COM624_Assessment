
import pandas as pd
from pathlib import Path

from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
from sklearn.ensemble import IsolationForest
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics import silhouette_score

# Load the cleaned dataset
project_folder = Path(__file__).resolve().parent.parent
input_file = project_folder / "data" / "processed" / "phishing_model_ready.csv"
output_folder = project_folder / "data" / "processed"

df = pd.read_csv(input_file, keep_default_na=False)

print("Dataset shape:", df.shape)

# Remove columns that should not be used
df = df.drop(columns=["body_word_count"], errors="ignore")

# Group domains into the top 20, Known and Unknown categories
def group_domains(column):
    values = df[column].replace(["", "NaN", "nan", "None"], pd.NA)

    top_20 = values.dropna().value_counts().head(20).index

    df[column] = values.apply(
        lambda x: x if pd.isna(x) else x if x in top_20 else "Known"
    ).fillna("Unknown")

for column in ["sender_domain", "reply_to_domain"]:
    group_domains(column)

# Separate text, categorical and numerical features
text_features = ["subject", "body"]

categorical_features = [
    "attachment_type",
    "spf_result",
    "dkim_result",
    "sender_domain",
    "sender_tld",
    "reply_to_domain",
    "reply_to_tld",
    "reply_domain_match"
]

numerical_features = [
    "num_links",
    "has_attachment",
    "email_size_kb",
    "received_hops",
    "has_sender_email",
    "has_reply_to",
    "subject_length",
    "subject_word_count",
    "body_length",
    "subject_urgency",
    "subject_threat",
    "subject_reward",
    "subject_authority",
    "subject_politeness",
    "body_urgency",
    "body_threat",
    "body_reward",
    "body_authority",
    "body_action",
    "body_politeness"
]

# Prepare the features for clustering
numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler(with_mean=False))
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer(
    transformers=[
        ("subject", TfidfVectorizer(max_features=1000, ngram_range=(1, 2)), "subject"),
        ("body", TfidfVectorizer(max_features=3000, ngram_range=(1, 2)), "body"),
        ("categorical", categorical_pipeline, categorical_features),
        ("numerical", numeric_pipeline, numerical_features)
    ]
)

X = preprocessor.fit_transform(df)
labels = df["label"].astype(int)

print("Prepared feature shape:", X.shape)

# Run K-Means clustering
kmeans = KMeans(n_clusters=5, random_state=42, n_init=10)
kmeans_labels = kmeans.fit_predict(X)

print("\nK-Means cluster sizes:")
print(pd.Series(kmeans_labels).value_counts().sort_index())

# Select a sample for the more expensive algorithms
sample_size = min(3000, X.shape[0])
sample_indices = df.sample(n=sample_size, random_state=42).index
X_sample = X[sample_indices]

# Reduce dimensions for hierarchical clustering, DBSCAN and anomaly detection
svd = TruncatedSVD(n_components=50, random_state=42)
X_reduced = svd.fit_transform(X_sample)

print("\nVariance explained by reduced features:",
      round(svd.explained_variance_ratio_.sum(), 3))

# Run hierarchical clustering
hierarchical = AgglomerativeClustering(n_clusters=5)
hierarchical_labels = hierarchical.fit_predict(X_reduced)

print("\nHierarchical cluster sizes:")
print(pd.Series(hierarchical_labels).value_counts().sort_index())

# Run DBSCAN
dbscan = DBSCAN(eps=1.5, min_samples=10)
dbscan_labels = dbscan.fit_predict(X_reduced)

print("\nDBSCAN cluster sizes:")
print(pd.Series(dbscan_labels).value_counts().sort_index())

# Run anomaly detection
isolation_forest = IsolationForest(
    contamination="auto",
    random_state=42
)

anomaly_labels = isolation_forest.fit_predict(X_reduced)

print("\nIsolation Forest results:")
print(pd.Series(anomaly_labels).value_counts())

# Compare clustering results with the known labels
results = pd.DataFrame({
    "label": labels,
    "kmeans_cluster": kmeans_labels
})

print("\nK-Means clusters compared with actual labels:")
print(pd.crosstab(results["kmeans_cluster"], results["label"]))

sample_results = pd.DataFrame({
    "label": labels.loc[sample_indices].values,
    "hierarchical_cluster": hierarchical_labels,
    "dbscan_cluster": dbscan_labels,
    "anomaly": anomaly_labels
}, index=sample_indices)

print("\nHierarchical clusters compared with actual labels:")
print(pd.crosstab(
    sample_results["hierarchical_cluster"],
    sample_results["label"]
))

print("\nDBSCAN clusters compared with actual labels:")
print(pd.crosstab(
    sample_results["dbscan_cluster"],
    sample_results["label"]
))

# Calculate silhouette scores where possible
if len(set(kmeans_labels)) > 1:
    print("\nK-Means silhouette score:",
          round(silhouette_score(X, kmeans_labels, sample_size=3000,
                                 random_state=42), 3))

if len(set(hierarchical_labels)) > 1:
    print("Hierarchical silhouette score:",
          round(silhouette_score(X_reduced, hierarchical_labels), 3))

if len(set(dbscan_labels)) > 1 and len(set(dbscan_labels)) < sample_size:
    print("DBSCAN silhouette score:",
          round(silhouette_score(X_reduced, dbscan_labels), 3))

# Save clustering results
results.to_csv(output_folder / "kmeans_results.csv", index=False)
sample_results.to_csv(output_folder / "sample_clustering_results.csv")

print("\nUnsupervised learning complete.")
