# ============================================================
# SEARCH RANKING MODEL
# Rank Search Results by Relevance Using User Signals
# ============================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import GroupShuffleSplit
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import ndcg_score

import warnings
warnings.filterwarnings("ignore")

# ============================================================
# 1. CONFIGURATION
# ============================================================

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

N_QUERIES = 500
DOCUMENTS_PER_QUERY = 20
TOP_K = 5


# ============================================================
# 2. CREATE SYNTHETIC SEARCH DATA
# ============================================================

def generate_search_data():

    rows = []

    for query_id in range(N_QUERIES):

        # Query characteristics
        query_length = np.random.randint(1, 8)

        for document_id in range(DOCUMENTS_PER_QUERY):

            # ------------------------------------------------
            # Document / query features
            # ------------------------------------------------

            text_similarity = np.random.beta(5, 2)

            semantic_similarity = np.clip(
                text_similarity + np.random.normal(0, 0.08),
                0,
                1
            )

            document_quality = np.random.beta(6, 2)

            freshness = np.random.beta(4, 3)

            # ------------------------------------------------
            # User behavior signals
            # ------------------------------------------------

            impressions = np.random.randint(20, 1000)

            # CTR influenced by relevance
            true_relevance = (
                0.40 * text_similarity +
                0.25 * semantic_similarity +
                0.20 * document_quality +
                0.15 * freshness
            )

            true_relevance = np.clip(true_relevance, 0, 1)

            ctr = np.clip(
                0.02 +
                0.55 * true_relevance +
                np.random.normal(0, 0.05),
                0,
                1
            )

            clicks = np.random.binomial(
                impressions,
                ctr
            )

            # Dwell time in seconds
            dwell_time = np.clip(
                10 +
                250 * true_relevance +
                np.random.normal(0, 30),
                5,
                600
            )

            # User's previous interaction
            historical_interaction = np.random.beta(3, 4)

            # Original search position
            original_position = np.random.randint(
                1,
                DOCUMENTS_PER_QUERY + 1
            )

            # Position bias
            position_bias = 1 / np.log2(
                original_position + 1
            )

            # ------------------------------------------------
            # Relevance label
            # ------------------------------------------------

            relevance_score = (
                0.30 * text_similarity +
                0.20 * semantic_similarity +
                0.15 * document_quality +
                0.10 * freshness +
                0.10 * ctr +
                0.10 * (dwell_time / 600) +
                0.05 * historical_interaction
            )

            # Add realistic noise
            relevance_score += np.random.normal(0, 0.04)

            relevance_score = np.clip(
                relevance_score,
                0,
                1
            )

            # Convert to graded relevance
            if relevance_score >= 0.80:
                relevance_label = 4
            elif relevance_score >= 0.65:
                relevance_label = 3
            elif relevance_score >= 0.50:
                relevance_label = 2
            elif relevance_score >= 0.30:
                relevance_label = 1
            else:
                relevance_label = 0

            rows.append([
                query_id,
                document_id,
                query_length,
                text_similarity,
                semantic_similarity,
                document_quality,
                freshness,
                impressions,
                clicks,
                ctr,
                dwell_time,
                historical_interaction,
                original_position,
                position_bias,
                relevance_label
            ])

    columns = [
        "query_id",
        "document_id",
        "query_length",
        "text_similarity",
        "semantic_similarity",
        "document_quality",
        "freshness",
        "impressions",
        "clicks",
        "ctr",
        "dwell_time",
        "historical_interaction",
        "original_position",
        "position_bias",
        "relevance"
    ]

    return pd.DataFrame(rows, columns=columns)


# ============================================================
# 3. LOAD DATA
# ============================================================

df = generate_search_data()

print("\n============================================================")
print("SEARCH RANKING DATASET")
print("============================================================")

print("Dataset shape:", df.shape)

print("\nFirst 5 rows:")
print(df.head())

print("\nRelevance distribution:")
print(df["relevance"].value_counts().sort_index())


# ============================================================
# 4. FEATURE SELECTION
# ============================================================

features = [
    "query_length",
    "text_similarity",
    "semantic_similarity",
    "document_quality",
    "freshness",
    "impressions",
    "clicks",
    "ctr",
    "dwell_time",
    "historical_interaction",
    "original_position",
    "position_bias"
]

X = df[features]
y = df["relevance"]
groups = df["query_id"]


# ============================================================
# 5. TRAIN / TEST SPLIT BY QUERY
# ============================================================

# IMPORTANT:
# We split by query instead of randomly splitting rows.
# Otherwise documents from the same query could appear
# in both train and test data.

splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.20,
    random_state=RANDOM_STATE
)

train_idx, test_idx = next(
    splitter.split(
        X,
        y,
        groups=groups
    )
)

X_train = X.iloc[train_idx]
X_test = X.iloc[test_idx]

y_train = y.iloc[train_idx]
y_test = y.iloc[test_idx]

train_groups = groups.iloc[train_idx]
test_groups = groups.iloc[test_idx]

print("\nTraining queries:", train_groups.nunique())
print("Testing queries:", test_groups.nunique())


# ============================================================
# 6. FEATURE SCALING
# ============================================================

scaler = MinMaxScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)


# ============================================================
# 7. TRAIN RANKING MODEL
# ============================================================

print("\n============================================================")
print("TRAINING RANKING MODEL")
print("============================================================")

model = RandomForestRegressor(
    n_estimators=300,
    max_depth=12,
    min_samples_split=5,
    min_samples_leaf=2,
    random_state=RANDOM_STATE,
    n_jobs=-1
)

model.fit(
    X_train_scaled,
    y_train
)

print("Model training completed.")


# ============================================================
# 8. PREDICT RELEVANCE SCORES
# ============================================================

predicted_scores = model.predict(X_test_scaled)


# ============================================================
# 9. NDCG FUNCTION
# ============================================================

def calculate_ndcg(data, true_labels, predicted_scores, k=5):

    scores = []

    query_values = data["query_id"].values

    unique_queries = np.unique(query_values)

    for query in unique_queries:

        mask = query_values == query

        actual = true_labels[mask]
        predicted = predicted_scores[mask]

        if len(actual) > 1:

            score = ndcg_score(
                [actual],
                [predicted],
                k=min(k, len(actual))
            )

            scores.append(score)

    return np.mean(scores)


# ============================================================
# 10. BASELINE RANKING
# ============================================================

# Baseline uses only text similarity.

baseline_scores = X_test["text_similarity"].values

baseline_ndcg = calculate_ndcg(
    df.iloc[test_idx],
    y_test.values,
    baseline_scores,
    TOP_K
)


# ============================================================
# 11. MACHINE LEARNING RANKING
# ============================================================

model_ndcg = calculate_ndcg(
    df.iloc[test_idx],
    y_test.values,
    predicted_scores,
    TOP_K
)


# ============================================================
# 12. PRINT RESULTS
# ============================================================

print("\n============================================================")
print("MODEL PERFORMANCE")
print("============================================================")

print(
    f"Baseline NDCG@{TOP_K}: "
    f"{baseline_ndcg:.4f}"
)

print(
    f"Random Forest NDCG@{TOP_K}: "
    f"{model_ndcg:.4f}"
)

improvement = (
    (model_ndcg - baseline_ndcg)
    / baseline_ndcg
) * 100

print(
    f"Improvement: {improvement:.2f}%"
)


# ============================================================
# 13. FEATURE IMPORTANCE
# ============================================================

importance = pd.DataFrame({
    "Feature": features,
    "Importance": model.feature_importances_
})

importance = importance.sort_values(
    by="Importance",
    ascending=False
)

print("\n============================================================")
print("FEATURE IMPORTANCE")
print("============================================================")

print(importance)


# ============================================================
# 14. FEATURE IMPORTANCE GRAPH
# ============================================================

plt.figure(figsize=(10, 6))

plt.barh(
    importance["Feature"],
    importance["Importance"]
)

plt.xlabel("Importance")
plt.ylabel("Feature")
plt.title("Feature Importance in Search Ranking Model")

plt.gca().invert_yaxis()

plt.tight_layout()
plt.show()


# ============================================================
# 15. BASELINE VS MODEL
# ============================================================

plt.figure(figsize=(8, 5))

models = [
    "Baseline\n(Text Similarity)",
    "Random Forest\nRanking"
]

scores = [
    baseline_ndcg,
    model_ndcg
]

plt.bar(
    models,
    scores
)

plt.ylabel(f"NDCG@{TOP_K}")
plt.title("Search Ranking Performance Comparison")

plt.ylim(
    0,
    1
)

plt.tight_layout()
plt.show()


# ============================================================
# 16. SEARCH ENGINE FUNCTION
# ============================================================

def search_and_rank(
    query_length,
    documents
):

    """
    Rank candidate documents for a new search query.

    documents must contain:
        text_similarity
        semantic_similarity
        document_quality
        freshness
        impressions
        clicks
        ctr
        dwell_time
        historical_interaction
        original_position
    """

    documents = documents.copy()

    documents["query_length"] = query_length

    documents["position_bias"] = (
        1 /
        np.log2(
            documents["original_position"] + 1
        )
    )

    input_data = documents[features]

    input_scaled = scaler.transform(
        input_data
    )

    documents["ranking_score"] = model.predict(
        input_scaled
    )

    documents = documents.sort_values(
        by="ranking_score",
        ascending=False
    )

    return documents


# ============================================================
# 17. DEMONSTRATION SEARCH
# ============================================================

print("\n============================================================")
print("DEMONSTRATION SEARCH")
print("============================================================")

# Pick one query from test data
example_query_id = test_groups.iloc[0]

example_results = df[
    df["query_id"] == example_query_id
].copy()

# Remove target/query identifiers
search_documents = example_results.drop(
    columns=[
        "query_id",
        "document_id",
        "query_length",
        "relevance"
    ]
).copy()

ranked_results = search_and_rank(
    query_length=4,
    documents=search_documents
)

print("\nRanked Search Results:")

display_columns = [
    "text_similarity",
    "semantic_similarity",
    "document_quality",
    "ctr",
    "dwell_time",
    "historical_interaction",
    "ranking_score"
]

print(
    ranked_results[
        display_columns
    ].head(TOP_K).to_string(
        index=False
    )
)


# ============================================================
# 18. SAVE MODEL RESULTS
# ============================================================

importance.to_csv(
    "feature_importance.csv",
    index=False
)

ranked_results.to_csv(
    "ranked_search_results.csv",
    index=False
)

df.to_csv(
    "search_ranking_dataset.csv",
    index=False
)

print("\nFiles saved:")
print("1. search_ranking_dataset.csv")
print("2. feature_importance.csv")
print("3. ranked_search_results.csv")

print("\n============================================================")
print("PROJECT COMPLETED")
print("============================================================")