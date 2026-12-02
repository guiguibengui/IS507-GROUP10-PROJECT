import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from openpyxl import load_workbook
from sklearn.model_selection import train_test_split
from sklearn.metrics import log_loss, accuracy_score, roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

# 1. Data Loading
file_path = Path(__file__).resolve().parent / "507 DATASET.xlsx"

players = pd.read_excel(file_path, sheet_name="Sheet1")
matches = pd.read_excel(file_path, sheet_name="Sheet2")

print("Players shape:", players.shape)
print("Matches shape:", matches.shape)

# 2. Data Inspection
# Inspect player-level data
print("\nPlayer-level Data Information:")
players.info()

print("\nMissing Values:")
print(players.isnull().sum())

print("\nDuplicate Rows:")
print(players.duplicated().sum())

# Inspect player-match data
print("\nPlayer-match Data Information:")
matches.info()

print("\nMissing Values:")
print(matches.isnull().sum())

print("\nDuplicate Rows:")
print(matches.duplicated().sum())

# 3. Data Cleaning
# 3.1 Handling Missing Values
matches["playerID"] = matches["playerID"].ffill()

print("\nMissing Values After Cleaning:")
print(matches.isnull().sum())

# 3.2 Renaming Columns
players = players.rename(columns={
    "playerID": "player_id",
    "WINRATE %": "win_rate",
    "KD": "kd",
    "ACS": "acs",
    "KAST %": "kast_pct",
    "DDΔ/rnd": "damage_differential_per_round",
    "HS %": "hs_pct"
})

matches = matches.rename(columns={
    "playerID": "player_id",
    "matchID": "match_id",
    "WIN OR LOSE(1/0)": "result",
    "ACS": "acs",
    "KD": "kd",
    "DDΔ/Round": "damage_differential_per_round",
    "HS %": "hs_pct",
    "KAST %": "kast_pct"
})

# 3.3 Checking Duplicate Records
# Check for duplicate player records
print("\nDuplicate Players:")
print(players.duplicated(subset=["player_id"]).sum())

# Check for duplicate player-match records
print("\nDuplicate Player-match Records:")
print(matches.duplicated(
    subset=["player_id", "match_id"]
).sum())

# 3.4 Checking Invalid Values
# Check for invalid values in player-level data
print("\nInvalid Values in Player-level Data:")

print("Win Rate:", (~players["win_rate"].between(0, 100)).sum())
print("KD:", (players["kd"] < 0).sum())
print("ACS:", (players["acs"] < 0).sum())
print("KAST:", (~players["kast_pct"].between(0, 100)).sum())
print("HS:", (~players["hs_pct"].between(0, 100)).sum())

# Check for invalid values in player-match data
print("\nInvalid Values in Player-match Data:")

print("Match ID:", (~matches["match_id"].between(1, 10)).sum())
print("Result:", (~matches["result"].isin([0, 1])).sum())
print("KD:", (matches["kd"] < 0).sum())
print("ACS:", (matches["acs"] < 0).sum())
print("KAST:", (~matches["kast_pct"].between(0, 100)).sum())
print("HS:", (~matches["hs_pct"].between(0, 100)).sum())

# 3.5 Data Integrity
print("\nNumber of Unique Players:")
print("Sheet1:", players["player_id"].nunique())
print("Sheet2:", matches["player_id"].nunique())

matches_per_player = matches.groupby("player_id").size()

print("\nNumber of Players Without Exactly 10 Matches:")
print((matches_per_player != 10).sum())

# 3.6 Data Consistency Between Two Sheets
player_ids_sheet1 = set(players["player_id"])
player_ids_sheet2 = set(matches["player_id"])

print("\nAre Player IDs Consistent?")
print(player_ids_sheet1 == player_ids_sheet2)

# 3.7 Rank Extraction
workbook = load_workbook(file_path)
sheet = workbook["Sheet1"]

rank_rows = {
    2: "Bronze",
    7: "Silver",
    12: "Gold",
    17: "Platinum",
    22: "Diamond",
    27: "Ascendant",
    32: "Immortal",
    37: "Radiant"
}

rank_mapping = {}

for row, rank in rank_rows.items():
    color = sheet.cell(row=row, column=1).fill.fgColor
    color_key = (color.type, color.value, color.tint)
    rank_mapping[color_key] = rank

player_ranks = {}

for row in range(2, 42):
    cell = sheet.cell(row=row, column=1)
    player_id = cell.value
    color = cell.fill.fgColor
    color_key = (color.type, color.value, color.tint)

    player_ranks[player_id] = rank_mapping[color_key]

players["rank"] = players["player_id"].map(player_ranks)
matches["rank"] = matches["player_id"].map(player_ranks)

print("\nPlayer-level Rank Distribution:")
print(players["rank"].value_counts())

print("\nPlayer-match Rank Distribution:")
print(matches["rank"].value_counts())

print("\nMissing Rank Values:")
print("Sheet1:", players["rank"].isnull().sum())
print("Sheet2:", matches["rank"].isnull().sum())

print("\nUpdated Dataset Shapes:")
print("Sheet1:", players.shape)
print("Sheet2:", matches.shape)

# 4. Exploratory Data Analysis
# 4.1 Descriptive Statistics
print("\nPlayer-level Descriptive Statistics:")
print(players.describe().round(2).T.to_string())

print("\nPlayer-match Descriptive Statistics:")
print(matches.drop(columns=["match_id"]).describe().round(2).T.to_string())

# 4.2 Win/Loss Distribution
result_counts = matches["result"].value_counts().sort_index()

result_proportions = matches["result"].value_counts(
    normalize=True
).sort_index()

print("\nWin/Loss Counts:")
print(result_counts)

print("\nWin/Loss Proportions:")
print(result_proportions)

plt.figure(figsize=(6, 4))

ax = sns.countplot(data=matches, x="result")

for bar in ax.containers:
    labels = []
    for v in bar.datavalues:
        percentage = v / len(matches)
        label = f"{v:.0f} ({percentage:.0%})"
        labels.append(label)
    ax.bar_label(bar, labels=labels, padding=5)

plt.ylim(0, 240)
plt.xticks([0, 1], ["Loss", "Win"])
plt.xlabel("Match Outcome")
plt.ylabel("Number of Records")
plt.title("Win/Loss Distribution")

plt.tight_layout()

# 4.3 Feature Distribution
# 4.3.1 Player-level Feature Distribution
player_features = [
    "win_rate",
    "kd",
    "acs",
    "kast_pct",
    "hs_pct",
    "damage_differential_per_round"
]

fig, axes = plt.subplots(2, 3, figsize=(15, 8))

for i, feature in enumerate(player_features):
    sns.histplot(
        data=players,
        x=feature,
        bins=10,
        kde=True,
        ax=axes[i // 3, i % 3]
    )

    axes[i // 3, i % 3].set_title(feature)

fig.suptitle("Player-level Feature Distributions")
plt.tight_layout()

# 4.3.2 Player-match Feature Distribution
match_features = [
    "kd",
    "acs",
    "kast_pct",
    "hs_pct",
    "damage_differential_per_round"
]

fig, axes = plt.subplots(2, 3, figsize=(15, 8))

for i, feature in enumerate(match_features):
    sns.histplot(
        data=matches,
        x=feature,
        bins=20,
        kde=True,
        ax=axes[i // 3, i % 3]
    )

    axes[i // 3, i % 3].set_title(feature)

axes[1, 2].axis("off")

fig.suptitle("Player-match Feature Distributions")
plt.tight_layout()

# 4.4 Performance by Rank
# 4.4.1 Player-level Performance by Rank
rank_order = [
    "Bronze",
    "Silver",
    "Gold",
    "Platinum",
    "Diamond",
    "Ascendant",
    "Immortal",
    "Radiant"
]

player_rank_stats = players.groupby("rank")[player_features].mean()

player_rank_stats = player_rank_stats.reindex(rank_order)

print("\nAverage Player Performance by Rank:")
print(player_rank_stats.round(2).to_string())

fig, axes = plt.subplots(2, 3, figsize=(16, 9))

for i, feature in enumerate(player_features):
    sns.barplot(
        data=players,
        x="rank",
        y=feature,
        order=rank_order,
        errorbar=None,
        ax=axes[i // 3, i % 3]
    )

    axes[i // 3, i % 3].set_title(feature)
    axes[i // 3, i % 3].tick_params(axis="x", rotation=45)

fig.suptitle("Average Player Performance by Rank")
plt.tight_layout()

# 4.4.2 Player-match Performance by Rank
match_rank_features = ["result"] + match_features

match_rank_stats = matches.groupby("rank")[match_rank_features].mean()

match_rank_stats = match_rank_stats.rename(
    columns={"result": "win_rate"}
)
# use win_rate*100 to convert to percentage and compare with player-level win_rate
match_rank_stats["win_rate"] = match_rank_stats["win_rate"] * 100

match_rank_stats = match_rank_stats.reindex(rank_order)

print("\nAverage Player-match Performance by Rank:")
print(match_rank_stats.round(2).to_string())

fig, axes = plt.subplots(2, 3, figsize=(16, 9))

for i, feature in enumerate(player_features):
    
    ax = axes[i // 3, i % 3]

    sns.barplot(
        data=match_rank_stats.reset_index(),
        x="rank",
        y=feature,
        order=rank_order,
        errorbar=None,
        ax=ax
    )

    ax.set_title(feature)
    ax.tick_params(axis="x", rotation=45)

fig.suptitle("Average Player-match Performance by Rank")
plt.tight_layout()

# 4.5 Outlier Analysis
# 4.5.1 Player-level Outlier Analysis
fig, axes = plt.subplots(2, 3, figsize=(15, 8))

for i, feature in enumerate(player_features):
    ax = axes[i // 3, i % 3]
# set up IQR rules for outlier detection
    sns.boxplot(
        data=players,
        y=feature,
        whis=1.5,
        ax=ax
    )

    ax.set_title(feature)

fig.suptitle("Player-level Outlier Analysis")
plt.tight_layout()

# 4.5.2 Player-match Outlier Analysis

fig, axes = plt.subplots(2, 3, figsize=(15, 8))

for i, feature in enumerate(match_features):
    ax = axes[i // 3, i % 3]
#set up IQR rules for outlier detection
    sns.boxplot(
        data=matches,
        y=feature,
        whis=1.5,
        ax=ax
    )

    ax.set_title(feature)

axes[1, 2].axis("off")

fig.suptitle("Player-match Outlier Analysis")
plt.tight_layout()

# 4.6 Correlation Analysis
# 4.6.1 Player-level Correlation Analysis
player_corr = players[player_features].corr(method="pearson")

print("\nPlayer-level Correlation Matrix:")
print(player_corr.round(2).to_string())

plt.figure(figsize=(10, 8))

sns.heatmap(
    player_corr,
    annot=True,
    fmt=".2f",
    cmap="Blues",
    vmin=-1,
    vmax=1,
    center=0,
    square=True
)

plt.title("Player-level Correlation Matrix")
plt.tight_layout()

# 4.6.2 Player-match Correlation Analysis
match_corr_features = ["result"] + match_features

match_corr = matches[match_corr_features].corr(
    method="pearson"
)

print("\nPlayer-match Correlation Matrix:")
print(match_corr.round(2).to_string())

plt.figure(figsize=(10, 8))

sns.heatmap(
    match_corr,
    annot=True,
    fmt=".2f",
    cmap="Blues",
    vmin=-1,
    vmax=1,
    center=0,
    square=True
)

plt.title("Player-match Correlation Matrix")
plt.tight_layout()

# 4.7 Performance by Match Outcome
outcome_stats = matches.groupby("result")[match_features].mean()

outcome_stats = outcome_stats.rename(
    index={0: "Loss", 1: "Win"}
)

print("\nAverage Performance by Match Outcome:")
print(outcome_stats.round(2).T.to_string())

fig, axes = plt.subplots(2, 3, figsize=(15, 8))

for i, feature in enumerate(match_features):
    ax = axes[i // 3, i % 3]

    sns.boxplot(
        data=matches,
        x="result",
        y=feature,
        order=[0, 1],
        ax=ax
    )

    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Loss", "Win"])
    ax.set_title(feature)
    ax.set_xlabel("Match Outcome")

axes[1, 2].axis("off")

fig.suptitle("Performance by Match Outcome")
plt.tight_layout()

# 5. Feature Engineering
# 5.1 Sorting Match Records
model_data = matches.copy()

model_data = model_data.sort_values(
    by=["player_id", "match_id"],
    ascending=[True, False]
).reset_index(drop=True)

# 5.2 Creating Rolling Historical Features
window_size = 5

for feature in match_features:

    model_data["avg_" + feature] = (
        model_data.groupby("player_id")[feature]
        .transform(
            lambda x: x.shift(1).rolling(window_size).mean()
        )
    )

model_data["recent_win_rate"] = (
    model_data.groupby("player_id")["result"]
    .transform(
        lambda x: x.shift(1).rolling(window_size).mean()
    )
)

# 5.3 Removing Incomplete Windows
historical_features = [
    "recent_win_rate",
    "avg_kd",
    "avg_acs",
    "avg_kast_pct",
    "avg_hs_pct",
    "avg_damage_differential_per_round"
]

complete_data = model_data.dropna(
    subset=historical_features
).copy()

print("\nNumber of Records Before Removing Incomplete Windows:")
print(len(model_data))

print("\nNumber of Records After Removing Incomplete Windows:")
print(len(complete_data))

print("\nMissing Historical Features:")
print(complete_data[historical_features].isnull().sum())

# 5.4 Constructing the Prediction Dataset
prediction_columns = [
    "player_id",
    "match_id",
    "rank"
] + historical_features + ["result"]

prediction_data = complete_data[prediction_columns].copy()

prediction_data = prediction_data.reset_index(drop=True)

print("\nPrediction Dataset Shape:")
print(prediction_data.shape)

# 5.5 Validating Engineered Features
assert len(prediction_data) == 200

assert prediction_data["player_id"].nunique() == 40

assert (prediction_data.groupby("player_id").size() == 5).all()

assert prediction_data["match_id"].between(1, 5).all()

print("\nPrediction Dataset Structure Validation: Passed")

for index, row in prediction_data.iterrows():

    player_id = row["player_id"]
    target_match = row["match_id"]

    history = matches[
        (matches["player_id"] == player_id) &
        (matches["match_id"] > target_match) &
        (matches["match_id"] <= target_match + 5)
    ]

    assert len(history) == 5

    for feature in match_features:
        expected_value = history[feature].mean()
        actual_value = row["avg_" + feature]

        assert np.isclose(expected_value, actual_value)

    expected_win_rate = history["result"].mean()

    assert np.isclose(
        expected_win_rate,
        row["recent_win_rate"]
    )

print("\nHistorical Feature Validation: Passed")

for index, row in prediction_data.iterrows():

    target_record = matches[
        (matches["player_id"] == row["player_id"]) &
        (matches["match_id"] == row["match_id"])
    ]

    assert len(target_record) == 1

    assert row["result"] == target_record["result"].iloc[0]

print("\nTarget Variable Validation: Passed")

# 5.6 Checking Prediction Dataset
print("\nPrediction Dataset Outcome Distribution:")
print(prediction_data["result"].value_counts().sort_index())

print("\nPrediction Dataset Outcome Proportions:")
print(
    prediction_data["result"]
    .value_counts(normalize=True)
    .sort_index()
)

print("\nRecent Win Rate Distribution:")
print(
    prediction_data["recent_win_rate"]
    .value_counts()
    .sort_index()
)

print("\nDuplicate Prediction Records:")
print(
    prediction_data.duplicated(
        subset=["player_id", "match_id"]
    ).sum()
)

# 6. Data Splitting
# 6.1 Splitting Players
player_groups = prediction_data[
    ["player_id", "rank"]
].drop_duplicates()
# 60% training, 20% validation, 20% test
train_players, temp_players = train_test_split(
    player_groups,
    test_size=0.4,
    random_state=42,
    stratify=player_groups["rank"]
)

val_players, test_players = train_test_split(
    temp_players,
    test_size=0.5,
    random_state=42,
    stratify=temp_players["rank"]
)

print("\nNumber of Training Players:", len(train_players))
print("Number of Validation Players:", len(val_players))
print("Number of Test Players:", len(test_players))

# 6.2 Splitting Prediction Records
train_data = prediction_data[
    prediction_data["player_id"].isin(train_players["player_id"])
].copy()

val_data = prediction_data[
    prediction_data["player_id"].isin(val_players["player_id"])
].copy()

test_data = prediction_data[
    prediction_data["player_id"].isin(test_players["player_id"])
].copy()

print("\nTraining Dataset Shape:", train_data.shape)
print("Validation Dataset Shape:", val_data.shape)
print("Test Dataset Shape:", test_data.shape)

# 6.3 Validating Data Splits
train_ids = set(train_data["player_id"])
val_ids = set(val_data["player_id"])
test_ids = set(test_data["player_id"])

# Check player overlap
assert len(train_ids & val_ids) == 0
assert len(train_ids & test_ids) == 0
assert len(val_ids & test_ids) == 0

print("\nPlayer Overlap Validation: Passed")

# Check dataset completeness
assert len(train_data) + len(val_data) + len(test_data) == len(prediction_data)

assert train_ids | val_ids | test_ids == set(prediction_data["player_id"])

print("\nData Split Completeness Validation: Passed")

# 6.4 Checking Rank and Outcome Distribution
# 6.4.1 Rank Distribution
split_rank_stats = pd.DataFrame({
    "Training": train_players["rank"].value_counts(),
    "Validation": val_players["rank"].value_counts(),
    "Test": test_players["rank"].value_counts()
}).reindex(rank_order)

print("\nRank Distribution by Dataset:")
print(split_rank_stats.to_string())

# 6.4.2 Outcome Distribution
split_outcome_counts = pd.DataFrame({
    "Training": train_data["result"].value_counts(),
    "Validation": val_data["result"].value_counts(),
    "Test": test_data["result"].value_counts()
}).reindex([0, 1])

split_outcome_counts = split_outcome_counts.rename(
    index={0: "Loss", 1: "Win"}
)

print("\nOutcome Counts by Dataset:")
print(split_outcome_counts.to_string())

split_outcome_proportions = (
    split_outcome_counts / split_outcome_counts.sum()
) * 100

print("\nOutcome Percentages by Dataset:")
print(split_outcome_proportions.round(2).to_string())

# 6.5 Separating Features and Target
X_train = train_data[historical_features].copy()
y_train = train_data["result"].copy()

X_val = val_data[historical_features].copy()
y_val = val_data["result"].copy()

X_test = test_data[historical_features].copy()
y_test = test_data["result"].copy()

print("\nTraining Set:")
print("X_train shape:", X_train.shape)
print("y_train shape:", y_train.shape)

print("\nValidation Set:")
print("X_val shape:", X_val.shape)
print("y_val shape:", y_val.shape)

print("\nTest Set:")
print("X_test shape:", X_test.shape)
print("y_test shape:", y_test.shape)

# 7. Historical Feature Analysis
# 7.1 Historical Feature Distribution
print("\nTraining Historical Feature Statistics:")
print(X_train.describe().round(2).T.to_string())

fig, axes = plt.subplots(2, 3, figsize=(15, 8))

for i, feature in enumerate(historical_features):

    ax = axes[i // 3, i % 3]

    if feature == "recent_win_rate":
        sns.countplot(
            data=X_train,
            x=feature,
            order=[0, 0.2, 0.4, 0.6, 0.8, 1.0],
            ax=ax
        )

    else:
        sns.histplot(
            data=X_train,
            x=feature,
            bins=15,
            kde=True,
            ax=ax
        )

    ax.set_title(feature)

fig.suptitle("Training Historical Feature Distributions")
plt.tight_layout()

# 7.2 Historical Feature Correlation
historical_corr_features = historical_features + ["result"]

historical_corr = train_data[
    historical_corr_features
].corr(method="pearson")

print("\nHistorical Feature Correlation Matrix:")
print(historical_corr.round(2).to_string())

plt.figure(figsize=(11, 9))

sns.heatmap(
    historical_corr,
    annot=True,
    fmt=".2f",
    cmap="Blues",
    vmin=-1,
    vmax=1,
    center=0,
    square=True
)

plt.title("Training Historical Feature Correlation Matrix")
plt.tight_layout()

# 8. Baseline Models
# 8.1 Constant Probability Baseline
baseline_prob = y_train.mean()

baseline_val_prob = np.full(len(y_val), baseline_prob)

baseline_val_pred = (baseline_val_prob >= 0.5).astype(int)

print("\nConstant Probability Baseline:")
print("Predicted Win Probability:", baseline_prob)

print("Validation Log Loss:",
      log_loss(y_val, baseline_val_prob))

print("Validation Accuracy:",
      accuracy_score(y_val, baseline_val_pred))

print("Validation ROC-AUC:",
      roc_auc_score(y_val, baseline_val_prob))

# 8.2 Recent Win Rate Baseline
win_rate_model = LogisticRegression()

win_rate_model.fit(
    X_train[["recent_win_rate"]],
    y_train
)

win_rate_val_prob = win_rate_model.predict_proba(
    X_val[["recent_win_rate"]]
)[:, 1]

win_rate_val_pred = (win_rate_val_prob >= 0.5).astype(int)

print("\nRecent Win Rate Baseline:")

print("Validation Log Loss:",
      log_loss(y_val, win_rate_val_prob))

print("Validation Accuracy:",
      accuracy_score(y_val, win_rate_val_pred))

print("Validation ROC-AUC:",
      roc_auc_score(y_val, win_rate_val_prob))

# 9. Logistic Regression(Primary Model)
# 9.1 Feature Standardization
scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)

X_val_scaled = scaler.transform(X_val)

# 9.2 Logistic Regression and Regularization Tuning
best_log_loss = float("inf")
lr_tuning_results = []

for c in [0.01, 0.1, 1, 10]:

    model = LogisticRegression(C=c)
    model.fit(X_train_scaled, y_train)

    train_prob = model.predict_proba(X_train_scaled)[:, 1]
    val_prob = model.predict_proba(X_val_scaled)[:, 1]

    train_loss = log_loss(y_train, train_prob)
    val_loss = log_loss(y_val, val_prob)
    lr_tuning_results.append({"C": c, "Train Loss": train_loss, "Validation Loss": val_loss})

    print(f"C={c}: Train Loss={train_loss:.4f}, Val Loss={val_loss:.4f}")

    if val_loss < best_log_loss:
        best_log_loss = val_loss
        best_c = c
        logistic_model = model

logistic_val_prob = logistic_model.predict_proba(X_val_scaled)[:, 1]

logistic_val_pred = (logistic_val_prob >= 0.5).astype(int)

print("\nFull Logistic Regression:")
print("Best C:", best_c)
print("Validation Log Loss:", best_log_loss)
print("Validation Accuracy:", accuracy_score(y_val, logistic_val_pred))
print("Validation ROC-AUC:", roc_auc_score(y_val, logistic_val_prob))

# 10. Decision Tree(Comparison Model)
# 10.1 Decision Tree and Hyperparameter Tuning
best_tree_loss = float("inf")
tree_tuning_results = []

for depth in [1, 2, 3, 4]:

    model = DecisionTreeClassifier(
        max_depth=depth,
        min_samples_leaf=10,
        random_state=42
    )

    model.fit(X_train, y_train)

    train_prob = model.predict_proba(X_train)[:, 1]
    val_prob = model.predict_proba(X_val)[:, 1]

    train_loss = log_loss(y_train, train_prob)
    val_loss = log_loss(y_val, val_prob)
    tree_tuning_results.append({"Depth": depth, "Train Loss": train_loss, "Validation Loss": val_loss})

    print(f"Depth={depth}: Train Loss={train_loss:.4f}, Val Loss={val_loss:.4f}")

    if val_loss < best_tree_loss:
        best_tree_loss = val_loss
        best_depth = depth
        tree_model = model

tree_val_prob = tree_model.predict_proba(X_val)[:, 1]

tree_val_pred = (tree_val_prob >= 0.5).astype(int)

print("\nDecision Tree:")
print("Best Depth:", best_depth)
print("Validation Log Loss:", best_tree_loss)
print("Validation Accuracy:", accuracy_score(y_val, tree_val_pred))
print("Validation ROC-AUC:", roc_auc_score(y_val, tree_val_prob))

# 11. Model Evaluation
# 11.1 Validation Results Comparison
def evaluate_model(y_true, y_prob):

    y_pred = (y_prob >= 0.5).astype(int)

    return {
        "Log Loss": log_loss(y_true, y_prob),
        "Accuracy": accuracy_score(y_true, y_pred),
        "ROC-AUC": roc_auc_score(y_true, y_prob)
    }


validation_results = pd.DataFrame({
    "Constant Probability": evaluate_model(y_val, baseline_val_prob),
    "Recent Win Rate": evaluate_model(y_val, win_rate_val_prob),
    "Logistic Regression": evaluate_model(y_val, logistic_val_prob),
    "Decision Tree": evaluate_model(y_val, tree_val_prob)
}).T

print("\nValidation Results Comparison:")
print(validation_results.round(4).to_string())

# 11.2 Test Set Evaluation
baseline_test_prob = np.full(len(y_test), baseline_prob)

win_rate_test_prob = win_rate_model.predict_proba(
    X_test[["recent_win_rate"]]
)[:, 1]

X_test_scaled = scaler.transform(X_test)

logistic_test_prob = logistic_model.predict_proba(
    X_test_scaled
)[:, 1]

tree_test_prob = tree_model.predict_proba(X_test)[:, 1]

test_results = pd.DataFrame({
    "Constant Probability": evaluate_model(y_test, baseline_test_prob),
    "Recent Win Rate": evaluate_model(y_test, win_rate_test_prob),
    "Logistic Regression": evaluate_model(y_test, logistic_test_prob),
    "Decision Tree": evaluate_model(y_test, tree_test_prob)
}).T

print("\nTest Results Comparison:")
print(test_results.round(4).to_string())

# 12. Results Visualization
# 12.1 Validation and Test Log Loss Comparison
loss_comparison = pd.DataFrame({
    "Validation": validation_results["Log Loss"],
    "Test": test_results["Log Loss"]
})

ax = loss_comparison.plot(
    kind="bar",
    figsize=(10, 6),
    rot=15
)

for bar in ax.containers:
    ax.bar_label(bar, fmt="%.4f", padding=3)

plt.ylabel("Log Loss")
plt.xlabel("Model")
plt.title("Validation and Test Log Loss Comparison")
plt.ylim(0, 0.85)
plt.tight_layout()

# 12.2 Hyperparameter Tuning Visualization
lr_tuning = pd.DataFrame(lr_tuning_results)
tree_tuning = pd.DataFrame(tree_tuning_results)

fig, axes =plt.subplots(
    1,2,
    figsize=(14, 6),
    sharey=True
)

# Logistic Regression
axes[0].plot(
    lr_tuning["C"],
    lr_tuning["Train Loss"],
    marker="o",
    label="Training"
)

axes[0].plot(
    lr_tuning["C"],
    lr_tuning["Validation Loss"],
    marker="o",
    label="Validation"
)

axes[0].set_xscale("log")
axes[0].set_xticks([0.01, 0.1, 1, 10])
axes[0].set_xticklabels(["0.01", "0.1", "1", "10"])
axes[0].set_xlabel("C")
axes[0].set_ylabel("Log Loss")
axes[0].set_title("Logistic Regression")
axes[0].legend()
axes[0].grid(alpha=0.3)

# Decision Tree
axes[1].plot(
    tree_tuning["Depth"],
    tree_tuning["Train Loss"],
    marker="o",
    label="Training"
)

axes[1].plot(
    tree_tuning["Depth"],
    tree_tuning["Validation Loss"],
    marker="o",
    label="Validation"
)

axes[1].set_xticks([1, 2, 3, 4])
axes[1].set_xlabel("Maximum Depth")
axes[1].set_ylabel("Log Loss")
axes[1].set_title("Decision Tree")
axes[1].legend()
axes[1].grid(alpha=0.3)

fig.suptitle("Hyperparameter Tuning and Model Complexity")

plt.tight_layout()

# Display all figures
plt.show()