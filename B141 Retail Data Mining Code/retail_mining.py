# B141 Data Mining: Customer Purchase Propensity and Basket Cross-Sell Mining
# Download Online Retail.xlsx from https://archive.ics.uci.edu/dataset/352/online+retail
# Install dependencies: python -m pip install -r requirements.txt
# Run: python retail_mining.py "Online Retail.xlsx"
# All tables and charts will be saved in the results directory.
# A product is represented by StockCode because the dataset has no category
# or cost columns. Revenue is therefore not a measure of profit or margin.

import sys
from pathlib import Path
from collections import Counter
from itertools import combinations

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_predict
from sklearn.metrics import (
    silhouette_score, roc_auc_score, average_precision_score,
    precision_score, recall_score, f1_score, precision_recall_curve,
    roc_curve
)
from sklearn.inspection import permutation_importance

OUTPUT = Path("results")
OUTPUT.mkdir(exist_ok=True)
SEED = 42


def save_table(data, name):
    data.to_csv(OUTPUT / (name + ".csv"), index=False)


def save_chart(name):
    plt.tight_layout()
    plt.savefig(OUTPUT / (name + ".png"), dpi=150)
    plt.close()


# 1. Read transaction records and prepare historical and future windows.
def load_data(filename):
    if filename.lower().endswith(".csv"):
        raw = pd.read_csv(filename, encoding="latin1")
    else:
        raw = pd.read_excel(filename)
    raw["InvoiceNo"] = raw["InvoiceNo"].astype("string").str.strip()
    raw["StockCode"] = raw["StockCode"].astype("string").str.strip()
    raw["InvoiceDate"] = pd.to_datetime(raw["InvoiceDate"], errors="coerce")
    raw["Quantity"] = pd.to_numeric(raw["Quantity"], errors="coerce")
    raw["UnitPrice"] = pd.to_numeric(raw["UnitPrice"], errors="coerce")
    raw["CustomerID"] = pd.to_numeric(raw["CustomerID"], errors="coerce")
    raw = raw.dropna(subset=["InvoiceDate", "CustomerID", "InvoiceNo"])
    raw["Cancelled"] = raw["InvoiceNo"].str.upper().str.startswith("C")
    raw = raw.drop_duplicates()
    clean = raw.dropna(subset=["Description", "StockCode"])
    clean = clean[
        (~clean["Cancelled"]) &
        (clean["Quantity"] > 0) &
        (clean["UnitPrice"] > 0)
    ].copy()
    cutoff = clean["InvoiceDate"].max() - pd.Timedelta(days=60)
    history = clean[clean["InvoiceDate"] <= cutoff].copy()
    future = clean[clean["InvoiceDate"] > cutoff]
    cancellations = raw[(raw["InvoiceDate"] <= cutoff) & raw["Cancelled"]]
    exposure = cancellations.groupby("CustomerID")["InvoiceNo"].nunique()
    print("Observation cutoff:", cutoff)
    print("Historical rows:", len(history), "Future rows:", len(future))
    if history.empty or future.empty:
        raise ValueError("The data must cover more than sixty days.")
    # Keep the hold-out period separate. Purchases after the cutoff determine
    # the binary label; they must never contribute to historical customer features.
    # The label indicates a purchase within sixty days, not permanent churn.
    return history, future, exposure, cutoff


def prepare_history(history, train_ids):
    # Learn the outlier limits using the training customers only.
    training = history[history["CustomerID"].isin(train_ids)]
    for column in ["Quantity", "UnitPrice"]:
        limit = training[column].quantile(0.995)
        history[column] = history[column].clip(upper=limit)
    history["Revenue"] = history["Quantity"] * history["UnitPrice"]
    history["Hour"] = history["InvoiceDate"].dt.hour
    history["Weekday"] = history["InvoiceDate"].dt.day_name()
    save_table(history, "cleaned_transactions")
    return history


# 2. Aggregate customer recency, frequency, monetary and basket features.
def customer_features(history, exposure, cutoff):
    customers = history.groupby("CustomerID").agg(
        LastOrder=("InvoiceDate", "max"),
        Frequency=("InvoiceNo", "nunique"),
        Monetary=("Revenue", "sum"),
        Diversity=("StockCode", "nunique")
    )
    customers["Recency"] = (cutoff - customers.pop("LastOrder")).dt.total_seconds() / 86400
    customers["AverageBasket"] = customers["Monetary"] / customers["Frequency"]
    customers["CancellationCount"] = exposure.reindex(customers.index).fillna(0)
    orders = history.groupby(["CustomerID", "InvoiceNo"])["InvoiceDate"].min()
    orders = orders.reset_index().sort_values(["CustomerID", "InvoiceDate"])
    gaps = orders.groupby("CustomerID")["InvoiceDate"].diff().dt.total_seconds() / 86400
    customers["AverageGap"] = gaps.groupby(orders["CustomerID"]).mean().reindex(customers.index)
    # Customers with only one invoice have no measurable order interval.
    customers["AverageGap"] = customers["AverageGap"].fillna(0)
    return customers


# 3. Exploratory analysis of historical positive sales.
def explore(history, customers):
    daily = history.set_index("InvoiceDate")["Revenue"].resample("D").sum()
    daily.plot(figsize=(11, 4), title="Daily capped sales revenue")
    plt.ylabel("Revenue")
    save_chart("daily_sales")

    sales = customers["Monetary"].sort_values(ascending=False)
    cumulative = sales.cumsum() / sales.sum() * 100
    percent = np.arange(1, len(sales) + 1) / len(sales) * 100
    plt.plot(np.r_[0, percent], np.r_[0, cumulative], label="Pareto")
    plt.plot([0, 100], [0, 100], "--", label="Equal distribution")
    plt.xlabel("Customers (%)")
    plt.ylabel("Cumulative revenue (%)")
    plt.legend()
    save_chart("revenue_pareto")
    ascending = sales.sort_values().cumsum() / sales.sum() * 100
    plt.plot(np.r_[0, percent], np.r_[0, ascending])
    plt.plot([0, 100], [0, 100], "--")
    plt.xlabel("Customers (%)")
    plt.ylabel("Revenue (%)")
    save_chart("lorenz_curve")
    print("Top 20% customer revenue share:",
          sales.head(int(np.ceil(len(sales) * 0.2))).sum() / sales.sum())

    baskets = history.groupby("InvoiceNo").agg(
        BasketValue=("Revenue", "sum"), Items=("StockCode", "nunique"),
        OrderDate=("InvoiceDate", "min")
    )
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    sns.histplot(baskets["BasketValue"], log_scale=True, ax=axes[0])
    sns.boxplot(x=baskets["BasketValue"], ax=axes[1])
    save_chart("order_distribution")

    weekdays = ["Monday", "Tuesday", "Wednesday", "Thursday",
                "Friday", "Saturday", "Sunday"]
    heatmap = pd.crosstab(baskets["OrderDate"].dt.day_name(),
                          baskets["OrderDate"].dt.hour).reindex(weekdays).fillna(0)
    sns.heatmap(heatmap, cmap="Blues")
    save_chart("weekday_hour_heatmap")
    sns.scatterplot(data=baskets, x="Items", y="BasketValue", alpha=0.4)
    plt.yscale("log")
    save_chart("basket_variety")
    print("Average basket value:", baskets["BasketValue"].mean())
    print("Median basket value:", baskets["BasketValue"].median())

    baskets["BasketType"] = np.where(baskets["Items"] > 1, "Multiple products", "Single product")
    basket_summary = baskets.groupby("BasketType").agg(
        Orders=("BasketValue", "size"),
        MeanValue=("BasketValue", "mean"),
        MedianValue=("BasketValue", "median"),
        TotalRevenue=("BasketValue", "sum")
    )
    save_table(basket_summary.reset_index(), "basket_summary")
    weekday_summary = baskets.groupby(baskets["OrderDate"].dt.day_name()).agg(
        Orders=("BasketValue", "size"), Revenue=("BasketValue", "sum")
    )
    save_table(weekday_summary.reindex(weekdays).reset_index(), "weekday_summary")
    # Revenue reflects positive capped purchases only. Returns and cancellations
    # were excluded rather than subtracted, so this is not accounting net sales.
    # Daily changes show demand patterns but cannot establish promotional causes
    # without a separate campaign calendar. Compare product order frequencies to
    # prioritize inventory and assortment decisions instead of claiming margins.

    products = history.groupby("StockCode").agg(
        Description=("Description", "first"), Units=("Quantity", "sum"),
        Revenue=("Revenue", "sum"), Orders=("InvoiceNo", "nunique")
    ).sort_values("Revenue", ascending=False)
    products["BasketAttachment"] = products["Orders"] / len(baskets)
    save_table(products.reset_index(), "product_performance")
    products.head(10)["Revenue"].sort_values().plot.barh()
    plt.xlabel("Revenue")
    save_chart("top_products")


# 4. Use standardized RFM variables for K-means customer segmentation.
def segment(customers):
    rfm = customers[["Recency", "Frequency", "Monetary"]]
    scaled = StandardScaler().fit_transform(rfm)
    scores = []
    for k in range(3, 7):
        model = KMeans(n_clusters=k, random_state=SEED, n_init=10)
        labels = model.fit_predict(scaled)
        score = silhouette_score(scaled, labels)
        scores.append({"Clusters": k, "Silhouette": score})
    comparison = pd.DataFrame(scores)
    save_table(comparison, "cluster_comparison")
    best_k = int(comparison.sort_values("Silhouette").iloc[-1]["Clusters"])
    model = KMeans(n_clusters=best_k, random_state=SEED, n_init=10)
    customers["Cluster"] = model.fit_predict(scaled)
    profiles = customers.groupby("Cluster").agg(
        Customers=("Recency", "size"), Recency=("Recency", "mean"),
        Frequency=("Frequency", "mean"), Monetary=("Monetary", "mean")
    )
    sns.scatterplot(data=customers, x="Recency", y="Monetary",
                    hue="Cluster", palette="tab10")
    plt.yscale("log")
    save_chart("rfm_segments")
    # Identify relatively inactive customers with above-median historical spend.
    customers["AtRiskHighValue"] = (
        (customers["Recency"] >= rfm["Recency"].median()) &
        (customers["Monetary"] >= rfm["Monetary"].median())
    )
    # Assign readable descriptions based on the actual relative cluster profiles.
    # The numeric cluster IDs themselves do not indicate customer quality.
    profiles["Segment"] = "Regular"
    low_recency = profiles["Recency"].median()
    high_money = profiles["Monetary"].median()
    at_risk = (profiles["Recency"] >= low_recency) & (profiles["Monetary"] >= high_money)
    loyal = (profiles["Recency"] < low_recency) & (profiles["Monetary"] >= high_money)
    profiles.loc[at_risk, "Segment"] = "At-Risk High-Value"
    profiles.loc[loyal, "Segment"] = "Active High-Value"
    customers["Segment"] = customers["Cluster"].map(profiles["Segment"])
    save_table(profiles.reset_index(), "cluster_profiles")
    return customers


# 5. Basic Apriori for frequent single items and pairs.
def basket_rules(history):
    baskets = history.groupby("InvoiceNo")["StockCode"].agg(set)
    total = len(baskets)
    single_counts = Counter()
    pair_counts = Counter()
    minimum_support = 0.02
    minimum_confidence = 0.30
    for basket in baskets:
        single_counts.update(basket)
    frequent = {item for item, count in single_counts.items()
                if count / total >= minimum_support}
    # Only frequent single items can form a frequent pair.
    for basket in baskets:
        pair_counts.update(combinations(sorted(basket & frequent), 2))
    names = history.groupby("StockCode")["Description"].first()
    rules = []
    for (first, second), count in pair_counts.items():
        support = count / total
        if support < minimum_support:
            continue
        for a, b in [(first, second), (second, first)]:
            confidence = count / single_counts[a]
            lift = confidence / (single_counts[b] / total)
            if confidence >= minimum_confidence and lift > 1:
                rules.append([a, b, names[a], names[b], count,
                              support, confidence, lift])
    columns = ["Antecedent", "Consequent", "ProductA", "ProductB",
               "BasketCount", "Support", "Confidence", "Lift"]
    rules = pd.DataFrame(rules, columns=columns)
    rules = rules.sort_values(["Lift", "Support"], ascending=False)
    save_table(rules, "cross_sell_rules")
    print("Qualified cross-sell rules:", len(rules))


# 6. Compare classifiers with a stratified split and cross-validation.
def classify(customers, train_ids, test_ids, target):
    features = ["Recency", "Frequency", "Monetary", "Diversity",
                "AverageBasket", "CancellationCount", "AverageGap"]
    X = customers[features]
    y = target.reindex(X.index)
    X_train, X_test = X.loc[train_ids], X.loc[test_ids]
    y_train, y_test = y.loc[train_ids], y.loc[test_ids]
    models = {
        "Logistic Regression": make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=1000, class_weight="balanced")),
        "Random Forest": RandomForestClassifier(
            n_estimators=100, max_depth=8, random_state=SEED, class_weight="balanced"),
        "Gradient Boosting": HistGradientBoostingClassifier(
            max_iter=100, max_depth=4, random_state=SEED)
    }
    folds = min(5, int(y_train.value_counts().min()))
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=SEED)
    results = []
    threshold_results = []
    fitted = {}
    majority = int(y_train.mode().iloc[0])
    print("Majority class accuracy:", (y_test == majority).mean())
    print("Training repeat rate:", y_train.mean())
    print("Test repeat rate:", y_test.mean())
    plt.figure(figsize=(7, 5))
    for name, model in models.items():
        validation = cross_val_predict(model, X_train, y_train, cv=cv,
                                       method="predict_proba")[:, 1]
        thresholds = np.arange(0.20, 0.81, 0.05)
        threshold = max(thresholds, key=lambda t: f1_score(
            y_train, validation >= t, zero_division=0))
        model.fit(X_train, y_train)
        probability = model.predict_proba(X_test)[:, 1]
        predicted = (probability >= threshold).astype(int)
        # Threshold performance on validation predictions, not the test labels.
        for t in thresholds:
            decision = validation >= t
            threshold_results.append({
                "Model": name, "Threshold": round(t, 2),
                "Precision": precision_score(y_train, decision, zero_division=0),
                "Recall": recall_score(y_train, decision, zero_division=0),
                "F1": f1_score(y_train, decision, zero_division=0)
            })
        validation_ap = average_precision_score(y_train, validation)
        results.append({
            "Model": name, "Threshold": threshold,
            "CV PR-AUC (AP)": validation_ap,
            "ROC-AUC": roc_auc_score(y_test, probability),
            "PR-AUC (AP)": average_precision_score(y_test, probability),
            "Precision": precision_score(y_test, predicted, zero_division=0),
            "Recall": recall_score(y_test, predicted, zero_division=0),
            "F1": f1_score(y_test, predicted, zero_division=0)
        })
        fitted[name] = (model, threshold)
        fpr, tpr, _ = roc_curve(y_test, probability)
        plt.plot(fpr, tpr, label=name)
    plt.plot([0, 1], [0, 1], "--")
    plt.xlabel("False positive rate")
    plt.ylabel("True positive rate")
    plt.legend()
    save_chart("roc_comparison")
    results = pd.DataFrame(results).sort_values("CV PR-AUC (AP)", ascending=False)
    save_table(results, "model_comparison")
    save_table(pd.DataFrame(threshold_results), "threshold_comparison")
    # Average precision summarizes the precision-recall curve and is a common
    # measure for imbalanced classification. A higher score indicates stronger
    # ranking of customers who actually repeat. The best model is selected using
    # training cross-validation rather than the held-out test metrics.
    print(results.to_string(index=False))
    best_name = results.iloc[0]["Model"]
    best, threshold = fitted[best_name]
    print("Selected from cross-validation:", best_name)
    probability = best.predict_proba(X_test)[:, 1]
    precision, recall, _ = precision_recall_curve(y_test, probability)
    plt.plot(recall, precision)
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    save_chart("precision_recall")

    importance = permutation_importance(best, X_test, y_test, n_repeats=5,
                                        scoring="average_precision", random_state=SEED)
    ranks = pd.DataFrame({"Feature": features, "Importance": importance.importances_mean})
    save_table(ranks.sort_values("Importance", ascending=False), "feature_importance")
    # Refit only after held-out evaluation; scores are demonstration scores.
    best.fit(X, y)
    customers["RepeatProbability"] = best.predict_proba(X)[:, 1]
    customers["PredictedRepeat"] = (customers["RepeatProbability"] >= threshold).astype(int)
    customers["ActualRepeat"] = y
    customers["TopDecile"] = customers["RepeatProbability"] >= customers["RepeatProbability"].quantile(0.9)
    customers["WinBackCandidate"] = (
        (customers["Segment"] == "At-Risk High-Value") & customers["TopDecile"]
    )
    save_table(customers.reset_index(), "customer_scores")
    # These scores use a model refitted with the observed labels. They are a
    # retrospective demonstration and not an independent performance estimate.
    # In production, rebuild features at a new cutoff and apply the fitted model
    # to customers whose next sixty days have not happened yet.
    candidates = customers[customers["WinBackCandidate"]]
    save_table(candidates.reset_index(), "win_back_candidates")


def main():
    filename = sys.argv[1] if len(sys.argv) > 1 else "Online Retail.xlsx"
    history, future, exposure, cutoff = load_data(filename)
    ids = pd.Index(history["CustomerID"].unique())
    target = pd.Series(ids.isin(future["CustomerID"]).astype(int), index=ids)
    print("Eligible customers:", len(ids))
    print("Repeat purchase customers:", target.sum())
    if target.nunique() < 2 or target.value_counts().min() < 5:
        raise ValueError("Both repeat and non-repeat classes need sufficient customers.")
    train_ids, test_ids = train_test_split(
        ids, test_size=0.25, stratify=target, random_state=SEED)
    history = prepare_history(history, train_ids)
    customers = customer_features(history, exposure, cutoff)
    explore(history, customers)
    customers = segment(customers)
    basket_rules(history)
    classify(customers, train_ids, test_ids, target)
    print("Analysis complete. Outputs saved to", OUTPUT)


if __name__ == "__main__":
    main()
