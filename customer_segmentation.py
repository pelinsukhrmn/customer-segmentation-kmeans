"""Segment the customers of a real online shop by recency, frequency and monetary value."""

import argparse
import urllib.request
import zipfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import StandardScaler

DATA_URL = "https://archive.ics.uci.edu/static/public/352/online+retail.zip"
DATA_DIR = Path("data")
IMAGE_DIR = Path("images")
FEATURES = ["recency_days", "orders", "revenue"]
K_RANGE = range(2, 9)
SEED = 42


def load_transactions() -> pd.DataFrame:
    """Download the UCI Online Retail data once and keep a fast local copy."""
    cache = DATA_DIR / "transactions.pkl"
    if cache.exists():
        return pd.read_pickle(cache)
    DATA_DIR.mkdir(exist_ok=True)
    archive = DATA_DIR / "online_retail.zip"
    if not archive.exists():
        print("Downloading dataset (23 MB)...")
        urllib.request.urlretrieve(DATA_URL, archive)
    with zipfile.ZipFile(archive) as z, z.open("Online Retail.xlsx") as f:
        df = pd.read_excel(f, dtype={"InvoiceNo": str, "StockCode": str})
    df.to_pickle(cache)
    return df


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Keep real product sales that belong to a known customer."""
    df = df.drop_duplicates()
    df = df[df["CustomerID"].notna()]
    df = df[~df["InvoiceNo"].str.startswith("C")]  # cancellations
    df = df[(df["Quantity"] > 0) & (df["UnitPrice"] > 0)]
    df = df[df["StockCode"].str.match(r"^\d{5}")]  # drops postage, fees, manual entries
    return df.assign(
        CustomerID=df["CustomerID"].astype(int), Revenue=df["Quantity"] * df["UnitPrice"]
    )


def build_rfm(sales: pd.DataFrame) -> pd.DataFrame:
    """One row per customer: days since last order, number of orders, total revenue."""
    today = sales["InvoiceDate"].max().normalize() + pd.Timedelta(days=1)
    rfm = sales.groupby("CustomerID").agg(
        last_order=("InvoiceDate", "max"),
        orders=("InvoiceNo", "nunique"),
        revenue=("Revenue", "sum"),
    )
    rfm["recency_days"] = (today - rfm["last_order"].dt.normalize()).dt.days
    return rfm[FEATURES]


def scale(rfm: pd.DataFrame) -> np.ndarray:
    """All three features are heavily right-skewed, so take logs before scaling."""
    return StandardScaler().fit_transform(np.log1p(rfm))


def fit(X: np.ndarray, k: int, seed: int = SEED) -> KMeans:
    return KMeans(n_clusters=k, random_state=seed, n_init=10).fit(X)


def stability(X: np.ndarray, k: int, rounds: int = 20) -> float:
    """Mean adjusted Rand index between the full fit and fits on 80% subsamples."""
    rng = np.random.default_rng(SEED)
    reference = fit(X, k).labels_
    scores = []
    for i in range(rounds):
        sample = rng.choice(len(X), int(0.8 * len(X)), replace=False)
        scores.append(adjusted_rand_score(reference, fit(X[sample], k, seed=i).predict(X)))
    return float(np.mean(scores))


def compare_k(X: np.ndarray) -> pd.DataFrame:
    rows = []
    for k in K_RANGE:
        model = fit(X, k)
        rows.append(
            {
                "k": k,
                "inertia": model.inertia_,
                "silhouette": silhouette_score(X, model.labels_),
                "stability": stability(X, k),
            }
        )
    return pd.DataFrame(rows).set_index("k")


def summarize(rfm: pd.DataFrame, labels: np.ndarray) -> pd.DataFrame:
    """Describe clusters in original units, ordered from most to least valuable."""
    grouped = rfm.assign(cluster=labels).groupby("cluster")
    summary = grouped.median().add_prefix("median_")
    summary["customers"] = grouped.size()
    summary["customer_share"] = summary["customers"] / len(rfm)
    summary["revenue_share"] = grouped["revenue"].sum() / rfm["revenue"].sum()
    return summary.sort_values("median_revenue", ascending=False).reset_index(drop=True)


def plot(rfm: pd.DataFrame, labels: np.ndarray, scores: pd.DataFrame, k: int) -> None:
    IMAGE_DIR.mkdir(exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.5))
    for ax, column in zip(axes, ["silhouette", "stability"]):
        ax.plot(scores.index, scores[column], marker="o", color="#2a78d6")
        ax.axvline(k, color="#999", linestyle="--", linewidth=1)
        ax.set(xlabel="k", title=column.capitalize())
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(IMAGE_DIR / "choosing_k.png", dpi=150)

    order = rfm.assign(c=labels).groupby("c")["revenue"].median().sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(7.5, 5))
    colors = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#4a3aa7", "#e34948"]
    for i, cluster in enumerate(order.index):
        part = rfm[labels == cluster]
        ax.scatter(
            part["recency_days"], part["revenue"], s=10, alpha=0.55, color=colors[i],
            label=f"Segment {i + 1} ({len(part)})", linewidths=0,
        )
    ax.set(
        xscale="log", yscale="log", xlabel="Days since last order (log)",
        ylabel="Revenue, GBP (log)", title="Customer segments",
    )
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, markerscale=2)
    fig.tight_layout()
    fig.savefig(IMAGE_DIR / "segments.png", dpi=150)
    plt.close("all")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--k", type=int, default=4, help="number of segments (default: 4)")
    k = parser.parse_args().k

    raw = load_transactions()
    sales = clean(raw)
    rfm = build_rfm(sales)
    print(f"{len(raw):,} rows -> {len(sales):,} sales from {len(rfm):,} customers")

    X = scale(rfm)
    scores = compare_k(X)
    print("\nChoosing k:")
    print(scores.round(3).to_string())

    labels = fit(X, k).labels_
    print(f"\nSegments for k={k}:")
    print(summarize(rfm, labels).round(2).to_string())
    plot(rfm, labels, scores, k)
    print(f"\nPlots saved to {IMAGE_DIR}/")


if __name__ == "__main__":
    main()
