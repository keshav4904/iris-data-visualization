from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from sklearn.datasets import load_iris

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "visualizations"
ORDER = ["setosa", "versicolor", "virginica"]
FEATURES = ["sepal_length", "sepal_width", "petal_length", "petal_width"]
PALETTE = dict(zip(ORDER, ["#0072B2", "#E69F00", "#CC79A7"]))
sns.set_theme(style="whitegrid", context="notebook", font_scale=1.05)

def load_data():
    iris = load_iris(as_frame=True)
    df = iris.data.copy()
    df.columns = FEATURES
    df["species"] = iris.target.map(dict(enumerate(iris.target_names)))
    assert df.shape == (150, 5) and not df.isna().any().any()
    assert df["species"].value_counts().eq(50).all()
    return df

def chart(ax, df, kind):
    med = df.groupby("species")["petal_length"].median()
    means = df.groupby("species")["petal_length"].mean()
    r = df[FEATURES].corr()
    if kind == "histogram":
        sns.histplot(df, x="petal_length", bins=15, color=PALETTE["setosa"], ax=ax)
        ax.set(title="Petal length has distinct clusters", xlabel="Petal length (cm)", ylabel="Flowers")
        takeaway = f"{(df.petal_length < 2).sum()} of {len(df)} flowers have petals shorter than 2 cm."
    elif kind == "boxplot":
        sns.boxplot(df, x="species", y="petal_length", hue="species", order=ORDER, palette=PALETTE, legend=False, ax=ax)
        ax.set(title="Setosa has the shortest petals", xlabel="Species", ylabel="Petal length (cm)")
        takeaway = f"Median lengths: {med['setosa']:.2f}, {med['versicolor']:.2f}, {med['virginica']:.2f} cm (species order)."
    elif kind == "bar_chart":
        sns.barplot(df, x="species", y="petal_length", hue="species", order=ORDER, palette=PALETTE, errorbar=None, legend=False, ax=ax)
        ax.set(title="Virginica has the longest mean petals", xlabel="Species", ylabel="Mean petal length (cm)", ylim=(0, 6.4))
        ax.bar_label(ax.containers[0], fmt="%.2f", padding=3)
        for c in ax.containers[1:]: ax.bar_label(c, fmt="%.2f", padding=3)
        takeaway = f"Virginica averages {means['virginica']:.2f} cm versus {means['setosa']:.2f} cm for setosa."
    elif kind == "scatter_plot":
        sns.scatterplot(df, x="petal_length", y="petal_width", hue="species", hue_order=ORDER, palette=PALETTE, style="species", s=48, alpha=.85, ax=ax)
        ax.set(title="Longer petals tend to be wider", xlabel="Petal length (cm)", ylabel="Petal width (cm)")
        ax.legend(title="Species", loc="upper left", fontsize=8)
        takeaway = f"Petal length and width correlate at r = {r.loc['petal_length','petal_width']:.3f}."
    elif kind == "correlation_heatmap":
        labels = ["Sepal L", "Sepal W", "Petal L", "Petal W"]
        sns.heatmap(r, annot=True, fmt=".2f", cmap="vlag", vmin=-1, vmax=1, center=0, square=True, xticklabels=labels, yticklabels=labels, ax=ax, cbar_kws={"label":"Pearson r", "shrink":.8})
        ax.set(title="Petal measurements correlate most strongly", xlabel="Feature (cm)", ylabel="Feature (cm)")
        ax.tick_params(axis="x", rotation=0)
        ax.tick_params(axis="y", rotation=0)
        takeaway = f"Strongest off-diagonal relationship: petal length vs width (r = {r.loc['petal_length','petal_width']:.3f})."
    else:
        raise ValueError(kind)
    ax.text(.5, -.24, takeaway, ha="center", va="top", transform=ax.transAxes, fontsize=9, color="#334155", wrap=True)
    return takeaway

def main():
    df = load_data()
    OUT.mkdir(exist_ok=True)
    (ROOT / "data").mkdir(exist_ok=True)
    df.to_csv(ROOT / "data" / "iris.csv", index=False)
    kinds = ["histogram", "boxplot", "bar_chart", "scatter_plot", "correlation_heatmap"]
    for kind in kinds:
        fig, ax = plt.subplots(figsize=(8.5, 5.6))
        print(f"{kind}: {chart(ax, df, kind)}")
        fig.tight_layout(pad=2)
        fig.savefig(OUT / f"{kind}.png", dpi=150, bbox_inches="tight")
        plt.close(fig)
    fig, axes = plt.subplots(2, 2, figsize=(15, 11))
    for ax, kind in zip(axes.flat, ["histogram", "boxplot", "scatter_plot", "correlation_heatmap"]):
        chart(ax, df, kind)
    fig.suptitle("Iris flowers | Four views of morphology", fontsize=21, fontweight="bold", color="#172554")
    fig.tight_layout(rect=(0,0,1,.95), h_pad=4.2, w_pad=2.2)
    fig.savefig(OUT / "dashboard.png", dpi=150)
    plt.close(fig)
    print(df.groupby("species")[FEATURES].agg(["mean","median"]).round(3))
    print(df[FEATURES].corr().round(3))
    print(f"Validated {len(df)} rows; missing values: {df.isna().sum().sum()}.")

if __name__ == "__main__":
    main()
