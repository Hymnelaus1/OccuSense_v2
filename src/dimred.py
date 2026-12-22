"""Advanced option: dimensionality reduction with PCA (and a t-SNE picture)."""
import numpy as np
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from data_processing import CLASSES, TARGET, prepare
from evaluation import cross_predict, day_splits, fold_ids, save_table, scores
from models import SEED, default_models
from plotting import CLASS_COLORS, plt, save


def main():
    df, sets = prepare()
    y, fold, splits = df[TARGET].to_numpy(), fold_ids(df), day_splits(df)
    models = default_models()
    chosen = {name: models[name] for name in ("Logistic Regression", "SVM (RBF)", "Random Forest")}

    rows = []
    for fs, cols in sets.items():
        counts = [2, 3, 5, 8, 12, 16] + ([20, 25] if len(cols) > 16 else [])
        for n in counts:
            for name, model in chosen.items():
                # scaler and PCA are inside the pipeline: fitted on training days only
                pipe = make_pipeline(StandardScaler(), PCA(n_components=n, random_state=SEED), model)
                yp = cross_predict(pipe, df[cols], y, splits)
                rows.append({"features": fs, "components": n, "model": name, **scores(y, yp, fold)})
            print(fs, n, {r["model"]: round(r["macro_f1"], 3) for r in rows[-3:]}, flush=True)
    table = save_table(rows, "pca", "pca_scores.csv")

    # descriptive view of the 16 sensors (all rows; not used for any score)
    cols = sets["raw16"]
    Z = StandardScaler().fit_transform(df[cols])
    pca = PCA(random_state=SEED).fit(Z)
    var = pca.explained_variance_ratio_
    save_table([{"component": i + 1, "variance_ratio": v, "cumulative": c}
                for i, (v, c) in enumerate(zip(var, np.cumsum(var)))], "pca", "explained_variance.csv")
    save_table([{"sensor": c, "PC1": pca.components_[0, i], "PC2": pca.components_[1, i],
                 "PC3": pca.components_[2, i]} for i, c in enumerate(cols)], "pca", "loadings.csv")

    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.9))
    ax[0].plot(range(1, len(var) + 1), np.cumsum(var), marker="o", ms=3)
    ax[0].set(xlabel="Components", ylabel="Cumulative variance", title="Explained variance",
              ylim=(0, 1.02))
    ref = table[table.features == "raw16"]
    for name in chosen:
        part = ref[ref.model == name]
        ax[1].plot(part.components, part.macro_f1, marker="o", ms=3, label=name)
    ax[1].set(xlabel="Components", ylabel="Macro-F1 (day CV)", title="PCA + classifier, 16 sensors",
              ylim=(0, 1))
    ax[1].legend(frameon=False, fontsize=7)
    save(fig, "pca_variance_scores")

    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    x = np.arange(len(cols))
    ax.bar(x - 0.2, pca.components_[0], 0.4, label="PC1")
    ax.bar(x + 0.2, pca.components_[1], 0.4, label="PC2")
    ax.set_xticks(x, cols, rotation=90, fontsize=7)
    ax.set_title("Loadings of the first two components")
    ax.legend(frameon=False)
    save(fig, "pca_loadings")

    rng = np.random.default_rng(SEED)
    idx = rng.choice(len(df), 3000, replace=False)
    maps = [("PCA", pca.transform(Z)[idx, :2]),
            ("t-SNE", TSNE(n_components=2, random_state=SEED, perplexity=40).fit_transform(Z[idx]))]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0))
    for ax, (title, points) in zip(axes, maps):
        for k in CLASSES:
            m = y[idx] == k
            ax.scatter(points[m, 0], points[m, 1], s=4, alpha=0.6, color=CLASS_COLORS[k], label=str(k))
        ax.set_title(title)
        ax.set_xticks([])
        ax.set_yticks([])
    axes[0].legend(title="People", frameon=False, fontsize=7)
    save(fig, "pca_tsne_map")


if __name__ == "__main__":
    main()
