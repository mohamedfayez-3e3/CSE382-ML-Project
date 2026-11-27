from . import kmeans
import src.preprocessing as pp
from src.config import Task, ROOT
from src.evaluation.metrics import clustering_metrics
import pandas as pd

ALGORITHMS = {
    "kmeans": kmeans
}

def get_algorithm(name: str):
    if name not in ALGORITHMS:
        raise ValueError(f"Unknown algorithm {name}")
    return ALGORITHMS[name]

def run_cluster(cfg, name):
    X_raw = pd.DataFrame(pp.get_preprocessed_data(Task.CLUSTERING))
    pipeline = pp.build_preprocessor(Task.CLUSTERING)
    X = pipeline.fit_transform(X_raw)

    algo = get_algorithm(name)
    model = algo.build_baseline(cfg)
    labels = algo.get_labels(model, X)

    metrics = clustering_metrics(X, labels)
    print(metrics)

    out = X_raw.copy()
    out["cluster"] = labels
    out.to_csv(ROOT / cfg["paths"]["outputs"]["clustering"] / "kmeans_clusters.csv", index=False)
