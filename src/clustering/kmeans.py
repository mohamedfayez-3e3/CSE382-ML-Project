from sklearn.cluster import KMeans

def build_baseline(cfg):
    return KMeans(
        n_clusters=5,
        n_init=10,
        random_state=cfg["seed"]
    )

def build(cfg, **params):
    return KMeans(
        n_init=10,
        random_state=cfg["seed"],
        **params
    )

def get_labels(model : KMeans, X):
    return model.fit_predict(X)