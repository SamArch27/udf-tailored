# Plain-Python counterpart of hipy/lib/kmeans1d.py (what HiPy compiles to builtin::kmeans1d_labels):
# UDFBench's per-group k-means loop, with scikit-learn.
import numpy as np


def labels(values, k, max_iter, tol, max_fits):
    from sklearn.cluster import KMeans
    data = np.asarray(values, dtype=float).reshape(-1, 1)
    prev = None
    km = None
    # (UDFBench's KMeans has no random_state, so each group's clusters depended on how many draws
    # the groups before it took -- on the order DuckDB hands over the groups, which changes with
    # the thread count. One generator per call: the same group gets the same clusters, its
    # successive fits still differently initialized.)
    rng = np.random.RandomState(0)
    for _ in range(max_fits):
        km = KMeans(n_clusters=k, max_iter=max_iter, tol=tol, random_state=rng)
        km.fit(data)
        if prev is not None and np.allclose(prev, km.cluster_centers_, atol=tol):
            break
        prev = km.cluster_centers_.copy()
    return [int(c) for c in km.labels_]
