import numpy as np


def recall_at_k(ranked_ids, relevant_ids, k=5):
    """Macro mean of |top-k ∩ relevant| / |relevant|; no hit-rate alias."""
    if k < 1 or len(ranked_ids) != len(relevant_ids) or not relevant_ids:
        raise ValueError("Need matching non-empty queries and k >= 1")
    values = []
    for ranking, relevant in zip(ranked_ids, relevant_ids):
        relevant = set(relevant)
        if not relevant:
            raise ValueError("Every evaluated query must have a relevant gallery item")
        top = ranking[:k]
        if len(set(top)) != len(top):
            raise ValueError("Ranking contains duplicate gallery identifiers")
        values.append(len(set(top) & relevant) / len(relevant))
    return float(np.mean(values))


def identity_retrieval(features, products, row_ids, k=5, include_rankings=False):
    """First view per product is query; all other views form one common gallery."""
    groups = {}
    for i, product in enumerate(products):
        groups.setdefault(str(product), []).append(i)
    eligible = [indices for indices in groups.values() if len(indices) >= 2]
    if not eligible:
        raise ValueError("At least one product needs two different views")
    queries = [g[0] for g in eligible]
    gallery = sorted((i for g in eligible for i in g[1:]), key=lambda i: row_ids[i])
    features = features / np.maximum(np.linalg.norm(features, axis=1, keepdims=True), 1e-8)
    scores = features[queries] @ features[gallery].T
    # Stable sorting: ties use gallery order fixed by row id.
    rankings = [[int(row_ids[gallery[j]]) for j in np.argsort(-s, kind="stable")] for s in scores]
    relevant = [{int(row_ids[i]) for i in gallery if products[i] == products[q]} for q in queries]
    failures = [{"query": int(row_ids[q]), "relevant": sorted(rel), "top5": rank[:5]}
                for q, rel, rank in zip(queries, relevant, rankings) if not (set(rank[:k]) & rel)]
    result = {"recall_at_5": recall_at_k(rankings, relevant, k), "queries": len(queries),
              "gallery": len(gallery), "errors": failures[:20]}
    if include_rankings:
        result["rankings"] = [{"query": int(row_ids[q]), "relevant": sorted(rel), "ranked": rank}
                              for q, rel, rank in zip(queries, relevant, rankings)]
    return result
