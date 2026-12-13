"""Lloyd-style K-means clustering with explicit starting centroids."""

import numpy as np

from common_utils import ensure_2d, format_number, pretty_print_array


def validate_kmeans_inputs(X, centroids, max_iterations=None):
    """Validate points, centroid dimensions, and the optional iteration limit."""
    X = ensure_2d(X)
    centroids = ensure_2d(centroids)

    if X.size == 0:
        raise ValueError("Input matrix must contain at least one point.")
    if centroids.size == 0:
        raise ValueError("Centroid matrix must contain at least one centroid.")
    if X.shape[1] != centroids.shape[1]:
        raise ValueError(
            f"Feature dimension mismatch: input points have {X.shape[1]} column(s) "
            f"but centroids have {centroids.shape[1]} column(s)."
        )
    if not np.all(np.isfinite(X)):
        raise ValueError("Input matrix must contain only finite numeric values.")
    if not np.all(np.isfinite(centroids)):
        raise ValueError("Centroid matrix must contain only finite numeric values.")
    if max_iterations is not None:
        if int(max_iterations) != max_iterations or max_iterations < 1:
            raise ValueError("Max iterations must be a positive integer or left empty.")

    return X, centroids, None if max_iterations is None else int(max_iterations)


def k_means(X, initial_centroids, max_iterations=None):
    """Alternate nearest-centroid assignment and mean updates; return iteration history."""
    X, centroids, max_iterations = validate_kmeans_inputs(X, initial_centroids, max_iterations)
    centroids = centroids.copy()
    assignments, distances, cost = assign_clusters(X, centroids)
    history = [
        {
            "iteration": 0,
            "start_centroids": centroids.copy(),
            "distances": distances,
            "assignments": assignments.copy(),
            "centroids": centroids.copy(),
            "cost": cost,
            "converged": False,
        }
    ]
    iteration = 0

    while max_iterations is None or iteration < max_iterations:
        iteration += 1
        # Lloyd update: recompute means from the current assignments.
        next_centroids = update_centroids(X, assignments, centroids)
        next_assignments, next_distances, next_cost = assign_clusters(X, next_centroids)
        converged = np.allclose(next_centroids, centroids, atol=1e-10, rtol=1e-10)

        if converged:
            history[-1]["converged"] = True
            break

        history.append(
            {
                "iteration": iteration,
                "start_centroids": centroids.copy(),
                "distances": next_distances,
                "assignments": next_assignments.copy(),
                "centroids": next_centroids.copy(),
                "cost": next_cost,
                "converged": converged,
            }
        )

        centroids = next_centroids
        assignments = next_assignments

    return history


def assign_clusters(X, centroids):
    """Return nearest-centroid indices, distances and within-cluster squared error."""
    distances = euclidean_distance_matrix(X, centroids)
    assignments = np.argmin(distances, axis=1)
    cost = float(np.sum(np.square(distances[np.arange(X.shape[0]), assignments])))
    return assignments, distances, cost


def euclidean_distance_matrix(X, centroids):
    """Return distances for every point-centroid pair."""
    # Broadcasting creates one feature-difference vector for every point/centroid pair.
    diff = X[:, np.newaxis, :] - centroids[np.newaxis, :, :]
    return np.linalg.norm(diff, axis=2)


def update_centroids(X, assignments, previous_centroids):
    """Replace each nonempty cluster centre with its member mean."""
    next_centroids = previous_centroids.copy()
    for cluster_index in range(previous_centroids.shape[0]):
        members = X[assignments == cluster_index]
        # Keep an empty cluster at its previous centre instead of taking mean([]).
        if members.size:
            next_centroids[cluster_index] = np.mean(members, axis=0)
    return next_centroids


def print_k_means_result(history):
    for item in history:
        title = "Initial clusters" if item["iteration"] == 0 else f"Iteration {item['iteration']}"
        print(f"\n{title}")
        pretty_print_array("centroids", item["centroids"], show_python=False)
        pretty_print_array("cluster", (item["assignments"] + 1).reshape(-1, 1), show_python=False)
        print(f"cost: {format_number(item['cost'])}")
        if item["converged"]:
            print("converged")
