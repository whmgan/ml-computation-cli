"""Run from the repository root with `python -m examples.demo`."""

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from common_utils import add_bias_column, calculate_closed_form_weights, calculate_ridge_weights
from decision_tree_utils import classification_impurity_summary, find_best_regression_split
from gradient_descent import gradient_descent
from kmeans_utils import k_means
from one_hot_classification import fit_one_hot_linear_classification, predict_one_hot_linear_classification
from pearson_correlation import pearson_correlation_details
from polynomial_regression import fit_polynomial_regression, predict_polynomial_regression


def main():
    # Fit a simple synthetic sensor calibration relationship: output = 1 + 2*input.
    design = add_bias_column([[0], [1], [2], [3]])
    targets = np.array([[1], [3], [5], [7]])
    _, weights = calculate_closed_form_weights(design, targets)
    prediction = add_bias_column([[4]]) @ weights
    assert_allclose(prediction, [[9]])
    print("Linear calibration prediction:", prediction.item())

    # Fit a known quadratic, then evaluate an unseen sample.
    poly, _, weights, _, _ = fit_polynomial_regression(np.array([[0], [1], [2], [3]]), np.array([[1], [4], [9], [16]]), 2)
    prediction = predict_polynomial_regression(poly, weights, [[4]])
    assert_allclose(prediction, [[25]])

    # Ridge must shrink even for a square identity design matrix.
    _, _, weights = calculate_ridge_weights(np.eye(2), [[2], [4]], 1)
    assert_allclose(weights, [[1], [2]])
    print("Ridge weights:", weights.ravel())

    # Classify synthetic sensor readings into low and high groups.
    _, weights, _, labels, _, _ = fit_one_hot_linear_classification(design, [['low'], ['low'], ['high'], ['high']])
    scores = predict_one_hot_linear_classification(weights, add_bias_column([[0], [3]]), labels)
    assert_array_equal(np.argmax(scores, axis=1), [0, 1])

    # Optimise a known quadratic; two updates halve each coordinate twice.
    _, _, history = gradient_descent('x^2 + y^2', initial_values=[1, 2], learning_rate=0.25, iterations=2)
    assert_allclose(history[-1]['values'], [0.25, 0.5])
    print("Gradient descent final cost:", history[-1]['cost'])

    corr = pearson_correlation_details([[1], [2], [3]], [[2], [4], [6]])['pearson']
    assert_allclose(corr, [[1]])
    print("Pearson correlation:", corr.item())

    _, _, impurity = classification_impurity_summary([[3, 1], [1, 3]])
    assert_allclose(impurity, 0.375)
    best, _ = find_best_regression_split([1, 2, 3, 4], [2, 2, 10, 10])
    assert_allclose([best['threshold'], best['overall_mse']], [2.5, 0])
    print("Best split:", best['threshold'], "with MSE", best['overall_mse'])

    clusters = k_means([[0], [1], [10], [11]], [[0], [10]])[-1]
    assert_allclose(clusters['centroids'], [[0.5], [10.5]])
    print("K-means centroids:", clusters['centroids'].ravel())
    print("All synthetic example checks passed.")


if __name__ == '__main__':
    main()
