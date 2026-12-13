"""L2-regularised least-squares fitting and prediction."""

from common_utils import calculate_ridge_weights, print_error_summary, print_system_info, print_value, print_weights


def fit_ridge_regression(X, y, ridge_lambda, form="auto"):
    """Fit ridge weights for the supplied design matrix and report training error."""
    system, resolved_form, w = calculate_ridge_weights(X, y, ridge_lambda=ridge_lambda, form=form)
    print_system_info("X", X, system=system, form=resolved_form)
    print_weights(w)
    print("")

    y_calculated = X @ w
    print_value("y_calculated", y_calculated)
    sum_of_square, mean_squared_error = print_error_summary(y, y_calculated)

    return system, resolved_form, w, sum_of_square, mean_squared_error


def predict_ridge_regression(w, X_test):
    """Compute predictions using the ridge weights."""
    y_predicted = X_test @ w
    print_value("y_predicted", y_predicted)
    return y_predicted


def ridge_regression(X, y, ridge_lambda, X_test=None, form="auto"):
    system, resolved_form, w, sum_of_square, mean_squared_error = fit_ridge_regression(
        X, y, ridge_lambda=ridge_lambda, form=form
    )
    y_predicted = None
    if X_test is not None:
        y_predicted = predict_ridge_regression(w, X_test)
    return (system, resolved_form, w, sum_of_square, mean_squared_error, y_predicted)
