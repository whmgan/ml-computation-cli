# Numerical methods

Throughout the toolkit, `X` generally has `n` observations in rows and `d` features in columns; `y` has matching observation rows. A bias column, when selected, is prepended to the design matrix. Outputs are floating-point approximations.

## Linear systems and regression

The menu reports the coefficient and augmented matrix ranks. It uses `numpy.linalg.lstsq` to find a least-squares solution for `Xw = y`; for `wX = y`, it solves the transposed equation and transposes the solution back. Equal coefficient and augmented ranks indicate consistency within numerical rank tolerances. Regression uses `pinv(X) @ y`, the minimum-Euclidean-norm solution when the fit is underdetermined or rank-deficient. Squared error and MSE are computed independently for each output column. Residual RMSE is the square root of MSE, not the standard error of an estimated coefficient.

## Polynomial models

`PolynomialFeatures` produces the constant, powers and all cross-feature interaction terms up to the specified degree. Two features at degree 3 yield 10 transformed columns. The fitted transformer is reused for new observations to preserve feature ordering. High degree or many features can substantially increase memory and runtime. Rank-deficient fits can extrapolate poorly despite small training error.

## Ridge regularisation

The objective is `||Xw - y||² + lambda ||w||²`. The primal solve is `(X.T @ X + lambda I)w = X.T @ y`. The dual solve is `w = X.T @ solve(X @ X.T + lambda I, y)`. The automatic option selects the dual form for wide matrices and the primal form otherwise. For zero lambda, use the pseudoinverse instead. All columns, including an intercept if supplied, are penalised. This convention can differ from other ML packages.

## Least-squares classification

Single-column class labels are mapped to one-hot columns in first-occurrence order. A multicolumn numeric target matrix is used directly. Fit a weight matrix by least squares; predict the class with the largest score. Scores are not probabilities and ties select the first column.

## Pearson correlation

The tool centres each column and calculates cross-covariance divided by the product of population standard deviations. Constant columns have undefined correlation and are rejected. Row-vector or matching-column inputs can be automatically transposed; the CLI reports when this happens.

## Gradient descent

For a scalar cost `C`, SymPy differentiates with respect to each variable, sorted by name unless supplied explicitly. Each iteration updates `w <- w - learning_rate * gradient(C)`. Iteration zero is the initial point. Optional early stopping checks parameter or cost change against a tolerance. Convergence to a global optimum is not guaranteed. Only supported arithmetic and mathematical function syntax is accepted; expensive symbolic expressions can still consume substantial resources.

## Decision-tree statistics

Gini is `1 - sum(p_i²)`, entropy is `-sum(p_i log2(p_i))` for positive probabilities, and misclassification impurity is `1 - max(p_i)`. Combined node impurity is weighted by sample count. Regression leaves predict their target means, and the split MSE weights each leaf by its sample count. The best one-level split is selected from midpoints between consecutive distinct values of a single feature. It is not a full recursive tree implementation.

## K-means

The algorithm uses Euclidean distances to assign each observation to its nearest centroid, recomputes centroids as means of assigned observations and tracks the sum of squared within-cluster distances. An empty cluster keeps its previous centre. History starts at iteration zero; convergence is based on negligible centroid movement, and a redundant converged iteration is not appended. Internal labels start at zero; the CLI displays labels starting at one. The starting centroids are supplied by the user, so different starting positions may produce different solutions.
