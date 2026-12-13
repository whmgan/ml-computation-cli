"""Reference-value regression tests for the ML Computation CLI.

Run from the project root: python -m unittest discover -s tests -v
No mock mathematical oracle from the solver under test is reused for predictions.
"""
import contextlib
import io
import unittest
from unittest.mock import patch

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
from sklearn.preprocessing import PolynomialFeatures

import main
from common_utils import (
    add_bias_column,
    calculate_closed_form_weights,
    calculate_ridge_weights,
    format_number,
    parse_mixed_array,
    parse_numeric_array,
    system_type,
    squared_error_summary,
)
from decision_tree_utils import (
    classification_impurity,
    classification_impurity_summary,
    find_best_regression_split,
    regression_threshold_summary,
)
from gradient_descent import gradient_descent, infer_variables, parse_cost_expression
from kmeans_utils import k_means
from linear_regression import fit_linear_regression, predict_linear_regression
from one_hot_classification import (
    fit_one_hot_linear_classification,
    fit_one_hot_polynomial_classification,
    predict_one_hot_linear_classification,
    predict_one_hot_polynomial_classification,
    prepare_class_targets,
)
from polynomial_regression import fit_polynomial_regression, predict_polynomial_regression
from ridge_polynomial_regression import fit_ridge_poly_regression, predict_ridge_poly_regression
from ridge_regression import fit_ridge_regression, predict_ridge_regression
from pearson_correlation import pearson_correlation_details


@contextlib.contextmanager
def silence():
    with contextlib.redirect_stdout(io.StringIO()):
        yield


class ArrayAndFormattingTests(unittest.TestCase):
    def test_parse_whitespace_and_semicolons(self):
        assert_array_equal(parse_numeric_array('1 2; 3 4'), [[1,2],[3,4]])

    def test_parse_python_arrays(self):
        assert_array_equal(parse_numeric_array('[[1, 2], [3, 4]]'), [[1,2],[3,4]])

    def test_parse_unicode_minus(self):
        assert_array_equal(parse_numeric_array('−1 −2; 3 4'), [[-1,-2],[3,4]])

    def test_parse_ragged_rejected(self):
        with self.assertRaises(ValueError):
            parse_numeric_array('1 2; 3')

    def test_parse_mixed_labels(self):
        assert_array_equal(parse_mixed_array('cat;dog;cat').ravel(), ['cat','dog','cat'])

    def test_display_preserves_noninteger_values(self):
        self.assertEqual(format_number(999.99), '999.99')
        self.assertEqual(format_number(100000.1), '100000.1')
        self.assertEqual(format_number(1.000009), '1.000009')
        self.assertEqual(format_number(-322.0), '-322')

    def test_system_type_not_confuse_square_with_rank(self):
        self.assertEqual(system_type(np.eye(2)), 'full rank')
        self.assertEqual(system_type(np.ones((2, 2))), 'square rank-deficient')
        self.assertEqual(system_type(np.ones((2, 3))), 'underdetermined')
        self.assertEqual(system_type(np.ones((3, 2))), 'overdetermined')

    def test_error_summary_accepts_lists_and_rejects_broadcasting(self):
        sse, mse = squared_error_summary([1, 2], [[1], [4]])
        assert_allclose(sse, [4])
        assert_allclose(mse, [2])
        with self.assertRaises(ValueError):
            squared_error_summary([[1], [2]], [[1, 2]])

    def test_inspect_singular_inverse_no_crash(self):
        with io.StringIO() as buffer, contextlib.redirect_stdout(buffer):
            main.inspect_array_details(np.array([[1,2],[2,4]], dtype=float))
            output = buffer.getvalue()
        self.assertIn('inverse exists: no', output)


class LinearAlgebraAndOLS(unittest.TestCase):
    def test_ordinary_least_squares_square(self):
        X=np.array([[1.,2.],[3.,4.]])
        y=np.array([[4.],[10.]])
        _, w=calculate_closed_form_weights(X,y)
        assert_allclose(X@w,y,atol=1e-12)

    def test_overdetermined(self):
        X=np.array([[1.,0.],[1.,1.],[1.,2.],[1.,3.]])
        y=np.array([[1.],[3.],[5.],[7.]])
        system,w=calculate_closed_form_weights(X,y)
        self.assertEqual(system,'overdetermined')
        assert_allclose(w,[[1],[2]],atol=1e-12)

    def test_underdetermined_min_norm(self):
        X=np.array([[1.,1.,0.],[0.,1.,1.]])
        y=np.array([[1.],[2.]])
        _,w=calculate_closed_form_weights(X,y)
        assert_allclose(w,np.linalg.lstsq(X,y,rcond=None)[0],atol=1e-12)

    def test_singular_square_min_norm(self):
        X=np.array([[1.,2.],[2.,4.]])
        y=np.array([[3.],[6.]])
        _,w=calculate_closed_form_weights(X,y)
        assert_allclose(w,[[0.6],[1.2]],atol=1e-12)

    def test_linear_fit_predict(self):
        X=add_bias_column([[0],[1],[2],[3]])
        y=np.array([[1],[3],[5],[7]])
        with silence():
            _,w,_,mse=fit_linear_regression(X,y)
            yp=predict_linear_regression(w,add_bias_column([[4]]))
        assert_allclose(mse,0,atol=1e-12)
        assert_allclose(yp,[[9]],atol=1e-12)

    def test_solve_left_equation(self):
        X=np.array([[1.,2.,3.],[4.,5.,6.]])
        expected_w=np.array([[2.,3.]])
        y=expected_w @ X
        obtained=np.linalg.lstsq(X.T,y.T,rcond=None)[0].T
        assert_allclose(obtained,expected_w,atol=1e-12)


class PolynomialTests(unittest.TestCase):
    def test_order_3_rank_deficient_extrapolation(self):
        X=np.array([[1,2],[2,3],[3,4],[4,5],[5,6]],dtype=float)
        y=np.array([[5],[8],[12],[17],[23]],dtype=float)
        with silence():
            poly, system,w,_,mse=fit_polynomial_regression(X,y,3)
            pred=predict_polynomial_regression(poly,w,[[22,8]])
        self.assertEqual(system,'underdetermined')
        self.assertEqual(poly.transform(X).shape,(5,10))
        assert_allclose(poly.transform(X)@w,y,atol=1e-9)
        assert_allclose(mse,0,atol=1e-14)
        assert_allclose(pred,[[-322]],atol=1e-6)

    def test_polynomial_orders_1_to_6_and_cross_terms(self):
        X=np.array([[0.,0.],[1.,2.],[2.,1.],[3.,2.],[4.,5.],[-1.,1.],[1.,-2.],[2.,-1.]])
        y=np.array([[1.],[3.],[2.],[5.],[6.],[0.],[1.],[2.]])
        for order in range(1,7):
            with self.subTest(order=order):
                with silence():
                    poly,_,w,_,_=fit_polynomial_regression(X,y,order)
                    pred=predict_polynomial_regression(poly,w,[[1.5,2.5]])
                P=PolynomialFeatures(order).fit_transform(X)
                P_test=PolynomialFeatures(order).fit(X).transform([[1.5,2.5]])
                reference=np.linalg.lstsq(P,y,rcond=None)[0]
                assert_allclose(w,reference,rtol=1e-7,atol=1e-7)
                assert_allclose(pred,P_test@reference,rtol=1e-7,atol=1e-7)
        self.assertEqual(PolynomialFeatures(3).fit_transform(X).shape[1],10)


class RidgeTests(unittest.TestCase):
    def test_square_matrix_lambda_is_not_ignored(self):
        _, form,w=calculate_ridge_weights(np.eye(2),np.array([[2.],[4.]]),ridge_lambda=1.0)
        self.assertEqual(form,'primal form')
        assert_allclose(w,[[1.],[2.]],atol=1e-12)

    def test_lambda_zero_singular(self):
        X=np.array([[1.,2.],[2.,4.]])
        Y=np.array([[3.],[6.]])
        _,_,w=calculate_ridge_weights(X,Y,ridge_lambda=0.0)
        assert_allclose(w,[[0.6],[1.2]],atol=1e-12)

    def test_negative_nan_lambda_rejected(self):
        for value in (-1, float('nan'), float('inf')):
            with self.subTest(lambda_=value),self.assertRaises(ValueError):
                calculate_ridge_weights(np.eye(2),np.array([[1.],[2.]]),ridge_lambda=value)

    def test_primal_dual_auto_agree_with_reference(self):
        matrices=[np.array([[1,0],[0,1],[1,1],[2,1]],dtype=float),
                  np.array([[1,0,1,1],[0,1,1,1]],dtype=float),
                  np.array([[1,2],[2,4]],dtype=float)]
        for X in matrices:
            y=np.arange(1,X.shape[0]+1,dtype=float).reshape(-1,1)
            lam=0.7
            reference=np.linalg.solve(X.T@X+lam*np.eye(X.shape[1]),X.T@y)
            for form in ('auto','primal form','dual form'):
                with self.subTest(shape=X.shape,form=form):
                    _,_,w=calculate_ridge_weights(X,y,lam,form)
                    assert_allclose(w,reference,rtol=1e-10,atol=1e-10)

    def test_fit_ridge_and_test_prediction(self):
        X=add_bias_column([[1],[2],[3]])
        y=np.array([[2],[4],[6]])
        with silence():
            _,_,w,_,_=fit_ridge_regression(X,y,ridge_lambda=0.5)
            pred=predict_ridge_regression(w,add_bias_column([[4]]))
        expected=np.linalg.solve(X.T@X+0.5*np.eye(2),X.T@y)
        assert_allclose(w,expected,atol=1e-12)
        assert_allclose(pred,add_bias_column([[4]])@expected,atol=1e-12)

    def test_polynomial_ridge_order_1_to_6(self):
        X=np.array([[0.,0.],[1.,2.],[2.,1.],[3.,2.],[4.,5.],[-1.,1.],[1.,-2.]])
        y=np.array([[1.],[3.],[2.],[5.],[6.],[0.],[1.]])
        for order in range(1,7):
            with self.subTest(order=order):
                with silence():
                    poly,_,_,w,_,_=fit_ridge_poly_regression(X,y,ridge_lambda=0.7,order=order,form='auto')
                    pred=predict_ridge_poly_regression(poly,w,[[1.5,2.5]])
                P=PolynomialFeatures(order).fit_transform(X)
                pref=np.linalg.solve(P.T@P+0.7*np.eye(P.shape[1]),P.T@y)
                assert_allclose(w,pref,rtol=2e-6,atol=2e-6)
                assert_allclose(pred,poly.transform([[1.5,2.5]])@pref,rtol=2e-6,atol=2e-6)


class ClassificationTests(unittest.TestCase):
    def test_numeric_labels_to_one_hot(self):
        targets,labels=prepare_class_targets([[2],[1],[2],[3]])
        self.assertEqual(labels,[2,1,3])
        assert_array_equal(targets,[[1,0,0],[0,1,0],[1,0,0],[0,0,1]])

    def test_text_labels_to_one_hot(self):
        targets,labels=prepare_class_targets([['cat'],['dog'],['cat']])
        self.assertEqual(labels,['cat','dog'])
        assert_array_equal(targets,[[1,0],[0,1],[1,0]])

    def test_encoded_targets_pass_through(self):
        encoded=np.array([[1,0],[0,1],[1,0]])
        target,labels=prepare_class_targets(encoded)
        assert_array_equal(target,encoded)
        self.assertIsNone(labels)

    def test_near_integer_different_numeric_labels(self):
        _,labels=prepare_class_targets([[1.],[1.000009]])
        self.assertEqual(len(labels),2)

    def test_multicolumn_text_rejected(self):
        with self.assertRaises(ValueError):
            prepare_class_targets([['cat','dog'],['dog','cat']])

    def test_linear_classification(self):
        X=add_bias_column([[0],[1],[2],[3]])
        Y=np.array([['A'],['A'],['B'],['B']])
        with silence():
            _,w,encoded,labels,_,_=fit_one_hot_linear_classification(X,Y)
            pred=predict_one_hot_linear_classification(w,add_bias_column([[0],[3]]),class_labels=labels)
        self.assertEqual(labels,['A','B'])
        assert_array_equal(np.argmax(pred,axis=1),[0,1])

    def test_polynomial_classification(self):
        X=np.array([[0],[1],[2],[3]],dtype=float)
        Y=np.array([['A'],['A'],['B'],['B']])
        with silence():
            poly,_,w,_,labels,_,_=fit_one_hot_polynomial_classification(X,Y,order=2)
            pred=predict_one_hot_polynomial_classification(poly,w,[[0],[3]],class_labels=labels)
        assert_array_equal(np.argmax(pred,axis=1),[0,1])


class PearsonTests(unittest.TestCase):
    def test_perfect_positive_and_negative(self):
        X=np.array([[1],[2],[3],[4]])
        for Y,expected in [(np.array([[2],[4],[6],[8]]),1),
                           (np.array([[8],[6],[4],[2]]),-1)]:
            assert_allclose(pearson_correlation_details(X,Y)['pearson'],[[expected]],atol=1e-12)

    def test_multiple_columns_and_row_orientation(self):
        X=np.array([[1,2],[2,3],[3,4],[4,5]],dtype=float)
        Y=np.array([[1],[2],[3],[4]],dtype=float)
        self.assertEqual(pearson_correlation_details(X,Y)['pearson'].shape,(2,1))
        self.assertEqual(pearson_correlation_details([[1,2,3]],[[2,4,6]])['observations'],3)

    def test_constant_variable_rejected(self):
        with self.assertRaises(ValueError):
            pearson_correlation_details([[1],[1],[1]],[[1],[2],[3]])

    def test_small_nonzero_variation_is_valid(self):
        x=np.array([[1e-12],[2e-12],[3e-12]],dtype=float)
        y=np.array([[2e-12],[4e-12],[6e-12]],dtype=float)
        assert_allclose(pearson_correlation_details(x,y)['pearson'],[[1.]],atol=1e-12)


class GradientTests(unittest.TestCase):
    def test_variables_and_analytical_update(self):
        self.assertEqual(infer_variables('y^2+x^2'),['x','y'])
        expr,grad,hist=gradient_descent('x**2 + y**2',initial_values=[1,2],learning_rate=0.25,iterations=2)
        assert_allclose(hist[1]['values'],[0.5,1],atol=1e-12)
        assert_allclose(hist[2]['values'],[0.25,0.5],atol=1e-12)
        assert_allclose(hist[2]['cost'],0.3125,atol=1e-12)

    def test_tolerance(self):
        _,_,hist=gradient_descent('x**2',initial_values=[1],learning_rate=0.5,iterations=100,tolerance=1e-12)
        self.assertLess(len(hist),101)
        assert_allclose(hist[-1]['values'],[0],atol=1e-12)

    def test_invalid_parameters(self):
        for kwargs in ({'learning_rate':0},{'learning_rate':float('nan')},{'tolerance':-1},{'iterations':0}):
            with self.subTest(kwargs=kwargs),self.assertRaises(ValueError):
                gradient_descent('x**2',initial_values=[1],**kwargs)


class ExpressionSafetyTests(unittest.TestCase):
    def test_supported_functions_and_caret(self):
        self.assertEqual(infer_variables('sin(x)^2 + exp(y) + pi'), ['x', 'y'])
        _, _, history = gradient_descent('sqrt(x) + log(x)', initial_values=[4], iterations=1)
        self.assertTrue(np.isfinite(history[-1]['cost']))

    def test_reject_non_math_syntax(self):
        for expression in ("__import__('os')", 'x.__class__', 'open(x)', 'x[0]', '(lambda: x)()'):
            with self.subTest(expression=expression), self.assertRaises(ValueError):
                parse_cost_expression(expression)

    def test_reject_initial_nonfinite_cost(self):
        with self.assertRaises(ValueError):
            gradient_descent('1/x', initial_values=[0], iterations=1)


class TreesTests(unittest.TestCase):
    def test_impurity_reference(self):
        counts=[3,1]
        self.assertAlmostEqual(classification_impurity(counts,'gini'),0.375)
        self.assertAlmostEqual(classification_impurity(counts,'entropy'),0.8112781244591328)
        self.assertAlmostEqual(classification_impurity(counts,'misclassification'),0.25)

    def test_weighted_impurity(self):
        sizes,vals,total=classification_impurity_summary([[3,1],[1,3]],'gini')
        assert_allclose(sizes,[4,4])
        assert_allclose(vals,[.375,.375])
        self.assertAlmostEqual(total,.375)

    def test_bad_class_counts_rejected(self):
        for counts in ([float('nan'),2],[-1,2]):
            with self.assertRaises(ValueError):
                classification_impurity(counts)

    def test_regression_threshold_and_best(self):
        X=[1,2,3,4]
        Y=[2,2,10,10]
        t=regression_threshold_summary(X,Y,2.5)
        self.assertAlmostEqual(t['root_mse'],16)
        self.assertAlmostEqual(t['overall_mse'],0)
        best,summaries=find_best_regression_split(X,Y)
        self.assertAlmostEqual(best['threshold'],2.5)
        self.assertEqual(len(summaries),3)

    def test_multifeature_tree_rejected(self):
        with self.assertRaises(ValueError):
            regression_threshold_summary([[1,2],[2,3]],[1,2],1.5)


class KMeansTests(unittest.TestCase):
    def test_convergence_cost_and_assignments(self):
        history=k_means([[0],[1],[10],[11]],[[0],[10]])
        assert_allclose(history[-1]['centroids'],[[.5],[10.5]],atol=1e-12)
        assert_array_equal(history[-1]['assignments'],[0,0,1,1])
        self.assertAlmostEqual(history[-1]['cost'],1)
        self.assertTrue(history[-1]['converged'])

    def test_max_iterations(self):
        history=k_means([[0],[1],[10],[11]],[[0],[10]],max_iterations=1)
        self.assertEqual(len(history),2)

    def test_empty_cluster_keeps_centroid(self):
        history=k_means([[0],[0],[10],[10]],[[0],[10],[100]],max_iterations=1)
        assert_allclose(history[-1]['centroids'][2],[100])

    def test_multidimensional(self):
        history=k_means([[0,0],[0,1],[10,10],[10,11]],[[0,0],[10,10]])
        assert_allclose(history[-1]['centroids'],[[0,.5],[10,10.5]])


class MenuEndToEnd(unittest.TestCase):
    def test_no_double_bias_when_already_provided(self):
        with patch('builtins.input',side_effect=[
            '6','1 1;1 2;1 3','2;4;6','1','auto','n','1 4','',''
        ]),patch('main.clear'):
            b=io.StringIO()
            with contextlib.redirect_stdout(b):
                self.assertTrue(main.process_input())
            self.assertIn('y_predicted',b.getvalue())
            self.assertEqual(main.LAST_RESULT.shape,(1,1))

    def test_all_15_options_and_exit(self):
        examples = {
            '1':(['1 2;3 4'],'shape:'),
            '2':(['1 0;0 1','5;7'],'rank(coefficients):'),
            '3':(['1 0;0 1','5 7'],'rank(coefficients):'),
            '4':(['1;2;3','3;5;7','y','4',''],'y_predicted'),
            '5':(['1 2;2 3;3 4;4 5;5 6','5;8;12;17;23','3','22 8',''],'y_predicted: -322'),
            '6':(['1;2;3','2;4;6','1','auto','y','4',''],'y_predicted'),
            '7':(['1;2;3','2;4;6','1','3','auto','4',''],'y_predicted'),
            '8':(['0;1;2;3','A;A;B;B','y','1.5'],'y_predicted_class'),
            '9':(['0;1;2;3','A;A;B;B','2','1.5'],'y_predicted_class'),
            '10':(['1;2;3','2;4;6'],'pearson'),
            '11':([], 'Cached Arrays'),
            '12':(['x**2 + y**2','1,2','0.1','3',''],'final_parameters'),
            '13':(['3 1;1 3','all'],'weighted_gini'),
            '14':(['1;2;3;4','2;2;10;10','','y'],'Best split:'),
            '15':(['0;1;10;11','0;10',''],'converged'),
        }
        for option,(inputs,expected) in examples.items():
            with self.subTest(menu=option):
                main.LAST_INPUT=None; main.LAST_RESULT=None
                with patch('builtins.input',side_effect=[option,*inputs,'']),patch('main.clear'):
                    buffer=io.StringIO()
                    with contextlib.redirect_stdout(buffer):
                        keep_going=main.process_input()
                    output=buffer.getvalue()
                self.assertTrue(keep_going)
                self.assertIn(expected,output)
                self.assertNotIn('ERROR:',output)
        with patch('builtins.input',return_value='0'):
            with silence():
                self.assertFalse(main.process_input())

if __name__ == '__main__':
    unittest.main()
