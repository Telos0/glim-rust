use nalgebra::{DMatrix, DVector};

use crate::factor_graph::FactorGraph;
use crate::gaussian_factor::JacobianFactor;
use crate::gaussian_graph::GaussianFactorGraph;
use crate::noise::NoiseModel;
use crate::ordering::colamd;
use crate::values::{Key, Values, VectorValues};

/// `λ` changes by this factor after each trial.
const LAMBDA_FACTOR: f64 = 10.0;
/// Give up when `λ` reaches this value.
const LAMBDA_UPPER_BOUND: f64 = 1e5;
/// Accept a step if the cost decreases by at least this fraction of what the linear model predicts.
const MIN_MODEL_FIDELITY: f64 = 1e-3;
/// Limits of the Hessian diagonal in [`LevenbergMarquardt::diagonal_damping`].
const DIAGONAL_RANGE: (f64, f64) = (1e-6, 1e32);

pub type TerminationCriterion<'a> = Box<dyn FnMut(&Values) -> bool + 'a>;
pub type StatusCallback<'a> = Box<dyn FnMut(&LevenbergMarquardtStatus, &Values) + 'a>;

/// The Levenberg-Marquardt optimizer.
/// gtsam_points: `LevenbergMarquardtOptimizerExt` and `LevenbergMarquardtExtParams`.
///
/// Each iteration linearizes the graph to `½ |A δ - b|²` and looks for a damping `λ` with which the
/// solution of
///
/// ```text
/// (AᵀA + λ D) δ = Aᵀb        D = I, or diag(AᵀA) with diagonal damping
/// ```
///
/// decreases the actual cost. A small `λ` gives a Gauss-Newton step, a large one a short step along
/// the gradient. `λ` is divided by 10 after a success and multiplied by 10 after a failure.
///
/// It differs from GTSAM's own optimizer in two ways:
/// - The current cost is evaluated again after each linearization. Scan matching factors have found
///   new correspondences by then, so it is a different function.
/// - For the same reason the cost may go up between two iterations. Convergence is tested with the
///   absolute value of the change, where GTSAM stops at any increase.
pub struct LevenbergMarquardt<'a> {
    /// The number of successful steps can exceed this by one: the C++ code compares with `>`.
    pub max_iterations: usize,
    pub initial_lambda: f64,
    /// Stop when the cost changes by less than this.
    pub absolute_error_tolerance: f64,
    /// Stop when the cost changes by less than this fraction.
    pub relative_error_tolerance: f64,
    /// Damp every component in proportion to its Hessian diagonal instead of equally, which makes the
    /// steps independent of the units.
    pub diagonal_damping: bool,
    /// Called with the current values after each iteration. Returning true stops the optimization.
    pub termination_criterion: Option<TerminationCriterion<'a>>,
    /// Called for every `λ` that was tried, with the values before the step.
    pub status_callback: Option<StatusCallback<'a>>,
}

impl Default for LevenbergMarquardt<'_> {
    fn default() -> Self {
        Self {
            max_iterations: 100,
            initial_lambda: 1e-5,
            absolute_error_tolerance: 1e-5,
            relative_error_tolerance: 1e-5,
            diagonal_damping: false,
            termination_criterion: None,
            status_callback: None,
        }
    }
}

/// What happened when a `λ` was tried. gtsam_points: `LevenbergMarquardtOptimizationStatus`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LevenbergMarquardtStatus {
    /// Number of successful steps before this one.
    pub iterations: usize,
    /// Number of values of `λ` that were tried before this one.
    pub total_inner_iterations: usize,
    /// Cost before the step.
    pub error: f64,
    /// How much the step decreased the cost. Zero if there was no valid step.
    pub cost_change: f64,
    pub lambda: f64,
    /// False if the linear system was indeterminate.
    pub solve_success: bool,
}

/// GTSAM: `internal::LevenbergMarquardtState`.
struct State {
    values: Values,
    error: f64,
    lambda: f64,
    iterations: usize,
    total_inner_iterations: usize,
}

impl LevenbergMarquardt<'_> {
    /// Minimizes the cost of `graph`, starting from `initial`.
    ///
    /// Never fails: if no step decreases the cost, the result is the last good estimate.
    ///
    /// # Panics
    /// If a variable of the graph has no initial value.
    pub fn optimize(&mut self, graph: &mut FactorGraph, initial: Values) -> Values {
        let ordering = colamd(&graph.variable_index());
        let mut state = State {
            values: initial,
            error: f64::MAX,
            lambda: self.initial_lambda,
            iterations: 0,
            total_inner_iterations: 0,
        };

        loop {
            let previous_error = state.error;
            self.iterate(graph, &ordering, &mut state);

            let change = (previous_error - state.error).abs();
            let stop = state.iterations > self.max_iterations
                || !state.error.is_finite()
                || change < self.absolute_error_tolerance
                || change / previous_error.abs() < self.relative_error_tolerance;
            // Always called, since it may keep track of the values.
            let user_stop = self
                .termination_criterion
                .as_mut()
                .is_some_and(|criterion| criterion(&state.values));
            if stop || user_stop {
                return state.values;
            }
        }
    }

    /// Linearizes once and tries different `λ` until a step succeeds or there is no hope.
    fn iterate(&mut self, graph: &mut FactorGraph, ordering: &[Key], state: &mut State) {
        let linear = graph.linearize(&state.values);
        state.error = graph.error(&state.values);

        // The diagonal of D.
        let damping: VectorValues = if self.diagonal_damping {
            let (min, max) = DIAGONAL_RANGE;
            let mut diagonal = linear.hessian_diagonal();
            for d in diagonal.values_mut() {
                d.apply(|d| *d = d.max(min).min(max));
            }
            diagonal
        } else {
            let ones = |&key| (key, DVector::from_element(state.values[key].dim(), 1.0));
            ordering.iter().map(ones).collect()
        };

        while !self.try_lambda(graph, ordering, &linear, &damping, state) {}
    }

    /// Tries the current `λ` and updates the state. Returns whether the iteration is over.
    fn try_lambda(
        &mut self,
        graph: &FactorGraph,
        ordering: &[Key],
        linear: &GaussianFactorGraph,
        damping: &VectorValues,
        state: &mut State,
    ) -> bool {
        let solution = damp(linear, damping, state.lambda)
            .eliminate_sequential(ordering)
            .and_then(|bayes_net| bayes_net.solve());

        // The new values and their cost, if they are good enough.
        let mut step = None;
        let mut cost_change = 0.0;
        let mut converged = false;
        if let Ok(delta) = &solution {
            // The cost of the linear model at δ = 0. With robust kernels this is not state.error.
            let zero = delta.iter().map(|(&k, d)| (k, DVector::zeros(d.len())));
            let linear_error = linear.error(&zero.collect());
            let linear_change = linear_error - linear.error(delta);

            if linear_change >= 0.0 {
                let new_values = state.values.retract(delta);
                let new_error = graph.error(&new_values);
                cost_change = state.error - new_error;

                // Close to the minimum the predicted change drowns in rounding errors.
                if linear_change > f64::EPSILON * linear_error
                    && cost_change / linear_change > MIN_MODEL_FIDELITY
                {
                    step = Some((new_values, new_error));
                }
                converged = cost_change.abs() < self.relative_error_tolerance * state.error;
            }
        }

        if let Some(callback) = &mut self.status_callback {
            let status = LevenbergMarquardtStatus {
                iterations: state.iterations,
                total_inner_iterations: state.total_inner_iterations,
                error: state.error,
                cost_change,
                lambda: state.lambda,
                solve_success: solution.is_ok(),
            };
            callback(&status, &state.values);
        }

        if let Some((values, error)) = step {
            state.values = values;
            state.error = error;
            state.lambda /= LAMBDA_FACTOR;
            state.iterations += 1;
            state.total_inner_iterations += 1;
            true
        } else if converged {
            // The step was not good, but so short that a larger λ makes no difference.
            true
        } else {
            state.lambda *= LAMBDA_FACTOR;
            state.total_inner_iterations += 1;
            state.lambda >= LAMBDA_UPPER_BOUND
        }
    }
}

/// GTSAM's own `LevenbergMarquardtOptimizer`. It takes the same steps as [`LevenbergMarquardt`], but stops as
/// soon as one of them decreases the cost by less than `tolerance`, absolute or relative.
///
/// GTSAM's defaults are 100 iterations and a tolerance of 1e-5.
pub fn optimize_like_gtsam(
    graph: &mut FactorGraph,
    initial: Values,
    max_iterations: usize,
    tolerance: f64,
) -> Values {
    let cost = graph.clone();
    let mut last_error = cost.error(&initial);
    let mut optimizer = LevenbergMarquardt {
        // One less, because of the `>` in the other optimizer.
        max_iterations: max_iterations - 1,
        relative_error_tolerance: tolerance,
        absolute_error_tolerance: 0.0,
        termination_criterion: Some(Box::new(move |values| {
            let error = cost.error(values);
            let decrease = last_error - error;
            let converged = decrease <= tolerance || decrease / last_error <= tolerance;
            last_error = error;
            converged
        })),
        ..Default::default()
    };
    optimizer.optimize(graph, initial)
}

/// Adds the cost `½ λ δᵀ D δ`, as one factor `½ |sqrt(λ D) δ|²` per variable.
/// GTSAM: `LevenbergMarquardtState::buildDampedSystem`.
fn damp(linear: &GaussianFactorGraph, damping: &VectorValues, lambda: f64) -> GaussianFactorGraph {
    let mut damped = linear.clone();
    for (&key, diagonal) in damping {
        let dim = diagonal.len();
        let sqrt_d = DMatrix::from_diagonal(&diagonal.map(f64::sqrt));
        let zero = DVector::zeros(dim);
        let noise = NoiseModel::isotropic_precision(dim, lambda);
        let factor = JacobianFactor::new(&[(key, sqrt_d.as_view())], zero.as_view(), &noise);
        damped.factors.push(factor.into());
    }
    damped
}
