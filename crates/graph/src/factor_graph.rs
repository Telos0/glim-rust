use std::any::Any;
use std::ops::Deref;

use rayon::prelude::*;

use crate::gaussian_factor::GaussianFactor;
use crate::gaussian_graph::GaussianFactorGraph;
use crate::ordering::VariableIndex;
use crate::values::{Key, Values};

/// One term of the cost function. GTSAM: `NonlinearFactor`.
///
/// Implement this for new factor types. A factor with an error vector and Jacobians returns a
/// [`crate::JacobianFactor`], see the types in [`crate::factors`]. A factor that sums over many
/// residuals, such as scan matching, returns a [`crate::HessianFactor`] instead.
///
/// Factors also have to be `Clone`, because a smoother keeps a second copy to restart from. Large data
/// like point clouds should be behind an [`std::sync::Arc`].
///
/// `Any` allows to get a factor back from a graph, to ask it about its state after an optimization.
pub trait Factor: Any + Send + Sync + CloneFactor {
    /// The variables that the cost depends on.
    fn keys(&self) -> &[Key];

    /// The cost at `values`. This has to be the full cost including the factor ½, if there is one.
    fn error(&self, values: &Values) -> f64;

    /// Approximates the cost by a quadratic function of the step `δ`, where the new values are
    /// `values ⊞ δ`.
    ///
    /// This takes `&mut self` because a scan matching factor searches its correspondences here and
    /// keeps them, so that following calls of [`Self::error`] evaluate the same function.
    fn linearize(&mut self, values: &Values) -> GaussianFactor;

    /// Whether an evaluation takes long compared with waking up a thread, so at least some 0.1 ms.
    ///
    /// Several factors of this kind are evaluated in parallel, with [`Self::error`] and
    /// [`Self::linearize`]. The `start_` methods are not used for them.
    fn is_expensive(&self) -> bool {
        false
    }

    /// Starts [`Self::error`] and returns a function that waits for the result.
    ///
    /// The optimizers start all factors of a batch before they wait for the first one. A factor type
    /// that is faster in a batch, for example on a GPU, only collects its input here and computes
    /// everything when the first result is needed. All others keep this implementation.
    fn start_error<'a>(&'a self, values: &Values) -> Pending<'a, f64> {
        let error = self.error(values);
        Box::new(move || error)
    }

    /// Starts [`Self::linearize`] and returns a function that waits for the result, see
    /// [`Self::start_error`].
    fn start_linearize<'a>(&'a mut self, values: &Values) -> Pending<'a, GaussianFactor> {
        let linear = self.linearize(values);
        Box::new(move || linear)
    }
}

/// The result of a computation that may still be running. Calling it waits for the end.
pub type Pending<'a, T> = Box<dyn FnOnce() -> T + 'a>;

/// Makes `Box<dyn Factor>` cloneable. Implemented for every [`Factor`] that is `Clone`.
pub trait CloneFactor {
    fn clone_box(&self) -> Box<dyn Factor>;
}

impl<T: Factor + Clone + 'static> CloneFactor for T {
    fn clone_box(&self) -> Box<dyn Factor> {
        Box::new(self.clone())
    }
}

impl Clone for Box<dyn Factor> {
    fn clone(&self) -> Self {
        // Not `self.clone_box()`, which would put the box into another box.
        (**self).clone_box()
    }
}

/// Linearizes a batch of factors at the same values.
///
/// Together with [`FactorGraph::error`], this is the only place where factors are evaluated.
///
/// Both start all factors before they wait for the first result, so that factors on the GPU are
/// computed together. In C++ this is the `LinearizationHook` of gtsam_points. The expensive ones run in
/// parallel on the CPU. The results are in the order of the factors, so whatever is done with them does
/// not depend on the number of threads.
pub fn linearize(factors: Vec<&mut dyn Factor>, values: &Values) -> Vec<GaussianFactor> {
    evaluate_all(
        factors,
        |factor| factor.linearize(values),
        |factor| factor.start_linearize(values),
    )
}

/// `F` is a reference to a factor. `compute` is for expensive factors, `start` for all others.
fn evaluate_all<'a, F, T>(
    factors: Vec<F>,
    compute: impl Fn(F) -> T + Sync,
    start: impl Fn(F) -> Pending<'a, T>,
) -> Vec<T>
where
    F: Deref<Target: Factor> + Send,
    T: Send,
{
    let mut results: Vec<Option<T>> = factors.iter().map(|_| None).collect();
    let (expensive, others): (Vec<_>, Vec<_>) = factors
        .into_iter()
        .zip(&mut results)
        .partition(|(factor, _)| factor.is_expensive());

    let others = others.into_iter();
    let started: Vec<_> = others
        .map(|(factor, result)| (start(factor), result))
        .collect();
    let compute = |(factor, result): (F, &mut Option<T>)| *result = Some(compute(factor));
    if expensive.len() > 1 {
        expensive.into_par_iter().for_each(compute);
    } else {
        // It can use all threads by itself.
        expensive.into_iter().for_each(compute);
    }
    for (finish, result) in started {
        *result = Some(finish());
    }

    let results = results.into_iter();
    results.map(|result| result.expect("computed")).collect()
}

/// The cost function: a sum of factors. GTSAM: `NonlinearFactorGraph`.
#[derive(Default, Clone)]
pub struct FactorGraph {
    factors: Vec<Box<dyn Factor>>,
}

impl FactorGraph {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn add(&mut self, factor: impl Factor + 'static) {
        self.add_boxed(Box::new(factor));
    }

    pub fn add_boxed(&mut self, factor: Box<dyn Factor>) {
        self.factors.push(factor);
    }

    pub fn into_factors(self) -> Vec<Box<dyn Factor>> {
        self.factors
    }

    pub fn factors(&self) -> &[Box<dyn Factor>] {
        &self.factors
    }

    pub fn variable_index(&self) -> VariableIndex {
        VariableIndex::new(self.factors.iter().map(|factor| factor.keys()))
    }

    /// The total cost.
    pub fn error(&self, values: &Values) -> f64 {
        let factors = self.factors.iter().map(|factor| &**factor);
        let errors = evaluate_all(
            factors.collect(),
            |factor: &dyn Factor| factor.error(values),
            |factor| factor.start_error(values),
        );
        errors.into_iter().sum()
    }

    /// Linearizes all factors.
    pub fn linearize(&mut self, values: &Values) -> GaussianFactorGraph {
        let factors = self.factors.iter_mut().map(|factor| &mut **factor as _);
        GaussianFactorGraph {
            factors: linearize(factors.collect(), values),
        }
    }
}
