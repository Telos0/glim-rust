//! Incremental smoothing: keeps the solution of a growing factor graph up to date without solving it
//! from scratch every time.
//!
//! Ported from gtsam_points (`gtsam_points/optimizers`: `isam2_ext`, `isam2_ext_impl`,
//! `incremental_fixed_lag_smoother_ext`, `incremental_fixed_lag_smoother_ext_with_fallback`),
//! Copyright (c) 2021 Kenji Koide, MIT license, and GTSAM 4.3a0 (`gtsam/inference`: `BayesTree`,
//! `ClusterTree`, `EliminationTree`, `JunctionTree`, `Symbol`; `gtsam/nonlinear`: `ISAM2`,
//! `ISAM2Clique`, `BayesTreeMarginalizationHelper`, `FixedLagSmoother`; `gtsam/navigation`:
//! `ImuFactor`), Copyright (c) 2010 Georgia Tech Research Corporation, under the BSD license in
//! `LICENSE-GTSAM`.
//!
//! - [`Isam2`] is the algorithm. GLIM's global mapping uses it directly.
//! - [`FixedLagSmoother`] only keeps the last few seconds.
//! - [`FixedLagSmootherWithFallback`] also survives when the problem becomes unsolvable for a moment.
//!   This is what GLIM's odometry uses.
//!
//! Read the documentation of [`glim_graph`] first.
//!
//! # The Bayes tree
//!
//! Eliminating a variable `x` solves for it as a function of the variables it shares a factor with,
//! and leaves a new factor on those. Of these, the one that is eliminated next has to wait for that
//! factor, so it becomes the parent of `x`. This makes a tree. Variables that can be eliminated
//! together are grouped into a *clique*, and the result is the *Bayes tree* ([`BayesTree`]).
//!
//! For the factors `(a b) (b c) (c d) (d e)` and the order `a e b c d`:
//!
//! ```text
//!        [c d]              root, eliminated last
//!        /   \
//!   [b | c]  [e | d]        "b as a function of c"
//!      |
//!   [a | b]
//! ```
//!
//! Information flows in two directions:
//! - **Up, elimination**: each clique adds up its own factors and the messages of its children. It
//!   solves for its variables, and sends what is left to its parent. This is the expensive part.
//!   Every clique stores the message that it sent ([`Clique::separator_factor`]).
//! - **Down, back substitution**: the root knows its solution. Every other clique can compute its own
//!   once the cliques above are solved.
//!
//! # Why only the top has to be redone
//!
//! A new factor on `d` and `e` changes the clique `[e | d]`, hence its message, hence the root. The
//! branch of `a` and `b` stays as it is, because messages only go up. In general, a change affects the
//! cliques of the variables involved and everything above them. The rest falls apart into subtrees
//! (*orphans*), each of which is represented completely by its stored message.
//!
//! So an update removes the affected cliques and eliminates their factors again, together with the
//! messages of the orphans. It is free to choose a new elimination order for these variables. The most
//! recent ones go last, that is into the root, because the next factors will probably involve them
//! again. In odometry an update then only touches a few cliques. A loop closure connects a new
//! variable with an old one deep in the tree, which affects much more. From 65 % of all variables on,
//! the whole tree is made anew.
//!
//! # The steps of an update
//!
//! See [`Isam2::update`]. `θ` is the linearization point, `δ` the solution of the linear system, and
//! `θ ⊞ δ` the estimate.
//!
//! 1. Add the new factors and variables.
//! 2. *Relinearization*: where a component of `δ` has reached the threshold, move `θ` to the estimate.
//!    All factors of such a variable have to be linearized again, which changes the cliques that they
//!    are in.
//! 3. Redo the top of the tree, for the variables of the new factors and for those of step 2.
//! 4. When someone asks for the solution, do the back substitution. It follows the change down from the
//!    new cliques, and stops where the solution hardly changes any more (*wildfire*).
//!
//! # Marginalization
//!
//! To keep the problem small, old variables are removed. Just deleting them with their factors would
//! forget what they say about the others. In the tree this is simple: the message of a clique is
//! exactly that information. If the old variables are at the bottom of the tree, their cliques can be
//! cut off, and their messages stay as ordinary factors. That is why the smoother makes sure that old
//! variables are eliminated first. See [`Isam2::marginalize_leaves`].
//!
//! # What is approximated
//!
//! If the problem is linear, the result is the same as solving the complete history at once, with or
//! without marginalization, except for the wildfire threshold. Otherwise there are these differences:
//! - Each update does at most one Gauss-Newton step. There is no check whether the cost decreases, as
//!   Levenberg-Marquardt has. GLIM calls the update more than once per frame.
//! - Variables are only relinearized above the threshold. Below it, the factors are used away from the
//!   point where their Jacobians are valid. For GLIM's 0.1 rad that is not negligible, but such large
//!   steps are rare.
//! - Wildfire leaves errors below the threshold of 0.001 in variables far from the change.
//! - The factors that replace marginalized variables are frozen at their linearization point, and so
//!   are the variables they depend on. Errors in it can not be repaired later.
//!
//! # Parallel execution
//!
//! Nothing runs in parallel yet. The places for it are
//! - [`glim_graph::linearize`], which gets all outdated factors as one batch, and
//! - the loop in `eliminate_clusters`, since clusters in different branches are independent.

mod bayes_tree;
mod elimination;
mod fallback;
mod fixed_lag;
mod imu_factor;
mod isam2;
mod marginalization;
mod symbol;

pub use bayes_tree::{BayesTree, Clique, CliqueId};
pub use fallback::FixedLagSmootherWithFallback;
pub use fixed_lag::{FixedLagSmoother, Timestamps};
pub use imu_factor::ImuFactor;
pub use isam2::{Isam2, Isam2Params, Isam2Result, Isam2UpdateParams};
pub use marginalization::keys_to_reeliminate;
pub use symbol::{symbol, symbol_letter};
