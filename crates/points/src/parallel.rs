//! Parallel sums that do not depend on the number of threads.

use std::ops::{AddAssign, Range};

use rayon::prelude::*;

/// Indices per task: large enough to hide the scheduling cost, small enough to balance the load.
const CHUNK_SIZE: usize = 512;

/// Returns `f(0..512) + f(512..1024) + ...` over `0..n`.
///
/// Floating-point addition is not associative, so the result depends on how the terms are grouped.
/// C++ (`scan_matching_reduce_omp`) keeps one partial sum per thread and lets the scheduler hand out
/// the points, so its last digits change from run to run. Here the grouping is fixed: the chunk
/// boundaries depend only on `n`, and the partial sums are added in chunk order.
pub fn sum_chunks<T>(n: usize, f: impl Fn(Range<usize>) -> T + Sync) -> T
where
    T: Default + AddAssign + Send,
{
    let partial_sums: Vec<T> = (0..n.div_ceil(CHUNK_SIZE))
        .into_par_iter()
        .map(|chunk| f(chunk * CHUNK_SIZE..n.min((chunk + 1) * CHUNK_SIZE)))
        .collect();

    let mut sum = T::default();
    for partial in partial_sums {
        sum += partial;
    }
    sum
}
