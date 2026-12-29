//! Random choice and sorting: everything that decides which points are picked.
//!
//! The results depend on the seed only, not on the number of threads or the platform. C++ picks other
//! points, because the C++ standard leaves the algorithms open. The feature `libstdcxx` replaces this
//! module by one that picks the same points as C++, see `lib.rs`.

use std::cmp::Ordering;

use rayon::prelude::*;

/// Random numbers from a seed: SplitMix64 (Steele, Lea, Flood: "Fast splittable pseudorandom number
/// generators", 2014).
///
/// The state counts in steps of an odd constant, so it takes all 2^64 values before it repeats. The output
/// is the state with its bits mixed.
#[derive(Clone, Default)]
pub struct Rng {
    state: u64,
}

impl Rng {
    pub fn new(seed: u32) -> Self {
        Self { state: seed.into() }
    }

    fn next_u64(&mut self) -> u64 {
        // 2^64 divided by the golden ratio
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    pub fn next_u32(&mut self) -> u32 {
        (self.next_u64() >> 32) as u32
    }

    /// A number from 0 to `n - 1`, all with the same probability (Lemire: "Fast random integer generation in
    /// an interval", 2019).
    pub fn below(&mut self, n: usize) -> usize {
        let n = n as u64;
        loop {
            // A random number divided by 2^64 is in [0, 1). Times n, its integer part is the result.
            let product = u128::from(self.next_u64()) * u128::from(n);
            let fraction = product as u64;
            // 2^64 is not a multiple of n, so some results would come up once more than others. That is over
            // if the 2^64 % n smallest fractions are left out. The first condition avoids the slow division.
            if fraction >= n || fraction >= n.wrapping_neg() % n {
                return (product >> 64) as usize;
            }
        }
    }
}

/// Picks `n` items at random and keeps their order. All of them if there are fewer.
///
/// Selection sampling (Knuth, "The Art of Computer Programming", volume 2, 3.4.2, algorithm S): an item is
/// taken with the probability (still wanted) / (still left).
pub fn sample(items: &[usize], n: usize, rng: &mut Rng) -> Vec<usize> {
    let mut wanted = n.min(items.len());
    let mut sampled = Vec::with_capacity(wanted);
    for (i, &item) in items.iter().enumerate() {
        if rng.below(items.len() - i) < wanted {
            sampled.push(item);
            wanted -= 1;
        }
    }
    sampled
}

/// Brings the items into a random order (Fisher-Yates): every place, from the last to the first, gets one of
/// the items that are not placed yet.
pub fn shuffle<T>(items: &mut [T], rng: &mut Rng) {
    for i in (1..items.len()).rev() {
        items.swap(i, rng.below(i + 1));
    }
}

/// Items that compare equal keep their order.
pub fn sort<T: Copy>(items: &mut [T], compare: impl Fn(&T, &T) -> Ordering) {
    items.sort_by(compare);
}

/// Like [`sort`], with all threads.
pub fn par_sort<T: Copy + Send>(items: &mut [T], compare: impl Fn(&T, &T) -> Ordering + Sync) {
    items.par_sort_by(compare);
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Checks that all places were hit about equally often, with the chi-squared statistic of `counts`.
    ///
    /// For k degrees of freedom, chance exceeds k + 2 sqrt(k t) + 2 t with a probability of at most exp(-t)
    /// (Laurent and Massart, 2000). With t = 10 that is 1 of 22000.
    fn check_uniform(counts: &[u32], name: &str) {
        let expected = f64::from(counts.iter().sum::<u32>()) / counts.len() as f64;
        let squares = counts
            .iter()
            .map(|&c| (f64::from(c) - expected).powi(2) / expected);
        let chi_squared: f64 = squares.sum();
        let (k, t) = ((counts.len() - 1) as f64, 10.0);
        let limit = k + 2.0 * (k * t).sqrt() + 2.0 * t;
        println!("{name}: chi squared {chi_squared:.1}, expected {k}, limit {limit:.1}");
        assert!(chi_squared < limit, "{name}");
    }

    #[test]
    fn numbers_are_uniform() {
        let mut rng = Rng::default();
        for n in [2, 3, 10, 1000] {
            let mut counts = vec![0; n];
            (0..n * 10_000).for_each(|_| counts[rng.below(n)] += 1);
            check_uniform(&counts, &format!("below({n})"));
        }
        assert_eq!(rng.below(1), 0);
    }

    /// With n = 3 * 2^62 and nothing left out, multiples of 3 come up twice as often as the others.
    #[test]
    fn large_ranges_are_unbiased() {
        let mut rng = Rng::default();
        let mut counts = [0; 3];
        (0..30_000).for_each(|_| counts[rng.below(3 << 62) % 3] += 1);
        check_uniform(&counts, "below(3 * 2^62)");
    }

    /// Not only every item, but every pair of items has the same chance.
    #[test]
    fn samples_are_uniform() {
        let mut rng = Rng::default();
        let items: Vec<usize> = (0..10).collect();
        let (mut single, mut pairs) = (vec![0; 10], vec![0; 45]);
        for _ in 0..450_000 {
            let picked = sample(&items, 2, &mut rng);
            let [i, j] = picked[..] else {
                panic!("two items")
            };
            single[i] += 1;
            single[j] += 1;
            pairs[j * (j - 1) / 2 + i] += 1;
        }
        check_uniform(&single, "items");
        check_uniform(&pairs, "pairs");
    }

    #[test]
    fn samples_keep_the_order() {
        let mut rng = Rng::default();
        // Descending, so that sorting would be noticed
        let items: Vec<usize> = (0..100).rev().collect();
        for n in 0..=100 {
            let sampled = sample(&items, n, &mut rng);
            assert_eq!(sampled.len(), n);
            assert!(sampled.windows(2).all(|w| w[0] > w[1]));
        }
        assert_eq!(sample(&items, 100, &mut rng), items);
        assert_eq!(sample(&items, 101, &mut rng), items);
        assert_eq!(sample(&[], 1, &mut rng), []);
    }

    #[test]
    fn all_permutations_are_equally_likely() {
        let mut rng = Rng::default();
        let mut counts = std::collections::BTreeMap::new();
        for _ in 0..240_000 {
            let mut items = [0, 1, 2, 3];
            shuffle(&mut items, &mut rng);
            *counts.entry(items).or_insert(0) += 1;
        }
        assert_eq!(counts.len(), 24);
        assert!(counts.keys().all(|items| {
            let mut sorted = *items;
            sorted.sort_unstable();
            sorted == [0, 1, 2, 3]
        }));
        let counts: Vec<u32> = counts.into_values().collect();
        check_uniform(&counts, "permutations");

        shuffle::<usize>(&mut [], &mut rng);
    }

    #[test]
    fn sorting_keeps_the_order_of_ties_for_any_number_of_threads() {
        let mut rng = Rng::default();
        // Enough for several threads, with about 200 ties for each key
        let items: Vec<(usize, usize)> = (0..20_000).map(|i| (rng.below(100), i)).collect();
        let mut expected = items.clone();
        expected.sort_unstable();

        let mut sorted = items.clone();
        sort(&mut sorted, |a, b| a.0.cmp(&b.0));
        assert_eq!(sorted, expected);
        for num_threads in 1..=8 {
            let pool = rayon::ThreadPoolBuilder::new().num_threads(num_threads);
            let mut sorted = items.clone();
            let run = || par_sort(&mut sorted, |a, b| a.0.cmp(&b.0));
            pool.build().unwrap().install(run);
            assert_eq!(sorted, expected, "{num_threads} threads");
        }
    }

    /// A change of these numbers changes every map.
    #[test]
    fn fixed_values() {
        // The first numbers of SplitMix64 for this seed, also given for other implementations of it
        let mut rng = Rng::new(1234567);
        assert_eq!(rng.next_u64(), 6457827717110365317);
        assert_eq!(rng.next_u64(), 3203168211198807973);
        assert_eq!(rng.next_u32(), (9817491932198370423_u64 >> 32) as u32);

        // The others were computed with Python.
        let mut rng = Rng::new(1);
        let numbers = [(); 8].map(|()| rng.below(100));
        assert_eq!(numbers, [56, 74, 97, 44, 44, 76, 87, 52]);

        let items: Vec<usize> = (0..20).collect();
        assert_eq!(sample(&items, 5, &mut Rng::new(1)), [8, 12, 14, 15, 19]);

        let mut items: Vec<usize> = (0..10).collect();
        shuffle(&mut items, &mut Rng::new(1));
        assert_eq!(items, [9, 0, 1, 4, 8, 2, 3, 7, 6, 5]);
    }
}
