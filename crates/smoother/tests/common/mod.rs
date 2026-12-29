// Each test file uses a different part of this module.
#![allow(dead_code)]

use std::collections::BTreeSet;

use glim_golden::{load_f64, load_i64, load_matrices};
use glim_graph::{Key, Values, Variable, VectorValues};
use glim_lie::Pose3;
use glim_smoother::BayesTree;

pub fn load_poses(name: &str) -> Vec<Pose3> {
    let matrices = load_matrices::<4, 4>(name);
    matrices.iter().map(Pose3::from_matrix).collect()
}

/// Checks the errors of one quantity as they come, so that the first deviation is reported. Run the
/// tests with `--nocapture` to see the worst error and where it happened.
pub struct Checker {
    name: String,
    tolerance: f64,
    worst: (f64, usize),
}

impl Checker {
    pub fn new(name: &str, tolerance: f64) -> Self {
        Self {
            name: name.to_string(),
            tolerance,
            worst: (0.0, 0),
        }
    }

    /// Compares absolute values.
    pub fn check(&mut self, update: usize, key: Key, actual: &[f64], expected: &[f64]) {
        assert_eq!(actual.len(), expected.len(), "{}: dimension", self.name);
        for (a, e) in actual.iter().zip(expected) {
            self.check_error(update, key, (a - e).abs());
        }
    }

    pub fn check_error(&mut self, update: usize, key: Key, error: f64) {
        // `error > tolerance` would let NaN through.
        assert!(
            error <= self.tolerance,
            "{}: update {update}, variable {key:#x}: error {error:e}",
            self.name
        );
        if error > self.worst.0 {
            self.worst = (error, update);
        }
    }
}

impl Drop for Checker {
    fn drop(&mut self) {
        let (error, update) = self.worst;
        println!("{:<36} worst {error:.1e} at update {update}", self.name);
    }
}

/// The numbers in the order in which C++ writes them.
pub fn to_numbers(value: &Variable) -> Vec<f64> {
    match value {
        // Matrices are stored by rows.
        Variable::Pose3(pose) => pose.to_matrix().transpose().as_slice().to_vec(),
        Variable::Vector3(v) => v.as_slice().to_vec(),
        Variable::Bias(bias) => bias.as_slice().to_vec(),
    }
}

/// The state of a C++ smoother after each update.
pub struct Log {
    keys: Entries<i64>,
    theta: Entries<f64>,
    estimate: Entries<f64>,
    delta: Entries<f64>,
    stats: Vec<Vec<usize>>,
    prefix: String,
    checkers: [Checker; 3],
}

/// Lists of different length, one per update.
struct Entries<T> {
    data: Vec<T>,
    offsets: Vec<i64>,
}

impl<T> Entries<T> {
    fn get(&self, i: usize) -> &[T] {
        &self.data[self.offsets[i] as usize..self.offsets[i + 1] as usize]
    }
}

impl Log {
    /// `tolerances` are those of the linearization points, `δ` and the estimates.
    pub fn load(prefix: &str, tolerances: [f64; 3]) -> Self {
        let floats = |name, offsets| Entries {
            data: load_f64(&format!("{prefix}_{name}.npy")).data,
            offsets: load_i64(&format!("{prefix}_{offsets}_offsets.npy")).data,
        };
        let stats = load_i64(&format!("{prefix}_stats.npy"));
        let row = |row: &[i64]| row.iter().map(|&n| n as usize).collect();
        let name = prefix.trim_start_matches("smoother/");
        let checker = |quantity, i| Checker::new(&format!("{name} {quantity}"), tolerances[i]);
        Self {
            keys: load_entries(prefix, "keys", "key"),
            theta: floats("theta", "value"),
            estimate: floats("estimate", "value"),
            delta: floats("delta", "delta"),
            stats: stats.data.chunks(stats.shape[1]).map(row).collect(),
            prefix: prefix.to_string(),
            checkers: [
                checker("linearization point", 0),
                checker("delta", 1),
                checker("estimate", 2),
            ],
        }
    }

    pub fn len(&self) -> usize {
        self.stats.len()
    }

    pub fn stats(&self, update: usize) -> &[usize] {
        &self.stats[update]
    }

    /// Compares the variables and their values.
    pub fn check_values(
        &mut self,
        update: usize,
        theta: &Values,
        delta: &VectorValues,
        estimate: &Values,
    ) {
        let keys: Vec<Key> = theta.iter().map(|(key, _)| key).collect();
        let expected: Vec<Key> = self.keys.get(update).iter().map(|&k| k as Key).collect();
        assert_eq!(keys, expected, "update {update}: variables");

        let mut expected = [&self.theta, &self.delta, &self.estimate].map(|e| e.get(update));
        for (key, value) in theta.iter() {
            let actual = [
                to_numbers(value),
                delta[&key].as_slice().to_vec(),
                to_numbers(&estimate[key]),
            ];
            for i in 0..3 {
                let (own, rest) = expected[i].split_at(actual[i].len());
                self.checkers[i].check(update, key, &actual[i], own);
                expected[i] = rest;
            }
        }
        assert!(expected.iter().all(|rest| rest.is_empty()));
    }

    /// The cliques after each update, sorted by their first frontal variable.
    pub fn load_cliques(&self) -> impl Fn(usize) -> Vec<(Vec<Key>, Vec<Key>)> + use<> {
        let entries: Entries<i64> = load_entries(&self.prefix, "cliques", "clique");
        move |update| {
            let mut data = entries.get(update).iter().map(|&n| n as Key);
            let mut cliques = Vec::new();
            while let Some(n_frontals) = data.next() {
                let n_parents = data.next().unwrap();
                let mut take = |n| data.by_ref().take(n as usize).collect();
                cliques.push((take(n_frontals), take(n_parents)));
            }
            cliques
        }
    }
}

fn load_entries(prefix: &str, name: &str, offsets: &str) -> Entries<i64> {
    Entries {
        data: load_i64(&format!("{prefix}_{name}.npy")).data,
        offsets: load_i64(&format!("{prefix}_{offsets}_offsets.npy")).data,
    }
}

/// Frontals and parents of each clique, sorted by the first frontal variable.
pub fn cliques(tree: &BayesTree) -> Vec<(Vec<Key>, Vec<Key>)> {
    let ids = tree.top_down().into_iter();
    let mut cliques: Vec<_> = ids
        .map(|id| &tree[id].conditional)
        .map(|c| (c.frontals().to_vec(), c.parents().to_vec()))
        .collect();
    cliques.sort();
    cliques
}

/// Checks everything that makes it a Bayes tree of the given variables.
pub fn check_tree(tree: &BayesTree, variables: &Values) {
    let mut seen = BTreeSet::new();
    for id in tree.top_down() {
        let clique = &tree[id];
        let c = &clique.conditional;

        // Every variable is frontal exactly once, and the index knows where.
        for &key in c.frontals() {
            assert!(seen.insert(key), "{key:#x} is frontal twice");
            assert_eq!(tree.clique_of(key), Some(id));
        }

        // The links go both ways.
        match clique.parent {
            Some(parent) => assert!(tree[parent].children.contains(&id)),
            None => assert!(tree.roots().contains(&id)),
        }

        // The parent variables are all in the clique above. This is the running intersection
        // property: the cliques that contain a variable are connected.
        let parents: BTreeSet<Key> = c.parents().iter().copied().collect();
        if let Some(parent) = clique.parent {
            let above = &tree[parent].conditional;
            let above: BTreeSet<Key> = above
                .frontals()
                .iter()
                .chain(above.parents())
                .copied()
                .collect();
            assert!(parents.is_subset(&above));
            assert!(!parents.is_empty());
        } else {
            assert!(parents.is_empty());
        }

        // The message to the parent is about the parent variables.
        assert_eq!(clique.separator_factor.keys(), c.parents());

        // R is upper triangular with a positive diagonal.
        let r = c.r();
        assert!(r.diagonal().iter().all(|&d| d > 0.0));
        assert_eq!(
            r.lower_triangle(),
            nalgebra::DMatrix::from_diagonal(&r.diagonal())
        );
    }
    let variables: BTreeSet<Key> = variables.iter().map(|(key, _)| key).collect();
    assert_eq!(seen, variables);
}
