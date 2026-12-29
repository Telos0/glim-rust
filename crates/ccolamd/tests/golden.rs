//! Compares the orderings in `golden/data/graph/ordering`, computed by GTSAM, with this crate.

use glim_ccolamd::ccolamd;
use glim_golden::load_i64;

fn load(name: &str) -> Vec<usize> {
    let array = load_i64(&format!("graph/ordering/{name}.npy"));
    array.data.iter().map(|&v| v as usize).collect()
}

/// 60 graphs with 3 to 488 variables. The variables are numbered from 0, so keys and columns are
/// the same.
#[test]
fn same_permutation_as_gtsam() {
    let factor_offsets = load("graph_factor_offsets");
    let key_offsets = load("factor_key_offsets");
    let keys = load("keys");
    let variable_offsets = load("graph_variable_offsets");
    let groups = load("groups");
    let colamd = load("colamd");
    let constrained = load("colamd_constrained");

    assert_eq!(variable_offsets.len(), 61);
    for (factors, variables) in factor_offsets.windows(2).zip(variable_offsets.windows(2)) {
        let variables = variables[0]..variables[1];
        let n_rows = factors[1] - factors[0];
        let mut columns = vec![Vec::new(); variables.len()];
        for row in 0..n_rows {
            let factor = factors[0] + row;
            for &key in &keys[key_offsets[factor]..key_offsets[factor + 1]] {
                columns[key].push(row);
            }
        }

        assert_eq!(
            ccolamd(n_rows, columns.clone(), &vec![0; variables.len()]),
            colamd[variables.clone()]
        );
        assert_eq!(
            ccolamd(n_rows, columns, &groups[variables.clone()]),
            constrained[variables]
        );
    }
}
