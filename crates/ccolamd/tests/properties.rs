//! Checks the orderings without the C++ data.

use glim_ccolamd::ccolamd;

/// A star: variable 0 shares a factor with each of the others. Eliminating it first would connect
/// all of them.
fn star(n: usize) -> (usize, Vec<Vec<usize>>) {
    let mut columns = vec![(0..n - 1).collect::<Vec<_>>()];
    columns.extend((0..n - 1).map(|row| vec![row]));
    // A factor that is not connected to anything, so that column 0 is not completely dense.
    columns.push(vec![n - 1]);
    (n, columns)
}

/// Number of nonzero blocks in the Cholesky factor, found by simulating the elimination.
fn fill(n_rows: usize, columns: &[Vec<usize>], order: &[usize]) -> usize {
    let mut rows = vec![std::collections::BTreeSet::new(); n_rows];
    for (c, column) in columns.iter().enumerate() {
        for &r in column {
            rows[r].insert(c);
        }
    }
    let mut nonzeros = 0;
    for c in order {
        let (with, mut without): (Vec<_>, Vec<_>) =
            rows.into_iter().partition(|row| row.contains(c));
        let mut union: std::collections::BTreeSet<usize> = with.into_iter().flatten().collect();
        nonzeros += union.len();
        union.remove(c);
        without.push(union);
        rows = without;
    }
    nonzeros
}

#[test]
fn star_has_no_fill_in() {
    let (n_rows, columns) = star(20);
    let order = ccolamd(n_rows, columns.clone(), &[0; 21]);
    // One diagonal block per variable and one block per edge.
    assert_eq!(fill(n_rows, &columns, &order), 21 + 19);
    let natural: Vec<usize> = (0..21).collect();
    assert!(fill(n_rows, &columns, &natural) > 200);
}

#[test]
fn groups_are_ordered_one_after_the_other() {
    let (n_rows, columns) = star(20);
    // The worst choice, the center first, is enforced. Group 1 stays empty.
    let mut groups = vec![2; 21];
    groups[0] = 0;
    let order = ccolamd(n_rows, columns, &groups);
    assert_eq!(order[0], 0);
    let mut sorted = order;
    sorted.sort_unstable();
    assert!(sorted.into_iter().eq(0..21));
}

#[test]
fn row_order_and_duplicates_do_not_matter() {
    let columns = vec![vec![0, 1], vec![1, 2], vec![2, 3], vec![0, 3], vec![3, 4]];
    let mut jumbled = columns.clone();
    for column in &mut jumbled {
        column.reverse();
        column.push(column[0]);
    }
    assert_eq!(ccolamd(5, columns, &[0; 5]), ccolamd(5, jumbled, &[0; 5]));
}

#[test]
fn degenerate_inputs() {
    assert!(ccolamd(0, vec![], &[]).is_empty());
    assert_eq!(ccolamd(1, vec![vec![0]], &[0]), [0]);
    // Only empty and completely dense columns: natural order, empty ones last.
    assert_eq!(
        ccolamd(1, vec![vec![], vec![0], vec![0]], &[0; 3]),
        [1, 2, 0]
    );
}
