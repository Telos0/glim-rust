//! CCOLAMD: constrained column approximate minimum degree ordering.
//!
//! Finds an order in which to eliminate the variables of a least-squares problem `min |A x - b|²`,
//! so that the Cholesky factor of `AᵀA` stays sparse. Rows of `A` are factors, columns are
//! variables. Only the sparsity pattern matters.
//!
//! Ported from CCOLAMD 2.9 (`ccolamd.c`, as bundled with GTSAM 4.3a0), Copyright (C) 2005-2016,
//! Univ. of Florida. Authors: Timothy A. Davis, Sivasankaran Rajamanickam, and Stefan Larimore.
//! Closely based on COLAMD by Davis, Stefan Larimore, in collaboration with Esmond Ng, and John
//! Gilbert. <http://www.suitesparse.com>. BSD 3-clause license, see `LICENSE-CCOLAMD`.
//!
//! # The algorithm
//!
//! Eliminating a variable connects all variables it shares a factor with: its rows are replaced by
//! one new row, their union (the *pivot row*). The greedy rule is to always eliminate the variable
//! that creates the smallest new row. Four ideas make that fast:
//!
//! - **Approximate degree**: the exact size of a union is expensive, so a column is scored with an
//!   upper bound, the sum of the sizes of its rows.
//! - **Supercolumns**: columns with the same rows stay the same forever. They are merged and
//!   eliminated together.
//! - **Mass elimination**: a column whose only row is the new pivot row causes no more fill-in, so
//!   it is eliminated right away.
//! - **Aggressive absorption**: a row that is a subset of the pivot row carries no information
//!   about the pattern, so it is dropped.
//!
//! The columns eliminated in one step form a *front*. The fronts form a tree, which is traversed in
//! postorder at the end.
//!
//! The C code packs everything into one integer array with linked lists and a garbage collector.
//! That does not influence the result, so plain vectors are used here. The settings are the ones of
//! GTSAM: only completely dense rows and columns are ignored, absorption is aggressive, and the
//! order is meant for Cholesky, not LU.

mod degree_lists;

use std::collections::HashMap;
use std::mem;

use degree_lists::DegreeLists;

struct Column {
    /// Live rows of this column.
    rows: Vec<usize>,
    /// The original columns that this supercolumn stands for, itself first.
    members: Vec<usize>,
    /// False once ordered, merged into another column, or ignored.
    alive: bool,
    /// Approximate external degree: how many other columns the elimination would connect.
    score: usize,
    /// The last front whose pivot row contains this column.
    in_pivot_row_of: Option<usize>,
}

impl Column {
    /// Number of original columns.
    fn thickness(&self) -> usize {
        self.members.len()
    }
}

struct Row {
    /// Includes columns that died after the row was created.
    columns: Vec<usize>,
    alive: bool,
    /// Number of original columns that are still alive.
    degree: usize,
    /// Number of original rows that this row stands for.
    thickness: usize,
    /// The front that created this row, or `None` for an original row.
    front: Option<usize>,
    /// `|row \ pivot row|`, valid while processing the front `difference_of`.
    difference: usize,
    difference_of: Option<usize>,
}

/// The columns that are eliminated in one step.
struct Front {
    /// Supercolumns, in elimination order.
    columns: Vec<usize>,
    /// The front that uses the row produced by this one.
    parent: Option<usize>,
    /// Size of the dense matrix that this step has to factorize.
    size: usize,
}

/// Computes the elimination order. GTSAM: `ccolamd()` with the settings of
/// `Ordering::ColamdConstrained`.
///
/// `columns[c]` lists the rows of column `c`, in any order. `groups[c]` is the constraint group of
/// column `c`: all columns of group 0 are ordered first, then those of group 1, and so on. Returns
/// the columns in elimination order.
///
/// # Panics
/// If a row index is not below `n_rows`, a group is larger than the number of columns, or `groups`
/// and `columns` differ in length.
pub fn ccolamd(n_rows: usize, columns: Vec<Vec<usize>>, groups: &[usize]) -> Vec<usize> {
    let n_cols = columns.len();
    assert_eq!(groups.len(), n_cols, "one group per column");
    assert!(groups.iter().all(|&g| g <= n_cols), "group out of range");
    let n_groups = groups.iter().max().map_or(0, |max| max + 1);

    let (mut rows, mut columns) = build(n_rows, columns);
    let ignored = init_scores(&mut rows, &mut columns, groups, n_groups);
    let fronts = find_fronts(&mut rows, &mut columns, groups, &ignored);

    let mut ordered = vec![Vec::new(); n_groups];
    for front in postorder(&fronts, groups) {
        for &c in &fronts[front].columns {
            ordered[groups[c]].extend(&columns[c].members);
        }
    }
    ordered
        .into_iter()
        .zip(ignored)
        .flat_map(|(ordered, ignored)| ordered.into_iter().chain(ignored))
        .collect()
}

/// Row and column form of the matrix. C: `init_rows_cols`.
fn build(n_rows: usize, columns: Vec<Vec<usize>>) -> (Vec<Row>, Vec<Column>) {
    let mut rows: Vec<Row> = (0..n_rows)
        .map(|_| Row {
            columns: Vec::new(),
            alive: true,
            degree: 0,
            thickness: 1,
            front: None,
            difference: 0,
            difference_of: None,
        })
        .collect();
    let columns = columns
        .into_iter()
        .enumerate()
        .map(|(c, mut column)| {
            column.sort_unstable();
            column.dedup();
            for &r in &column {
                rows[r].columns.push(c);
                rows[r].degree += 1;
            }
            Column {
                rows: column,
                members: vec![c],
                alive: true,
                score: 0,
                in_pivot_row_of: None,
            }
        })
        .collect();
    (rows, columns)
}

/// Kills empty and dense rows and columns and scores the others. Returns the killed columns of each
/// group, which go to the end of the group. C: `init_scoring`.
///
/// A row that contains all columns says nothing about the order, and a column that is in all rows
/// has to come last anyway.
fn init_scores(
    rows: &mut [Row],
    columns: &mut [Column],
    groups: &[usize],
    n_groups: usize,
) -> Vec<Vec<usize>> {
    let (n_rows, n_cols) = (rows.len(), columns.len());
    // Filled from the back to the front: empty columns end up last.
    let mut ignored = vec![Vec::new(); n_groups];

    for c in (0..n_cols).rev() {
        if columns[c].rows.is_empty() {
            columns[c].alive = false;
            ignored[groups[c]].push(c);
        }
    }
    for c in (0..n_cols).rev() {
        if columns[c].alive && columns[c].rows.len() == n_rows {
            for &r in &columns[c].rows {
                rows[r].degree -= 1;
            }
            columns[c].alive = false;
            ignored[groups[c]].push(c);
        }
    }
    for row in rows.iter_mut() {
        row.alive = row.degree > 0 && row.degree < n_cols;
    }
    for c in (0..n_cols).rev() {
        let column = &mut columns[c];
        if !column.alive {
            continue;
        }
        column.rows.retain(|&r| rows[r].alive);
        if column.rows.is_empty() {
            column.alive = false;
            ignored[groups[c]].push(c);
        }
        let degree_sum: usize = column.rows.iter().map(|&r| rows[r].degree - 1).sum();
        column.score = degree_sum.min(n_cols);
    }

    for group in &mut ignored {
        group.reverse();
    }
    ignored
}

/// The state of the elimination. C: the local variables of `find_ordering`.
struct Elimination<'a> {
    rows: &'a mut [Row],
    columns: &'a mut [Column],
    groups: &'a [usize],
    /// The live columns of the current group, by score.
    lists: DegreeLists,
    /// Number of original columns that already have their place.
    n_placed: usize,
    fronts: Vec<Front>,
}

/// Eliminates all live columns, group by group. C: `find_ordering`.
fn find_fronts(
    rows: &mut [Row],
    columns: &mut [Column],
    groups: &[usize],
    ignored: &[Vec<usize>],
) -> Vec<Front> {
    let n_cols = columns.len();
    let mut columns_of_group = vec![Vec::new(); ignored.len()];
    for (c, &group) in groups.iter().enumerate() {
        columns_of_group[group].push(c);
    }

    let mut state = Elimination {
        rows,
        columns,
        groups,
        lists: DegreeLists::new(n_cols),
        n_placed: 0,
        fronts: Vec::new(),
    };
    for (columns, ignored) in columns_of_group.iter().zip(ignored) {
        // The list hands out the last insertion first, so ties go to the smallest index. Some
        // columns may already be merged into others.
        for &c in columns.iter().rev() {
            if state.columns[c].alive {
                state.lists.insert(c, state.columns[c].score);
            }
        }
        while let Some(pivot) = state.lists.pop_min() {
            state.eliminate(pivot);
        }
        state.n_placed += ignored.len();
    }
    state.fronts
}

impl Elimination<'_> {
    /// Eliminates a supercolumn, and the columns that come for free, as a new front.
    fn eliminate(&mut self, pivot: usize) {
        let n_cols = self.columns.len();
        let group = self.groups[pivot];
        let front = self.fronts.len();
        let mut n_pivots = self.columns[pivot].thickness();
        self.columns[pivot].alive = false;
        self.n_placed += n_pivots;

        // Merge the rows of the pivot column into the pivot row.
        let merged_rows = mem::take(&mut self.columns[pivot].rows);
        let mut pivot_row = Vec::new();
        let mut pivot_row_degree = 0;
        let mut n_front_rows = 0;
        for &r in &merged_rows {
            n_front_rows += self.absorb_row(r);
            for c in mem::take(&mut self.rows[r].columns) {
                let column = &mut self.columns[c];
                if column.alive && column.in_pivot_row_of != Some(front) {
                    column.in_pivot_row_of = Some(front);
                    pivot_row_degree += column.thickness();
                    pivot_row.push(c);
                }
            }
        }

        // |row \ pivot row| of every row that touches the pivot row: start with the degree and
        // subtract the columns they have in common, one at a time.
        for &c in &pivot_row {
            if self.groups[c] == group {
                self.lists.remove(c, self.columns[c].score);
            }
            for i in 0..self.columns[c].rows.len() {
                let r = self.columns[c].rows[i];
                let row = &mut self.rows[r];
                if !row.alive {
                    continue;
                }
                if row.difference_of != Some(front) {
                    row.difference_of = Some(front);
                    row.difference = row.degree;
                }
                row.difference -= self.columns[c].thickness();
                if row.difference == 0 {
                    // Aggressive absorption: the row is a subset of the pivot row.
                    n_front_rows += self.absorb_row(r);
                }
            }
        }

        // First part of the new scores: Σ |row \ pivot row|.
        let mut eliminated = Vec::new();
        for &c in &pivot_row {
            let column = &mut self.columns[c];
            column.rows.retain(|&r| self.rows[r].alive);
            if column.rows.is_empty() && self.groups[c] == group {
                // Mass elimination: only the pivot row is left in this column.
                column.alive = false;
                pivot_row_degree -= column.thickness();
                n_pivots += column.thickness();
                self.n_placed += column.thickness();
                eliminated.push(c);
            } else {
                let sum: usize = column.rows.iter().map(|&r| self.rows[r].difference).sum();
                column.score = sum.min(n_cols);
            }
        }

        merge_identical_columns(&pivot_row, self.columns, self.groups);
        pivot_row.retain(|&c| self.columns[c].alive);

        // Second part of the new scores: the pivot row itself, without the column.
        let new_row = merged_rows[0];
        for &c in &pivot_row {
            let column = &mut self.columns[c];
            column.rows.push(new_row);
            let max_score = n_cols - self.n_placed - column.thickness();
            column.score = (column.score + pivot_row_degree - column.thickness()).min(max_score);
            if self.groups[c] == group {
                self.lists.insert(c, column.score);
            }
        }
        if !pivot_row.is_empty() {
            // The pivot row takes the place of one of the merged rows.
            self.rows[new_row] = Row {
                columns: pivot_row,
                alive: true,
                degree: pivot_row_degree,
                thickness: n_front_rows.saturating_sub(n_pivots),
                front: Some(front),
                difference: 0,
                difference_of: None,
            };
        }

        // C prepends each column to a linked list, the pivot last. This only affects the order
        // inside of the front.
        eliminated.push(pivot);
        eliminated.reverse();
        self.fronts.push(Front {
            columns: eliminated,
            parent: None,
            size: n_front_rows * (n_pivots + pivot_row_degree),
        });
    }

    /// Kills a row that becomes part of the front under construction. Returns the number of
    /// original rows in it.
    fn absorb_row(&mut self, r: usize) -> usize {
        let front = self.fronts.len();
        let row = &mut self.rows[r];
        debug_assert!(row.alive, "live columns only contain live rows");
        row.alive = false;
        if let Some(child) = row.front {
            self.fronts[child].parent = Some(front);
        }
        row.thickness
    }
}

/// Merges columns of the pivot row that have the same rows. C: `detect_super_cols`.
///
/// Only columns with the same hash, the sum of the row indices, are compared. Of a set of identical
/// columns, the last one absorbs the others, starting with its neighbor.
fn merge_identical_columns(pivot_row: &[usize], columns: &mut [Column], groups: &[usize]) {
    let mut buckets: HashMap<usize, Vec<usize>> = HashMap::new();
    for &c in pivot_row.iter().rev() {
        if !columns[c].alive {
            continue;
        }
        let bucket = buckets.entry(columns[c].rows.iter().sum()).or_default();
        let identical = bucket
            .iter()
            .find(|&&other| groups[other] == groups[c] && columns[other].rows == columns[c].rows);
        match identical {
            Some(&other) => {
                columns[c].alive = false;
                let members = mem::take(&mut columns[c].members);
                columns[other].members.extend(members);
            }
            None => bucket.push(c),
        }
    }
}

/// Orders the fronts so that children come before their parent, and the child with the largest
/// matrix in its subtree right before it. C: `ccolamd_fsize`, `ccolamd_postorder`,
/// `ccolamd_post_tree`.
///
/// Fronts of different groups are not connected, because the order of the groups is fixed.
fn postorder(fronts: &[Front], groups: &[usize]) -> Vec<usize> {
    let group = |front: usize| groups[fronts[front].columns[0]];

    // A parent is always created after its children.
    let mut subtree_size: Vec<usize> = fronts.iter().map(|f| f.size).collect();
    let mut children = vec![Vec::new(); fronts.len()];
    let mut roots = Vec::new();
    for (i, front) in fronts.iter().enumerate() {
        if let Some(parent) = front.parent {
            subtree_size[parent] = subtree_size[parent].max(subtree_size[i]);
        }
        match front.parent {
            Some(parent) if group(parent) == group(i) => children[parent].push(i),
            _ => roots.push(i),
        }
    }
    for children in &mut children {
        // max_by_key returns the last maximum, like the C code.
        let largest = (0..children.len()).max_by_key(|&i| subtree_size[children[i]]);
        if let Some(i) = largest {
            let child = children.remove(i);
            children.push(child);
        }
    }

    // Visiting each node before its children, last child first, is the postorder backwards.
    let mut order = Vec::with_capacity(fronts.len());
    let mut stack = roots;
    while let Some(i) = stack.pop() {
        order.push(i);
        stack.append(&mut children[i]);
    }
    order.reverse();
    order
}
