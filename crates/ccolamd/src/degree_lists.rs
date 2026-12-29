/// A priority queue of columns with small integer scores: one linked list per score.
///
/// Of the columns with the smallest score, the one inserted last comes out first. This tie-breaking
/// decides most of the final order. A column can be removed in constant time, which is why the
/// lists are doubly linked.
pub struct DegreeLists {
    /// First column of each score.
    head: Vec<Option<usize>>,
    next: Vec<Option<usize>>,
    prev: Vec<Option<usize>>,
    /// All scores below this one are empty.
    min_score: usize,
}

impl DegreeLists {
    /// For columns and scores in `0..=n`.
    pub fn new(n: usize) -> Self {
        Self {
            head: vec![None; n + 1],
            next: vec![None; n + 1],
            prev: vec![None; n + 1],
            min_score: 0,
        }
    }

    pub fn insert(&mut self, column: usize, score: usize) {
        let next = self.head[score].replace(column);
        if let Some(next) = next {
            self.prev[next] = Some(column);
        }
        self.next[column] = next;
        self.prev[column] = None;
        self.min_score = self.min_score.min(score);
    }

    /// `score` has to be the one that `column` was inserted with.
    pub fn remove(&mut self, column: usize, score: usize) {
        let (prev, next) = (self.prev[column], self.next[column]);
        match prev {
            Some(prev) => self.next[prev] = next,
            None => self.head[score] = next,
        }
        if let Some(next) = next {
            self.prev[next] = prev;
        }
    }

    pub fn pop_min(&mut self) -> Option<usize> {
        let offset = self.head[self.min_score..]
            .iter()
            .position(Option::is_some)?;
        self.min_score += offset;
        let column = self.head[self.min_score]?;
        self.remove(column, self.min_score);
        Some(column)
    }
}
