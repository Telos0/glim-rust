//! Factors that are computed together, such as the ones on a GPU.

use std::sync::{Arc, Mutex};

use glim_graph::factors::LinearDamping;
use glim_graph::{Factor, FactorGraph, GaussianFactor, Key, Pending, Values, linearize};
use glim_lie::Pose3;

/// Writes down when it is started and when somebody waits for its result.
#[derive(Clone)]
struct Recorder {
    keys: [Key; 1],
    log: Arc<Mutex<Vec<(&'static str, Key)>>>,
}

impl Recorder {
    fn record(&self, event: &'static str) {
        self.log.lock().unwrap().push((event, self.keys[0]));
    }
}

impl Factor for Recorder {
    fn keys(&self) -> &[Key] {
        &self.keys
    }

    fn error(&self, values: &Values) -> f64 {
        self.start_error(values)()
    }

    fn linearize(&mut self, values: &Values) -> GaussianFactor {
        self.start_linearize(values)()
    }

    fn start_error<'a>(&'a self, _: &Values) -> Pending<'a, f64> {
        self.record("start");
        Box::new(|| {
            self.record("finish");
            self.keys[0] as f64
        })
    }

    fn start_linearize<'a>(&'a mut self, values: &Values) -> Pending<'a, GaussianFactor> {
        self.record("start");
        let linear = LinearDamping::isotropic(self.keys[0], 6, 1.0).linearize(values);
        Box::new(|| {
            self.record("finish");
            linear
        })
    }
}

/// Takes long, and costs its key.
#[derive(Clone)]
struct Expensive([Key; 1]);

impl Factor for Expensive {
    fn keys(&self) -> &[Key] {
        &self.0
    }

    fn is_expensive(&self) -> bool {
        true
    }

    fn error(&self, _: &Values) -> f64 {
        // The first one is the last one to finish.
        std::thread::sleep(std::time::Duration::from_millis(10 * (4 - self.0[0])));
        self.0[0] as f64
    }

    fn linearize(&mut self, values: &Values) -> GaussianFactor {
        self.error(values);
        LinearDamping::isotropic(self.0[0], 6, 1.0).linearize(values)
    }
}

/// Every factor is started before the first result is requested, and the results are in order.
#[test]
fn all_factors_start_before_the_first_one_finishes() {
    let log = Arc::new(Mutex::new(Vec::new()));
    let mut graph = FactorGraph::new();
    let mut values = Values::new();
    for key in 1..4 {
        values.insert(key, Pose3::identity());
        let log = log.clone();
        graph.add(Recorder { keys: [key], log });
        // Two that know nothing about batches. The first one goes to another thread.
        graph.add(Expensive([key]));
        graph.add(LinearDamping::isotropic(key, 6, 1.0));
    }
    let expected: Vec<_> = (1..4)
        .map(|key| ("start", key))
        .chain((1..4).map(|key| ("finish", key)))
        .collect();

    assert_eq!(graph.error(&values), 12.0);
    assert_eq!(std::mem::take(&mut *log.lock().unwrap()), expected);

    let linear = graph.linearize(&values);
    assert_eq!(std::mem::take(&mut *log.lock().unwrap()), expected);
    let keys: Vec<_> = linear.factors.iter().map(|f| f.keys()[0]).collect();
    assert_eq!(keys, [1, 1, 1, 2, 2, 2, 3, 3, 3]);

    let mut factors = graph.into_factors();
    let factors = factors.iter_mut().map(|factor| &mut **factor as _);
    assert_eq!(linearize(factors.collect(), &values).len(), 9);
    assert_eq!(*log.lock().unwrap(), expected);
}
