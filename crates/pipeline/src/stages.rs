// Derived from glim (async_odometry_estimation.cpp, async_sub_mapping.cpp, async_global_mapping.cpp),
// MIT License. Copyright (c) 2024 koide3

//! What the three threads do with each message, without the threads.

use std::collections::VecDeque;
use std::sync::Arc;

use glim_config::GlobalConfig;
use glim_imu::ImuSample;
use glim_lie::Pose3;
use glim_mapping::SubMap;
use glim_odometry::EstimationFrame;
use glim_preprocess::PreprocessedFrame;

use crate::live::Live;
use crate::modules::{
    GlobalMapping, Odometry, SubMapping, open_global_mapping, open_odometry, open_sub_mapping,
};

/// The input of a stage: the results of the previous one, and all IMU samples.
///
/// GLIM has two queues for each stage, and the sensor callback puts the IMU samples into those of all three.
/// How much IMU data a stage has when it gets a scan then depends on timing. Here every stage passes the IMU
/// samples on, in one queue with its results, so the order is always the same. The IMU data can not come too
/// late, because the results of a stage are older than the samples it has passed on.
pub enum Event<T> {
    Imu(ImuSample),
    Data(T),
}

/// A step of the pipeline that has another one after it.
pub trait Stage: Send + 'static {
    type Input: Send;
    type Output: Send;

    fn insert(&mut self, event: Event<Self::Input>) -> Result<Vec<Event<Self::Output>>, String>;

    /// Returns what is left when there is no more input.
    fn finish(self) -> Result<Vec<Event<Self::Output>>, String>;
}

/// The state of the three stages. GLIM: the `Async...` classes.
pub struct Stages {
    pub odometry: OdometryStage,
    pub sub_mapping: SubMappingStage,
    pub global_mapping: GlobalMappingStage,
}

pub struct OdometryStage {
    odometry: Box<dyn Odometry>,
    /// Scans of which the IMU data is not complete yet.
    waiting: VecDeque<Arc<PreprocessedFrame>>,
    last_imu_time: f64,
    live: Option<Arc<Live>>,
}

pub struct SubMappingStage(Box<dyn SubMapping>);

pub struct GlobalMappingStage {
    mapping: Box<dyn GlobalMapping>,
    live: Option<Arc<Live>>,
}

impl Stages {
    pub fn open(config: &GlobalConfig) -> Result<Self, String> {
        Ok(Self::new(
            open_odometry(config)?,
            open_sub_mapping(config)?,
            open_global_mapping(config)?,
        ))
    }

    pub fn new(
        odometry: Box<dyn Odometry>,
        sub_mapping: Box<dyn SubMapping>,
        global_mapping: Box<dyn GlobalMapping>,
    ) -> Self {
        Self {
            odometry: OdometryStage {
                last_imu_time: if odometry.requires_imu() {
                    f64::NEG_INFINITY
                } else {
                    f64::INFINITY
                },
                odometry,
                waiting: VecDeque::new(),
                live: None,
            },
            sub_mapping: SubMappingStage(sub_mapping),
            global_mapping: GlobalMappingStage {
                mapping: global_mapping,
                live: None,
            },
        }
    }

    /// Lets the stages report their results while they work.
    pub fn connect(&mut self, live: &Arc<Live>) {
        self.odometry.live = Some(live.clone());
        self.global_mapping.live = Some(live.clone());
    }
}

impl OdometryStage {
    /// Processes the scans that end before `time`.
    fn process_until(&mut self, time: f64) -> Result<Vec<Event<EstimationFrame>>, String> {
        let mut events = Vec::new();
        while let Some(scan) = self.waiting.pop_front_if(|scan| scan.scan_end_time <= time) {
            let update = self.odometry.insert_frame(scan)?;
            if let Some(live) = &self.live {
                live.scan_processed(update.as_ref());
            }
            if let Some(update) = update {
                events.extend(update.marginalized.into_iter().map(Event::Data));
            }
        }
        Ok(events)
    }
}

impl Stage for OdometryStage {
    type Input = PreprocessedFrame;
    type Output = EstimationFrame;

    fn insert(
        &mut self,
        event: Event<PreprocessedFrame>,
    ) -> Result<Vec<Event<EstimationFrame>>, String> {
        let mut events = Vec::new();
        match event {
            Event::Imu(sample) => {
                self.odometry.insert_imu(sample);
                self.last_imu_time = self.last_imu_time.max(sample.stamp);
                events.push(Event::Imu(sample));
            }
            Event::Data(scan) => {
                self.waiting.push_back(Arc::new(scan));
                // GLIM waits forever.
                if self.last_imu_time == f64::NEG_INFINITY && self.waiting.len() == 100 {
                    return Err("there is no IMU data for the first 100 scans".into());
                }
            }
        }
        events.extend(self.process_until(self.last_imu_time)?);
        Ok(events)
    }

    fn finish(mut self) -> Result<Vec<Event<EstimationFrame>>, String> {
        let mut events = self.process_until(f64::INFINITY)?;
        let remaining = self.odometry.into_remaining_frames();
        events.extend(remaining.into_iter().map(Event::Data));
        Ok(events)
    }
}

impl Stage for SubMappingStage {
    type Input = EstimationFrame;
    type Output = SubMap;

    fn insert(&mut self, event: Event<EstimationFrame>) -> Result<Vec<Event<SubMap>>, String> {
        Ok(match event {
            Event::Imu(sample) => {
                self.0.insert_imu(sample);
                vec![Event::Imu(sample)]
            }
            Event::Data(frame) => {
                let submap = self.0.insert_frame(&frame);
                submap.into_iter().map(Event::Data).collect()
            }
        })
    }

    fn finish(mut self) -> Result<Vec<Event<SubMap>>, String> {
        Ok(self.0.finish().into_iter().map(Event::Data).collect())
    }
}

impl GlobalMappingStage {
    pub fn insert(&mut self, event: Event<SubMap>) -> Result<(), String> {
        match event {
            Event::Imu(sample) => {
                self.mapping.insert_imu(sample);
                Ok(())
            }
            Event::Data(submap) => {
                self.mapping.insert_submap(submap)?;
                self.report();
                Ok(())
            }
        }
    }

    /// Returns whether a submap has moved.
    pub fn optimize(&mut self) -> Result<bool, String> {
        let poses = |mapping: &dyn GlobalMapping| -> Vec<Pose3> {
            let submaps = mapping.submaps().iter();
            submaps.map(|submap| submap.t_world_origin).collect()
        };
        let before = poses(&*self.mapping);
        self.mapping.optimize()?;
        let has_changed = poses(&*self.mapping) != before;
        if has_changed {
            self.report();
        }
        Ok(has_changed)
    }

    pub fn finish(&mut self) -> Result<(), String> {
        self.mapping.finish()?;
        self.report();
        Ok(())
    }

    pub fn into_mapping(self) -> Box<dyn GlobalMapping> {
        self.mapping
    }

    fn report(&self) {
        if let Some(live) = &self.live {
            live.map_changed(self.mapping.submaps());
        }
    }
}
