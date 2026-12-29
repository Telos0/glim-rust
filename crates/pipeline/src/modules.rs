//! The exchangeable parts of the pipeline. In GLIM they are shared libraries, which it loads by the
//! `so_name` of the configuration files. Here the same names select one of the types below.
//!
//! To add a module, implement the trait for it and add its name to the `open_...` function. A module that
//! needs a GPU should be behind a Cargo feature, so that the default build does without `cubecl`.

use std::io;
use std::path::Path;
use std::sync::Arc;

use glim_config::GlobalConfig;
use glim_imu::ImuSample;
use glim_lie::so3;
use glim_mapping::{
    CloudMatching, CompactCloud, CpuCloudMatching, GlobalMappingParams, PassthroughSubMapping,
    PassthroughSubMappingParams, PoseGraphMapping, PoseGraphMappingParams, SubMap,
    SubMappingParams,
};
use glim_odometry::{
    CpuOdometry, CtOdometry, CtOdometryParams, EstimationFrame, ImuOdometry, OdometryUpdate,
    ScanMatching,
};
use glim_preprocess::PreprocessedFrame;
use nalgebra::Vector3;

/// GLIM: `OdometryEstimationBase`
pub trait Odometry: Send {
    /// If true, a scan has to wait for the IMU data up to its end.
    fn requires_imu(&self) -> bool;

    fn insert_imu(&mut self, sample: ImuSample);

    /// Returns `None` if there is no pose for this scan, as during the initialization.
    ///
    /// # Errors
    /// If the odometry can not go on.
    fn insert_frame(
        &mut self,
        frame: Arc<PreprocessedFrame>,
    ) -> Result<Option<OdometryUpdate>, String>;

    /// The frames that are still in the time window, at the end of the sequence.
    fn into_remaining_frames(self: Box<Self>) -> Vec<EstimationFrame>;
}

/// GLIM: `SubMappingBase`
pub trait SubMapping: Send {
    fn insert_imu(&mut self, _sample: ImuSample) {}

    /// Adds a frame that the odometry will not change any more. Returns a submap if this completes one.
    fn insert_frame(&mut self, frame: &EstimationFrame) -> Option<SubMap>;

    /// Makes a submap of the frames that are left at the end of the sequence.
    fn finish(&mut self) -> Option<SubMap>;
}

/// GLIM: `GlobalMappingBase`
pub trait GlobalMapping: Send {
    fn insert_imu(&mut self, _sample: ImuSample) {}

    /// # Errors
    /// If the mapping can not go on.
    fn insert_submap(&mut self, submap: SubMap) -> Result<(), String>;

    /// Improves the map without new data.
    ///
    /// # Errors
    /// If the mapping can not go on.
    fn optimize(&mut self) -> Result<(), String>;

    /// Improves the map a last time, at the end of the sequence.
    ///
    /// # Errors
    /// If that failed.
    fn finish(&mut self) -> Result<(), String> {
        self.optimize()
    }

    fn submaps(&self) -> &[SubMap<CompactCloud>];

    /// Writes the map to a directory, with the poses as they are now.
    fn save(&self, directory: &Path) -> io::Result<()>;
}

pub fn open_odometry(config: &GlobalConfig) -> Result<Box<dyn Odometry>, String> {
    const CPU: &str = "libodometry_estimation_cpu.so";
    const CT: &str = "libodometry_estimation_ct.so";
    let name = so_name(config, "config_odometry", "odometry_estimation", CPU)?;
    match name.as_str() {
        CPU => Ok(Box::new(CpuOdometry::open(config)?)),
        CT => {
            let params = CtOdometryParams::from_config(&config.load("config_odometry")?);
            Ok(Box::new(CtOdometry::new(params)))
        }
        #[cfg(feature = "gpu")]
        "libodometry_estimation_gpu.so" => {
            let matching = glim_gpu_odometry::GpuScanMatching::new(config, &gpu())?;
            Ok(Box::new(ImuOdometry::new(config, matching)?))
        }
        _ => Err(not_available(
            "config_odometry",
            &name,
            &format!("{CPU}, {CT}"),
        )),
    }
}

/// Without a submapping there is nothing to do for the global mapping either.
pub fn open_sub_mapping(config: &GlobalConfig) -> Result<Box<dyn SubMapping>, String> {
    const PASSTHROUGH: &str = "libsub_mapping_passthrough.so";
    const DEFAULT: &str = "libsub_mapping.so";
    const FILE: &str = "config_sub_mapping";
    if !is_enabled(config, "enable_local_mapping")? {
        return Ok(Box::new(Disabled));
    }
    let name = so_name(config, FILE, "sub_mapping", DEFAULT)?;
    match name.as_str() {
        DEFAULT => {
            let params = SubMappingParams::open(config)?;
            match factor_type(config, FILE, "sub_mapping")?.as_str() {
                CPU_FACTOR => Ok(Box::new(glim_mapping::SubMapping::new(
                    params,
                    CpuCloudMatching,
                ))),
                #[cfg(feature = "gpu")]
                GPU_FACTOR => Ok(Box::new(glim_mapping::SubMapping::new(
                    params,
                    glim_gpu_mapping::GpuCloudMatching::new(gpu()),
                ))),
                other => Err(factor_not_available(FILE, other)),
            }
        }
        PASSTHROUGH => {
            let params = PassthroughSubMappingParams::from_config(&config.load(FILE)?);
            Ok(Box::new(PassthroughSubMapping::new(params)))
        }
        "" => Ok(Box::new(Disabled)),
        _ => Err(not_available(
            FILE,
            &name,
            &format!("{DEFAULT}, {PASSTHROUGH}"),
        )),
    }
}

pub fn open_global_mapping(config: &GlobalConfig) -> Result<Box<dyn GlobalMapping>, String> {
    const POSE_GRAPH: &str = "libglobal_mapping_pose_graph.so";
    const DEFAULT: &str = "libglobal_mapping.so";
    const FILE: &str = "config_global_mapping";
    if !is_enabled(config, "enable_global_mapping")? {
        return Ok(Box::new(Disabled));
    }
    let name = so_name(config, FILE, "global_mapping", DEFAULT)?;
    match name.as_str() {
        DEFAULT => {
            let sensors = config.load("config_sensors")?;
            let params = GlobalMappingParams::from_config(&config.load(FILE)?, &sensors);
            match factor_type(config, FILE, "global_mapping")?.as_str() {
                CPU_FACTOR => Ok(Box::new(glim_mapping::GlobalMapping::new(
                    params,
                    CpuCloudMatching,
                ))),
                #[cfg(feature = "gpu")]
                GPU_FACTOR => Ok(Box::new(glim_mapping::GlobalMapping::new(
                    params,
                    glim_gpu_mapping::GpuCloudMatching::new(gpu()),
                ))),
                other => Err(factor_not_available(FILE, other)),
            }
        }
        POSE_GRAPH => {
            let params = PoseGraphMappingParams::from_config(&config.load(FILE)?);
            Ok(Box::new(PoseGraphMapping::new(params)))
        }
        "" => Ok(Box::new(Disabled)),
        _ => Err(not_available(
            FILE,
            &name,
            &format!("{DEFAULT}, {POSE_GRAPH}"),
        )),
    }
}

/// The GPU, which all modules share. They then also share its blocks of memory.
#[cfg(feature = "gpu")]
fn gpu() -> glim_gpu::Gpu {
    static GPU: std::sync::OnceLock<glim_gpu::Gpu> = std::sync::OnceLock::new();
    let open = || {
        let gpu = glim_gpu::Gpu::new();
        gpu.compile_kernels();
        gpu
    };
    GPU.get_or_init(open).clone()
}

const CPU_FACTOR: &str = "VGICP";
const GPU_FACTOR: &str = "VGICP_GPU";

/// Where the submapping or the global mapping compares points.
fn factor_type(config: &GlobalConfig, file: &str, module: &str) -> Result<String, String> {
    let name = config
        .load(file)?
        .get(module, "registration_error_factor_type");
    Ok(name.unwrap_or_else(|| CPU_FACTOR.into()))
}

fn factor_not_available(file: &str, name: &str) -> String {
    let hint = if name == GPU_FACTOR {
        ". Build glim-rust with `--features gpu` for it"
    } else {
        ""
    };
    format!("{file}: registration_error_factor_type {name} is not available{hint}")
}

fn is_enabled(config: &GlobalConfig, name: &str) -> Result<bool, String> {
    Ok(config
        .load("config_ros")?
        .get("glim_ros", name)
        .unwrap_or(true))
}

fn so_name(
    config: &GlobalConfig,
    file: &str,
    module: &str,
    default: &str,
) -> Result<String, String> {
    let name = config.load(file)?.get(module, "so_name");
    Ok(name.unwrap_or_else(|| default.into()))
}

fn not_available(file: &str, name: &str, available: &str) -> String {
    format!(
        "{file} in config.json selects a file with the module {name}, which is not available in \
         glim-rust. Available: {available}"
    )
}

impl<M: ScanMatching + Send> Odometry for ImuOdometry<M> {
    fn requires_imu(&self) -> bool {
        true
    }
    fn insert_imu(&mut self, sample: ImuSample) {
        ImuOdometry::insert_imu(self, sample);
    }
    fn insert_frame(
        &mut self,
        frame: Arc<PreprocessedFrame>,
    ) -> Result<Option<OdometryUpdate>, String> {
        ImuOdometry::insert_frame(self, frame).map_err(|e| e.to_string())
    }
    fn into_remaining_frames(self: Box<Self>) -> Vec<EstimationFrame> {
        ImuOdometry::into_remaining_frames(*self)
    }
}

impl Odometry for CtOdometry {
    fn requires_imu(&self) -> bool {
        false
    }
    fn insert_imu(&mut self, _sample: ImuSample) {}
    fn insert_frame(
        &mut self,
        frame: Arc<PreprocessedFrame>,
    ) -> Result<Option<OdometryUpdate>, String> {
        // Without points and without an IMU, nothing is known about this scan.
        if frame.points.is_empty() {
            return Ok(None);
        }
        let (frame, marginalized) = CtOdometry::insert_frame(self, frame);
        // The mean during the scan
        let motion = frame.t_world_imu.between(&self.end_pose());
        let duration = frame.raw.scan_end_time - frame.stamp;
        Ok(Some(OdometryUpdate {
            angular_velocity: if duration > 0.0 {
                so3::log(&motion.rotation) / duration
            } else {
                Vector3::zeros()
            },
            frame,
            marginalized,
        }))
    }
    fn into_remaining_frames(self: Box<Self>) -> Vec<EstimationFrame> {
        self.active_frames().cloned().collect()
    }
}

impl SubMapping for PassthroughSubMapping {
    fn insert_frame(&mut self, frame: &EstimationFrame) -> Option<SubMap> {
        PassthroughSubMapping::insert_frame(self, frame)
    }
    fn finish(&mut self) -> Option<SubMap> {
        PassthroughSubMapping::finish(self)
    }
}

impl<M: CloudMatching> SubMapping for glim_mapping::SubMapping<M>
where
    Self: Send,
{
    fn insert_imu(&mut self, sample: ImuSample) {
        glim_mapping::SubMapping::insert_imu(self, sample);
    }
    fn insert_frame(&mut self, frame: &EstimationFrame) -> Option<SubMap> {
        glim_mapping::SubMapping::insert_frame(self, frame)
    }
    fn finish(&mut self) -> Option<SubMap> {
        glim_mapping::SubMapping::finish(self)
    }
}

impl GlobalMapping for PoseGraphMapping {
    fn insert_submap(&mut self, submap: SubMap) -> Result<(), String> {
        PoseGraphMapping::insert_submap(self, submap);
        Ok(())
    }
    fn optimize(&mut self) -> Result<(), String> {
        PoseGraphMapping::optimize(self);
        Ok(())
    }
    fn finish(&mut self) -> Result<(), String> {
        PoseGraphMapping::finish(self);
        Ok(())
    }
    fn submaps(&self) -> &[SubMap<CompactCloud>] {
        PoseGraphMapping::submaps(self)
    }
    fn save(&self, directory: &Path) -> io::Result<()> {
        PoseGraphMapping::save(self, directory)
    }
}

impl<M: CloudMatching> GlobalMapping for glim_mapping::GlobalMapping<M>
where
    Self: Send,
{
    fn insert_imu(&mut self, sample: ImuSample) {
        glim_mapping::GlobalMapping::insert_imu(self, sample);
    }
    fn insert_submap(&mut self, submap: SubMap) -> Result<(), String> {
        glim_mapping::GlobalMapping::insert_submap(self, submap).map_err(|e| e.to_string())
    }
    fn optimize(&mut self) -> Result<(), String> {
        glim_mapping::GlobalMapping::optimize(self).map_err(|e| e.to_string())
    }
    fn submaps(&self) -> &[SubMap<CompactCloud>] {
        glim_mapping::GlobalMapping::submaps(self)
    }
    fn save(&self, directory: &Path) -> io::Result<()> {
        glim_mapping::GlobalMapping::save(self, directory)
    }
}

/// Stands for a module that is switched off.
struct Disabled;

impl SubMapping for Disabled {
    fn insert_frame(&mut self, _frame: &EstimationFrame) -> Option<SubMap> {
        None
    }
    fn finish(&mut self) -> Option<SubMap> {
        None
    }
}

impl GlobalMapping for Disabled {
    fn insert_submap(&mut self, _submap: SubMap) -> Result<(), String> {
        Ok(())
    }
    fn optimize(&mut self) -> Result<(), String> {
        Ok(())
    }
    fn submaps(&self) -> &[SubMap<CompactCloud>] {
        &[]
    }
    fn save(&self, _directory: &Path) -> io::Result<()> {
        Err(io::Error::other("the global mapping is switched off"))
    }
}
