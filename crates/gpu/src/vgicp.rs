//! The VGICP cost and its derivatives for a batch of factors.
//! gtsam_points: `vgicp_derivatives.cuh`, `lookup_voxels.cuh`, `nonlinear_factor_set_gpu.cpp`.
//!
//! C++ issues a kernel and a parallel sum for each factor, distributed over several CUDA streams.
//! Here a batch is one buffer of factors and one launch, in which every cube works on a chunk of
//! 1024 points of some factor. A second launch adds up the chunks. The sums are in a fixed order,
//! so the result of a factor does not depend on the rest of its batch.

use std::sync::{Arc, OnceLock};

use cubecl::prelude::*;
use glim_lie::Pose3;

use crate::gaussian::{
    GAUSSIAN_CELLS, Mat3, POSE_WORDS, Pose, Vec3, add, cross, dot, invert, load_cov, load_extra,
    load_mean, load_pose, multiply, pose_words, rotate_covariance, subtract, transform, vec3,
};
use crate::memory::{Cell, Gpu, UNITS, buffer};
use crate::point_cloud::GpuPointCloud;
use crate::voxelmap::{GpuVoxelMap, lookup};

/// What a factor sums up over its points: error, number of inliers, `b_t` (6), and the blocks of
/// `H_tt`: rotation-translation (9, column by column), and the upper triangles of rotation-rotation
/// (6) and translation-translation (6).
pub(crate) const OUTPUTS: usize = 29;
pub(crate) type Output = [f32; OUTPUTS];

/// A factor to compute at the relative pose `T = T_target_source`.
pub(crate) struct Job {
    pub target: Arc<GpuVoxelMap>,
    pub source: Arc<GpuPointCloud>,
    /// Determines the correspondences and the weights `Ω`.
    pub linearization_point: Pose3,
    /// Where to compute the error.
    pub evaluation_point: Pose3,
    pub surface_validation: bool,
    /// If false, only the error is computed and the other outputs contain garbage.
    pub derivatives: bool,
    pub output: Arc<OnceLock<Output>>,
}

impl Job {
    /// Jobs with the same key can be computed by the same launch.
    fn launch_key(&self) -> (bool, usize, usize) {
        let blocks = (self.source.region.block_id(), self.target.region.block_id());
        (self.derivatives, blocks.0, blocks.1)
    }
}

impl Gpu {
    /// Adds a job to the current batch. The returned function waits for its result, and computes the
    /// batch if that has not happened yet.
    pub(crate) fn start(&self, job: Job) -> impl FnOnce() -> Output + use<> {
        let output = job.output.clone();
        self.queue().lock().unwrap().push(job);
        let gpu = self.clone();
        move || {
            if output.get().is_none() {
                gpu.compute_batch();
            }
            *output.get().expect("the batch contained this job")
        }
    }

    /// Computes everything in the queue.
    ///
    /// The queue stays locked until the results are there. A thread whose job was taken by the batch
    /// of another thread waits for the lock and then finds its result.
    fn compute_batch(&self) {
        let mut queue = self.queue().lock().unwrap();
        let mut jobs = std::mem::take(&mut *queue);
        if jobs.is_empty() {
            return;
        }
        jobs.sort_by_key(Job::launch_key);

        // Pairs [factor, first point]
        let mut chunks: Vec<u32> = Vec::new();
        let mut factors: Vec<u32> = Vec::new();
        for (i, job) in jobs.iter().enumerate() {
            let first_chunk = chunks.len() as u32 / 2;
            for first_point in (0..job.source.len).step_by(CHUNK_POINTS as usize) {
                chunks.extend([i as u32, first_point]);
            }
            // In the order of the constants below.
            factors.extend([
                first_chunk,
                chunks.len() as u32 / 2,
                job.source.region.start(),
                job.source.len,
                job.target.region.start(),
                job.target.num_buckets,
                job.target.resolution.to_bits(),
                u32::from(job.surface_validation),
            ]);
            factors.extend(pose_words(&job.linearization_point));
            factors.extend(pose_words(&job.evaluation_point));
        }

        let client = self.client();
        let num_chunks = chunks.len() / 2;
        let factors_gpu = client.create_from_slice(u32::as_bytes(&factors));
        let chunks_gpu = client.create_from_slice(u32::as_bytes(&chunks));
        let partial_sums = client.empty(num_chunks * OUTPUTS * 4);
        let outputs = client.empty(jobs.len() * OUTPUTS * 4);
        let mut first_chunk = 0;
        // Usually one group. There are more when the data does not fit into one block of memory.
        for group in jobs.chunk_by(|a, b| a.launch_key() == b.launch_key()) {
            let points = group.iter().map(|job| job.source.len);
            let group_chunks = points.map(|n| n.div_ceil(CHUNK_POINTS)).sum();
            // SAFETY: the kernels only access the chunks, regions and outputs listed in the buffers.
            unsafe {
                evaluate::launch_unchecked(
                    client,
                    CubeCount::Static(group_chunks, 1, 1),
                    CubeDim::new_1d(UNITS),
                    group[0].source.region.memory(),
                    group[0].target.region.memory(),
                    buffer(&factors_gpu, factors.len()),
                    buffer(&chunks_gpu, chunks.len()),
                    buffer(&partial_sums, num_chunks * OUTPUTS),
                    first_chunk,
                    group[0].derivatives,
                )
            };
            first_chunk += group_chunks;
        }
        unsafe {
            add_chunks::launch_unchecked(
                client,
                CubeCount::Static(jobs.len() as u32, 1, 1),
                CubeDim::new_1d(UNITS),
                buffer(&partial_sums, num_chunks * OUTPUTS),
                buffer(&factors_gpu, factors.len()),
                buffer(&outputs, jobs.len() * OUTPUTS),
            )
        };

        let outputs = client.read_one(outputs).expect("GPU failure");
        let outputs = f32::from_bytes(&outputs).as_chunks().0;
        for (job, output) in jobs.iter().zip(outputs) {
            job.output.set(*output).expect("computed once");
        }
    }
}

// ---- kernels ----

/// `u32` words per factor in the buffer of factors, and the position of each value.
const FACTOR_WORDS: u32 = 8 + 2 * POSE_WORDS;
const FIRST_CHUNK: u32 = 0;
const END_CHUNK: u32 = 1;
const FIRST_POINT: u32 = 2;
const NUM_POINTS: u32 = 3;
const FIRST_BUCKET: u32 = 4;
const NUM_BUCKETS: u32 = 5;
const RESOLUTION: u32 = 6;
const SURFACE_VALIDATION: u32 = 7;
const LINEARIZATION_POINT: u32 = 8;
const EVALUATION_POINT: u32 = 8 + POSE_WORDS;

/// Points that a work item adds up.
const POINTS_PER_UNIT: u32 = 8;
const CHUNK_POINTS: u32 = UNITS * POINTS_PER_UNIT;
/// Work items that execute together on NVIDIA hardware.
const PLANE_UNITS: u32 = 32;
const PLANES: usize = (UNITS / PLANE_UNITS) as usize;

/// cos 80°. The comment in C++ says 10°.
const SURFACE_VALIDATION_THRESHOLD: f32 = 0.174;

/// Sums over one chunk of points per cube.
///
/// ```text
/// q = T a     e = μ_B - q     Ω = (C_B + R C_A Rᵀ)⁻¹     J_t = [ -[q]ₓ  I ]
///
/// H_tt = Σ J_tᵀ Ω J_t = Σ [ [q]ₓ Ω [q]ₓᵀ   [q]ₓ Ω ]     b_t = Σ J_tᵀ Ω e = Σ [ q × Ω e ]
///                         [ Ω [q]ₓᵀ         Ω      ]                         [ Ω e     ]
/// ```
///
/// C++ also sums up `H_ts`, `H_ss` and `b_s`, which follow from these, see `GpuVgicpFactor`.
#[cube(launch_unchecked)]
fn evaluate(
    points: &[Cell],
    map: &[Cell],
    factors: &[u32],
    chunks: &[u32],
    partial_sums: &mut [f32],
    first_chunk: u32,
    #[comptime] derivatives: bool,
) {
    let chunk = first_chunk as usize + CUBE_POS;
    let factor = chunks[chunk * 2] * FACTOR_WORDS;
    let chunk_point = chunks[chunk * 2 + 1];
    let first_point = factors[(factor + FIRST_POINT) as usize];
    let num_points = factors[(factor + NUM_POINTS) as usize];
    let first_bucket = factors[(factor + FIRST_BUCKET) as usize];
    let num_buckets = factors[(factor + NUM_BUCKETS) as usize];
    let resolution = f32::reinterpret(factors[(factor + RESOLUTION) as usize]);
    let surface_validation = factors[(factor + SURFACE_VALIDATION) as usize] != 0;
    let linearization_point = load_pose(factors, factor + LINEARIZATION_POINT);
    let evaluation_point = load_pose(factors, factor + EVALUATION_POINT);

    let num_outputs = comptime!(if derivatives { OUTPUTS } else { 1 });
    let mut sums = Array::<f32>::new(num_outputs);
    #[unroll]
    for i in 0..num_outputs {
        sums[i] = 0.0f32;
    }

    for k in 0..POINTS_PER_UNIT {
        let point = chunk_point + k * UNITS + UNIT_POS;
        if point < num_points {
            let at = first_point + point * GAUSSIAN_CELLS;
            let a = load_mean(points, at);
            let q = transform(linearization_point, a);

            let mut voxel = i32::new(-1);
            if !surface_validation || faces_sensor(points, at, linearization_point, q) {
                voxel = lookup(map, first_bucket, num_buckets, resolution, q);
            }
            if voxel >= 0 {
                let voxel = first_bucket + num_buckets + voxel as u32 * GAUSSIAN_CELLS;
                let cov_a = rotate_covariance(linearization_point.rotation, load_cov(points, at));
                let cov_b = load_cov(map, voxel);
                let omega = invert(Mat3 {
                    x: add(cov_a.x, cov_b.x),
                    y: add(cov_a.y, cov_b.y),
                    z: add(cov_a.z, cov_b.z),
                });
                let e = subtract(load_mean(map, voxel), transform(evaluation_point, a));
                let omega_e = multiply(omega, e);
                sums[0] += dot(e, omega_e);

                if comptime!(derivatives) {
                    sums[1] += 1.0f32;
                    accumulate(&mut sums, 2usize, cross(q, omega_e));
                    accumulate(&mut sums, 5usize, omega_e);
                    // The columns of [q]ₓ Ω. Ω is symmetric, so its rows are its columns.
                    let c0 = cross(q, omega.x);
                    let c1 = cross(q, omega.y);
                    let c2 = cross(q, omega.z);
                    accumulate(&mut sums, 8usize, c0);
                    accumulate(&mut sums, 11usize, c1);
                    accumulate(&mut sums, 14usize, c2);
                    // The rows of [q]ₓ Ω [q]ₓᵀ
                    let r0 = cross(q, vec3(c0.x, c1.x, c2.x));
                    let r1 = cross(q, vec3(c0.y, c1.y, c2.y));
                    let r2 = cross(q, vec3(c0.z, c1.z, c2.z));
                    accumulate(&mut sums, 17usize, r0);
                    accumulate(&mut sums, 20usize, vec3(r1.y, r1.z, r2.z));
                    accumulate(&mut sums, 23usize, omega.x);
                    accumulate(&mut sums, 26usize, vec3(omega.y.y, omega.y.z, omega.z.z));
                }
            }
        }
    }

    // First add up the work items of each plane, then the planes.
    let mut shared = Shared::<[f32]>::new_slice(PLANES * num_outputs);
    let plane = (UNIT_POS / PLANE_UNITS) as usize;
    #[unroll]
    for i in 0..num_outputs {
        let sum = plane_sum(sums[i]);
        if UNIT_POS_PLANE == 0 {
            shared[plane * num_outputs + i] = sum;
        }
    }
    sync_cube();
    let i = UNIT_POS as usize;
    if i < num_outputs {
        let mut sum = 0.0f32;
        #[unroll]
        for plane in 0..PLANES {
            sum += shared[plane * num_outputs + i];
        }
        partial_sums[chunk * OUTPUTS + i] = sum;
    }
}

/// Whether the surface at a point can be seen from the origin of the target frame. The normal points
/// to the sensor of the source frame. If it does not point to the other sensor, too, the point is
/// probably on the back of a wall that was seen from its front.
#[cube]
fn faces_sensor(points: &[Cell], at: u32, pose: Pose, q: Vec3) -> bool {
    let normal = multiply(pose.rotation, load_extra(points, at));
    dot(q, normal) <= SURFACE_VALIDATION_THRESHOLD * f32::sqrt(dot(q, q))
}

#[cube]
fn accumulate(sums: &mut Array<f32>, i: usize, v: Vec3) {
    sums[i] += v.x;
    sums[i + 1] += v.y;
    sums[i + 2] += v.z;
}

/// Adds up the chunks of each factor, with one cube per factor and one work item per output.
#[cube(launch_unchecked)]
fn add_chunks(partial_sums: &[f32], factors: &[u32], outputs: &mut [f32]) {
    let i = UNIT_POS as usize;
    if i < OUTPUTS {
        let factor = CUBE_POS as u32 * FACTOR_WORDS;
        let first = factors[(factor + FIRST_CHUNK) as usize];
        let end = factors[(factor + END_CHUNK) as usize];
        let mut sum = 0.0f32;
        for chunk in first..end {
            sum += partial_sums[chunk as usize * OUTPUTS + i];
        }
        outputs[CUBE_POS * OUTPUTS + i] = sum;
    }
}
