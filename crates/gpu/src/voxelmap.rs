//! Gaussian voxelmap in a hash table.
//! gtsam_points: `gaussian_voxelmap_gpu.cu`, `gaussian_voxelmap_gpu_funcs.cu`, `vector3_hash.cuh`.

use cubecl::prelude::*;
use cubecl::server::Handle;
use glim_lie::Pose3;
use nalgebra::{Matrix3, Vector3};

use crate::gaussian::{
    GAUSSIAN_CELLS, POSE_WORDS, Vec3, load_mean, load_pose, pose_words, transform, unpack,
};
use crate::memory::{CELL_BYTES, Cell, Gpu, Region, UNITS, buffer, cubes};
use crate::point_cloud::GpuPointCloud;

const INITIAL_BUCKETS: u32 = 8192 * 2;
/// A voxel is in one of this many buckets, starting at its hash.
const MAX_SCAN: u32 = 10;

/// The frame that others are matched to, as one Gaussian per voxel. gtsam_points:
/// `GaussianVoxelMapGPU`, without intensities and offloading to CPU memory.
pub struct GpuVoxelMap {
    pub(crate) gpu: Gpu,
    /// First the hash table with one cell `[x, y, z, voxel index]` per bucket, where the index is -1
    /// if the bucket is empty. Then the Gaussians of the voxels, with the number of points as the
    /// first extra value.
    pub(crate) region: Region,
    /// Always a power of two.
    pub(crate) num_buckets: u32,
    num_voxels: u32,
    pub(crate) resolution: f32,
}

/// The Gaussian of one voxel, copied from the GPU. See `glim_points::GaussianVoxel`.
#[derive(Clone, Debug, PartialEq)]
pub struct GpuVoxel {
    pub coord: Vector3<i32>,
    pub num_points: usize,
    pub mean: Vector3<f64>,
    pub cov: Matrix3<f64>,
}

impl GpuVoxelMap {
    /// Builds the map with voxels of `resolution` metres.
    ///
    /// The table grows until every point has a bucket. C++ stops as soon as at most 0.1 % of the
    /// points have none, and leaves these out. That saves little memory, but changes the Hessian of
    /// some factors by up to 3 %.
    /// A frame ends up with up to 65,536 buckets of 16 bytes.
    pub fn new(cloud: &GpuPointCloud, resolution: f64) -> Self {
        let gpu = &cloud.gpu;
        let client = gpu.client();
        let resolution = resolution as f32;
        let (points, first_point, n) = (|| cloud.region.memory(), cloud.region.start(), cloud.len);

        let mut num_buckets = INITIAL_BUCKETS;
        let (owners, voxels, num_voxels) = loop {
            let owners = filled(client, num_buckets, -1);
            let voxels = client.empty(num_buckets as usize * 4);
            let counters = filled(client, 2, 0);
            // SAFETY: the kernels of this file check their indices, here and below.
            unsafe {
                assign_buckets::launch_unchecked(
                    client,
                    cubes(n),
                    CubeDim::new_1d(UNITS),
                    points(),
                    buffer(&owners, num_buckets as usize),
                    buffer(&voxels, num_buckets as usize),
                    buffer(&counters, 2),
                    first_point,
                    n,
                    num_buckets,
                    resolution,
                )
            };
            let counters = client.read_one(counters).expect("GPU failure");
            let [num_voxels, failures] = i32::from_bytes(&counters)[..] else {
                unreachable!("two counters")
            };
            if failures == 0 {
                break (owners, voxels, num_voxels as u32);
            }
            num_buckets *= 2;
        };

        let region = gpu.allocate(num_buckets + num_voxels * GAUSSIAN_CELLS);
        let first_voxel = region.start() + num_buckets;
        // An i64 has the size of two i32.
        let sums = filled(client, 2 * num_voxels * SUMS, 0);
        let sums = || buffer(&sums, (num_voxels * SUMS) as usize);
        unsafe {
            write_buckets::launch_unchecked(
                client,
                cubes(num_buckets),
                CubeDim::new_1d(UNITS),
                points(),
                buffer(&owners, num_buckets as usize),
                buffer(&voxels, num_buckets as usize),
                region.memory(),
                first_point,
                region.start(),
                num_buckets,
                resolution,
            );
            sum_points::launch_unchecked(
                client,
                cubes(n),
                CubeDim::new_1d(UNITS),
                points(),
                region.memory(),
                sums(),
                first_point,
                n,
                region.start(),
                num_buckets,
                resolution,
            );
            write_voxels::launch_unchecked(
                client,
                cubes(num_voxels),
                CubeDim::new_1d(UNITS),
                sums(),
                region.memory(),
                first_voxel,
                num_voxels,
            );
        }
        Self {
            gpu: gpu.clone(),
            region,
            num_buckets,
            num_voxels,
            resolution,
        }
    }

    /// Copies all voxels to the CPU, in a random order.
    pub fn voxels(&self) -> Vec<GpuVoxel> {
        let bytes = self.gpu.client().read_one(self.region.handle());
        let bytes = bytes.expect("GPU failure");
        let (buckets, voxels) = bytes.split_at(self.num_buckets as usize * CELL_BYTES as usize);
        let voxels = f32::from_bytes(voxels);
        let buckets = i32::from_bytes(buckets).as_chunks::<4>().0;
        let occupied = buckets.iter().filter(|bucket| bucket[3] >= 0);
        occupied
            .map(|bucket| {
                let (mean, cov, extra) = unpack(&voxels[bucket[3] as usize * 12..][..12]);
                GpuVoxel {
                    coord: Vector3::new(bucket[0], bucket[1], bucket[2]),
                    num_points: extra.x as usize,
                    mean,
                    cov,
                }
            })
            .collect()
    }

    /// The number of occupied voxels.
    pub fn len(&self) -> usize {
        self.num_voxels as usize
    }

    /// Never true, since a point cloud has points.
    pub fn is_empty(&self) -> bool {
        self.num_voxels == 0
    }
}

/// Fraction of the source points that fall into an occupied voxel of at least one target, given the
/// pose `T_target_source` of each. gtsam_points: `overlap_gpu`.
pub fn overlap(targets: &[(&GpuVoxelMap, Pose3)], source: &GpuPointCloud) -> f64 {
    let client = source.gpu.client();
    let n = source.len;
    let poses: Vec<u32> = targets.iter().flat_map(|(_, t)| pose_words(t)).collect();
    let poses_gpu = client.create_from_slice(u32::as_bytes(&poses));
    let hits = filled(client, n, 0);
    let count = filled(client, 1, 0);
    for (i, (target, _)) in targets.iter().enumerate() {
        unsafe {
            count_hits::launch_unchecked(
                client,
                cubes(n),
                CubeDim::new_1d(UNITS),
                source.region.memory(),
                target.region.memory(),
                buffer(&poses_gpu, poses.len()),
                buffer(&hits, n as usize),
                buffer(&count, 1),
                source.region.start(),
                n,
                target.region.start(),
                target.num_buckets,
                target.resolution,
                i as u32,
            )
        };
    }
    let count = client.read_one(count).expect("GPU failure");
    f64::from(i32::from_bytes(&count)[0]) / f64::from(n)
}

/// Poses that [`overlaps`] computes in one launch. All launches share one queue, so another thread, such as an
/// odometry, waits until this one is done. For 64 poses and 50,000 points that is 2 ms on an MX150. All poses of a
/// large grid at once would block it 10 times longer, and be only 5 % faster.
const BATCH_POSES: usize = 64;

/// [`overlap`] with one target at each of several poses `T_target_source`.
///
/// Starting a kernel and waiting for its result takes longer than counting the points at one pose, so this does it
/// once for many poses.
pub fn overlaps(target: &GpuVoxelMap, source: &GpuPointCloud, poses: &[Pose3]) -> Vec<f64> {
    let client = source.gpu.client();
    let n = source.len;
    let mut overlaps = Vec::new();
    for batch in poses.chunks(BATCH_POSES) {
        let words: Vec<u32> = batch.iter().flat_map(pose_words).collect();
        let poses_gpu = client.create_from_slice(u32::as_bytes(&words));
        let num_poses = batch.len() as u32;
        let counts = filled(client, num_poses, 0);
        unsafe {
            count_hits_of_poses::launch_unchecked(
                client,
                CubeCount::Static(n.div_ceil(UNITS) * num_poses, 1, 1),
                CubeDim::new_1d(UNITS),
                source.region.memory(),
                target.region.memory(),
                buffer(&poses_gpu, words.len()),
                buffer(&counts, batch.len()),
                num_poses,
                source.region.start(),
                n,
                target.region.start(),
                target.num_buckets,
                target.resolution,
            )
        };
        let counts = client.read_one(counts).expect("GPU failure");
        let counts = i32::from_bytes(&counts).iter();
        overlaps.extend(counts.map(|&count| f64::from(count) / f64::from(n)));
    }
    overlaps
}

/// CubeCL does not initialize new buffers.
fn filled(client: &Client, n: u32, value: i32) -> Handle {
    let memory = client.empty(n as usize * 4);
    let units = CubeDim::new_1d(UNITS);
    unsafe {
        fill::launch_unchecked(
            client,
            cubes(n),
            units,
            buffer(&memory, n as usize),
            n,
            value,
        )
    };
    memory
}

#[cube(launch_unchecked)]
fn fill(memory: &mut [i32], n: u32, value: i32) {
    if ABSOLUTE_POS < n as usize {
        memory[ABSOLUTE_POS] = value;
    }
}

// ---- hash table ----

type Coord = Vector<i32, Const<4>>;

/// `floor(p / resolution)`. The last element is 0.
#[cube]
fn voxel_coord(p: Vec3, resolution: f32) -> Coord {
    let mut coord = Coord::new(0i32);
    coord.insert(0usize, i32::cast_from(f32::floor(p.x / resolution)));
    coord.insert(1usize, i32::cast_from(f32::floor(p.y / resolution)));
    coord.insert(2usize, i32::cast_from(f32::floor(p.z / resolution)));
    coord
}

#[cube]
fn same_voxel(a: Coord, b: Coord) -> bool {
    a.extract(0usize) == b.extract(0usize)
        && a.extract(1usize) == b.extract(1usize)
        && a.extract(2usize) == b.extract(2usize)
}

/// One step of the 64-bit MurmurHash2, as in Boost.
#[cube]
fn hash_combine(h: u64, k: i32) -> u64 {
    let m = 0xc6a4a7935bd1e995u64;
    let mut k = u64::cast_from(i64::cast_from(k));
    k *= m;
    k ^= k >> 47u64;
    k *= m;
    ((h ^ k) * m) + 0xe6546b64u64
}

/// The `i`-th bucket in which a voxel may be. The number of buckets is a power of two.
#[cube]
fn bucket(coord: Coord, i: u32, num_buckets: u32) -> u32 {
    let mut h = hash_combine(0u64, coord.extract(0usize));
    h = hash_combine(h, coord.extract(1usize));
    h = hash_combine(h, coord.extract(2usize));
    (u32::cast_from(h & 0xffffffffu64) + i) & (num_buckets - 1u32)
}

/// Index of the voxel that contains `p`, or -1. gtsam_points: `lookup_voxel`.
#[cube]
pub(crate) fn lookup(
    memory: &[Cell],
    first_bucket: u32,
    num_buckets: u32,
    resolution: f32,
    p: Vec3,
) -> i32 {
    let coord = voxel_coord(p, resolution);
    let mut found = i32::new(-1);
    for i in 0..MAX_SCAN {
        let entry = memory[(first_bucket + bucket(coord, i, num_buckets)) as usize];
        let entry = Coord::reinterpret(entry);
        if entry.extract(3usize) < 0 {
            break;
        }
        if same_voxel(entry, coord) {
            found = entry.extract(3usize);
            break;
        }
    }
    found
}

/// All points compete for the buckets. The first one to write its index into a bucket owns it and
/// gets the next free voxel index. A point that finds an owner in its own voxel has nothing to do.
/// The others go on to the next bucket.
#[cube(launch_unchecked)]
fn assign_buckets(
    points: &[Cell],
    owners: &[Atomic<i32>],
    voxels: &mut [i32],
    counters: &[Atomic<i32>], // [voxels, points without a bucket]
    first_point: u32,
    n: u32,
    num_buckets: u32,
    resolution: f32,
) {
    let point = ABSOLUTE_POS as u32;
    if point < n {
        let mean = load_mean(points, first_point + point * GAUSSIAN_CELLS);
        let coord = voxel_coord(mean, resolution);
        let mut done = false;
        for i in 0..MAX_SCAN {
            let b = bucket(coord, i, num_buckets) as usize;
            // On an NVIDIA GPU this only fails if the bucket is taken, in spite of its name.
            let owner = owners[b].compare_exchange_weak(-1i32, point as i32);
            if owner < 0 {
                voxels[b] = counters[0].fetch_add(1i32);
                done = true;
                break;
            }
            let owner_mean = load_mean(points, first_point + owner as u32 * GAUSSIAN_CELLS);
            if same_voxel(coord, voxel_coord(owner_mean, resolution)) {
                done = true;
                break;
            }
        }
        if !done {
            counters[1].fetch_add(1i32);
        }
    }
}

/// Replaces the owner by the coordinate, so that a lookup only loads one cell per bucket.
#[cube(launch_unchecked)]
fn write_buckets(
    points: &[Cell],
    owners: &[i32],
    voxels: &[i32],
    map: &mut [Cell],
    first_point: u32,
    first_bucket: u32,
    num_buckets: u32,
    resolution: f32,
) {
    let b = ABSOLUTE_POS as u32;
    if b < num_buckets {
        let owner = owners[b as usize];
        let mut entry = Coord::new(-1i32);
        if owner >= 0 {
            let mean = load_mean(points, first_point + owner as u32 * GAUSSIAN_CELLS);
            entry = voxel_coord(mean, resolution);
            entry.insert(3usize, voxels[b as usize]);
        }
        map[(first_bucket + b) as usize] = Cell::reinterpret(entry);
    }
}

/// Sums per voxel: mean (3), covariance (6), number of points.
///
/// The points of a voxel arrive in a random order. Sums of integers do not depend on it, so the same
/// points always give the same map. C++ adds `f32`, which rounds differently in each run.
const SUMS: u32 = 10;
/// The sums count steps of 2⁻³² (metres for the mean), and overflow at 2³¹, which is more than a
/// million points at 1 km.
const STEPS: f32 = 4_294_967_296.0;

#[cube(launch_unchecked)]
fn sum_points(
    points: &[Cell],
    map: &[Cell],
    sums: &[Atomic<i64>],
    first_point: u32,
    n: u32,
    first_bucket: u32,
    num_buckets: u32,
    resolution: f32,
) {
    let point = ABSOLUTE_POS as u32;
    if point < n {
        let at = first_point + point * GAUSSIAN_CELLS;
        let voxel = lookup(
            map,
            first_bucket,
            num_buckets,
            resolution,
            load_mean(points, at),
        );
        let sum = (voxel as u32 * SUMS) as usize;
        #[unroll]
        for i in 0..9usize {
            let cell = Vector::<f32, Const<4>>::reinterpret(points[at as usize + i / 4]);
            sums[sum + i].fetch_add(i64::cast_from(cell.extract(i % 4) * STEPS));
        }
        sums[sum + 9].fetch_add(1i64);
    }
}

/// Divides the sums by the number of points.
///
/// The covariance of a voxel is the mean of the covariances of its points, not their scatter.
#[cube(launch_unchecked)]
fn write_voxels(sums: &[i64], map: &mut [Cell], first_voxel: u32, num_voxels: u32) {
    let voxel = ABSOLUTE_POS as u32;
    if voxel < num_voxels {
        let sum = (voxel * SUMS) as usize;
        let n = f32::cast_from(sums[sum + 9]);
        let at = (first_voxel + voxel * GAUSSIAN_CELLS) as usize;
        #[unroll]
        for c in 0..GAUSSIAN_CELLS as usize {
            let mut cell = Vector::<f32, Const<4>>::new(0.0f32);
            #[unroll]
            for i in 0..4usize {
                if comptime!(c * 4 + i < 9) {
                    let steps = f32::cast_from(sums[sum + c * 4 + i]);
                    cell.insert(i, steps / STEPS / n);
                } else if comptime!(c * 4 + i == 9) {
                    cell.insert(i, n);
                }
            }
            map[at + c] = Cell::reinterpret(cell);
        }
    }
}

// ---- overlap ----

/// Marks the points that fall into a voxel, and counts those that were not marked before.
#[cube(launch_unchecked)]
fn count_hits(
    points: &[Cell],
    map: &[Cell],
    poses: &[u32],
    hits: &mut [i32],
    count: &[Atomic<i32>],
    first_point: u32,
    n: u32,
    first_bucket: u32,
    num_buckets: u32,
    resolution: f32,
    target: u32,
) {
    let point = ABSOLUTE_POS as u32;
    let mut new_hit = 0i32;
    if point < n && hits[ABSOLUTE_POS] == 0 {
        let pose = load_pose(poses, target * POSE_WORDS);
        let p = transform(
            pose,
            load_mean(points, first_point + point * GAUSSIAN_CELLS),
        );
        if lookup(map, first_bucket, num_buckets, resolution, p) >= 0 {
            hits[ABSOLUTE_POS] = 1i32;
            new_hit = 1i32;
        }
    }
    let new_hits = plane_sum(new_hit);
    if UNIT_POS_PLANE == 0 {
        count[0].fetch_add(new_hits);
    }
}

/// Counts the points that fall into a voxel, for each pose. A cube takes 128 points and one pose.
#[cube(launch_unchecked)]
fn count_hits_of_poses(
    points: &[Cell],
    map: &[Cell],
    poses: &[u32],
    counts: &[Atomic<i32>],
    num_poses: u32,
    first_point: u32,
    n: u32,
    first_bucket: u32,
    num_buckets: u32,
    resolution: f32,
) {
    // First all poses of the same points, because these are then still in the cache.
    let cube = CUBE_POS as u32;
    let pose = cube % num_poses;
    let point = cube / num_poses * UNITS + UNIT_POS;
    let mut hit = 0i32;
    if point < n {
        let p = transform(
            load_pose(poses, pose * POSE_WORDS),
            load_mean(points, first_point + point * GAUSSIAN_CELLS),
        );
        if lookup(map, first_bucket, num_buckets, resolution, p) >= 0 {
            hit = 1i32;
        }
    }
    let hits = plane_sum(hit);
    if UNIT_POS_PLANE == 0 {
        counts[pose as usize].fetch_add(hits);
    }
}
