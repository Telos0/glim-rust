//! Reading only the submaps of a map, on made up ones.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use glim_imu::ImuBias;
use glim_lie::Pose3;
use glim_mapping::{PointCloud, SavedSubMap, SubMap, read_points, read_submaps};
use glim_odometry::EstimationFrame;
use nalgebra::{Matrix3, Matrix4, Vector3, Vector6};

fn frame(id: usize) -> EstimationFrame {
    EstimationFrame {
        id,
        stamp: 1_700_000_000.123_456_7 + 0.1 * id as f64,
        t_lidar_imu: Pose3::exp(&Vector6::new(0.0, 0.1, 0.0, 0.2, 0.0, 0.0)),
        t_world_imu: Pose3::exp(&(Vector6::repeat(0.01) * id as f64)),
        v_world_imu: Vector3::zeros(),
        imu_bias: ImuBias::default(),
        covariances: None,
        raw: Arc::default(),
        imu_rate_trajectory: Vec::new(),
        points: Arc::default(),
        normals: Arc::default(),
        covs: Arc::default(),
    }
}

fn submap(id: usize, num_points: usize) -> SubMap {
    let point = |i: usize| Vector3::new(0.1, -2.3, 1e-3) * (i + id) as f64;
    let cov = |i: usize| Matrix3::from_fn(|r, c| ((r + 1) * (c + 1) + i) as f64 * 0.01);
    let frames: Vec<_> = (3 * id..3 * id + 3).map(frame).collect();
    SubMap {
        id,
        t_world_origin: Pose3::exp(&Vector6::new(0.3, -0.2, 1.0, 12.3, -45.6, 0.7)),
        t_origin_endpoint_l: Pose3::exp(&Vector6::new(0.0, 0.0, 1e-7, 1.0, 2.0, 3.0)),
        t_origin_endpoint_r: Pose3::identity(),
        cloud: PointCloud {
            points: Arc::new((0..num_points).map(point).collect()),
            normals: Arc::new(vec![Vector3::z(); num_points]),
            covs: Arc::new((0..num_points).map(cov).collect()),
        },
        odom_frames: frames.clone(),
        frames,
    }
}

fn save(name: &str, submaps: &[SubMap]) -> PathBuf {
    let directory = Path::new(env!("CARGO_TARGET_TMPDIR")).join(name);
    let _ = fs::remove_dir_all(&directory);
    for (i, submap) in submaps.iter().enumerate() {
        let submap = submap.clone().compact();
        submap.save(&directory.join(format!("{i:06}"))).unwrap();
    }
    let graph = format!("num_submaps: {}\nnum_all_frames: 6\n", submaps.len());
    fs::write(directory.join("graph.txt"), graph).unwrap();
    directory
}

fn assert_same(read: &SavedSubMap, submap: &SubMap) {
    assert_eq!(read.id, submap.id);
    let first = &submap.odom_frames[0].t_world_imu;
    let t_odom_origin = first.compose(&submap.t_origin_endpoint_l.inverse());
    for (a, b) in [
        (&read.t_world_origin, &submap.t_world_origin),
        (&read.t_odom_origin, &t_odom_origin),
        (&read.t_origin_endpoint_l, &submap.t_origin_endpoint_l),
        (&read.t_origin_endpoint_r, &submap.t_origin_endpoint_r),
    ] {
        // Six digits
        assert!((a.to_matrix() - b.to_matrix()).amax() < 1e-4);
    }
    let stamps = [&submap.frames[0], &submap.frames[2]].map(|frame| frame.stamp);
    assert!((read.stamps[0] - stamps[0]).abs() < 1e-6 && (read.stamps[1] - stamps[1]).abs() < 1e-6);
    assert_eq!(read.trajectory.len(), submap.odom_frames.len());
    for (position, frame) in read.trajectory.iter().zip(&submap.odom_frames) {
        let expected = t_odom_origin.transform_to(&frame.t_world_imu.translation);
        assert!((position - expected).norm() < 1e-4);
    }
    let cloud = submap.clone().compact().cloud;
    assert!(read.cloud.points == cloud.points && read.cloud.covs == cloud.covs);
    assert!(read.cloud.normals.is_empty());
}

#[test]
fn reads_what_was_saved() {
    let submaps = [submap(0, 50), submap(1, 0), submap(2, 7)];
    let directory = save("submaps", &submaps);
    let read = read_submaps(&directory).unwrap();
    assert_eq!(read.len(), 3);
    for (read, submap) in read.iter().zip(&submaps) {
        assert_same(read, submap);
    }
    assert_eq!(read_points(&directory).unwrap().len(), 57);
}

/// C++ GLIM lines up the columns, writes small numbers with an exponent, and may leave out the normals.
#[test]
fn reads_the_text_of_cpp() {
    let directory = save("submaps_cpp", &[submap(4, 5)]);
    let data = "id: 4
T_world_origin: 
           1 -4.88797e-13  6.91634e-07      5.90726
-5.47745e-13            1  1.49869e-06      3.85914
-6.91634e-07 -1.49869e-06            1    0.0238659
           0            0            0            1
T_origin_endpoint_L: 
 0 -1  0  2
 1  0  0  0
 0  0  1 -3
 0  0  0  1
T_origin_endpoint_R: 
1 0 0 0
0 1 0 0
0 0 1 0
0 0 0 1
T_lidar_imu: 
1 0 0 0
0 1 0 0
0 0 1 0
0 0 0 1
imu_bias:  0 0 0 0 0 0
frame_id: 2
num_frames: 1
frame_0
id: 71
stamp: 1625132069.859227180
T_odom_lidar: 
 0 -1  0 12
 1  0  0  0
 0  0  1 -3
 0  0  0  1
T_world_lidar: 
1 0 0 0
0 1 0 0
0 0 1 0
0 0 0 1
v_world_imu: 0 0 0
";
    let folder = directory.join("000000");
    fs::write(folder.join("data.txt"), data).unwrap();
    fs::remove_file(folder.join("normals_compact.bin")).unwrap();
    let submaps = read_submaps(&directory).unwrap();
    let submap = &submaps[0];
    assert_eq!((submap.id, submap.cloud.points.len()), (4, 5));
    #[rustfmt::skip]
    let expected = Matrix4::new(
        1.0, -4.88797e-13, 6.91634e-07, 5.90726,
        -5.47745e-13, 1.0, 1.49869e-06, 3.85914,
        -6.91634e-07, -1.49869e-06, 1.0, 0.0238659,
        0.0, 0.0, 0.0, 1.0,
    );
    assert_eq!(submap.t_world_origin.to_matrix(), expected);
    assert_eq!(
        submap.t_origin_endpoint_l.translation,
        Vector3::new(2.0, 0.0, -3.0)
    );
    let t_odom_origin = Pose3::new(Matrix3::identity(), Vector3::new(10.0, 0.0, 0.0));
    assert_eq!(submap.t_odom_origin, t_odom_origin);
    assert_eq!(submap.stamps, [1_625_132_069.859_227_2; 2]);
    assert_eq!(submap.trajectory, [Vector3::new(2.0, 0.0, -3.0)]);
}

#[test]
fn damaged_maps_are_refused() {
    let submaps = [submap(0, 50), submap(1, 20)];
    // Damages a file and expects an error that names it.
    let check = |name: &str, damage: &dyn Fn(&Path), file: &str, message: &str| {
        let directory = save(name, &submaps);
        damage(&directory.join(file));
        let error = read_submaps(&directory).unwrap_err().to_string();
        let file = directory.join(file).display().to_string();
        assert!(
            error.starts_with(&file) && error.contains(message),
            "{error}"
        );
    };
    let remove = |file: &Path| fs::remove_file(file).unwrap();
    for (name, file) in [
        ("no_graph", "graph.txt"),
        ("no_data", "000001/data.txt"),
        ("no_points", "000001/points_compact.bin"),
        ("no_covs", "000000/covs_compact.bin"),
    ] {
        check(name, &remove, file, "No such file");
    }

    let cut = |file: &Path| {
        let bytes = fs::read(file).unwrap();
        fs::write(file, &bytes[..bytes.len() - 5]).unwrap();
    };
    let points = "000000/points_compact.bin";
    check("cut_points", &cut, points, "in the middle of a point");
    let cut = |file: &Path| {
        let bytes = fs::read(file).unwrap();
        fs::write(file, &bytes[..bytes.len() - 24]).unwrap();
    };
    let covs = "000000/covs_compact.bin";
    check("cut_covs", &cut, covs, "49 covariances for 50 points");

    let replace = |from: &'static str, to: &'static str| {
        move |file: &Path| {
            let text = fs::read_to_string(file).unwrap();
            assert!(text.contains(from));
            fs::write(file, text.replace(from, to)).unwrap();
        }
    };
    let data = "000001/data.txt";
    let endpoint = "T_origin_endpoint_L:";
    check("no_pose", &replace(endpoint, "T:"), data, endpoint);
    let origin = "T_world_origin:";
    let not_a_number = replace(origin, "T_world_origin: nan");
    check("bad_pose", &not_a_number, data, origin);
    check("no_stamp", &replace("stamp:", "time:"), data, "stamp");
    check("no_id", &replace("id:", "number:"), data, "no id");
    let graph = "graph.txt";
    check(
        "no_number",
        &replace("num_submaps:", "submaps:"),
        graph,
        "num_submaps",
    );
}
