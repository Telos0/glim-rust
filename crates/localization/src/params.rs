use std::f64::consts::PI;

use glim_config::Config;

use crate::global_initialization::GlobalInitializationParams;
use crate::global_search::{Budget, GlobalSearchParams, Limits};
use crate::map_matching::MapMatchingParams;
use crate::relocalization::RelocalizationParams;

/// Parameters of [`Localization`](crate::Localization).
#[derive(Debug, Clone, PartialEq)]
pub struct LocalizationParams {
    /// Sizes of the voxels of the map, m, starting with the finest.
    pub resolutions: Vec<f64>,
    pub matching: MapMatchingParams,
    pub relocalization: RelocalizationParams,
    pub initialization: GlobalInitializationParams,
    /// If the robot has moved farther than this, m, since the last submap that was found in the map, it counts as lost, see
    /// [`LocalizationState::Lost`](crate::LocalizationState::Lost).
    pub max_unmatched_distance: f64,
}

impl LocalizationParams {
    /// Reads the module `localization` of the file that `config.json` selects for `config_global_mapping`. The README lists
    /// most of its parameters. All of them have a default, so the module may be missing.
    ///
    /// The finest voxels and the smallest coarse overlap of a map match are those of the module `global_mapping`
    /// (`submap_voxel_resolution`, `submap_voxelmap_scaling_factor`, `min_implicit_loop_overlap`).
    ///
    /// # Errors
    /// If a value is outside of its range.
    pub fn from_config(config: &Config) -> Result<Self, String> {
        const MODULE: &str = "localization";
        const MAPPING: &str = "global_mapping";
        let float = |name, default: f64| config.get(MODULE, name).unwrap_or(default);
        let count = |name, default: usize| config.get(MODULE, name).unwrap_or(default);
        let mapping = |name, default: f64| config.get(MAPPING, name).unwrap_or(default);

        let resolution = mapping("submap_voxel_resolution", 0.5);
        let scaling = mapping("submap_voxelmap_scaling_factor", 2.0);
        let levels = 0..count("submap_voxelmap_levels", 3) as i32;
        let resolutions: Vec<_> = levels.map(|i| resolution * scaling.powi(i)).collect();
        if resolutions.is_empty() {
            return Err(format!(
                "{MODULE}/submap_voxelmap_levels has to be positive"
            ));
        }

        let max_distance = float("max_submap_distance", 20.0);
        // Zero switches the check of the tilt off.
        let max_tilt = float("reloc_max_tilt_deg", 2.0).to_radians();
        let max_tilt = if max_tilt > 0.0 { max_tilt } else { PI };
        let tilt_overlap_margin = float("reloc_tilt_overlap_margin", 0.02);
        let min_overlap = float("min_localization_overlap", 0.6);
        Ok(Self {
            resolutions,
            matching: MapMatchingParams {
                max_distance,
                min_coarse_overlap: mapping("min_implicit_loop_overlap", 0.1),
                distance_penalty: float("matching_dist_penalty", 0.02),
                max_tilt,
                max_overlap_loss: tilt_overlap_margin,
                min_overlap,
                max_correction: float("max_correction_dist", 5.0),
            },
            relocalization: RelocalizationParams {
                max_distance,
                linear_window: float("linear_search_window", 4.0),
                angular_window: float("angular_search_window", PI / 2.0),
                min_coarse_overlap: min_overlap,
                rescore_margin: float("relocalization_rerank_margin", 0.1),
                max_targets: count("relocalization_max_targets", 6),
                max_starts: count("relocalization_multi_start", 3),
                max_tilt,
                level_overlap_margin: tilt_overlap_margin,
                min_overlap: float("min_relocalization_overlap", 0.8),
            },
            initialization: initialization(config)?,
            max_unmatched_distance: float("max_unmatched_distance", 30.0),
        })
    }
}

fn initialization(config: &Config) -> Result<GlobalInitializationParams, String> {
    // The value has to be in the range.
    let get = |name: &str, default: f64, min: f64, max: f64| {
        let value = config.get("localization", name).unwrap_or(default);
        if (min..=max).contains(&value) {
            Ok(value)
        } else {
            let range = format!("{min:.3e} to {max:.3e}");
            Err(format!(
                "localization/{name} = {value} is not in the range {range}"
            ))
        }
    };
    const POSITIVE: f64 = f64::MIN_POSITIVE;
    const MAX: f64 = f64::MAX;

    let min_score = get("global_search_min_score", 0.6, POSITIVE, 1.0)?;
    let min_height = get("global_min_height", 0.3, 0.0, MAX)?;
    let auto_budget = config.get("localization", "global_search_auto_budget");
    let auto = Budget::Auto {
        ratio: get("global_search_budget_ratio", 0.3, POSITIVE, MAX)?,
        evaluations_per_second: get(
            "global_search_evaluations_per_second",
            150_000.0,
            POSITIVE,
            MAX,
        )?,
        time_margin: get("global_search_timeout_margin", 2.0, 0.0, MAX)?,
    };
    let fixed = Budget::Fixed(Limits {
        evaluations: get("global_search_max_evaluations", 250_000.0, 1.0, MAX)? as usize,
        time: get("global_search_timeout", 5.0, POSITIVE, MAX)?,
    });
    Ok(GlobalInitializationParams {
        max_floor_spread: get("global_max_floor_spread", 0.75, POSITIVE, MAX)?,
        min_height,
        max_height: get("global_max_height", 1.8, min_height.next_up(), MAX)?,
        search: GlobalSearchParams {
            resolution: get("global_search_resolution", 0.3, 0.01, MAX)?,
            yaw_step: get("global_search_yaw_step", PI / 36.0, PI / 720.0, PI)?,
            levels: 6,
            max_grid_cells: get("global_search_max_grid_cells", 4e6, 9.0, MAX)? as usize,
            max_points: 600,
            min_score,
            max_candidates: 6,
            distinct_distance: 2.0,
            distinct_angle: PI / 6.0,
            budget: if auto_budget.unwrap_or(true) {
                auto
            } else {
                fixed
            },
        },
        min_coarse_overlap: min_score,
        min_overlap: get("global_min_overlap", 0.65, POSITIVE, 1.0)?,
        min_overlap_margin: get("global_score_margin", 0.08, POSITIVE, 1.0)?,
    })
}
