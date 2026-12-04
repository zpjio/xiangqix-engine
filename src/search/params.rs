//! Tunable search & pruning hyperparameters with SPSA metadata.

/// Specification for one bounded integer search parameter.
#[derive(Clone, Copy, Debug)]
pub struct ParamSpec {
    pub name: &'static str,
    pub min: f64,
    pub max: f64,
    pub c_scale: f64,
}

pub const NUM_SEARCH_PARAMS: usize = 21;

const ALL_PARAM_INDICES: [usize; NUM_SEARCH_PARAMS] = [
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20,
];
const NODE_PRUNE_INDICES: [usize; 5] = [0, 1, 2, 3, 4];
const PRUNING_INDICES: [usize; 5] = [7, 8, 9, 10, 11];
const LMR_INDICES: [usize; 4] = [12, 13, 14, 15];
const TACTICAL_INDICES: [usize; 7] = [5, 6, 16, 17, 18, 19, 20];

/// Named parameter subsets for low-variance grouped SPSA tuning.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum ParamGroup {
    #[default]
    All,
    Lmr,
    Pruning,
    NodePrune,
    Tactical,
}

impl ParamGroup {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "all" => Ok(Self::All),
            "lmr" => Ok(Self::Lmr),
            "pruning" => Ok(Self::Pruning),
            "node_prune" => Ok(Self::NodePrune),
            "tactical" => Ok(Self::Tactical),
            other => Err(format!(
                "invalid --group '{other}' (expected all|lmr|pruning|node_prune|tactical)"
            )),
        }
    }

    pub const fn name(self) -> &'static str {
        match self {
            Self::All => "all",
            Self::Lmr => "lmr",
            Self::Pruning => "pruning",
            Self::NodePrune => "node_prune",
            Self::Tactical => "tactical",
        }
    }

    pub const fn active_indices(self) -> &'static [usize] {
        match self {
            Self::All => &ALL_PARAM_INDICES,
            Self::NodePrune => &NODE_PRUNE_INDICES,
            Self::Pruning => &PRUNING_INDICES,
            Self::Lmr => &LMR_INDICES,
            Self::Tactical => &TACTICAL_INDICES,
        }
    }
}

pub const PARAM_SPECS: [ParamSpec; NUM_SEARCH_PARAMS] = [
    ParamSpec {
        name: "rfp_depth_mul",
        min: 60.0,
        max: 160.0,
        c_scale: 10.0,
    },
    ParamSpec {
        name: "rfp_improving",
        min: 5.0,
        max: 80.0,
        c_scale: 8.0,
    },
    ParamSpec {
        name: "rfp_tt_pv",
        min: 0.0,
        max: 60.0,
        c_scale: 6.0,
    },
    ParamSpec {
        name: "razor_depth_mul",
        min: 120.0,
        max: 380.0,
        c_scale: 22.0,
    },
    ParamSpec {
        name: "nmp_eval_div",
        min: 100.0,
        max: 380.0,
        c_scale: 22.0,
    },
    ParamSpec {
        name: "probcut_margin",
        min: 110.0,
        max: 320.0,
        c_scale: 18.0,
    },
    ParamSpec {
        name: "probcut_improving",
        min: 0.0,
        max: 90.0,
        c_scale: 10.0,
    },
    ParamSpec {
        name: "fp_base",
        min: 40.0,
        max: 220.0,
        c_scale: 16.0,
    },
    ParamSpec {
        name: "fp_depth_mul",
        min: 45.0,
        max: 175.0,
        c_scale: 12.0,
    },
    ParamSpec {
        name: "hp_depth_mul",
        min: 1500.0,
        max: 9000.0,
        c_scale: 600.0,
    },
    ParamSpec {
        name: "quiet_see_mul",
        min: 15.0,
        max: 75.0,
        c_scale: 6.0,
    },
    ParamSpec {
        name: "cap_see_mul",
        min: 50.0,
        max: 180.0,
        c_scale: 12.0,
    },
    ParamSpec {
        name: "lmr_base_x100",
        min: 25.0,
        max: 125.0,
        c_scale: 10.0,
    },
    ParamSpec {
        name: "lmr_div_x100",
        min: 145.0,
        max: 320.0,
        c_scale: 18.0,
    },
    ParamSpec {
        name: "lmr_hist_div",
        min: 6000.0,
        max: 26000.0,
        c_scale: 1600.0,
    },
    ParamSpec {
        name: "lmr_deeper_base",
        min: 12.0,
        max: 95.0,
        c_scale: 8.0,
    },
    ParamSpec {
        name: "se_beta_x10",
        min: 10.0,
        max: 45.0,
        c_scale: 4.0,
    },
    ParamSpec {
        name: "se_double_margin",
        min: 5.0,
        max: 65.0,
        c_scale: 6.0,
    },
    ParamSpec {
        name: "corr_div",
        min: 160.0,
        max: 560.0,
        c_scale: 32.0,
    },
    ParamSpec {
        name: "qsearch_delta",
        min: 80.0,
        max: 320.0,
        c_scale: 22.0,
    },
    ParamSpec {
        name: "dual_net_thresh",
        min: 120.0,
        max: 500.0,
        c_scale: 28.0,
    },
];

/// Tunable integer search & pruning constants matching Route 1 defaults.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SearchParams {
    pub rfp_depth_mul: i32,
    pub rfp_improving: i32,
    pub rfp_tt_pv: i32,
    pub razor_depth_mul: i32,
    pub nmp_eval_div: i32,
    pub probcut_margin: i32,
    pub probcut_improving: i32,
    pub fp_base: i32,
    pub fp_depth_mul: i32,
    pub hp_depth_mul: i32,
    pub quiet_see_mul: i32,
    pub cap_see_mul: i32,
    pub lmr_base_x100: i32,
    pub lmr_div_x100: i32,
    pub lmr_hist_div: i32,
    pub lmr_deeper_base: i32,
    pub se_beta_x10: i32,
    pub se_double_margin: i32,
    pub corr_div: i32,
    pub qsearch_delta: i32,
    pub dual_net_thresh: i32,
}

impl Default for SearchParams {
    fn default() -> Self {
        Self {
            rfp_depth_mul: 114,
            rfp_improving: 50,
            rfp_tt_pv: 17,
            razor_depth_mul: 247,
            nmp_eval_div: 219,
            probcut_margin: 168,
            probcut_improving: 68,
            fp_base: 77,
            fp_depth_mul: 65,
            hp_depth_mul: 3073,
            quiet_see_mul: 36,
            cap_see_mul: 116,
            lmr_base_x100: 96,
            lmr_div_x100: 278,
            lmr_hist_div: 10_613,
            lmr_deeper_base: 39,
            se_beta_x10: 20,
            se_double_margin: 26,
            corr_div: 249,
            qsearch_delta: 252,
            dual_net_thresh: 257,
        }
    }
}

impl SearchParams {
    pub fn to_array(&self) -> [f64; NUM_SEARCH_PARAMS] {
        [
            self.rfp_depth_mul as f64,
            self.rfp_improving as f64,
            self.rfp_tt_pv as f64,
            self.razor_depth_mul as f64,
            self.nmp_eval_div as f64,
            self.probcut_margin as f64,
            self.probcut_improving as f64,
            self.fp_base as f64,
            self.fp_depth_mul as f64,
            self.hp_depth_mul as f64,
            self.quiet_see_mul as f64,
            self.cap_see_mul as f64,
            self.lmr_base_x100 as f64,
            self.lmr_div_x100 as f64,
            self.lmr_hist_div as f64,
            self.lmr_deeper_base as f64,
            self.se_beta_x10 as f64,
            self.se_double_margin as f64,
            self.corr_div as f64,
            self.qsearch_delta as f64,
            self.dual_net_thresh as f64,
        ]
    }

    pub fn from_array(vals: &[f64; NUM_SEARCH_PARAMS]) -> Self {
        let q = |idx: usize| -> i32 {
            let s = PARAM_SPECS[idx];
            vals[idx].clamp(s.min, s.max).round() as i32
        };
        Self {
            rfp_depth_mul: q(0),
            rfp_improving: q(1),
            rfp_tt_pv: q(2),
            razor_depth_mul: q(3),
            nmp_eval_div: q(4),
            probcut_margin: q(5),
            probcut_improving: q(6),
            fp_base: q(7),
            fp_depth_mul: q(8),
            hp_depth_mul: q(9),
            quiet_see_mul: q(10),
            cap_see_mul: q(11),
            lmr_base_x100: q(12),
            lmr_div_x100: q(13),
            lmr_hist_div: q(14),
            lmr_deeper_base: q(15),
            se_beta_x10: q(16),
            se_double_margin: q(17),
            corr_div: q(18),
            qsearch_delta: q(19),
            dual_net_thresh: q(20),
        }
    }

    pub fn build_lmr_table(&self) -> [[i32; 64]; 64] {
        let base = (self.lmr_base_x100 as f64) / 100.0;
        let div = (self.lmr_div_x100.max(1) as f64) / 100.0;
        let mut t = [[0i32; 64]; 64];
        for (d, row) in t.iter_mut().enumerate().skip(1) {
            for (m, cell) in row.iter_mut().enumerate().skip(1) {
                let r = base + (d as f64).ln() * (m as f64).ln() / div;
                *cell = (r as i32).max(0);
            }
        }
        t
    }

    /// Fixed-point (`1/1024`-ply) LMR base table for low-cliff fractional reductions.
    pub fn build_lmr_table_fp(&self) -> [[i32; 64]; 64] {
        let base = (self.lmr_base_x100 as f64) / 100.0;
        let div = (self.lmr_div_x100.max(1) as f64) / 100.0;
        let mut t = [[0i32; 64]; 64];
        for (d, row) in t.iter_mut().enumerate().skip(1) {
            for (m, cell) in row.iter_mut().enumerate().skip(1) {
                let r = base + (d as f64).ln() * (m as f64).ln() / div;
                *cell = (r * 1024.0).round().max(0.0) as i32;
            }
        }
        t
    }

    pub fn format_rust_literal(&self) -> String {
        format!(
            "SearchParams {{ rfp_depth_mul: {}, rfp_improving: {}, rfp_tt_pv: {}, razor_depth_mul: {}, nmp_eval_div: {}, probcut_margin: {}, probcut_improving: {}, fp_base: {}, fp_depth_mul: {}, hp_depth_mul: {}, quiet_see_mul: {}, cap_see_mul: {}, lmr_base_x100: {}, lmr_div_x100: {}, lmr_hist_div: {}, lmr_deeper_base: {}, se_beta_x10: {}, se_double_margin: {}, corr_div: {}, qsearch_delta: {}, dual_net_thresh: {} }}",
            self.rfp_depth_mul,
            self.rfp_improving,
            self.rfp_tt_pv,
            self.razor_depth_mul,
            self.nmp_eval_div,
            self.probcut_margin,
            self.probcut_improving,
            self.fp_base,
            self.fp_depth_mul,
            self.hp_depth_mul,
            self.quiet_see_mul,
            self.cap_see_mul,
            self.lmr_base_x100,
            self.lmr_div_x100,
            self.lmr_hist_div,
            self.lmr_deeper_base,
            self.se_beta_x10,
            self.se_double_margin,
            self.corr_div,
            self.qsearch_delta,
            self.dual_net_thresh,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn search_params_roundtrip_and_lmr_table_match() {
        let def = SearchParams::default();
        assert_eq!(SearchParams::from_array(&def.to_array()), def);
        let lmr = def.build_lmr_table();
        let expected_d6_m8 = ((def.lmr_base_x100 as f64) / 100.0
            + (6.0f64).ln() * (8.0f64).ln() / ((def.lmr_div_x100 as f64) / 100.0))
            as i32;
        assert_eq!(lmr[6][8], expected_d6_m8);
    }

    #[test]
    fn param_groups_partition_all_search_params() {
        let mut seen = [false; NUM_SEARCH_PARAMS];
        for g in [
            ParamGroup::NodePrune,
            ParamGroup::Pruning,
            ParamGroup::Lmr,
            ParamGroup::Tactical,
        ] {
            for &idx in g.active_indices() {
                assert!(!seen[idx], "duplicate param index {idx} in {:?}", g);
                seen[idx] = true;
            }
        }
        assert!(seen.iter().all(|&x| x));
        assert_eq!(ParamGroup::All.active_indices().len(), NUM_SEARCH_PARAMS);
        assert_eq!(ParamGroup::parse("LMR"), Ok(ParamGroup::Lmr));
        assert_eq!(ParamGroup::parse("node_prune"), Ok(ParamGroup::NodePrune));
        assert!(ParamGroup::parse("invalid_group").is_err());
    }
}
