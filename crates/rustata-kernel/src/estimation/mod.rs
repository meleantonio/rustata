//! Shared estimation preparation and model execution layer.
//!
//! Estimation is built in layers:
//! - [`sample`]: `if`/`in` + listwise missing + weight filtering with bijective
//!   `original <-> kept <-> solver` row-index mappings.
//! - [`factor`]: Stata factor-variable parsing (`i.`, `ib#.`, `ibn.`, `ib(first|last|freq).`,
//!   `c.`, `#`, `##`), canonical `(equation, term)` stripe generation, and reusable
//!   fitted-design evaluation for `predict`.

pub(crate) mod agreement_roc;
pub mod anova;
pub mod areg;
pub(crate) mod arima;
pub(crate) mod autocorrelation;
mod bivariate_rows;
pub mod bootstrap;
mod censor_limits;
pub mod cloglog;
pub mod cnsreg;
mod coefficient_table;
pub mod community_iv;
pub mod count_censored;
mod count_rows;
mod count_tails;
mod cox_risk;
pub mod design_column;
mod design_rows;
pub mod discrete;
pub mod eivreg;
pub mod estat;
pub mod estimability;
pub mod estimates;
mod estimates_table;
pub mod estout;
pub mod estpost;
pub mod eststo;
pub mod esttab_tex;
pub mod factor;
pub mod fixreg_bridge;
pub mod fracreg;
pub mod fvcmd;
pub mod glm;
pub mod glm_count;
pub(crate) mod gmm;
mod gradient_steps;
pub(crate) mod gram;
mod group_numbers;
pub(crate) mod hac;
pub mod heavy_dispatch;
pub(crate) mod heavy_math;
pub mod heavy_predict;
pub mod iv;
pub mod ivprobit;
pub mod ivregress;
pub(crate) mod jackknife;
pub(crate) mod lagged;
pub mod margins;
mod matlist;
mod matrix_text;
pub mod mean;
pub mod meta;
pub mod mi;
pub mod mixed_effects;
pub mod ml;
pub mod ml_common;
pub(crate) mod ml_constraints;
pub(crate) mod multiple_comparisons;
mod multivariate_tables;
mod nested_fits;
pub mod newey;
mod nl;
pub mod nlcom;
mod normal_rows;
pub mod ols_direct;
mod ordered_products;
pub(crate) use rustata_mata::ordered_sums;
pub mod outreg;
pub(crate) use rustata_mata::pair_sums;
pub(crate) mod pairwise;
mod panel_columns;
mod panel_correlation;
mod panel_sums;
pub mod pca;
pub(crate) mod permute;
pub mod postest;
pub mod postest_diag;
pub mod predict;
mod predictnl;
pub mod probit;
mod product_factor;
pub mod psychometrics;
pub mod qreg;
pub mod rdrobust;
pub mod reghdfe;
pub mod result;
pub mod rolling;
mod row_blocks;
mod row_groups;
mod row_lls;
pub mod rreg;
pub mod sample;
pub mod selection_multi;
pub mod sem;
pub(crate) mod simulate;
pub(crate) mod sorts;
pub mod statsby;
pub mod stepwise;
mod streg_rows;
pub mod stsum;
pub mod suest;
pub mod survival;
pub mod svy;
mod system_instruments;
pub(crate) mod teffects;
mod tiled_sums;
pub mod timeseries;
pub(crate) mod tssmooth;
pub(crate) mod xb_rows;
pub mod xt_heavy;
pub(crate) mod xt_re_panel;
pub mod xtgls;
pub mod xtreg;
pub(crate) mod xtreg_mle;
pub mod zero_inflated;

pub use areg::exec_areg;
pub use estimates::exec_estimates;
pub use estout::{exec_estout, exec_esttab};
pub use glm::{exec_logit, exec_ppmlhdfe};
pub use iv::{exec_ivreg2, exec_ivreghdfe};
pub use reghdfe::{ParsedAbsorbTerm, exec_reghdfe, parse_absorb_clause};

pub use factor::{
    BaseSpec, ExpandedDesignMatrix, FactorAtom, FittedColumnSpec, FittedComponent,
    FittedDesignSpec, InteractionTerm, LevelTag, ParsedTermList, UnseenLevelPolicy,
    expand_design_matrix, parse_factor_varlist,
};
pub use ols_direct::{RegressVce, exec_regress};
pub use postest::{exec_lincom, exec_matrix, exec_test, exec_ttest};
pub use predict::exec_predict;
pub use probit::exec_probit;
pub use result::{AbsorbedFeEstimate, EstimationResult, FeGroupKey, FeKeyAtom, PredictionLink};
pub use sample::{
    SampleIndexMap, SampleRoleSpec, SolverSampleMap, WeightKind, WeightSpec,
    build_estimation_sample, extract_weight_clause, parse_weight_spec,
};
pub use xtreg::exec_xtreg;

/// Accumulate Stata's `vce(...)`, `robust`, and `cluster(...)` estimation options.
///
/// Black-box Stata 19.5: `robust` and `cluster(var)` may be combined in either order (yielding
/// clustered VCE), while repeating `robust`, repeating `cluster()`, repeating `vce()`, or
/// combining `vce()` with `robust`/`cluster()` is rejected with `r(198)`.
pub(crate) struct VceOptionBuilder<V, C> {
    vce_opt: Option<V>,
    saw_robust: bool,
    cluster_opt: Option<C>,
}

impl<V, C> Default for VceOptionBuilder<V, C> {
    fn default() -> Self {
        Self {
            vce_opt: None,
            saw_robust: false,
            cluster_opt: None,
        }
    }
}

impl<V, C> VceOptionBuilder<V, C> {
    pub(crate) fn set_vce(&mut self, v: V) -> Result<(), crate::session::SessionError> {
        if self.vce_opt.is_some() || self.saw_robust || self.cluster_opt.is_some() {
            return Err(crate::session::SessionError::syntax(
                "multiple vce specifications not allowed",
            ));
        }
        self.vce_opt = Some(v);
        Ok(())
    }

    pub(crate) fn set_robust(&mut self) -> Result<(), crate::session::SessionError> {
        if self.vce_opt.is_some() || self.saw_robust {
            return Err(crate::session::SessionError::syntax(
                "multiple vce specifications not allowed",
            ));
        }
        self.saw_robust = true;
        Ok(())
    }

    pub(crate) fn set_cluster(&mut self, c: C) -> Result<(), crate::session::SessionError> {
        if self.vce_opt.is_some() || self.cluster_opt.is_some() {
            return Err(crate::session::SessionError::syntax(
                "multiple vce specifications not allowed",
            ));
        }
        self.cluster_opt = Some(c);
        Ok(())
    }

    pub(crate) fn finish(
        self,
        mk_robust: impl FnOnce() -> V,
        mk_cluster: impl FnOnce(C) -> V,
    ) -> Option<V> {
        if let Some(v) = self.vce_opt {
            Some(v)
        } else if let Some(c) = self.cluster_opt {
            Some(mk_cluster(c))
        } else if self.saw_robust {
            Some(mk_robust())
        } else {
            None
        }
    }
}
