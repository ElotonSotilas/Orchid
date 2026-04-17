//! Optimization pass orchestration for Orchid IR.

pub mod pass;
pub mod pipeline;
pub mod invalidation;
pub mod effect_rules;
pub mod tier0;
pub mod tier1;

pub use pipeline::Pipeline;
pub use invalidation::InvalidationEngine;

#[cfg(test)]
mod tests {
    use crate::Pipeline;

    #[test]
    fn pipeline_defaults_to_tier0() {
        let pipeline = Pipeline::default();
        assert!(pipeline.run_tier0);
        assert!(!pipeline.run_tier1);
    }
}
