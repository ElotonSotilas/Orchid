//! Optimization pipeline configuration.

#[derive(Debug, Clone)]
pub struct Pipeline {
    pub run_tier0: bool,
    pub run_tier1: bool,
}

impl Default for Pipeline {
    fn default() -> Self {
        Self {
            run_tier0: true,
            run_tier1: false,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::Pipeline;

    #[test]
    fn tier1_is_opt_in_by_default() {
        let pipeline = Pipeline::default();
        assert!(!pipeline.run_tier1);
    }
}
