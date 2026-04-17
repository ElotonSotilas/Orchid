//! Fast always-on optimization pass set.

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Tier0Pass {
    ConstantFold,
    DeadCodeElim,
    CfgSimplify,
}

#[cfg(test)]
mod tests {
    use super::Tier0Pass;

    #[test]
    fn tier0_has_cfg_simplify() {
        assert!(matches!(Tier0Pass::CfgSimplify, Tier0Pass::CfgSimplify));
    }
}
