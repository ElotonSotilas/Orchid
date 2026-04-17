//! Optional heavier optimization pass set.

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Tier1Pass {
    GlobalValueNumbering,
    Sccp,
    InlineSmallFunctions,
}

#[cfg(test)]
mod tests {
    use super::Tier1Pass;

    #[test]
    fn tier1_includes_sccp() {
        assert!(matches!(Tier1Pass::Sccp, Tier1Pass::Sccp));
    }
}
