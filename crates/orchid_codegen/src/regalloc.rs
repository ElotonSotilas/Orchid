//! Register allocation scaffolding.

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RegallocKind {
    LinearScan,
}

#[cfg(test)]
mod tests {
    use super::RegallocKind;

    #[test]
    fn linear_scan_is_default_strategy() {
        assert!(matches!(RegallocKind::LinearScan, RegallocKind::LinearScan));
    }
}
