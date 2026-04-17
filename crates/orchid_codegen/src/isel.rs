//! Instruction selection scaffolding.

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IselMode {
    Fast,
    Balanced,
}

#[cfg(test)]
mod tests {
    use super::IselMode;

    #[test]
    fn fast_mode_is_available() {
        assert!(matches!(IselMode::Fast, IselMode::Fast));
    }
}
