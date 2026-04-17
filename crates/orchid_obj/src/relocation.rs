//! Relocation records used during object emission.

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Relocation {
    pub offset: u64,
    pub symbol: String,
}

#[cfg(test)]
mod tests {
    use super::Relocation;

    #[test]
    fn relocation_tracks_symbol_name() {
        let relocation = Relocation {
            offset: 4,
            symbol: "func".to_string(),
        };
        assert_eq!(relocation.symbol, "func");
    }
}
