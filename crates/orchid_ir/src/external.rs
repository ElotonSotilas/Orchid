//! Symbols resolved at link time (no IR body in this module).

/// Declares a function implemented outside the Orchid object (for example a libc entry).
///
/// The [`link_name`](Self::link_name) is the symbol name written into relocations and the
/// object file’s symbol table as an undefined global, so it must match the linker-visible name
/// (for example `"printf"`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExternalFunction {
    link_name: String,
}

impl ExternalFunction {
    pub fn new(link_name: impl Into<String>) -> Self {
        Self {
            link_name: link_name.into(),
        }
    }

    pub fn link_name(&self) -> &str {
        &self.link_name
    }
}

#[cfg(test)]
mod tests {
    use super::ExternalFunction;

    #[test]
    fn link_name_round_trip() {
        let e = ExternalFunction::new("puts");
        assert_eq!(e.link_name(), "puts");
    }
}
