//! Verification entry points for Orchid IR.

pub mod diagnostics;
pub mod rules;
pub mod verifier;

pub use diagnostics::code as VerifyCode;
pub use diagnostics::{VerifyError, VerifyLocation};
pub use verifier::Verifier;

#[cfg(test)]
mod tests {
    use crate::Verifier;
    use orchid_ir::SymbolGraph;

    #[test]
    fn verifier_accepts_empty_graph() {
        let verifier = Verifier::default();
        let graph = SymbolGraph::new();
        assert!(verifier.verify(&graph).is_ok());
    }
}
