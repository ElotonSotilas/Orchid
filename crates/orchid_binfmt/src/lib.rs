//! Binary container format for Orchid IR.

pub mod const_pool;
pub mod format;
pub mod function_bodies;
pub mod reader;
pub mod section;
pub mod symbol_table;
pub mod type_table;
pub mod writer;

pub use format::FileHeader;
pub use reader::{ReadError, read_graph, read_graph_strict};
pub use section::SectionHeader;
pub use writer::{WriteError, write_graph};
use orchid_ir::graph::SymbolGraph;
use orchid_verify::{Verifier, VerifyError};

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ReadVerifyError {
    Read(ReadError),
    Verify(VerifyError),
}

pub fn read_and_verify_graph(bytes: &[u8]) -> Result<SymbolGraph, ReadVerifyError> {
    let graph = read_graph(bytes).map_err(ReadVerifyError::Read)?;
    Verifier::default()
        .verify(&graph)
        .map_err(ReadVerifyError::Verify)?;
    Ok(graph)
}

pub fn read_and_verify_graph_strict(bytes: &[u8]) -> Result<SymbolGraph, ReadVerifyError> {
    let graph = read_graph_strict(bytes).map_err(ReadVerifyError::Read)?;
    Verifier::default()
        .verify(&graph)
        .map_err(ReadVerifyError::Verify)?;
    Ok(graph)
}

#[cfg(test)]
mod tests {
    use crate::FileHeader;

    #[test]
    fn header_uses_expected_magic() {
        assert_eq!(FileHeader::MAGIC, *b"ORCHIR\0\0");
    }
}
