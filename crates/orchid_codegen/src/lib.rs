//! Native code generation from Orchid IR.
//!
//! Codegen is staged conservatively: the default path runs the IR verifier, then
//! emits only small, explicitly documented instruction sequences. Raw bytes are
//! not packaged as ELF yet and are not safe to jump into from arbitrary C code
//! without a calling convention and loader story.

mod lower_x86_64_tier0;

pub mod backend;
pub mod error;
pub mod isel;
pub mod options;
pub mod regalloc;
pub mod target;

pub use backend::Codegen;
pub use error::CodegenError;
pub use orchid_obj::{ElfBuildError, Relocation, TextSymbol};
pub use options::{CompileOptions, CompileOutput, CpuArch, CpuSubset};

#[cfg(test)]
mod tests {
    use crate::Codegen;

    #[test]
    fn codegen_is_constructible() {
        let _ = Codegen::default();
    }
}
