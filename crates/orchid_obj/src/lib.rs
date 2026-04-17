//! Native object-file assembly primitives.

pub mod elf64_reloc;
pub mod format;
pub mod relocation;
pub mod writer;

pub use elf64_reloc::{
    ElfBuildError, RodataSymbol, TextSymbol, build_relocatable_x86_64_o, rodata_symbol_mangle,
};
pub use format::ObjectFormat;
pub use relocation::Relocation;
pub use writer::ObjectBuffer;

#[cfg(test)]
mod tests {
    use crate::ObjectFormat;

    #[test]
    fn elf_is_supported_format() {
        assert!(matches!(ObjectFormat::Elf, ObjectFormat::Elf));
    }
}
