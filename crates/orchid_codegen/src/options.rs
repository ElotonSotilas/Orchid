//! Compile-time options for the codegen driver.

use crate::target::TargetIsa;
use orchid_ir::constant::ConstantValue;
use orchid_ir::graph::{SymbolData, SymbolGraph};
use orchid_obj::{
    ElfBuildError, ObjectBuffer, Relocation, RodataSymbol, TextSymbol, build_relocatable_x86_64_o,
    rodata_symbol_mangle,
};

/// CPU architecture selector used for feature-policy and diagnostics.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CpuArch {
    X86_64,
    Aarch64,
}

/// Requested CPU subset/codename profile.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CpuSubset {
    /// Conservative baseline profile.
    Baseline,
    /// x86-64-v2 profile (SSE4.2/POPCNT-era baseline uplift).
    X86_64V2,
    /// x86-64-v3 profile (AVX/AVX2/BMI-era uplift).
    X86_64V3,
    /// x86-64 profile approximating Intel Haswell-era capabilities.
    Haswell,
    /// x86-64 profile approximating Intel Skylake-era capabilities.
    Skylake,
    /// x86-64 profile approximating AMD Zen 2 capabilities.
    Znver2,
    /// AArch64 Armv8-A generic profile.
    Armv8A,
    /// AArch64 profile approximating Neoverse N1 capabilities.
    NeoverseN1,
}

impl CpuSubset {
    pub fn as_str(self) -> &'static str {
        match self {
            CpuSubset::Baseline => "baseline",
            CpuSubset::X86_64V2 => "x86-64-v2",
            CpuSubset::X86_64V3 => "x86-64-v3",
            CpuSubset::Haswell => "haswell",
            CpuSubset::Skylake => "skylake",
            CpuSubset::Znver2 => "znver2",
            CpuSubset::Armv8A => "armv8-a",
            CpuSubset::NeoverseN1 => "neoverse-n1",
        }
    }

    /// Whether AtomicRmw ops are available either natively or via compatibility fallback.
    pub fn supports_x86_64_atomic_rmw(self) -> bool {
        matches!(
            self,
            CpuSubset::Baseline
                | CpuSubset::X86_64V2
                | CpuSubset::X86_64V3
                | CpuSubset::Haswell
                | CpuSubset::Skylake
                | CpuSubset::Znver2
        )
    }

    /// Whether scalar floating-point behavior is available either natively or via compatibility fallback.
    pub fn supports_x86_64_scalar_fp(self) -> bool {
        matches!(
            self,
            CpuSubset::Baseline
                | CpuSubset::X86_64V2
                | CpuSubset::X86_64V3
                | CpuSubset::Haswell
                | CpuSubset::Skylake
                | CpuSubset::Znver2
        )
    }

    /// Whether x86-64 vector/SIMD native tiers are available.
    pub fn supports_x86_64_vector_simd_native(self) -> bool {
        matches!(
            self,
            CpuSubset::X86_64V2
                | CpuSubset::X86_64V3
                | CpuSubset::Haswell
                | CpuSubset::Skylake
                | CpuSubset::Znver2
        )
    }

    /// Whether scalar floating-point can be emitted via the native fast path.
    pub fn supports_x86_64_scalar_fp_native(self) -> bool {
        self.supports_x86_64_vector_simd_native()
    }

    /// Whether atomic RMW can be emitted via the native fast path.
    pub fn supports_x86_64_atomic_rmw_native(self) -> bool {
        self.supports_x86_64_vector_simd_native()
    }

    pub fn is_compatible_with_arch(self, arch: CpuArch) -> bool {
        match arch {
            CpuArch::X86_64 => matches!(
                self,
                CpuSubset::Baseline
                    | CpuSubset::X86_64V2
                    | CpuSubset::X86_64V3
                    | CpuSubset::Haswell
                    | CpuSubset::Skylake
                    | CpuSubset::Znver2
            ),
            CpuArch::Aarch64 => matches!(
                self,
                CpuSubset::Baseline | CpuSubset::Armv8A | CpuSubset::NeoverseN1
            ),
        }
    }
}

/// User-tunable options for [`crate::Codegen::compile`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CompileOptions {
    /// Object / ABI target for lowering.
    pub target: TargetIsa,
    /// Requested architecture profile.
    pub arch: CpuArch,
    /// Requested subset/codename profile.
    pub subset: CpuSubset,
    /// When `true`, run [`orchid_verify::Verifier::verify`] before emitting bytes.
    pub verify_ir: bool,
}

impl Default for CompileOptions {
    fn default() -> Self {
        Self {
            target: TargetIsa::X86_64SysVElf,
            arch: CpuArch::X86_64,
            subset: CpuSubset::Baseline,
            verify_ir: true,
        }
    }
}

/// Successful output of [`crate::Codegen::compile`].
///
/// `object.bytes` holds raw machine code for the supported tier; it is **not** a
/// finished ELF relocatable yet. Do not execute it unless you also provide a
/// loader, relocations, and a defined calling convention for your entry symbol.
///
/// [`Relocation`] entries describe **absolute** 64-bit fixups at `offset` into
/// `object.bytes` (e.g. the immediate of a `movabs rax, imm64` placeholder).
///
/// [`CompileOutput::rodata`] holds static [`ConstantValue::Bytes`] globals emitted into `.rodata`.
#[derive(Debug, Clone)]
pub struct CompileOutput {
    pub object: ObjectBuffer,
    pub relocations: Vec<Relocation>,
    pub function_symbols: Vec<TextSymbol>,
    pub rodata: Vec<RodataSymbol>,
}

impl CompileOutput {
    /// Wrap machine bytes in a minimal **ELF64 ET_REL** object (`.text` + `.rela.text` / symtab).
    pub fn to_elf64_relocatable_x86_64(&self) -> Result<Vec<u8>, ElfBuildError> {
        build_relocatable_x86_64_o(
            &self.object.bytes,
            &self.relocations,
            &self.function_symbols,
            &self.rodata,
        )
    }
}

/// Collects pointer-typed byte constants for the ELF `.rodata` section (see [`rodata_symbol_mangle`]).
pub fn collect_rodata_symbols(graph: &SymbolGraph) -> Vec<RodataSymbol> {
    let mut rows: Vec<(u64, Vec<u8>)> = Vec::new();
    for node in graph.symbols() {
        if let SymbolData::Constant(c) = node.data() {
            if let ConstantValue::Bytes(b) = c.value() {
                if matches!(
                    c.ty(),
                    orchid_ir::types::Type::RawPtr | orchid_ir::types::Type::CapPtr
                ) {
                    rows.push((node.id().0, b.clone()));
                }
            }
        }
    }
    rows.sort_by(|a, b| a.0.cmp(&b.0));
    rows
        .into_iter()
        .map(|(id, bytes)| RodataSymbol {
            name: rodata_symbol_mangle(id),
            bytes,
            align: 16,
        })
        .collect()
}
