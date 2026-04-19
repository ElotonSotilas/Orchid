//! Backend coordinator from IR to machine code bytes.

use crate::error::CodegenError;
use crate::lower_x86_64_tier0;
use crate::options::{collect_rodata_symbols, CompileOptions, CompileOutput, CpuArch};
use crate::target::TargetIsa;
use orchid_ir::SymbolGraph;
use orchid_ir::graph::SymbolData;
use orchid_ir::instruction::{Instruction, Opcode};
use orchid_ir::types::Type;
use orchid_obj::ObjectBuffer;
use orchid_verify::Verifier;

#[derive(Debug, Default, Clone)]
pub struct Codegen;

impl Codegen {
    /// Lower verified IR to machine code according to [`CompileOptions`].
    ///
    /// The default [`CompileOptions`] run the IR verifier first and target x86-64
    /// System V. Emitted bytes are a **tier-0 machine blob** (see
    /// [`CompileOutput`]); they are not a loadable ELF object yet.
    pub fn compile(
        &self,
        graph: &SymbolGraph,
        options: &CompileOptions,
    ) -> Result<CompileOutput, CodegenError> {
        if options.verify_ir {
            Verifier.verify(graph)?;
        }
        if !options.subset.is_compatible_with_arch(options.arch) {
            return Err(CodegenError::unsupported(
                "",
                format!(
                    "subset `{}` is not compatible with arch {:?}",
                    options.subset.as_str(),
                    options.arch
                ),
            ));
        }

        match options.target {
            TargetIsa::X86_64SysVElf => {
                if options.arch != CpuArch::X86_64 {
                    return Err(CodegenError::unsupported(
                        "",
                        "target/arch mismatch: x86_64 target requires arch=x86_64",
                    ));
                }
                enforce_x86_64_subset_policy(graph, options)?;
                let mut bytes = Vec::new();
                let mut relocations = Vec::new();
                let mut function_symbols = Vec::new();
                let lowering_config = lower_x86_64_tier0::LoweringConfig {
                    prefer_scalar_fp_fallback: !options.subset.supports_x86_64_scalar_fp_native(),
                    prefer_atomic_rmw_fallback: !options.subset.supports_x86_64_atomic_rmw_native(),
                    prefer_vector_simd_native: options.subset.supports_x86_64_vector_simd_native(),
                    multiblock_phi_ret: None,
                };
                lower_x86_64_tier0::append_compiled_functions(
                    graph,
                    &mut bytes,
                    &mut relocations,
                    &mut function_symbols,
                    &lowering_config,
                )?;
                Ok(CompileOutput {
                    object: ObjectBuffer { bytes },
                    relocations,
                    function_symbols,
                    rodata: collect_rodata_symbols(graph),
                })
            }
            TargetIsa::Aarch64Elf => Err(CodegenError::unsupported(
                "",
                "AArch64 lowering is not implemented yet (only stubs exist)",
            )),
        }
    }
}

fn enforce_x86_64_subset_policy(
    graph: &SymbolGraph,
    options: &CompileOptions,
) -> Result<(), CodegenError> {
    for node in graph.symbols() {
        let SymbolData::Function(function) = node.data() else {
            continue;
        };
        for block in function.blocks() {
            for inst in block.instructions() {
                if matches!(
                    inst.opcode,
                    Opcode::AtomicAdd | Opcode::AtomicSub | Opcode::CmpXchg
                ) && !options.subset.supports_x86_64_atomic_rmw()
                {
                    return Err(CodegenError::unsupported(
                        function.name(),
                        format!(
                            "opcode {:?} requires subset >= x86-64-v2 (or codename profile), got `{}`",
                            inst.opcode,
                            options.subset.as_str()
                        ),
                    ));
                }
                if instruction_uses_x86_64_scalar_fp(inst, graph)
                    && !options.subset.supports_x86_64_scalar_fp()
                {
                    return Err(CodegenError::unsupported(
                        function.name(),
                        format!(
                            "opcode {:?} with scalar floating-point behavior requires subset >= x86-64-v2 (or codename profile), got `{}`",
                            inst.opcode,
                            options.subset.as_str()
                        ),
                    ));
                }
            }
        }
    }
    Ok(())
}

fn symbol_type_from_operand(
    graph: &SymbolGraph,
    operand: &orchid_ir::instruction::Operand,
) -> Option<orchid_ir::types::Type> {
    let orchid_ir::instruction::Operand::Symbol(sym_id) = operand else {
        return None;
    };
    graph
        .symbols()
        .iter()
        .find(|n| n.id() == *sym_id)
        .and_then(|n| match n.data() {
            SymbolData::Constant(c) => Some(c.ty()),
            SymbolData::ImportedValue(i) => Some(i.ty()),
            SymbolData::Function(_)
            | SymbolData::ExternalFunction(_)
            | SymbolData::InlineAsm(_) => None,
        })
}

fn instruction_uses_x86_64_scalar_fp(inst: &Instruction, graph: &SymbolGraph) -> bool {
    if matches!(inst.ty, Type::F32 | Type::F64) {
        return true;
    }
    if matches!(
        inst.opcode,
        Opcode::CmpEq
            | Opcode::CmpNe
            | Opcode::CmpLt
            | Opcode::CmpLe
            | Opcode::CmpGt
            | Opcode::CmpGe
    ) {
        return inst
            .operands
            .iter()
            .filter_map(|op| symbol_type_from_operand(graph, op))
            .any(|ty| matches!(ty, Type::F32 | Type::F64));
    }
    if matches!(inst.opcode, Opcode::Cast) {
        return inst
            .operands
            .first()
            .and_then(|op| symbol_type_from_operand(graph, op))
            .map(|ty| matches!(ty, Type::F32 | Type::F64))
            .unwrap_or(false);
    }
    false
}

#[cfg(test)]
mod tests {
    use super::Codegen;
    use crate::error::CodegenError;
    use crate::options::{CompileOptions, CpuSubset};
    use crate::target::TargetIsa;
    use orchid_ir::Constant;
    use orchid_ir::block::{Block, BlockId};
    use orchid_ir::function::Function;
    use orchid_ir::graph::SymbolGraph;
    use orchid_ir::instruction::{Instruction, Opcode, Operand};
    use orchid_ir::types::{Type, VectorDesc, VectorElem};
    use orchid_ir::value::ValueId;

    fn graph_returning_const_i64(value: i64) -> SymbolGraph {
        let mut graph = SymbolGraph::new();
        let ns = graph.add_namespace("m");
        let k = graph.add_constant_symbol(Constant::i64(value));
        graph.attach_symbol_to_namespace(ns, k).expect("attach");

        let mut function = Function::new("f");
        let mut block = Block::new(BlockId(0));
        block.append_instruction(Instruction::ret(Operand::Symbol(k)));
        function.add_block(block);
        let f = graph.add_function_symbol(function);
        graph.attach_symbol_to_namespace(ns, f).expect("attach");
        graph
    }

    fn opts_x86_64_v2() -> CompileOptions {
        let mut opts = CompileOptions::default();
        opts.subset = CpuSubset::X86_64V2;
        opts
    }

    fn opts_x86_64_baseline() -> CompileOptions {
        let mut opts = CompileOptions::default();
        opts.subset = CpuSubset::Baseline;
        opts
    }

    #[test]
    fn compile_vbroadcast_f32x4_native_uses_shufps_splat_baseline_uses_stack_lane_splat() {
        let v_ty = Type::Vector(VectorDesc::new(VectorElem::F32, 4).expect("f32x4"));
        let codegen = Codegen;
        let mut graph = SymbolGraph::new();
        let ns = graph.add_namespace("m");
        let k = graph.add_constant_symbol(Constant::f32(1.0));
        graph.attach_symbol_to_namespace(ns, k).expect("attach");

        let mut function = Function::new("f");
        let mut block = Block::new(BlockId(0));
        block.append_instruction(Instruction {
            opcode: Opcode::VBroadcast,
            ty: v_ty,
            result: Some(ValueId(0)),
            operands: vec![Operand::Symbol(k)],
            mem_flags: 0,
            mem_order: 0,
            mem_align: 0,
        });
        block.append_instruction(Instruction::ret(Operand::Value(ValueId(0))));
        function.add_block(block);
        let f = graph.add_function_symbol(function);
        graph.attach_symbol_to_namespace(ns, f).expect("attach");

        let native = codegen.compile(&graph, &opts_x86_64_v2()).expect("compile");
        assert!(
            native
                .object
                .bytes
                .windows(4)
                .any(|w| w == [0x0F, 0xC0, 0xC0, 0x00]),
            "expected shufps xmm0,xmm0,0 in native vbroadcast path: {:?}",
            native.object.bytes
        );

        let scalar = codegen.compile(&graph, &opts_x86_64_baseline()).expect("compile");
        assert!(
            scalar
                .object
                .bytes
                .windows(3)
                .any(|w| w == [0xF3, 0x0F, 0x6F]),
            "expected scalar vbroadcast fallback to load xmm from stack with movdqu: {:?}",
            scalar.object.bytes
        );
        assert!(
            !scalar
                .object
                .bytes
                .windows(4)
                .any(|w| w == [0x0F, 0xC0, 0xC0, 0x00]),
            "baseline subset should not emit shufps splat for vbroadcast"
        );
    }

    #[test]
    fn compile_tier0_ret_i64_constant_emits_movabs_and_ret() {
        let codegen = Codegen;
        let graph = graph_returning_const_i64(7);
        let out = codegen.compile(&graph, &opts_x86_64_v2()).expect("compile");

        let expected: Vec<u8> = {
            let mut v = vec![0x48, 0xB8];
            v.extend_from_slice(&7i64.to_le_bytes());
            v.push(0xC3);
            v
        };
        assert_eq!(out.object.bytes, expected);
        assert!(out.relocations.is_empty());
        assert_eq!(out.function_symbols.len(), 1);
        assert_eq!(out.function_symbols[0].name, "f");
        assert_eq!(out.function_symbols[0].offset, 0);
        assert_eq!(out.function_symbols[0].size, expected.len() as u64);
    }

    #[test]
    fn compile_add_two_i64_constants_then_ret_emits_add_sequence() {
        let codegen = Codegen;
        let mut graph = SymbolGraph::new();
        let ns = graph.add_namespace("m");
        let a = graph.add_constant_symbol(Constant::i64(3));
        let b = graph.add_constant_symbol(Constant::i64(4));
        graph.attach_symbol_to_namespace(ns, a).expect("attach");
        graph.attach_symbol_to_namespace(ns, b).expect("attach");

        let mut function = Function::new("f");
        let mut block = Block::new(BlockId(0));
        block.append_instruction(Instruction {
            opcode: Opcode::Add,
            ty: Type::I64,
            result: Some(ValueId(0)),
            operands: vec![Operand::Symbol(a), Operand::Symbol(b)],
            mem_flags: 0,
            mem_order: 0,
            mem_align: 0,
        });
        block.append_instruction(Instruction::ret(Operand::Value(ValueId(0))));
        function.add_block(block);
        let f = graph.add_function_symbol(function);
        graph.attach_symbol_to_namespace(ns, f).expect("attach");

        let out = codegen.compile(&graph, &opts_x86_64_v2()).expect("compile");

        let mut want = Vec::new();
        want.extend_from_slice(&[0x48, 0xB8]);
        want.extend_from_slice(&3i64.to_le_bytes());
        want.extend_from_slice(&[0x48, 0x05]);
        want.extend_from_slice(&4i32.to_le_bytes());
        want.push(0xC3);
        assert_eq!(out.object.bytes, want);
        assert!(out.relocations.is_empty());
        assert_eq!(out.function_symbols.len(), 1);
        assert_eq!(out.function_symbols[0].name, "f");
    }

    #[test]
    fn compile_add_with_large_second_operand_uses_rcx() {
        let codegen = Codegen;
        let mut graph = SymbolGraph::new();
        let ns = graph.add_namespace("m");
        let a = graph.add_constant_symbol(Constant::i64(1));
        let b = graph.add_constant_symbol(Constant::i64(0x1_0000_0000));
        graph.attach_symbol_to_namespace(ns, a).expect("attach");
        graph.attach_symbol_to_namespace(ns, b).expect("attach");

        let mut function = Function::new("f");
        let mut block = Block::new(BlockId(0));
        block.append_instruction(Instruction {
            opcode: Opcode::Add,
            ty: Type::I64,
            result: Some(ValueId(0)),
            operands: vec![Operand::Symbol(a), Operand::Symbol(b)],
            mem_flags: 0,
            mem_order: 0,
            mem_align: 0,
        });
        block.append_instruction(Instruction::ret(Operand::Value(ValueId(0))));
        function.add_block(block);
        let f = graph.add_function_symbol(function);
        graph.attach_symbol_to_namespace(ns, f).expect("attach");

        let out = codegen.compile(&graph, &opts_x86_64_v2()).expect("compile");

        let mut want = Vec::new();
        want.extend_from_slice(&[0x48, 0xB8]);
        want.extend_from_slice(&1i64.to_le_bytes());
        want.extend_from_slice(&[0x48, 0xB9]);
        want.extend_from_slice(&0x1_0000_0000i64.to_le_bytes());
        want.extend_from_slice(&[0x48, 0x01, 0xC8]);
        want.push(0xC3);
        assert_eq!(out.object.bytes, want);
        assert_eq!(out.function_symbols.len(), 1);
        assert_eq!(out.function_symbols[0].name, "f");
    }

    #[test]
    fn compile_sub_two_i64_constants_then_ret_emits_sub_sequence() {
        let codegen = Codegen;
        let mut graph = SymbolGraph::new();
        let ns = graph.add_namespace("m");
        let a = graph.add_constant_symbol(Constant::i64(9));
        let b = graph.add_constant_symbol(Constant::i64(4));
        graph.attach_symbol_to_namespace(ns, a).expect("attach");
        graph.attach_symbol_to_namespace(ns, b).expect("attach");

        let mut function = Function::new("f");
        let mut block = Block::new(BlockId(0));
        block.append_instruction(Instruction {
            opcode: Opcode::Sub,
            ty: Type::I64,
            result: Some(ValueId(0)),
            operands: vec![Operand::Symbol(a), Operand::Symbol(b)],
            mem_flags: 0,
            mem_order: 0,
            mem_align: 0,
        });
        block.append_instruction(Instruction::ret(Operand::Value(ValueId(0))));
        function.add_block(block);
        let f = graph.add_function_symbol(function);
        graph.attach_symbol_to_namespace(ns, f).expect("attach");

        let out = codegen.compile(&graph, &opts_x86_64_v2()).expect("compile");

        let mut want = Vec::new();
        want.extend_from_slice(&[0x48, 0xB8]);
        want.extend_from_slice(&9i64.to_le_bytes());
        want.extend_from_slice(&[0x48, 0x2D]);
        want.extend_from_slice(&4i32.to_le_bytes());
        want.push(0xC3);
        assert_eq!(out.object.bytes, want);
        assert!(out.relocations.is_empty());
    }

    #[test]
    fn compile_sub_with_large_second_operand_uses_rcx() {
        let codegen = Codegen;
        let mut graph = SymbolGraph::new();
        let ns = graph.add_namespace("m");
        let a = graph.add_constant_symbol(Constant::i64(7));
        let b = graph.add_constant_symbol(Constant::i64(0x1_0000_0000));
        graph.attach_symbol_to_namespace(ns, a).expect("attach");
        graph.attach_symbol_to_namespace(ns, b).expect("attach");

        let mut function = Function::new("f");
        let mut block = Block::new(BlockId(0));
        block.append_instruction(Instruction {
            opcode: Opcode::Sub,
            ty: Type::I64,
            result: Some(ValueId(0)),
            operands: vec![Operand::Symbol(a), Operand::Symbol(b)],
            mem_flags: 0,
            mem_order: 0,
            mem_align: 0,
        });
        block.append_instruction(Instruction::ret(Operand::Value(ValueId(0))));
        function.add_block(block);
        let f = graph.add_function_symbol(function);
        graph.attach_symbol_to_namespace(ns, f).expect("attach");

        let out = codegen.compile(&graph, &opts_x86_64_v2()).expect("compile");

        let mut want = Vec::new();
        want.extend_from_slice(&[0x48, 0xB8]);
        want.extend_from_slice(&7i64.to_le_bytes());
        want.extend_from_slice(&[0x48, 0xB9]);
        want.extend_from_slice(&0x1_0000_0000i64.to_le_bytes());
        want.extend_from_slice(&[0x48, 0x29, 0xC8, 0xC3]);
        assert_eq!(out.object.bytes, want);
    }

    #[test]
    fn compile_mul_two_i64_constants_then_ret_emits_imul_sequence() {
        let codegen = Codegen;
        let mut graph = SymbolGraph::new();
        let ns = graph.add_namespace("m");
        let a = graph.add_constant_symbol(Constant::i64(6));
        let b = graph.add_constant_symbol(Constant::i64(7));
        graph.attach_symbol_to_namespace(ns, a).expect("attach");
        graph.attach_symbol_to_namespace(ns, b).expect("attach");

        let mut function = Function::new("f");
        let mut block = Block::new(BlockId(0));
        block.append_instruction(Instruction {
            opcode: Opcode::Mul,
            ty: Type::I64,
            result: Some(ValueId(0)),
            operands: vec![Operand::Symbol(a), Operand::Symbol(b)],
            mem_flags: 0,
            mem_order: 0,
            mem_align: 0,
        });
        block.append_instruction(Instruction::ret(Operand::Value(ValueId(0))));
        function.add_block(block);
        let f = graph.add_function_symbol(function);
        graph.attach_symbol_to_namespace(ns, f).expect("attach");

        let out = codegen.compile(&graph, &opts_x86_64_v2()).expect("compile");

        let mut want = Vec::new();
        want.extend_from_slice(&[0x48, 0xB8]);
        want.extend_from_slice(&6i64.to_le_bytes());
        want.extend_from_slice(&[0x48, 0x69, 0xC0]);
        want.extend_from_slice(&7i32.to_le_bytes());
        want.push(0xC3);
        assert_eq!(out.object.bytes, want);
        assert!(out.relocations.is_empty());
    }

    #[test]
    fn compile_mul_with_large_second_operand_uses_rcx() {
        let codegen = Codegen;
        let mut graph = SymbolGraph::new();
        let ns = graph.add_namespace("m");
        let a = graph.add_constant_symbol(Constant::i64(3));
        let b = graph.add_constant_symbol(Constant::i64(0x1_0000_0000));
        graph.attach_symbol_to_namespace(ns, a).expect("attach");
        graph.attach_symbol_to_namespace(ns, b).expect("attach");

        let mut function = Function::new("f");
        let mut block = Block::new(BlockId(0));
        block.append_instruction(Instruction {
            opcode: Opcode::Mul,
            ty: Type::I64,
            result: Some(ValueId(0)),
            operands: vec![Operand::Symbol(a), Operand::Symbol(b)],
            mem_flags: 0,
            mem_order: 0,
            mem_align: 0,
        });
        block.append_instruction(Instruction::ret(Operand::Value(ValueId(0))));
        function.add_block(block);
        let f = graph.add_function_symbol(function);
        graph.attach_symbol_to_namespace(ns, f).expect("attach");

        let out = codegen.compile(&graph, &opts_x86_64_v2()).expect("compile");

        let mut want = Vec::new();
        want.extend_from_slice(&[0x48, 0xB8]);
        want.extend_from_slice(&3i64.to_le_bytes());
        want.extend_from_slice(&[0x48, 0xB9]);
        want.extend_from_slice(&0x1_0000_0000i64.to_le_bytes());
        want.extend_from_slice(&[0x48, 0x0F, 0xAF, 0xC1, 0xC3]);
        assert_eq!(out.object.bytes, want);
    }

    #[test]
    fn compile_add_i32_then_ret_emits_32bit_sequence() {
        let codegen = Codegen;
        let mut graph = SymbolGraph::new();
        let ns = graph.add_namespace("m");
        let a = graph.add_constant_symbol(Constant::i32(7));
        let b = graph.add_constant_symbol(Constant::i32(9));
        graph.attach_symbol_to_namespace(ns, a).expect("attach");
        graph.attach_symbol_to_namespace(ns, b).expect("attach");

        let mut function = Function::new("f");
        let mut block = Block::new(BlockId(0));
        block.append_instruction(Instruction {
            opcode: Opcode::Add,
            ty: Type::I32,
            result: Some(ValueId(0)),
            operands: vec![Operand::Symbol(a), Operand::Symbol(b)],
            mem_flags: 0,
            mem_order: 0,
            mem_align: 0,
        });
        block.append_instruction(Instruction::ret(Operand::Value(ValueId(0))));
        function.add_block(block);
        let f = graph.add_function_symbol(function);
        graph.attach_symbol_to_namespace(ns, f).expect("attach");

        let out = codegen.compile(&graph, &opts_x86_64_v2()).expect("compile");
        let mut want = vec![0xB8];
        want.extend_from_slice(&7i32.to_le_bytes());
        want.push(0x05);
        want.extend_from_slice(&9i32.to_le_bytes());
        want.push(0xC3);
        assert_eq!(out.object.bytes, want);
    }

    #[test]
    fn compile_mul_f32_then_ret_emits_sse_sequence() {
        let codegen = Codegen;
        let mut graph = SymbolGraph::new();
        let ns = graph.add_namespace("m");
        let a = graph.add_constant_symbol(Constant::f32(1.0));
        let b = graph.add_constant_symbol(Constant::f32(2.0));
        graph.attach_symbol_to_namespace(ns, a).expect("attach");
        graph.attach_symbol_to_namespace(ns, b).expect("attach");

        let mut function = Function::new("f");
        let mut block = Block::new(BlockId(0));
        block.append_instruction(Instruction {
            opcode: Opcode::Mul,
            ty: Type::F32,
            result: Some(ValueId(0)),
            operands: vec![Operand::Symbol(a), Operand::Symbol(b)],
            mem_flags: 0,
            mem_order: 0,
            mem_align: 0,
        });
        block.append_instruction(Instruction::ret(Operand::Value(ValueId(0))));
        function.add_block(block);
        let f = graph.add_function_symbol(function);
        graph.attach_symbol_to_namespace(ns, f).expect("attach");

        let out = codegen.compile(&graph, &opts_x86_64_v2()).expect("compile");
        let mut want = vec![0xB8];
        want.extend_from_slice(&(0x3F800000u32 as i32).to_le_bytes());
        want.push(0xB9);
        want.extend_from_slice(&(0x40000000u32 as i32).to_le_bytes());
        want.extend_from_slice(&[
            0x66, 0x0F, 0x6E, 0xC0, // movd xmm0,eax
            0x66, 0x0F, 0x6E, 0xC9, // movd xmm1,ecx
            0xF3, 0x0F, 0x59, 0xC1, // mulss xmm0,xmm1
            0x66, 0x0F, 0x7E, 0xC0, // movd eax,xmm0
            0xC3,
        ]);
        assert_eq!(out.object.bytes, want);
    }

    #[test]
    fn compile_div_f64_then_ret_emits_sse_sequence() {
        let codegen = Codegen;
        let mut graph = SymbolGraph::new();
        let ns = graph.add_namespace("m");
        let a = graph.add_constant_symbol(Constant::f64(1.0));
        let b = graph.add_constant_symbol(Constant::f64(2.0));
        graph.attach_symbol_to_namespace(ns, a).expect("attach");
        graph.attach_symbol_to_namespace(ns, b).expect("attach");

        let mut function = Function::new("f");
        let mut block = Block::new(BlockId(0));
        block.append_instruction(Instruction {
            opcode: Opcode::Div,
            ty: Type::F64,
            result: Some(ValueId(0)),
            operands: vec![Operand::Symbol(a), Operand::Symbol(b)],
            mem_flags: 0,
            mem_order: 0,
            mem_align: 0,
        });
        block.append_instruction(Instruction::ret(Operand::Value(ValueId(0))));
        function.add_block(block);
        let f = graph.add_function_symbol(function);
        graph.attach_symbol_to_namespace(ns, f).expect("attach");

        let out = codegen.compile(&graph, &opts_x86_64_v2()).expect("compile");
        let mut want = vec![0x48, 0xB8];
        want.extend_from_slice(&0x3ff0_0000_0000_0000i64.to_le_bytes());
        want.extend_from_slice(&[0x48, 0xB9]);
        want.extend_from_slice(&0x4000_0000_0000_0000i64.to_le_bytes());
        want.extend_from_slice(&[
            0x66, 0x48, 0x0F, 0x6E, 0xC0, // movq xmm0,rax
            0x66, 0x48, 0x0F, 0x6E, 0xC9, // movq xmm1,rcx
            0xF2, 0x0F, 0x5E, 0xC1, // divsd xmm0,xmm1
            0x66, 0x48, 0x0F, 0x7E, 0xC0, // movq rax,xmm0
            0xC3,
        ]);
        assert_eq!(out.object.bytes, want);
    }

    #[test]
    fn compile_shru_i32_then_ret_emits_32bit_shift_sequence() {
        let codegen = Codegen;
        let mut graph = SymbolGraph::new();
        let ns = graph.add_namespace("m");
        let a = graph.add_constant_symbol(Constant::i32(0x80));
        let s = graph.add_constant_symbol(Constant::i32(1));
        graph.attach_symbol_to_namespace(ns, a).expect("attach");
        graph.attach_symbol_to_namespace(ns, s).expect("attach");

        let mut function = Function::new("f");
        let mut block = Block::new(BlockId(0));
        block.append_instruction(Instruction {
            opcode: Opcode::ShrU,
            ty: Type::I32,
            result: Some(ValueId(0)),
            operands: vec![Operand::Symbol(a), Operand::Symbol(s)],
            mem_flags: 0,
            mem_order: 0,
            mem_align: 0,
        });
        block.append_instruction(Instruction::ret(Operand::Value(ValueId(0))));
        function.add_block(block);
        let f = graph.add_function_symbol(function);
        graph.attach_symbol_to_namespace(ns, f).expect("attach");

        let out = codegen.compile(&graph, &opts_x86_64_v2()).expect("compile");
        let mut want = vec![0xB8];
        want.extend_from_slice(&0x80i32.to_le_bytes());
        want.push(0xB9);
        want.extend_from_slice(&1i32.to_le_bytes());
        want.extend_from_slice(&[0xD3, 0xE8, 0xC3]);
        assert_eq!(out.object.bytes, want);
    }

    #[test]
    fn compile_cmpeq_i64_then_ret_emits_integer_cmp_sequence() {
        let codegen = Codegen;
        let mut graph = SymbolGraph::new();
        let ns = graph.add_namespace("m");
        let a = graph.add_constant_symbol(Constant::i64(10));
        let b = graph.add_constant_symbol(Constant::i64(10));
        graph.attach_symbol_to_namespace(ns, a).expect("attach");
        graph.attach_symbol_to_namespace(ns, b).expect("attach");

        let mut function = Function::new("f");
        let mut block = Block::new(BlockId(0));
        block.append_instruction(Instruction {
            opcode: Opcode::CmpEq,
            ty: Type::I32,
            result: Some(ValueId(0)),
            operands: vec![Operand::Symbol(a), Operand::Symbol(b)],
            mem_flags: 0,
            mem_order: 0,
            mem_align: 0,
        });
        block.append_instruction(Instruction::ret(Operand::Value(ValueId(0))));
        function.add_block(block);
        let f = graph.add_function_symbol(function);
        graph.attach_symbol_to_namespace(ns, f).expect("attach");

        let out = codegen.compile(&graph, &opts_x86_64_v2()).expect("compile");
        let mut want = vec![0x48, 0xB8];
        want.extend_from_slice(&10i64.to_le_bytes());
        want.extend_from_slice(&[0x48, 0xB9]);
        want.extend_from_slice(&10i64.to_le_bytes());
        want.extend_from_slice(&[
            0x48, 0x39, 0xC8, // cmp rax, rcx
            0x0F, 0x94, 0xC0, // sete al
            0x0F, 0xB6, 0xC0, // movzx eax, al
            0xC3,
        ]);
        assert_eq!(out.object.bytes, want);
    }

    #[test]
    fn compile_cmplt_f64_then_ret_emits_float_cmp_sequence() {
        let codegen = Codegen;
        let mut graph = SymbolGraph::new();
        let ns = graph.add_namespace("m");
        let a = graph.add_constant_symbol(Constant::f64(1.0));
        let b = graph.add_constant_symbol(Constant::f64(2.0));
        graph.attach_symbol_to_namespace(ns, a).expect("attach");
        graph.attach_symbol_to_namespace(ns, b).expect("attach");

        let mut function = Function::new("f");
        let mut block = Block::new(BlockId(0));
        block.append_instruction(Instruction {
            opcode: Opcode::CmpLt,
            ty: Type::I32,
            result: Some(ValueId(0)),
            operands: vec![Operand::Symbol(a), Operand::Symbol(b)],
            mem_flags: 0,
            mem_order: 0,
            mem_align: 0,
        });
        block.append_instruction(Instruction::ret(Operand::Value(ValueId(0))));
        function.add_block(block);
        let f = graph.add_function_symbol(function);
        graph.attach_symbol_to_namespace(ns, f).expect("attach");

        let out = codegen.compile(&graph, &opts_x86_64_v2()).expect("compile");
        let mut want = vec![0x48, 0xB8];
        want.extend_from_slice(&0x3ff0_0000_0000_0000i64.to_le_bytes());
        want.extend_from_slice(&[0x48, 0xB9]);
        want.extend_from_slice(&0x4000_0000_0000_0000i64.to_le_bytes());
        want.extend_from_slice(&[
            0x66, 0x48, 0x0F, 0x6E, 0xC0, // movq xmm0, rax
            0x66, 0x48, 0x0F, 0x6E, 0xC9, // movq xmm1, rcx
            0x66, 0x0F, 0x2E, 0xC1, // ucomisd xmm0, xmm1
            0x0F, 0x9C, 0xC0, // setl al
            0x0F, 0xB6, 0xC0, // movzx eax, al
            0xC3,
        ]);
        assert_eq!(out.object.bytes, want);
    }

    #[test]
    fn compile_select_i64_then_ret_emits_cmov_sequence() {
        let codegen = Codegen;
        let mut graph = SymbolGraph::new();
        let ns = graph.add_namespace("m");
        let cond = graph.add_constant_symbol(Constant::i32(1));
        let then_v = graph.add_constant_symbol(Constant::i64(22));
        let else_v = graph.add_constant_symbol(Constant::i64(11));
        graph.attach_symbol_to_namespace(ns, cond).expect("attach");
        graph
            .attach_symbol_to_namespace(ns, then_v)
            .expect("attach");
        graph
            .attach_symbol_to_namespace(ns, else_v)
            .expect("attach");

        let mut function = Function::new("f");
        let mut block = Block::new(BlockId(0));
        block.append_instruction(Instruction {
            opcode: Opcode::Select,
            ty: Type::I64,
            result: Some(ValueId(0)),
            operands: vec![
                Operand::Symbol(cond),
                Operand::Symbol(then_v),
                Operand::Symbol(else_v),
            ],
            mem_flags: 0,
            mem_order: 0,
            mem_align: 0,
        });
        block.append_instruction(Instruction::ret(Operand::Value(ValueId(0))));
        function.add_block(block);
        let f = graph.add_function_symbol(function);
        graph.attach_symbol_to_namespace(ns, f).expect("attach");

        let out = codegen.compile(&graph, &opts_x86_64_v2()).expect("compile");
        let mut want = vec![0xB9];
        want.extend_from_slice(&1i32.to_le_bytes());
        want.extend_from_slice(&[0x85, 0xC9]);
        want.extend_from_slice(&[0x48, 0xB8]);
        want.extend_from_slice(&11i64.to_le_bytes());
        want.extend_from_slice(&[0x48, 0xBA]);
        want.extend_from_slice(&22i64.to_le_bytes());
        want.extend_from_slice(&[0x48, 0x0F, 0x45, 0xC2, 0xC3]);
        assert_eq!(out.object.bytes, want);
    }

    #[test]
    fn compile_select_f32_then_ret_emits_cmov_sequence() {
        let codegen = Codegen;
        let mut graph = SymbolGraph::new();
        let ns = graph.add_namespace("m");
        let cond = graph.add_constant_symbol(Constant::i64(0));
        let then_v = graph.add_constant_symbol(Constant::f32(3.0));
        let else_v = graph.add_constant_symbol(Constant::f32(2.0));
        graph.attach_symbol_to_namespace(ns, cond).expect("attach");
        graph
            .attach_symbol_to_namespace(ns, then_v)
            .expect("attach");
        graph
            .attach_symbol_to_namespace(ns, else_v)
            .expect("attach");

        let mut function = Function::new("f");
        let mut block = Block::new(BlockId(0));
        block.append_instruction(Instruction {
            opcode: Opcode::Select,
            ty: Type::F32,
            result: Some(ValueId(0)),
            operands: vec![
                Operand::Symbol(cond),
                Operand::Symbol(then_v),
                Operand::Symbol(else_v),
            ],
            mem_flags: 0,
            mem_order: 0,
            mem_align: 0,
        });
        block.append_instruction(Instruction::ret(Operand::Value(ValueId(0))));
        function.add_block(block);
        let f = graph.add_function_symbol(function);
        graph.attach_symbol_to_namespace(ns, f).expect("attach");

        let out = codegen.compile(&graph, &opts_x86_64_v2()).expect("compile");
        let mut want = vec![0x48, 0xB9];
        want.extend_from_slice(&0i64.to_le_bytes());
        want.extend_from_slice(&[0x48, 0x85, 0xC9]);
        want.push(0xB8);
        want.extend_from_slice(&(2.0f32.to_bits() as i32).to_le_bytes());
        want.push(0xBA);
        want.extend_from_slice(&(3.0f32.to_bits() as i32).to_le_bytes());
        want.extend_from_slice(&[0x0F, 0x45, 0xC2, 0xC3]);
        assert_eq!(out.object.bytes, want);
    }

    #[test]
    fn compile_select_rawptr_then_ret_emits_cmov_with_relocations() {
        let codegen = Codegen;
        let mut graph = SymbolGraph::new();
        let ns = graph.add_namespace("m");
        let cond = graph.add_constant_symbol(Constant::i32(1));
        let then_ptr = graph.add_imported_value_symbol(orchid_ir::ImportedValue::new(
            "std.mem",
            "then_ptr",
            Type::RawPtr,
        ));
        let else_ptr = graph.add_imported_value_symbol(orchid_ir::ImportedValue::new(
            "std.mem",
            "else_ptr",
            Type::RawPtr,
        ));
        graph.attach_symbol_to_namespace(ns, cond).expect("attach");
        graph
            .attach_symbol_to_namespace(ns, then_ptr)
            .expect("attach");
        graph
            .attach_symbol_to_namespace(ns, else_ptr)
            .expect("attach");

        let mut function = Function::new("f");
        let mut block = Block::new(BlockId(0));
        block.append_instruction(Instruction {
            opcode: Opcode::Select,
            ty: Type::RawPtr,
            result: Some(ValueId(0)),
            operands: vec![
                Operand::Symbol(cond),
                Operand::Symbol(then_ptr),
                Operand::Symbol(else_ptr),
            ],
            mem_flags: 0,
            mem_order: 0,
            mem_align: 0,
        });
        block.append_instruction(Instruction::ret(Operand::Value(ValueId(0))));
        function.add_block(block);
        let f = graph.add_function_symbol(function);
        graph.attach_symbol_to_namespace(ns, f).expect("attach");

        let out = codegen.compile(&graph, &opts_x86_64_v2()).expect("compile");
        let mut want = vec![0xB9];
        want.extend_from_slice(&1i32.to_le_bytes());
        want.extend_from_slice(&[0x85, 0xC9]); // test ecx, ecx
        want.extend_from_slice(&[0x48, 0xB8]);
        want.extend_from_slice(&0i64.to_le_bytes());
        want.extend_from_slice(&[0x48, 0xBA]);
        want.extend_from_slice(&0i64.to_le_bytes());
        want.extend_from_slice(&[0x48, 0x0F, 0x45, 0xC2, 0xC3]);
        assert_eq!(out.object.bytes, want);
        assert_eq!(out.relocations.len(), 2);
        assert_eq!(out.relocations[0].offset, 9);
        assert_eq!(out.relocations[0].symbol, "std.mem::else_ptr");
        assert_eq!(out.relocations[1].offset, 19);
        assert_eq!(out.relocations[1].symbol, "std.mem::then_ptr");
    }

    #[test]
    fn compile_select_capptr_then_ret_emits_cmov_with_relocations() {
        let codegen = Codegen;
        let mut graph = SymbolGraph::new();
        let ns = graph.add_namespace("m");
        let cond = graph.add_constant_symbol(Constant::i64(0));
        let then_ptr = graph.add_imported_value_symbol(orchid_ir::ImportedValue::new(
            "std.cap",
            "then_cap",
            Type::CapPtr,
        ));
        let else_ptr = graph.add_imported_value_symbol(orchid_ir::ImportedValue::new(
            "std.cap",
            "else_cap",
            Type::CapPtr,
        ));
        graph.attach_symbol_to_namespace(ns, cond).expect("attach");
        graph
            .attach_symbol_to_namespace(ns, then_ptr)
            .expect("attach");
        graph
            .attach_symbol_to_namespace(ns, else_ptr)
            .expect("attach");

        let mut function = Function::new("f");
        let mut block = Block::new(BlockId(0));
        block.append_instruction(Instruction {
            opcode: Opcode::Select,
            ty: Type::CapPtr,
            result: Some(ValueId(0)),
            operands: vec![
                Operand::Symbol(cond),
                Operand::Symbol(then_ptr),
                Operand::Symbol(else_ptr),
            ],
            mem_flags: 0,
            mem_order: 0,
            mem_align: 0,
        });
        block.append_instruction(Instruction::ret(Operand::Value(ValueId(0))));
        function.add_block(block);
        let f = graph.add_function_symbol(function);
        graph.attach_symbol_to_namespace(ns, f).expect("attach");

        let out = codegen
            .compile(&graph, &CompileOptions::default())
            .expect("compile");
        let mut want = vec![0x48, 0xB9];
        want.extend_from_slice(&0i64.to_le_bytes());
        want.extend_from_slice(&[0x48, 0x85, 0xC9]); // test rcx, rcx
        want.extend_from_slice(&[0x48, 0xB8]);
        want.extend_from_slice(&0i64.to_le_bytes());
        want.extend_from_slice(&[0x48, 0xBA]);
        want.extend_from_slice(&0i64.to_le_bytes());
        want.extend_from_slice(&[0x48, 0x0F, 0x45, 0xC2, 0xC3]);
        assert_eq!(out.object.bytes, want);
        assert_eq!(out.relocations.len(), 2);
        assert_eq!(out.relocations[0].offset, 15);
        assert_eq!(out.relocations[0].symbol, "std.cap::else_cap");
        assert_eq!(out.relocations[1].offset, 25);
        assert_eq!(out.relocations[1].symbol, "std.cap::then_cap");
    }

    #[test]
    fn compile_cast_f64_to_i32_then_ret_constant_folds() {
        let codegen = Codegen;
        let mut graph = SymbolGraph::new();
        let ns = graph.add_namespace("m");
        let src = graph.add_constant_symbol(Constant::f64(5.75));
        graph.attach_symbol_to_namespace(ns, src).expect("attach");

        let mut function = Function::new("f");
        let mut block = Block::new(BlockId(0));
        block.append_instruction(Instruction {
            opcode: Opcode::Cast,
            ty: Type::I32,
            result: Some(ValueId(0)),
            operands: vec![Operand::Symbol(src)],
            mem_flags: 0,
            mem_order: 0,
            mem_align: 0,
        });
        block.append_instruction(Instruction::ret(Operand::Value(ValueId(0))));
        function.add_block(block);
        let f = graph.add_function_symbol(function);
        graph.attach_symbol_to_namespace(ns, f).expect("attach");

        let out = codegen.compile(&graph, &opts_x86_64_v2()).expect("compile");
        let mut want = vec![0xB8];
        want.extend_from_slice(&5i32.to_le_bytes());
        want.push(0xC3);
        assert_eq!(out.object.bytes, want);
    }

    #[test]
    fn compile_cmp_then_select_then_ret_uses_local_condition_value() {
        let codegen = Codegen;
        let mut graph = SymbolGraph::new();
        let ns = graph.add_namespace("m");
        let lhs = graph.add_constant_symbol(Constant::i64(7));
        let rhs = graph.add_constant_symbol(Constant::i64(7));
        let then_v = graph.add_constant_symbol(Constant::i64(101));
        let else_v = graph.add_constant_symbol(Constant::i64(202));
        graph.attach_symbol_to_namespace(ns, lhs).expect("attach");
        graph.attach_symbol_to_namespace(ns, rhs).expect("attach");
        graph
            .attach_symbol_to_namespace(ns, then_v)
            .expect("attach");
        graph
            .attach_symbol_to_namespace(ns, else_v)
            .expect("attach");

        let mut function = Function::new("f");
        let mut block = Block::new(BlockId(0));
        block.append_instruction(Instruction {
            opcode: Opcode::CmpEq,
            ty: Type::I32,
            result: Some(ValueId(0)),
            operands: vec![Operand::Symbol(lhs), Operand::Symbol(rhs)],
            mem_flags: 0,
            mem_order: 0,
            mem_align: 0,
        });
        block.append_instruction(Instruction {
            opcode: Opcode::Select,
            ty: Type::I64,
            result: Some(ValueId(1)),
            operands: vec![
                Operand::Value(ValueId(0)),
                Operand::Symbol(then_v),
                Operand::Symbol(else_v),
            ],
            mem_flags: 0,
            mem_order: 0,
            mem_align: 0,
        });
        block.append_instruction(Instruction::ret(Operand::Value(ValueId(1))));
        function.add_block(block);
        let f = graph.add_function_symbol(function);
        graph.attach_symbol_to_namespace(ns, f).expect("attach");

        let out = codegen
            .compile(&graph, &CompileOptions::default())
            .expect("compile");
        let mut want = vec![0x48, 0xB8];
        want.extend_from_slice(&7i64.to_le_bytes());
        want.extend_from_slice(&[0x48, 0xB9]);
        want.extend_from_slice(&7i64.to_le_bytes());
        want.extend_from_slice(&[
            0x48, 0x39, 0xC8, // cmp rax, rcx
            0x0F, 0x94, 0xC0, // sete al
            0x0F, 0xB6, 0xC0, // movzx eax, al
            0x85, 0xC0, // test eax, eax
            0x48, 0xB8,
        ]);
        want.extend_from_slice(&202i64.to_le_bytes());
        want.extend_from_slice(&[0x48, 0xBA]);
        want.extend_from_slice(&101i64.to_le_bytes());
        want.extend_from_slice(&[0x48, 0x0F, 0x45, 0xC2, 0xC3]);
        assert_eq!(out.object.bytes, want);
    }

    #[test]
    fn compile_cmp_then_select_then_ret_allows_local_then_arm_value() {
        let codegen = Codegen;
        let mut graph = SymbolGraph::new();
        let ns = graph.add_namespace("m");
        let lhs = graph.add_constant_symbol(Constant::i32(9));
        let rhs = graph.add_constant_symbol(Constant::i32(3));
        let else_v = graph.add_constant_symbol(Constant::i32(99));
        graph.attach_symbol_to_namespace(ns, lhs).expect("attach");
        graph.attach_symbol_to_namespace(ns, rhs).expect("attach");
        graph
            .attach_symbol_to_namespace(ns, else_v)
            .expect("attach");

        let mut function = Function::new("f");
        let mut block = Block::new(BlockId(0));
        block.append_instruction(Instruction {
            opcode: Opcode::CmpNe,
            ty: Type::I32,
            result: Some(ValueId(0)),
            operands: vec![Operand::Symbol(lhs), Operand::Symbol(rhs)],
            mem_flags: 0,
            mem_order: 0,
            mem_align: 0,
        });
        block.append_instruction(Instruction {
            opcode: Opcode::Select,
            ty: Type::I32,
            result: Some(ValueId(1)),
            operands: vec![
                Operand::Value(ValueId(0)),
                Operand::Value(ValueId(0)),
                Operand::Symbol(else_v),
            ],
            mem_flags: 0,
            mem_order: 0,
            mem_align: 0,
        });
        block.append_instruction(Instruction::ret(Operand::Value(ValueId(1))));
        function.add_block(block);
        let f = graph.add_function_symbol(function);
        graph.attach_symbol_to_namespace(ns, f).expect("attach");

        let out = codegen
            .compile(&graph, &CompileOptions::default())
            .expect("compile");
        let mut want = vec![0xB8];
        want.extend_from_slice(&9i32.to_le_bytes());
        want.push(0xB9);
        want.extend_from_slice(&3i32.to_le_bytes());
        want.extend_from_slice(&[
            0x39, 0xC8, // cmp eax, ecx
            0x0F, 0x95, 0xC0, // setne al
            0x0F, 0xB6, 0xC0, // movzx eax, al
            0x85, 0xC0, // test eax, eax
            0x89, 0xC2, // mov edx, eax
            0xB8,
        ]);
        want.extend_from_slice(&99i32.to_le_bytes());
        want.extend_from_slice(&[
            0x0F, 0x45, 0xC2, // cmovne eax, edx
            0xC3,
        ]);
        assert_eq!(out.object.bytes, want);
    }

    #[test]
    fn compile_cmp_then_select_then_ret_allows_local_else_arm_value() {
        let codegen = Codegen;
        let mut graph = SymbolGraph::new();
        let ns = graph.add_namespace("m");
        let lhs = graph.add_constant_symbol(Constant::i32(4));
        let rhs = graph.add_constant_symbol(Constant::i32(4));
        let then_v = graph.add_constant_symbol(Constant::i32(7));
        graph.attach_symbol_to_namespace(ns, lhs).expect("attach");
        graph.attach_symbol_to_namespace(ns, rhs).expect("attach");
        graph
            .attach_symbol_to_namespace(ns, then_v)
            .expect("attach");

        let mut function = Function::new("f");
        let mut block = Block::new(BlockId(0));
        block.append_instruction(Instruction {
            opcode: Opcode::CmpEq,
            ty: Type::I32,
            result: Some(ValueId(0)),
            operands: vec![Operand::Symbol(lhs), Operand::Symbol(rhs)],
            mem_flags: 0,
            mem_order: 0,
            mem_align: 0,
        });
        block.append_instruction(Instruction {
            opcode: Opcode::Select,
            ty: Type::I32,
            result: Some(ValueId(1)),
            operands: vec![
                Operand::Value(ValueId(0)),
                Operand::Symbol(then_v),
                Operand::Value(ValueId(0)),
            ],
            mem_flags: 0,
            mem_order: 0,
            mem_align: 0,
        });
        block.append_instruction(Instruction::ret(Operand::Value(ValueId(1))));
        function.add_block(block);
        let f = graph.add_function_symbol(function);
        graph.attach_symbol_to_namespace(ns, f).expect("attach");

        let out = codegen
            .compile(&graph, &CompileOptions::default())
            .expect("compile");
        let mut want = vec![0xB8];
        want.extend_from_slice(&4i32.to_le_bytes());
        want.push(0xB9);
        want.extend_from_slice(&4i32.to_le_bytes());
        want.extend_from_slice(&[
            0x39, 0xC8, // cmp eax, ecx
            0x0F, 0x94, 0xC0, // sete al
            0x0F, 0xB6, 0xC0, // movzx eax, al
            0x85, 0xC0, // test eax, eax
            0xBA,
        ]);
        want.extend_from_slice(&7i32.to_le_bytes());
        want.extend_from_slice(&[
            0x0F, 0x45, 0xC2, // cmovne eax, edx
            0xC3,
        ]);
        assert_eq!(out.object.bytes, want);
    }

    #[test]
    fn compile_cmp_then_select_then_ret_supports_rawptr_arms_with_relocations() {
        let codegen = Codegen;
        let mut graph = SymbolGraph::new();
        let ns = graph.add_namespace("m");
        let lhs = graph.add_constant_symbol(Constant::i32(1));
        let rhs = graph.add_constant_symbol(Constant::i32(1));
        let then_ptr = graph.add_imported_value_symbol(orchid_ir::ImportedValue::new(
            "std.mem",
            "then_ptr",
            Type::RawPtr,
        ));
        let else_ptr = graph.add_imported_value_symbol(orchid_ir::ImportedValue::new(
            "std.mem",
            "else_ptr",
            Type::RawPtr,
        ));
        graph.attach_symbol_to_namespace(ns, lhs).expect("attach");
        graph.attach_symbol_to_namespace(ns, rhs).expect("attach");
        graph
            .attach_symbol_to_namespace(ns, then_ptr)
            .expect("attach");
        graph
            .attach_symbol_to_namespace(ns, else_ptr)
            .expect("attach");

        let mut function = Function::new("f");
        let mut block = Block::new(BlockId(0));
        block.append_instruction(Instruction {
            opcode: Opcode::CmpEq,
            ty: Type::I32,
            result: Some(ValueId(0)),
            operands: vec![Operand::Symbol(lhs), Operand::Symbol(rhs)],
            mem_flags: 0,
            mem_order: 0,
            mem_align: 0,
        });
        block.append_instruction(Instruction {
            opcode: Opcode::Select,
            ty: Type::RawPtr,
            result: Some(ValueId(1)),
            operands: vec![
                Operand::Value(ValueId(0)),
                Operand::Symbol(then_ptr),
                Operand::Symbol(else_ptr),
            ],
            mem_flags: 0,
            mem_order: 0,
            mem_align: 0,
        });
        block.append_instruction(Instruction::ret(Operand::Value(ValueId(1))));
        function.add_block(block);
        let f = graph.add_function_symbol(function);
        graph.attach_symbol_to_namespace(ns, f).expect("attach");

        let out = codegen
            .compile(&graph, &CompileOptions::default())
            .expect("compile");
        let mut want = vec![0xB8];
        want.extend_from_slice(&1i32.to_le_bytes());
        want.push(0xB9);
        want.extend_from_slice(&1i32.to_le_bytes());
        want.extend_from_slice(&[
            0x39, 0xC8, // cmp eax, ecx
            0x0F, 0x94, 0xC0, // sete al
            0x0F, 0xB6, 0xC0, // movzx eax, al
            0x85, 0xC0, // test eax, eax
            0x48, 0xB8,
        ]);
        want.extend_from_slice(&0i64.to_le_bytes());
        want.extend_from_slice(&[0x48, 0xBA]);
        want.extend_from_slice(&0i64.to_le_bytes());
        want.extend_from_slice(&[0x48, 0x0F, 0x45, 0xC2, 0xC3]);
        assert_eq!(out.object.bytes, want);
        assert_eq!(out.relocations.len(), 2);
        assert_eq!(out.relocations[0].offset, 22);
        assert_eq!(out.relocations[0].symbol, "std.mem::else_ptr");
        assert_eq!(out.relocations[1].offset, 32);
        assert_eq!(out.relocations[1].symbol, "std.mem::then_ptr");
    }

    #[test]
    fn compile_cmp_then_select_then_ret_supports_capptr_arms_with_relocations() {
        let codegen = Codegen;
        let mut graph = SymbolGraph::new();
        let ns = graph.add_namespace("m");
        let lhs = graph.add_constant_symbol(Constant::i32(2));
        let rhs = graph.add_constant_symbol(Constant::i32(3));
        let then_ptr = graph.add_imported_value_symbol(orchid_ir::ImportedValue::new(
            "std.cap",
            "then_cap",
            Type::CapPtr,
        ));
        let else_ptr = graph.add_imported_value_symbol(orchid_ir::ImportedValue::new(
            "std.cap",
            "else_cap",
            Type::CapPtr,
        ));
        graph.attach_symbol_to_namespace(ns, lhs).expect("attach");
        graph.attach_symbol_to_namespace(ns, rhs).expect("attach");
        graph
            .attach_symbol_to_namespace(ns, then_ptr)
            .expect("attach");
        graph
            .attach_symbol_to_namespace(ns, else_ptr)
            .expect("attach");

        let mut function = Function::new("f");
        let mut block = Block::new(BlockId(0));
        block.append_instruction(Instruction {
            opcode: Opcode::CmpNe,
            ty: Type::I32,
            result: Some(ValueId(0)),
            operands: vec![Operand::Symbol(lhs), Operand::Symbol(rhs)],
            mem_flags: 0,
            mem_order: 0,
            mem_align: 0,
        });
        block.append_instruction(Instruction {
            opcode: Opcode::Select,
            ty: Type::CapPtr,
            result: Some(ValueId(1)),
            operands: vec![
                Operand::Value(ValueId(0)),
                Operand::Symbol(then_ptr),
                Operand::Symbol(else_ptr),
            ],
            mem_flags: 0,
            mem_order: 0,
            mem_align: 0,
        });
        block.append_instruction(Instruction::ret(Operand::Value(ValueId(1))));
        function.add_block(block);
        let f = graph.add_function_symbol(function);
        graph.attach_symbol_to_namespace(ns, f).expect("attach");

        let out = codegen
            .compile(&graph, &CompileOptions::default())
            .expect("compile");
        let mut want = vec![0xB8];
        want.extend_from_slice(&2i32.to_le_bytes());
        want.push(0xB9);
        want.extend_from_slice(&3i32.to_le_bytes());
        want.extend_from_slice(&[
            0x39, 0xC8, // cmp eax, ecx
            0x0F, 0x95, 0xC0, // setne al
            0x0F, 0xB6, 0xC0, // movzx eax, al
            0x85, 0xC0, // test eax, eax
            0x48, 0xB8,
        ]);
        want.extend_from_slice(&0i64.to_le_bytes());
        want.extend_from_slice(&[0x48, 0xBA]);
        want.extend_from_slice(&0i64.to_le_bytes());
        want.extend_from_slice(&[0x48, 0x0F, 0x45, 0xC2, 0xC3]);
        assert_eq!(out.object.bytes, want);
        assert_eq!(out.relocations.len(), 2);
        assert_eq!(out.relocations[0].offset, 22);
        assert_eq!(out.relocations[0].symbol, "std.cap::else_cap");
        assert_eq!(out.relocations[1].offset, 32);
        assert_eq!(out.relocations[1].symbol, "std.cap::then_cap");
    }

    #[test]
    fn compile_cmp_then_cast_then_ret_uses_local_value() {
        let codegen = Codegen;
        let mut graph = SymbolGraph::new();
        let ns = graph.add_namespace("m");
        let lhs = graph.add_constant_symbol(Constant::i32(9));
        let rhs = graph.add_constant_symbol(Constant::i32(3));
        graph.attach_symbol_to_namespace(ns, lhs).expect("attach");
        graph.attach_symbol_to_namespace(ns, rhs).expect("attach");

        let mut function = Function::new("f");
        let mut block = Block::new(BlockId(0));
        block.append_instruction(Instruction {
            opcode: Opcode::CmpNe,
            ty: Type::I32,
            result: Some(ValueId(0)),
            operands: vec![Operand::Symbol(lhs), Operand::Symbol(rhs)],
            mem_flags: 0,
            mem_order: 0,
            mem_align: 0,
        });
        block.append_instruction(Instruction {
            opcode: Opcode::Cast,
            ty: Type::I64,
            result: Some(ValueId(1)),
            operands: vec![Operand::Value(ValueId(0))],
            mem_flags: 0,
            mem_order: 0,
            mem_align: 0,
        });
        block.append_instruction(Instruction::ret(Operand::Value(ValueId(1))));
        function.add_block(block);
        let f = graph.add_function_symbol(function);
        graph.attach_symbol_to_namespace(ns, f).expect("attach");

        let out = codegen
            .compile(&graph, &CompileOptions::default())
            .expect("compile");
        let mut want = vec![0xB8];
        want.extend_from_slice(&9i32.to_le_bytes());
        want.push(0xB9);
        want.extend_from_slice(&3i32.to_le_bytes());
        want.extend_from_slice(&[
            0x39, 0xC8, // cmp eax, ecx
            0x0F, 0x95, 0xC0, // setne al
            0x0F, 0xB6, 0xC0, // movzx eax, al
            0x48, 0x98, // cdqe
            0xC3,
        ]);
        assert_eq!(out.object.bytes, want);
    }

    #[test]
    fn compile_load_then_cast_then_ret_uses_local_value() {
        let codegen = Codegen;
        let mut graph = SymbolGraph::new();
        let ns = graph.add_namespace("m");
        let ptr = graph.add_imported_value_symbol(orchid_ir::ImportedValue::new(
            "std.mem",
            "p",
            Type::RawPtr,
        ));
        graph.attach_symbol_to_namespace(ns, ptr).expect("attach");

        let mut function = Function::new("f");
        let mut block = Block::new(BlockId(0));
        block.append_instruction(Instruction {
            opcode: Opcode::Load,
            ty: Type::F64,
            result: Some(ValueId(0)),
            operands: vec![Operand::Symbol(ptr)],
            mem_flags: 0,
            mem_order: 0,
            mem_align: 0,
        });
        block.append_instruction(Instruction {
            opcode: Opcode::Cast,
            ty: Type::I32,
            result: Some(ValueId(1)),
            operands: vec![Operand::Value(ValueId(0))],
            mem_flags: 0,
            mem_order: 0,
            mem_align: 0,
        });
        block.append_instruction(Instruction::ret(Operand::Value(ValueId(1))));
        function.add_block(block);
        let f = graph.add_function_symbol(function);
        graph.attach_symbol_to_namespace(ns, f).expect("attach");

        let out = codegen.compile(&graph, &opts_x86_64_v2()).expect("compile");
        let mut want = vec![0x48, 0xB9];
        want.extend_from_slice(&0i64.to_le_bytes());
        want.extend_from_slice(&[
            0x48, 0x8B, 0x01, // mov rax, [rcx]
            0x66, 0x48, 0x0F, 0x6E, 0xC0, // movq xmm0, rax
            0xF2, 0x0F, 0x2C, 0xC0, // cvttsd2si eax, xmm0
            0xC3,
        ]);
        assert_eq!(out.object.bytes, want);
        assert_eq!(out.relocations.len(), 1);
        assert_eq!(out.relocations[0].symbol, "std.mem::p");
    }

    #[test]
    fn compile_load_then_select_then_ret_allows_local_else_arm_value() {
        let codegen = Codegen;
        let mut graph = SymbolGraph::new();
        let ns = graph.add_namespace("m");
        let ptr = graph.add_imported_value_symbol(orchid_ir::ImportedValue::new(
            "std.mem",
            "p",
            Type::RawPtr,
        ));
        let cond = graph.add_constant_symbol(Constant::i32(0));
        let then_v = graph.add_constant_symbol(Constant::i32(77));
        graph.attach_symbol_to_namespace(ns, ptr).expect("attach");
        graph.attach_symbol_to_namespace(ns, cond).expect("attach");
        graph
            .attach_symbol_to_namespace(ns, then_v)
            .expect("attach");

        let mut function = Function::new("f");
        let mut block = Block::new(BlockId(0));
        block.append_instruction(Instruction {
            opcode: Opcode::Load,
            ty: Type::I32,
            result: Some(ValueId(0)),
            operands: vec![Operand::Symbol(ptr)],
            mem_flags: 0,
            mem_order: 0,
            mem_align: 0,
        });
        block.append_instruction(Instruction {
            opcode: Opcode::Select,
            ty: Type::I32,
            result: Some(ValueId(1)),
            operands: vec![
                Operand::Symbol(cond),
                Operand::Symbol(then_v),
                Operand::Value(ValueId(0)),
            ],
            mem_flags: 0,
            mem_order: 0,
            mem_align: 0,
        });
        block.append_instruction(Instruction::ret(Operand::Value(ValueId(1))));
        function.add_block(block);
        let f = graph.add_function_symbol(function);
        graph.attach_symbol_to_namespace(ns, f).expect("attach");

        let out = codegen.compile(&graph, &opts_x86_64_v2()).expect("compile");
        let mut want = vec![0x48, 0xB9];
        want.extend_from_slice(&0i64.to_le_bytes());
        want.extend_from_slice(&[
            0x8B, 0x01, // mov eax, [rcx]
            0xB9,
        ]);
        want.extend_from_slice(&0i32.to_le_bytes());
        want.extend_from_slice(&[
            0x85, 0xC9, // test ecx, ecx
            0xBA,
        ]);
        want.extend_from_slice(&77i32.to_le_bytes());
        want.extend_from_slice(&[
            0x0F, 0x45, 0xC2, // cmovne eax, edx
            0xC3,
        ]);
        assert_eq!(out.object.bytes, want);
        assert_eq!(out.relocations.len(), 1);
        assert_eq!(out.relocations[0].symbol, "std.mem::p");
    }

    #[test]
    fn compile_load_then_select_then_ret_allows_local_then_arm_value() {
        let codegen = Codegen;
        let mut graph = SymbolGraph::new();
        let ns = graph.add_namespace("m");
        let ptr = graph.add_imported_value_symbol(orchid_ir::ImportedValue::new(
            "std.mem",
            "p",
            Type::RawPtr,
        ));
        let cond = graph.add_constant_symbol(Constant::i32(1));
        let else_v = graph.add_constant_symbol(Constant::i64(5));
        graph.attach_symbol_to_namespace(ns, ptr).expect("attach");
        graph.attach_symbol_to_namespace(ns, cond).expect("attach");
        graph
            .attach_symbol_to_namespace(ns, else_v)
            .expect("attach");

        let mut function = Function::new("f");
        let mut block = Block::new(BlockId(0));
        block.append_instruction(Instruction {
            opcode: Opcode::Load,
            ty: Type::I64,
            result: Some(ValueId(0)),
            operands: vec![Operand::Symbol(ptr)],
            mem_flags: 0,
            mem_order: 0,
            mem_align: 0,
        });
        block.append_instruction(Instruction {
            opcode: Opcode::Select,
            ty: Type::I64,
            result: Some(ValueId(1)),
            operands: vec![
                Operand::Symbol(cond),
                Operand::Value(ValueId(0)),
                Operand::Symbol(else_v),
            ],
            mem_flags: 0,
            mem_order: 0,
            mem_align: 0,
        });
        block.append_instruction(Instruction::ret(Operand::Value(ValueId(1))));
        function.add_block(block);
        let f = graph.add_function_symbol(function);
        graph.attach_symbol_to_namespace(ns, f).expect("attach");

        let out = codegen.compile(&graph, &opts_x86_64_v2()).expect("compile");
        let mut want = vec![0x48, 0xB9];
        want.extend_from_slice(&0i64.to_le_bytes());
        want.extend_from_slice(&[
            0x48, 0x8B, 0x01, // mov rax, [rcx]
            0xB9,
        ]);
        want.extend_from_slice(&1i32.to_le_bytes());
        want.extend_from_slice(&[
            0x85, 0xC9, // test ecx, ecx
            0x48, 0x89, 0xC2, // mov rdx, rax
            0x48, 0xB8,
        ]);
        want.extend_from_slice(&5i64.to_le_bytes());
        want.extend_from_slice(&[
            0x48, 0x0F, 0x45, 0xC2, // cmovne rax, rdx
            0xC3,
        ]);
        assert_eq!(out.object.bytes, want);
        assert_eq!(out.relocations.len(), 1);
        assert_eq!(out.relocations[0].symbol, "std.mem::p");
    }

    #[test]
    fn compile_div_then_ret_emits_idiv_sequence() {
        let codegen = Codegen;
        let mut graph = SymbolGraph::new();
        let ns = graph.add_namespace("m");
        let a = graph.add_constant_symbol(Constant::i64(42));
        let b = graph.add_constant_symbol(Constant::i64(5));
        graph.attach_symbol_to_namespace(ns, a).expect("attach");
        graph.attach_symbol_to_namespace(ns, b).expect("attach");

        let mut function = Function::new("f");
        let mut block = Block::new(BlockId(0));
        block.append_instruction(Instruction {
            opcode: Opcode::Div,
            ty: Type::I64,
            result: Some(ValueId(0)),
            operands: vec![Operand::Symbol(a), Operand::Symbol(b)],
            mem_flags: 0,
            mem_order: 0,
            mem_align: 0,
        });
        block.append_instruction(Instruction::ret(Operand::Value(ValueId(0))));
        function.add_block(block);
        let f = graph.add_function_symbol(function);
        graph.attach_symbol_to_namespace(ns, f).expect("attach");

        let out = codegen
            .compile(&graph, &CompileOptions::default())
            .expect("compile");
        let mut want = vec![0x48, 0xB8];
        want.extend_from_slice(&42i64.to_le_bytes());
        want.extend_from_slice(&[0x48, 0xB9]);
        want.extend_from_slice(&5i64.to_le_bytes());
        want.extend_from_slice(&[0x48, 0x99, 0x48, 0xF7, 0xF9, 0xC3]);
        assert_eq!(out.object.bytes, want);
    }

    #[test]
    fn compile_mod_then_ret_moves_remainder_to_rax() {
        let codegen = Codegen;
        let mut graph = SymbolGraph::new();
        let ns = graph.add_namespace("m");
        let a = graph.add_constant_symbol(Constant::i64(42));
        let b = graph.add_constant_symbol(Constant::i64(5));
        graph.attach_symbol_to_namespace(ns, a).expect("attach");
        graph.attach_symbol_to_namespace(ns, b).expect("attach");

        let mut function = Function::new("f");
        let mut block = Block::new(BlockId(0));
        block.append_instruction(Instruction {
            opcode: Opcode::Mod,
            ty: Type::I64,
            result: Some(ValueId(0)),
            operands: vec![Operand::Symbol(a), Operand::Symbol(b)],
            mem_flags: 0,
            mem_order: 0,
            mem_align: 0,
        });
        block.append_instruction(Instruction::ret(Operand::Value(ValueId(0))));
        function.add_block(block);
        let f = graph.add_function_symbol(function);
        graph.attach_symbol_to_namespace(ns, f).expect("attach");

        let out = codegen
            .compile(&graph, &CompileOptions::default())
            .expect("compile");
        let mut want = vec![0x48, 0xB8];
        want.extend_from_slice(&42i64.to_le_bytes());
        want.extend_from_slice(&[0x48, 0xB9]);
        want.extend_from_slice(&5i64.to_le_bytes());
        want.extend_from_slice(&[0x48, 0x99, 0x48, 0xF7, 0xF9, 0x48, 0x89, 0xD0, 0xC3]);
        assert_eq!(out.object.bytes, want);
    }

    #[test]
    fn compile_divu_and_modu_then_ret_emit_unsigned_div_sequence() {
        let codegen = Codegen;
        let mut graph = SymbolGraph::new();
        let ns = graph.add_namespace("m");
        let a = graph.add_constant_symbol(Constant::i64(42));
        let b = graph.add_constant_symbol(Constant::i64(5));
        graph.attach_symbol_to_namespace(ns, a).expect("attach");
        graph.attach_symbol_to_namespace(ns, b).expect("attach");

        let mut f_div = Function::new("f_divu");
        let mut b_div = Block::new(BlockId(0));
        b_div.append_instruction(Instruction {
            opcode: Opcode::DivU,
            ty: Type::I64,
            result: Some(ValueId(0)),
            operands: vec![Operand::Symbol(a), Operand::Symbol(b)],
            mem_flags: 0,
            mem_order: 0,
            mem_align: 0,
        });
        b_div.append_instruction(Instruction::ret(Operand::Value(ValueId(0))));
        f_div.add_block(b_div);
        let s_div = graph.add_function_symbol(f_div);
        graph.attach_symbol_to_namespace(ns, s_div).expect("attach");

        let mut f_mod = Function::new("f_modu");
        let mut b_mod = Block::new(BlockId(0));
        b_mod.append_instruction(Instruction {
            opcode: Opcode::ModU,
            ty: Type::I64,
            result: Some(ValueId(0)),
            operands: vec![Operand::Symbol(a), Operand::Symbol(b)],
            mem_flags: 0,
            mem_order: 0,
            mem_align: 0,
        });
        b_mod.append_instruction(Instruction::ret(Operand::Value(ValueId(0))));
        f_mod.add_block(b_mod);
        let s_mod = graph.add_function_symbol(f_mod);
        graph.attach_symbol_to_namespace(ns, s_mod).expect("attach");

        let out = codegen
            .compile(&graph, &CompileOptions::default())
            .expect("compile");

        let mut want = Vec::new();
        want.extend_from_slice(&[0x48, 0xB8]);
        want.extend_from_slice(&42i64.to_le_bytes());
        want.extend_from_slice(&[0x48, 0xB9]);
        want.extend_from_slice(&5i64.to_le_bytes());
        want.extend_from_slice(&[0x31, 0xD2, 0x48, 0xF7, 0xF1, 0xC3]);
        want.extend_from_slice(&[0x48, 0xB8]);
        want.extend_from_slice(&42i64.to_le_bytes());
        want.extend_from_slice(&[0x48, 0xB9]);
        want.extend_from_slice(&5i64.to_le_bytes());
        want.extend_from_slice(&[0x31, 0xD2, 0x48, 0xF7, 0xF1, 0x48, 0x89, 0xD0, 0xC3]);
        assert_eq!(out.object.bytes, want);
    }

    #[test]
    fn compile_div_by_zero_is_rejected_in_tier0() {
        let codegen = Codegen;
        let mut graph = SymbolGraph::new();
        let ns = graph.add_namespace("m");
        let a = graph.add_constant_symbol(Constant::i64(1));
        let z = graph.add_constant_symbol(Constant::i64(0));
        graph.attach_symbol_to_namespace(ns, a).expect("attach");
        graph.attach_symbol_to_namespace(ns, z).expect("attach");

        let mut function = Function::new("f");
        let mut block = Block::new(BlockId(0));
        block.append_instruction(Instruction {
            opcode: Opcode::Div,
            ty: Type::I64,
            result: Some(ValueId(0)),
            operands: vec![Operand::Symbol(a), Operand::Symbol(z)],
            mem_flags: 0,
            mem_order: 0,
            mem_align: 0,
        });
        block.append_instruction(Instruction::ret(Operand::Value(ValueId(0))));
        function.add_block(block);
        let f = graph.add_function_symbol(function);
        graph.attach_symbol_to_namespace(ns, f).expect("attach");

        let err = codegen
            .compile(&graph, &CompileOptions::default())
            .expect_err("must fail");
        assert!(matches!(err, CodegenError::Unsupported { .. }));
    }

    #[test]
    fn compile_ptradd_and_ptrsub_then_ret_are_supported() {
        let codegen = Codegen;
        let mut graph = SymbolGraph::new();
        let ns = graph.add_namespace("m");
        let base = graph.add_imported_value_symbol(orchid_ir::ImportedValue::new(
            "std.mem",
            "base",
            Type::RawPtr,
        ));
        let off = graph.add_constant_symbol(Constant::i64(16));
        graph.attach_symbol_to_namespace(ns, base).expect("attach");
        graph.attach_symbol_to_namespace(ns, off).expect("attach");

        let mut f_add = Function::new("f_ptradd");
        let mut b_add = Block::new(BlockId(0));
        b_add.append_instruction(Instruction {
            opcode: Opcode::PtrAdd,
            ty: Type::RawPtr,
            result: Some(ValueId(0)),
            operands: vec![Operand::Symbol(base), Operand::Symbol(off)],
            mem_flags: 0,
            mem_order: 0,
            mem_align: 0,
        });
        b_add.append_instruction(Instruction::ret(Operand::Value(ValueId(0))));
        f_add.add_block(b_add);
        let s_add = graph.add_function_symbol(f_add);
        graph.attach_symbol_to_namespace(ns, s_add).expect("attach");

        let mut f_sub = Function::new("f_ptrsub");
        let mut b_sub = Block::new(BlockId(0));
        b_sub.append_instruction(Instruction {
            opcode: Opcode::PtrSub,
            ty: Type::RawPtr,
            result: Some(ValueId(0)),
            operands: vec![Operand::Symbol(base), Operand::Symbol(off)],
            mem_flags: 0,
            mem_order: 0,
            mem_align: 0,
        });
        b_sub.append_instruction(Instruction::ret(Operand::Value(ValueId(0))));
        f_sub.add_block(b_sub);
        let s_sub = graph.add_function_symbol(f_sub);
        graph.attach_symbol_to_namespace(ns, s_sub).expect("attach");

        let out = codegen
            .compile(&graph, &CompileOptions::default())
            .expect("compile");
        let mut want = Vec::new();
        want.extend_from_slice(&[0x48, 0xB9]);
        want.extend_from_slice(&0i64.to_le_bytes());
        want.extend_from_slice(&[0x48, 0x81, 0xC1]);
        want.extend_from_slice(&16i32.to_le_bytes());
        want.extend_from_slice(&[0x48, 0x89, 0xC8, 0xC3]);
        want.extend_from_slice(&[0x48, 0xB9]);
        want.extend_from_slice(&0i64.to_le_bytes());
        want.extend_from_slice(&[0x48, 0x81, 0xE9]);
        want.extend_from_slice(&16i32.to_le_bytes());
        want.extend_from_slice(&[0x48, 0x89, 0xC8, 0xC3]);
        assert_eq!(out.object.bytes, want);
        assert_eq!(out.relocations.len(), 2);
        assert_eq!(out.relocations[0].symbol, "std.mem::base");
        assert_eq!(out.relocations[1].symbol, "std.mem::base");
    }

    #[test]
    fn compile_capfromraw_then_ret_emits_relocation_placeholder() {
        let codegen = Codegen;
        let mut graph = SymbolGraph::new();
        let ns = graph.add_namespace("m");
        let raw_ptr = graph.add_imported_value_symbol(orchid_ir::ImportedValue::new(
            "std.mem",
            "base",
            Type::RawPtr,
        ));
        graph
            .attach_symbol_to_namespace(ns, raw_ptr)
            .expect("attach");

        let mut function = Function::new("f");
        let mut block = Block::new(BlockId(0));
        block.append_instruction(Instruction {
            opcode: Opcode::CapFromRaw,
            ty: Type::CapPtr,
            result: Some(ValueId(0)),
            operands: vec![Operand::Symbol(raw_ptr)],
            mem_flags: 0,
            mem_order: 0,
            mem_align: 0,
        });
        block.append_instruction(Instruction::ret(Operand::Value(ValueId(0))));
        function.add_block(block);
        let f = graph.add_function_symbol(function);
        graph.attach_symbol_to_namespace(ns, f).expect("attach");

        let out = codegen.compile(&graph, &opts_x86_64_v2()).expect("compile");
        let mut want = vec![0x48, 0xB8];
        want.extend_from_slice(&0i64.to_le_bytes());
        want.push(0xC3);
        assert_eq!(out.object.bytes, want);
        assert_eq!(out.relocations.len(), 1);
        assert_eq!(out.relocations[0].offset, 2);
        assert_eq!(out.relocations[0].symbol, "std.mem::base");
    }

    #[test]
    fn compile_rawfromcap_then_ret_emits_relocation_placeholder() {
        let codegen = Codegen;
        let mut graph = SymbolGraph::new();
        let ns = graph.add_namespace("m");
        let cap_ptr = graph.add_imported_value_symbol(orchid_ir::ImportedValue::new(
            "std.cap",
            "base",
            Type::CapPtr,
        ));
        graph
            .attach_symbol_to_namespace(ns, cap_ptr)
            .expect("attach");

        let mut function = Function::new("f");
        let mut block = Block::new(BlockId(0));
        block.append_instruction(Instruction {
            opcode: Opcode::RawFromCap,
            ty: Type::RawPtr,
            result: Some(ValueId(0)),
            operands: vec![Operand::Symbol(cap_ptr)],
            mem_flags: 0,
            mem_order: 0,
            mem_align: 0,
        });
        block.append_instruction(Instruction::ret(Operand::Value(ValueId(0))));
        function.add_block(block);
        let f = graph.add_function_symbol(function);
        graph.attach_symbol_to_namespace(ns, f).expect("attach");

        let out = codegen.compile(&graph, &opts_x86_64_v2()).expect("compile");
        let mut want = vec![0x48, 0xB8];
        want.extend_from_slice(&0i64.to_le_bytes());
        want.push(0xC3);
        assert_eq!(out.object.bytes, want);
        assert_eq!(out.relocations.len(), 1);
        assert_eq!(out.relocations[0].offset, 2);
        assert_eq!(out.relocations[0].symbol, "std.cap::base");
    }

    #[test]
    fn compile_caprestrict_then_ret_emits_relocation_placeholder() {
        let codegen = Codegen;
        let mut graph = SymbolGraph::new();
        let ns = graph.add_namespace("m");
        let cap_ptr = graph.add_imported_value_symbol(orchid_ir::ImportedValue::new(
            "std.cap",
            "base",
            Type::CapPtr,
        ));
        graph
            .attach_symbol_to_namespace(ns, cap_ptr)
            .expect("attach");

        let mut function = Function::new("f");
        let mut block = Block::new(BlockId(0));
        block.append_instruction(Instruction {
            opcode: Opcode::CapRestrict,
            ty: Type::CapPtr,
            result: Some(ValueId(0)),
            operands: vec![Operand::Symbol(cap_ptr)],
            mem_flags: 0,
            mem_order: 0,
            mem_align: 0,
        });
        block.append_instruction(Instruction::ret(Operand::Value(ValueId(0))));
        function.add_block(block);
        let f = graph.add_function_symbol(function);
        graph.attach_symbol_to_namespace(ns, f).expect("attach");

        let out = codegen.compile(&graph, &opts_x86_64_v2()).expect("compile");
        let mut want = vec![0x48, 0xB8];
        want.extend_from_slice(&0i64.to_le_bytes());
        want.push(0xC3);
        assert_eq!(out.object.bytes, want);
        assert_eq!(out.relocations.len(), 1);
        assert_eq!(out.relocations[0].offset, 2);
        assert_eq!(out.relocations[0].symbol, "std.cap::base");
    }

    #[test]
    fn compile_ptrsub_then_load_then_ret_is_supported() {
        let codegen = Codegen;
        let mut graph = SymbolGraph::new();
        let ns = graph.add_namespace("m");
        let base = graph.add_imported_value_symbol(orchid_ir::ImportedValue::new(
            "std.mem",
            "base",
            Type::RawPtr,
        ));
        let off = graph.add_constant_symbol(Constant::i64(8));
        graph.attach_symbol_to_namespace(ns, base).expect("attach");
        graph.attach_symbol_to_namespace(ns, off).expect("attach");

        let mut function = Function::new("f");
        let mut block = Block::new(BlockId(0));
        block.append_instruction(Instruction {
            opcode: Opcode::PtrSub,
            ty: Type::RawPtr,
            result: Some(ValueId(0)),
            operands: vec![Operand::Symbol(base), Operand::Symbol(off)],
            mem_flags: 0,
            mem_order: 0,
            mem_align: 0,
        });
        block.append_instruction(Instruction {
            opcode: Opcode::Load,
            ty: Type::I64,
            result: Some(ValueId(1)),
            operands: vec![Operand::Value(ValueId(0))],
            mem_flags: 0,
            mem_order: 0,
            mem_align: 0,
        });
        block.append_instruction(Instruction::ret(Operand::Value(ValueId(1))));
        function.add_block(block);
        let f = graph.add_function_symbol(function);
        graph.attach_symbol_to_namespace(ns, f).expect("attach");

        let out = codegen
            .compile(&graph, &CompileOptions::default())
            .expect("compile");
        let mut want = vec![0x48, 0xB9];
        want.extend_from_slice(&0i64.to_le_bytes());
        want.extend_from_slice(&[0x48, 0x81, 0xE9]);
        want.extend_from_slice(&8i32.to_le_bytes());
        want.extend_from_slice(&[0x48, 0x8B, 0x01, 0xC3]);
        assert_eq!(out.object.bytes, want);
    }

    #[test]
    fn compile_shift_and_bitwise_ops_then_ret_are_supported() {
        let codegen = Codegen;
        let mut graph = SymbolGraph::new();
        let ns = graph.add_namespace("m");
        let a = graph.add_constant_symbol(Constant::i64(0xF0));
        let b = graph.add_constant_symbol(Constant::i64(3));
        graph.attach_symbol_to_namespace(ns, a).expect("attach");
        graph.attach_symbol_to_namespace(ns, b).expect("attach");

        let mk_fun = |name: &str, opcode: Opcode| {
            let mut f = Function::new(name);
            let mut blk = Block::new(BlockId(0));
            blk.append_instruction(Instruction {
                opcode,
                ty: Type::I64,
                result: Some(ValueId(0)),
                operands: vec![Operand::Symbol(a), Operand::Symbol(b)],
                mem_flags: 0,
                mem_order: 0,
                mem_align: 0,
            });
            blk.append_instruction(Instruction::ret(Operand::Value(ValueId(0))));
            f.add_block(blk);
            f
        };

        let s_shl = graph.add_function_symbol(mk_fun("f_shl", Opcode::Shl));
        let s_shr = graph.add_function_symbol(mk_fun("f_shr", Opcode::Shr));
        let s_shru = graph.add_function_symbol(mk_fun("f_shru", Opcode::ShrU));
        let s_and = graph.add_function_symbol(mk_fun("f_and", Opcode::And));
        let s_or = graph.add_function_symbol(mk_fun("f_or", Opcode::Or));
        let s_xor = graph.add_function_symbol(mk_fun("f_xor", Opcode::Xor));
        for s in [s_shl, s_shr, s_shru, s_and, s_or, s_xor] {
            graph.attach_symbol_to_namespace(ns, s).expect("attach");
        }

        let out = codegen
            .compile(&graph, &CompileOptions::default())
            .expect("compile");

        let mut want = Vec::new();
        // shl
        want.extend_from_slice(&[0x48, 0xB8]);
        want.extend_from_slice(&0xF0i64.to_le_bytes());
        want.extend_from_slice(&[0x48, 0xB9]);
        want.extend_from_slice(&3i64.to_le_bytes());
        want.extend_from_slice(&[0x48, 0xD3, 0xE0, 0xC3]);
        // shr (arith)
        want.extend_from_slice(&[0x48, 0xB8]);
        want.extend_from_slice(&0xF0i64.to_le_bytes());
        want.extend_from_slice(&[0x48, 0xB9]);
        want.extend_from_slice(&3i64.to_le_bytes());
        want.extend_from_slice(&[0x48, 0xD3, 0xF8, 0xC3]);
        // shru
        want.extend_from_slice(&[0x48, 0xB8]);
        want.extend_from_slice(&0xF0i64.to_le_bytes());
        want.extend_from_slice(&[0x48, 0xB9]);
        want.extend_from_slice(&3i64.to_le_bytes());
        want.extend_from_slice(&[0x48, 0xD3, 0xE8, 0xC3]);
        // and (imm32 path)
        want.extend_from_slice(&[0x48, 0xB8]);
        want.extend_from_slice(&0xF0i64.to_le_bytes());
        want.extend_from_slice(&[0x48, 0x25]);
        want.extend_from_slice(&3i32.to_le_bytes());
        want.push(0xC3);
        // or
        want.extend_from_slice(&[0x48, 0xB8]);
        want.extend_from_slice(&0xF0i64.to_le_bytes());
        want.extend_from_slice(&[0x48, 0x0D]);
        want.extend_from_slice(&3i32.to_le_bytes());
        want.push(0xC3);
        // xor
        want.extend_from_slice(&[0x48, 0xB8]);
        want.extend_from_slice(&0xF0i64.to_le_bytes());
        want.extend_from_slice(&[0x48, 0x35]);
        want.extend_from_slice(&3i32.to_le_bytes());
        want.push(0xC3);

        assert_eq!(out.object.bytes, want);
    }

    #[test]
    fn compile_ret_i64_import_emits_placeholder_and_relocation() {
        let codegen = Codegen;
        let mut graph = SymbolGraph::new();
        let ns = graph.add_namespace("m");
        let import = graph.add_imported_value_symbol(orchid_ir::ImportedValue::new(
            "std.env",
            "arg0",
            Type::I64,
        ));
        graph
            .attach_symbol_to_namespace(ns, import)
            .expect("attach");

        let mut function = Function::new("f");
        let mut block = Block::new(BlockId(0));
        block.append_instruction(Instruction::ret(Operand::Symbol(import)));
        function.add_block(block);
        let f = graph.add_function_symbol(function);
        graph.attach_symbol_to_namespace(ns, f).expect("attach");

        let out = codegen.compile(&graph, &opts_x86_64_v2()).expect("compile");

        let mut want = vec![0x48, 0xB8];
        want.extend_from_slice(&0i64.to_le_bytes());
        want.push(0xC3);
        assert_eq!(out.object.bytes, want);
        assert_eq!(out.relocations.len(), 1);
        assert_eq!(out.relocations[0].offset, 2);
        assert_eq!(out.relocations[0].symbol, "std.env::arg0");
        assert_eq!(out.function_symbols.len(), 1);
        assert_eq!(out.function_symbols[0].name, "f");
    }

    #[test]
    fn compile_call_then_ret_emits_indirect_call_with_relocation() {
        let codegen = Codegen;
        let mut graph = SymbolGraph::new();
        let ns = graph.add_namespace("m");

        let mut callee = Function::new("callee");
        let mut callee_block = Block::new(BlockId(0));
        let k = graph.add_constant_symbol(Constant::i64(9));
        graph.attach_symbol_to_namespace(ns, k).expect("attach");
        callee_block.append_instruction(Instruction::ret(Operand::Symbol(k)));
        callee.add_block(callee_block);
        let callee_sym = graph.add_function_symbol(callee);
        graph
            .attach_symbol_to_namespace(ns, callee_sym)
            .expect("attach");

        let mut caller = Function::new("caller");
        let mut caller_block = Block::new(BlockId(1));
        caller_block.append_instruction(Instruction {
            opcode: Opcode::Call,
            ty: Type::I64,
            result: Some(ValueId(0)),
            operands: vec![Operand::Symbol(callee_sym)],
            mem_flags: 0,
            mem_order: 0,
            mem_align: 0,
        });
        caller_block.append_instruction(Instruction::ret(Operand::Value(ValueId(0))));
        caller.add_block(caller_block);
        let caller_sym = graph.add_function_symbol(caller);
        graph
            .attach_symbol_to_namespace(ns, caller_sym)
            .expect("attach");

        let out = codegen.compile(&graph, &opts_x86_64_v2()).expect("compile");

        let mut want = vec![0x48, 0xB8];
        want.extend_from_slice(&9i64.to_le_bytes());
        want.push(0xC3);
        want.extend_from_slice(&[0x48, 0xB8]);
        want.extend_from_slice(&0i64.to_le_bytes());
        want.extend_from_slice(&[0xFF, 0xD0, 0xC3]);
        assert_eq!(out.object.bytes, want);
        assert_eq!(out.relocations.len(), 1);
        assert_eq!(out.relocations[0].offset, 13);
        assert_eq!(out.relocations[0].symbol, "callee");
    }

    #[test]
    fn compile_call_extern_then_ret_emits_relocation_to_link_name() {
        let codegen = Codegen;
        let mut graph = SymbolGraph::new();
        let ns = graph.add_namespace("m");
        let puts = graph.add_extern_function("puts");
        graph
            .attach_symbol_to_namespace(ns, puts)
            .expect("attach");

        let mut caller = Function::new("caller");
        let mut caller_block = Block::new(BlockId(0));
        caller_block.append_instruction(Instruction {
            opcode: Opcode::Call,
            ty: Type::I64,
            result: Some(ValueId(0)),
            operands: vec![Operand::Symbol(puts)],
            mem_flags: 0,
            mem_order: 0,
            mem_align: 0,
        });
        caller_block.append_instruction(Instruction::ret(Operand::Value(ValueId(0))));
        caller.add_block(caller_block);
        let caller_sym = graph.add_function_symbol(caller);
        graph
            .attach_symbol_to_namespace(ns, caller_sym)
            .expect("attach");

        let out = codegen.compile(&graph, &opts_x86_64_v2()).expect("compile");

        let mut want = vec![0x48, 0xB8];
        want.extend_from_slice(&0i64.to_le_bytes());
        want.extend_from_slice(&[0xFF, 0xD0, 0xC3]);
        assert_eq!(out.object.bytes, want);
        assert_eq!(out.relocations.len(), 1);
        assert_eq!(out.relocations[0].offset, 2);
        assert_eq!(out.relocations[0].symbol, "puts");
        assert_eq!(out.function_symbols.len(), 1);
        assert_eq!(out.function_symbols[0].name, "caller");
    }

    #[test]
    fn compile_call_then_select_then_ret_allows_local_then_arm_value() {
        let codegen = Codegen;
        let mut graph = SymbolGraph::new();
        let ns = graph.add_namespace("m");

        let mut callee = Function::new("callee");
        let mut callee_block = Block::new(BlockId(0));
        let k = graph.add_constant_symbol(Constant::i64(9));
        let else_v = graph.add_constant_symbol(Constant::i64(5));
        let cond = graph.add_constant_symbol(Constant::i32(1));
        graph.attach_symbol_to_namespace(ns, k).expect("attach");
        graph
            .attach_symbol_to_namespace(ns, else_v)
            .expect("attach");
        graph.attach_symbol_to_namespace(ns, cond).expect("attach");
        callee_block.append_instruction(Instruction::ret(Operand::Symbol(k)));
        callee.add_block(callee_block);
        let callee_sym = graph.add_function_symbol(callee);
        graph
            .attach_symbol_to_namespace(ns, callee_sym)
            .expect("attach");

        let mut caller = Function::new("caller");
        let mut caller_block = Block::new(BlockId(1));
        caller_block.append_instruction(Instruction {
            opcode: Opcode::Call,
            ty: Type::I64,
            result: Some(ValueId(0)),
            operands: vec![Operand::Symbol(callee_sym)],
            mem_flags: 0,
            mem_order: 0,
            mem_align: 0,
        });
        caller_block.append_instruction(Instruction {
            opcode: Opcode::Select,
            ty: Type::I64,
            result: Some(ValueId(1)),
            operands: vec![
                Operand::Symbol(cond),
                Operand::Value(ValueId(0)),
                Operand::Symbol(else_v),
            ],
            mem_flags: 0,
            mem_order: 0,
            mem_align: 0,
        });
        caller_block.append_instruction(Instruction::ret(Operand::Value(ValueId(1))));
        caller.add_block(caller_block);
        let caller_sym = graph.add_function_symbol(caller);
        graph
            .attach_symbol_to_namespace(ns, caller_sym)
            .expect("attach");

        let out = codegen.compile(&graph, &opts_x86_64_v2()).expect("compile");

        let mut want = vec![0x48, 0xB8];
        want.extend_from_slice(&9i64.to_le_bytes());
        want.push(0xC3);
        want.extend_from_slice(&[0x48, 0xB8]);
        want.extend_from_slice(&0i64.to_le_bytes());
        want.extend_from_slice(&[
            0xFF, 0xD0, // call rax
            0xB9,
        ]);
        want.extend_from_slice(&1i32.to_le_bytes());
        want.extend_from_slice(&[
            0x85, 0xC9, // test ecx, ecx
            0x48, 0x89, 0xC2, // mov rdx, rax
            0x48, 0xB8,
        ]);
        want.extend_from_slice(&5i64.to_le_bytes());
        want.extend_from_slice(&[
            0x48, 0x0F, 0x45, 0xC2, // cmovne rax, rdx
            0xC3,
        ]);
        assert_eq!(out.object.bytes, want);
        assert_eq!(out.relocations.len(), 1);
        assert_eq!(out.relocations[0].offset, 13);
        assert_eq!(out.relocations[0].symbol, "callee");
    }

    #[test]
    fn compile_call_then_select_then_ret_allows_local_else_arm_value() {
        let codegen = Codegen;
        let mut graph = SymbolGraph::new();
        let ns = graph.add_namespace("m");

        let mut callee = Function::new("callee");
        let mut callee_block = Block::new(BlockId(0));
        let k = graph.add_constant_symbol(Constant::i64(9));
        let then_v = graph.add_constant_symbol(Constant::i64(42));
        let cond = graph.add_constant_symbol(Constant::i32(0));
        graph.attach_symbol_to_namespace(ns, k).expect("attach");
        graph
            .attach_symbol_to_namespace(ns, then_v)
            .expect("attach");
        graph.attach_symbol_to_namespace(ns, cond).expect("attach");
        callee_block.append_instruction(Instruction::ret(Operand::Symbol(k)));
        callee.add_block(callee_block);
        let callee_sym = graph.add_function_symbol(callee);
        graph
            .attach_symbol_to_namespace(ns, callee_sym)
            .expect("attach");

        let mut caller = Function::new("caller");
        let mut caller_block = Block::new(BlockId(1));
        caller_block.append_instruction(Instruction {
            opcode: Opcode::Call,
            ty: Type::I64,
            result: Some(ValueId(0)),
            operands: vec![Operand::Symbol(callee_sym)],
            mem_flags: 0,
            mem_order: 0,
            mem_align: 0,
        });
        caller_block.append_instruction(Instruction {
            opcode: Opcode::Select,
            ty: Type::I64,
            result: Some(ValueId(1)),
            operands: vec![
                Operand::Symbol(cond),
                Operand::Symbol(then_v),
                Operand::Value(ValueId(0)),
            ],
            mem_flags: 0,
            mem_order: 0,
            mem_align: 0,
        });
        caller_block.append_instruction(Instruction::ret(Operand::Value(ValueId(1))));
        caller.add_block(caller_block);
        let caller_sym = graph.add_function_symbol(caller);
        graph
            .attach_symbol_to_namespace(ns, caller_sym)
            .expect("attach");

        let out = codegen.compile(&graph, &opts_x86_64_v2()).expect("compile");

        let mut want = vec![0x48, 0xB8];
        want.extend_from_slice(&9i64.to_le_bytes());
        want.push(0xC3);
        want.extend_from_slice(&[0x48, 0xB8]);
        want.extend_from_slice(&0i64.to_le_bytes());
        want.extend_from_slice(&[
            0xFF, 0xD0, // call rax
            0xB9,
        ]);
        want.extend_from_slice(&0i32.to_le_bytes());
        want.extend_from_slice(&[
            0x85, 0xC9, // test ecx, ecx
            0x48, 0xBA,
        ]);
        want.extend_from_slice(&42i64.to_le_bytes());
        want.extend_from_slice(&[
            0x48, 0x0F, 0x45, 0xC2, // cmovne rax, rdx
            0xC3,
        ]);
        assert_eq!(out.object.bytes, want);
        assert_eq!(out.relocations.len(), 1);
        assert_eq!(out.relocations[0].offset, 13);
        assert_eq!(out.relocations[0].symbol, "callee");
    }

    #[test]
    fn compile_call_then_select_then_ret_supports_rawptr_local_then_arm() {
        let codegen = Codegen;
        let mut graph = SymbolGraph::new();
        let ns = graph.add_namespace("m");

        let mut callee = Function::new("callee");
        let mut callee_block = Block::new(BlockId(0));
        let k = graph.add_constant_symbol(Constant::i64(9));
        let cond = graph.add_constant_symbol(Constant::i32(1));
        let alt_ptr = graph.add_imported_value_symbol(orchid_ir::ImportedValue::new(
            "std.mem",
            "alt",
            Type::RawPtr,
        ));
        graph.attach_symbol_to_namespace(ns, k).expect("attach");
        graph.attach_symbol_to_namespace(ns, cond).expect("attach");
        graph
            .attach_symbol_to_namespace(ns, alt_ptr)
            .expect("attach");
        callee_block.append_instruction(Instruction::ret(Operand::Symbol(k)));
        callee.add_block(callee_block);
        let callee_sym = graph.add_function_symbol(callee);
        graph
            .attach_symbol_to_namespace(ns, callee_sym)
            .expect("attach");

        let mut caller = Function::new("caller");
        let mut caller_block = Block::new(BlockId(1));
        caller_block.append_instruction(Instruction {
            opcode: Opcode::Call,
            ty: Type::RawPtr,
            result: Some(ValueId(0)),
            operands: vec![Operand::Symbol(callee_sym)],
            mem_flags: 0,
            mem_order: 0,
            mem_align: 0,
        });
        caller_block.append_instruction(Instruction {
            opcode: Opcode::Select,
            ty: Type::RawPtr,
            result: Some(ValueId(1)),
            operands: vec![
                Operand::Symbol(cond),
                Operand::Value(ValueId(0)),
                Operand::Symbol(alt_ptr),
            ],
            mem_flags: 0,
            mem_order: 0,
            mem_align: 0,
        });
        caller_block.append_instruction(Instruction::ret(Operand::Value(ValueId(1))));
        caller.add_block(caller_block);
        let caller_sym = graph.add_function_symbol(caller);
        graph
            .attach_symbol_to_namespace(ns, caller_sym)
            .expect("attach");

        let out = codegen.compile(&graph, &opts_x86_64_v2()).expect("compile");

        let mut want = vec![0x48, 0xB8];
        want.extend_from_slice(&9i64.to_le_bytes());
        want.push(0xC3);
        want.extend_from_slice(&[0x48, 0xB8]);
        want.extend_from_slice(&0i64.to_le_bytes());
        want.extend_from_slice(&[
            0xFF, 0xD0, // call rax
            0xB9,
        ]);
        want.extend_from_slice(&1i32.to_le_bytes());
        want.extend_from_slice(&[
            0x85, 0xC9, // test ecx, ecx
            0x48, 0x89, 0xC2, // mov rdx, rax
            0x48, 0xB8,
        ]);
        want.extend_from_slice(&0i64.to_le_bytes());
        want.extend_from_slice(&[
            0x48, 0x0F, 0x45, 0xC2, // cmovne rax, rdx
            0xC3,
        ]);
        assert_eq!(out.object.bytes, want);
        assert_eq!(out.relocations.len(), 2);
        assert_eq!(out.relocations[0].offset, 13);
        assert_eq!(out.relocations[0].symbol, "callee");
        assert_eq!(out.relocations[1].offset, 35);
        assert_eq!(out.relocations[1].symbol, "std.mem::alt");
    }

    #[test]
    fn compile_call_then_select_then_ret_supports_capptr_local_else_arm() {
        let codegen = Codegen;
        let mut graph = SymbolGraph::new();
        let ns = graph.add_namespace("m");

        let mut callee = Function::new("callee");
        let mut callee_block = Block::new(BlockId(0));
        let k = graph.add_constant_symbol(Constant::i64(9));
        let cond = graph.add_constant_symbol(Constant::i32(0));
        let base_cap = graph.add_imported_value_symbol(orchid_ir::ImportedValue::new(
            "std.cap",
            "base",
            Type::CapPtr,
        ));
        graph.attach_symbol_to_namespace(ns, k).expect("attach");
        graph.attach_symbol_to_namespace(ns, cond).expect("attach");
        graph
            .attach_symbol_to_namespace(ns, base_cap)
            .expect("attach");
        callee_block.append_instruction(Instruction::ret(Operand::Symbol(k)));
        callee.add_block(callee_block);
        let callee_sym = graph.add_function_symbol(callee);
        graph
            .attach_symbol_to_namespace(ns, callee_sym)
            .expect("attach");

        let mut caller = Function::new("caller");
        let mut caller_block = Block::new(BlockId(1));
        caller_block.append_instruction(Instruction {
            opcode: Opcode::Call,
            ty: Type::CapPtr,
            result: Some(ValueId(0)),
            operands: vec![Operand::Symbol(callee_sym)],
            mem_flags: 0,
            mem_order: 0,
            mem_align: 0,
        });
        caller_block.append_instruction(Instruction {
            opcode: Opcode::Select,
            ty: Type::CapPtr,
            result: Some(ValueId(1)),
            operands: vec![
                Operand::Symbol(cond),
                Operand::Symbol(base_cap),
                Operand::Value(ValueId(0)),
            ],
            mem_flags: 0,
            mem_order: 0,
            mem_align: 0,
        });
        caller_block.append_instruction(Instruction::ret(Operand::Value(ValueId(1))));
        caller.add_block(caller_block);
        let caller_sym = graph.add_function_symbol(caller);
        graph
            .attach_symbol_to_namespace(ns, caller_sym)
            .expect("attach");

        let out = codegen.compile(&graph, &opts_x86_64_v2()).expect("compile");

        let mut want = vec![0x48, 0xB8];
        want.extend_from_slice(&9i64.to_le_bytes());
        want.push(0xC3);
        want.extend_from_slice(&[0x48, 0xB8]);
        want.extend_from_slice(&0i64.to_le_bytes());
        want.extend_from_slice(&[
            0xFF, 0xD0, // call rax
            0xB9,
        ]);
        want.extend_from_slice(&0i32.to_le_bytes());
        want.extend_from_slice(&[
            0x85, 0xC9, // test ecx, ecx
            0x48, 0xBA,
        ]);
        want.extend_from_slice(&0i64.to_le_bytes());
        want.extend_from_slice(&[
            0x48, 0x0F, 0x45, 0xC2, // cmovne rax, rdx
            0xC3,
        ]);
        assert_eq!(out.object.bytes, want);
        assert_eq!(out.relocations.len(), 2);
        assert_eq!(out.relocations[0].offset, 13);
        assert_eq!(out.relocations[0].symbol, "callee");
        assert_eq!(out.relocations[1].offset, 32);
        assert_eq!(out.relocations[1].symbol, "std.cap::base");
    }

    #[test]
    fn compile_call_then_capfromraw_then_ret_uses_local_pointer_value() {
        let codegen = Codegen;
        let mut graph = SymbolGraph::new();
        let ns = graph.add_namespace("m");

        let mut callee = Function::new("callee");
        let mut callee_block = Block::new(BlockId(0));
        let k = graph.add_constant_symbol(Constant::i64(9));
        graph.attach_symbol_to_namespace(ns, k).expect("attach");
        callee_block.append_instruction(Instruction::ret(Operand::Symbol(k)));
        callee.add_block(callee_block);
        let callee_sym = graph.add_function_symbol(callee);
        graph
            .attach_symbol_to_namespace(ns, callee_sym)
            .expect("attach");

        let mut caller = Function::new("caller");
        let mut caller_block = Block::new(BlockId(1));
        caller_block.append_instruction(Instruction {
            opcode: Opcode::Call,
            ty: Type::RawPtr,
            result: Some(ValueId(0)),
            operands: vec![Operand::Symbol(callee_sym)],
            mem_flags: 0,
            mem_order: 0,
            mem_align: 0,
        });
        caller_block.append_instruction(Instruction {
            opcode: Opcode::CapFromRaw,
            ty: Type::CapPtr,
            result: Some(ValueId(1)),
            operands: vec![Operand::Value(ValueId(0))],
            mem_flags: 0,
            mem_order: 0,
            mem_align: 0,
        });
        caller_block.append_instruction(Instruction::ret(Operand::Value(ValueId(1))));
        caller.add_block(caller_block);
        let caller_sym = graph.add_function_symbol(caller);
        graph
            .attach_symbol_to_namespace(ns, caller_sym)
            .expect("attach");

        let out = codegen.compile(&graph, &opts_x86_64_v2()).expect("compile");

        let mut want = vec![0x48, 0xB8];
        want.extend_from_slice(&9i64.to_le_bytes());
        want.push(0xC3);
        want.extend_from_slice(&[0x48, 0xB8]);
        want.extend_from_slice(&0i64.to_le_bytes());
        want.extend_from_slice(&[0xFF, 0xD0, 0xC3]);
        assert_eq!(out.object.bytes, want);
        assert_eq!(out.relocations.len(), 1);
        assert_eq!(out.relocations[0].offset, 13);
        assert_eq!(out.relocations[0].symbol, "callee");
    }

    #[test]
    fn compile_call_then_rawfromcap_then_ret_uses_local_pointer_value() {
        let codegen = Codegen;
        let mut graph = SymbolGraph::new();
        let ns = graph.add_namespace("m");

        let mut callee = Function::new("callee");
        let mut callee_block = Block::new(BlockId(0));
        let k = graph.add_constant_symbol(Constant::i64(9));
        graph.attach_symbol_to_namespace(ns, k).expect("attach");
        callee_block.append_instruction(Instruction::ret(Operand::Symbol(k)));
        callee.add_block(callee_block);
        let callee_sym = graph.add_function_symbol(callee);
        graph
            .attach_symbol_to_namespace(ns, callee_sym)
            .expect("attach");

        let mut caller = Function::new("caller");
        let mut caller_block = Block::new(BlockId(1));
        caller_block.append_instruction(Instruction {
            opcode: Opcode::Call,
            ty: Type::CapPtr,
            result: Some(ValueId(0)),
            operands: vec![Operand::Symbol(callee_sym)],
            mem_flags: 0,
            mem_order: 0,
            mem_align: 0,
        });
        caller_block.append_instruction(Instruction {
            opcode: Opcode::RawFromCap,
            ty: Type::RawPtr,
            result: Some(ValueId(1)),
            operands: vec![Operand::Value(ValueId(0))],
            mem_flags: 0,
            mem_order: 0,
            mem_align: 0,
        });
        caller_block.append_instruction(Instruction::ret(Operand::Value(ValueId(1))));
        caller.add_block(caller_block);
        let caller_sym = graph.add_function_symbol(caller);
        graph
            .attach_symbol_to_namespace(ns, caller_sym)
            .expect("attach");

        let out = codegen.compile(&graph, &opts_x86_64_v2()).expect("compile");

        let mut want = vec![0x48, 0xB8];
        want.extend_from_slice(&9i64.to_le_bytes());
        want.push(0xC3);
        want.extend_from_slice(&[0x48, 0xB8]);
        want.extend_from_slice(&0i64.to_le_bytes());
        want.extend_from_slice(&[0xFF, 0xD0, 0xC3]);
        assert_eq!(out.object.bytes, want);
        assert_eq!(out.relocations.len(), 1);
        assert_eq!(out.relocations[0].offset, 13);
        assert_eq!(out.relocations[0].symbol, "callee");
    }

    #[test]
    fn compile_call_with_one_i64_symbol_arg_emits_sysv_mov_rdi_then_call() {
        let codegen = Codegen;
        let mut graph = SymbolGraph::new();
        let ns = graph.add_namespace("m");
        let arg = graph.add_constant_symbol(Constant::i64(1));
        graph.attach_symbol_to_namespace(ns, arg).expect("attach");

        let mut callee = Function::new("callee");
        let mut callee_block = Block::new(BlockId(0));
        callee_block.append_instruction(Instruction::ret(Operand::Symbol(arg)));
        callee.add_block(callee_block);
        let callee_sym = graph.add_function_symbol(callee);
        graph
            .attach_symbol_to_namespace(ns, callee_sym)
            .expect("attach");

        let mut caller = Function::new("caller");
        let mut caller_block = Block::new(BlockId(0));
        caller_block.append_instruction(Instruction {
            opcode: Opcode::Call,
            ty: Type::I64,
            result: Some(ValueId(0)),
            operands: vec![Operand::Symbol(callee_sym), Operand::Symbol(arg)],
            mem_flags: 0,
            mem_order: 0,
            mem_align: 0,
        });
        caller_block.append_instruction(Instruction::ret(Operand::Value(ValueId(0))));
        caller.add_block(caller_block);
        let caller_sym = graph.add_function_symbol(caller);
        graph
            .attach_symbol_to_namespace(ns, caller_sym)
            .expect("attach");

        let out = codegen.compile(&graph, &CompileOptions::default()).expect("compile");

        let mut want = Vec::new();
        want.extend_from_slice(&[0x48, 0xB8]);
        want.extend_from_slice(&1i64.to_le_bytes());
        want.push(0xC3);
        want.extend_from_slice(&[0x48, 0xB8]);
        want.extend_from_slice(&1i64.to_le_bytes());
        want.extend_from_slice(&[0x48, 0x89, 0xC7]);
        want.extend_from_slice(&[0x48, 0xB8]);
        want.extend_from_slice(&0i64.to_le_bytes());
        want.extend_from_slice(&[0xFF, 0xD0, 0xC3]);
        assert_eq!(out.object.bytes, want);
        assert_eq!(out.relocations.len(), 1);
        assert_eq!(out.relocations[0].symbol, "callee");
        assert_eq!(out.function_symbols.len(), 2);
    }

    #[test]
    fn compile_load_then_ret_emits_memory_read_with_relocation() {
        let codegen = Codegen;
        let mut graph = SymbolGraph::new();
        let ns = graph.add_namespace("m");
        let ptr = graph.add_imported_value_symbol(orchid_ir::ImportedValue::new(
            "std.mem",
            "p",
            Type::RawPtr,
        ));
        graph.attach_symbol_to_namespace(ns, ptr).expect("attach");

        let mut function = Function::new("f");
        let mut block = Block::new(BlockId(0));
        block.append_instruction(Instruction {
            opcode: Opcode::Load,
            ty: Type::I64,
            result: Some(ValueId(0)),
            operands: vec![Operand::Symbol(ptr)],
            mem_flags: 0,
            mem_order: 0,
            mem_align: 0,
        });
        block.append_instruction(Instruction::ret(Operand::Value(ValueId(0))));
        function.add_block(block);
        let f = graph.add_function_symbol(function);
        graph.attach_symbol_to_namespace(ns, f).expect("attach");

        let out = codegen.compile(&graph, &opts_x86_64_v2()).expect("compile");

        let mut want = vec![0x48, 0xB9];
        want.extend_from_slice(&0i64.to_le_bytes());
        want.extend_from_slice(&[0x48, 0x8B, 0x01, 0xC3]);
        assert_eq!(out.object.bytes, want);
        assert_eq!(out.relocations.len(), 1);
        assert_eq!(out.relocations[0].offset, 2);
        assert_eq!(out.relocations[0].symbol, "std.mem::p");
    }

    #[test]
    fn compile_store_then_ret_emits_memory_write_with_relocation() {
        let codegen = Codegen;
        let mut graph = SymbolGraph::new();
        let ns = graph.add_namespace("m");
        let ptr = graph.add_imported_value_symbol(orchid_ir::ImportedValue::new(
            "std.mem",
            "p",
            Type::RawPtr,
        ));
        let val = graph.add_constant_symbol(Constant::i64(42));
        graph.attach_symbol_to_namespace(ns, ptr).expect("attach");
        graph.attach_symbol_to_namespace(ns, val).expect("attach");

        let mut function = Function::new("f");
        let mut block = Block::new(BlockId(0));
        block.append_instruction(Instruction {
            opcode: Opcode::Store,
            ty: Type::Void,
            result: None,
            operands: vec![Operand::Symbol(ptr), Operand::Symbol(val)],
            mem_flags: 0,
            mem_order: 0,
            mem_align: 0,
        });
        block.append_instruction(Instruction::ret(Operand::Symbol(ptr)));
        function.add_block(block);
        let f = graph.add_function_symbol(function);
        graph.attach_symbol_to_namespace(ns, f).expect("attach");

        let out = codegen.compile(&graph, &opts_x86_64_v2()).expect("compile");

        let mut want = vec![0x48, 0xB9];
        want.extend_from_slice(&0i64.to_le_bytes());
        want.extend_from_slice(&[0x48, 0xB8]);
        want.extend_from_slice(&42i64.to_le_bytes());
        want.extend_from_slice(&[0x48, 0x89, 0x01, 0xC3]);
        assert_eq!(out.object.bytes, want);
        assert_eq!(out.relocations.len(), 1);
        assert_eq!(out.relocations[0].offset, 2);
        assert_eq!(out.relocations[0].symbol, "std.mem::p");
    }

    #[test]
    fn compile_store_with_non_constant_value_is_rejected() {
        let codegen = Codegen;
        let mut graph = SymbolGraph::new();
        let ns = graph.add_namespace("m");
        let ptr = graph.add_imported_value_symbol(orchid_ir::ImportedValue::new(
            "std.mem",
            "p",
            Type::RawPtr,
        ));
        graph.attach_symbol_to_namespace(ns, ptr).expect("attach");

        let mut function = Function::new("f");
        let mut block = Block::new(BlockId(0));
        block.append_instruction(Instruction {
            opcode: Opcode::Store,
            ty: Type::Void,
            result: None,
            operands: vec![Operand::Symbol(ptr), Operand::Value(ValueId(0))],
            mem_flags: 0,
            mem_order: 0,
            mem_align: 0,
        });
        block.append_instruction(Instruction::ret(Operand::Symbol(ptr)));
        function.add_block(block);
        let f = graph.add_function_symbol(function);
        graph.attach_symbol_to_namespace(ns, f).expect("attach");

        let mut opts = CompileOptions::default();
        opts.verify_ir = false;
        let err = codegen.compile(&graph, &opts).expect_err("must fail");
        assert!(matches!(err, CodegenError::Unsupported { .. }));
    }

    #[test]
    fn compile_call_ptr_then_load_then_ret_uses_local_pointer_value() {
        let codegen = Codegen;
        let mut graph = SymbolGraph::new();
        let ns = graph.add_namespace("m");
        let k = graph.add_constant_symbol(Constant::i64(7));
        graph.attach_symbol_to_namespace(ns, k).expect("attach");

        let mut callee = Function::new("callee");
        let mut callee_block = Block::new(BlockId(0));
        callee_block.append_instruction(Instruction::ret(Operand::Symbol(k)));
        callee.add_block(callee_block);
        let callee_sym = graph.add_function_symbol(callee);
        graph
            .attach_symbol_to_namespace(ns, callee_sym)
            .expect("attach");

        let mut caller = Function::new("caller");
        let mut caller_block = Block::new(BlockId(1));
        caller_block.append_instruction(Instruction {
            opcode: Opcode::Call,
            ty: Type::RawPtr,
            result: Some(ValueId(0)),
            operands: vec![Operand::Symbol(callee_sym)],
            mem_flags: 0,
            mem_order: 0,
            mem_align: 0,
        });
        caller_block.append_instruction(Instruction {
            opcode: Opcode::Load,
            ty: Type::I64,
            result: Some(ValueId(1)),
            operands: vec![Operand::Value(ValueId(0))],
            mem_flags: 0,
            mem_order: 0,
            mem_align: 0,
        });
        caller_block.append_instruction(Instruction::ret(Operand::Value(ValueId(1))));
        caller.add_block(caller_block);
        let caller_sym = graph.add_function_symbol(caller);
        graph
            .attach_symbol_to_namespace(ns, caller_sym)
            .expect("attach");

        let out = codegen
            .compile(&graph, &CompileOptions::default())
            .expect("compile");

        let mut want = vec![0x48, 0xB8];
        want.extend_from_slice(&7i64.to_le_bytes());
        want.push(0xC3);
        want.extend_from_slice(&[0x48, 0xB8]);
        want.extend_from_slice(&0i64.to_le_bytes());
        want.extend_from_slice(&[0xFF, 0xD0, 0x48, 0x89, 0xC1, 0x48, 0x8B, 0x01, 0xC3]);
        assert_eq!(out.object.bytes, want);
        assert_eq!(out.relocations.len(), 1);
        assert_eq!(out.relocations[0].offset, 13);
        assert_eq!(out.relocations[0].symbol, "callee");
    }

    #[test]
    fn compile_call_ptr_then_store_then_ret_uses_local_pointer_value() {
        let codegen = Codegen;
        let mut graph = SymbolGraph::new();
        let ns = graph.add_namespace("m");
        let k = graph.add_constant_symbol(Constant::i64(7));
        let v = graph.add_constant_symbol(Constant::i64(42));
        graph.attach_symbol_to_namespace(ns, k).expect("attach");
        graph.attach_symbol_to_namespace(ns, v).expect("attach");

        let mut callee = Function::new("callee");
        let mut callee_block = Block::new(BlockId(0));
        callee_block.append_instruction(Instruction::ret(Operand::Symbol(k)));
        callee.add_block(callee_block);
        let callee_sym = graph.add_function_symbol(callee);
        graph
            .attach_symbol_to_namespace(ns, callee_sym)
            .expect("attach");

        let mut caller = Function::new("caller");
        let mut caller_block = Block::new(BlockId(1));
        caller_block.append_instruction(Instruction {
            opcode: Opcode::Call,
            ty: Type::RawPtr,
            result: Some(ValueId(0)),
            operands: vec![Operand::Symbol(callee_sym)],
            mem_flags: 0,
            mem_order: 0,
            mem_align: 0,
        });
        caller_block.append_instruction(Instruction {
            opcode: Opcode::Store,
            ty: Type::Void,
            result: None,
            operands: vec![Operand::Value(ValueId(0)), Operand::Symbol(v)],
            mem_flags: 0,
            mem_order: 0,
            mem_align: 0,
        });
        caller_block.append_instruction(Instruction::ret(Operand::Value(ValueId(0))));
        caller.add_block(caller_block);
        let caller_sym = graph.add_function_symbol(caller);
        graph
            .attach_symbol_to_namespace(ns, caller_sym)
            .expect("attach");

        let out = codegen
            .compile(&graph, &CompileOptions::default())
            .expect("compile");

        let mut want = vec![0x48, 0xB8];
        want.extend_from_slice(&7i64.to_le_bytes());
        want.push(0xC3);
        want.extend_from_slice(&[0x48, 0xB8]);
        want.extend_from_slice(&0i64.to_le_bytes());
        want.extend_from_slice(&[0xFF, 0xD0, 0x48, 0x89, 0xC1]);
        want.extend_from_slice(&[0x48, 0xB8]);
        want.extend_from_slice(&42i64.to_le_bytes());
        want.extend_from_slice(&[0x48, 0x89, 0x01, 0x48, 0x89, 0xC8, 0xC3]);
        assert_eq!(out.object.bytes, want);
        assert_eq!(out.relocations.len(), 1);
        assert_eq!(out.relocations[0].offset, 13);
        assert_eq!(out.relocations[0].symbol, "callee");
    }

    #[test]
    fn compile_atomic_add_then_ret_is_supported() {
        let codegen = Codegen;
        let mut graph = SymbolGraph::new();
        let ns = graph.add_namespace("m");
        let ptr = graph.add_imported_value_symbol(orchid_ir::ImportedValue::new(
            "std.mem",
            "p",
            Type::RawPtr,
        ));
        let val = graph.add_constant_symbol(Constant::i64(5));
        graph.attach_symbol_to_namespace(ns, ptr).expect("attach");
        graph.attach_symbol_to_namespace(ns, val).expect("attach");

        let mut function = Function::new("f");
        let mut block = Block::new(BlockId(0));
        block.append_instruction(Instruction {
            opcode: Opcode::AtomicAdd,
            ty: Type::I64,
            result: Some(ValueId(0)),
            operands: vec![Operand::Symbol(ptr), Operand::Symbol(val)],
            mem_flags: 0b10,
            mem_order: 4,
            mem_align: 0,
        });
        block.append_instruction(Instruction::ret(Operand::Value(ValueId(0))));
        function.add_block(block);
        let f = graph.add_function_symbol(function);
        graph.attach_symbol_to_namespace(ns, f).expect("attach");

        let out = codegen.compile(&graph, &opts_x86_64_v2()).expect("compile");

        let mut want = vec![0x48, 0xB9];
        want.extend_from_slice(&0i64.to_le_bytes());
        want.extend_from_slice(&[0x48, 0xB8]);
        want.extend_from_slice(&5i64.to_le_bytes());
        want.extend_from_slice(&[0xF0, 0x48, 0x0F, 0xC1, 0x01, 0xC3]);
        assert_eq!(out.object.bytes, want);
        assert_eq!(out.relocations.len(), 1);
        assert_eq!(out.relocations[0].offset, 2);
        assert_eq!(out.relocations[0].symbol, "std.mem::p");
    }

    #[test]
    fn compile_atomic_sub_then_ret_is_supported() {
        let codegen = Codegen;
        let mut graph = SymbolGraph::new();
        let ns = graph.add_namespace("m");
        let ptr = graph.add_imported_value_symbol(orchid_ir::ImportedValue::new(
            "std.mem",
            "p",
            Type::RawPtr,
        ));
        let val = graph.add_constant_symbol(Constant::i64(9));
        graph.attach_symbol_to_namespace(ns, ptr).expect("attach");
        graph.attach_symbol_to_namespace(ns, val).expect("attach");

        let mut function = Function::new("f");
        let mut block = Block::new(BlockId(0));
        block.append_instruction(Instruction {
            opcode: Opcode::AtomicSub,
            ty: Type::I64,
            result: Some(ValueId(0)),
            operands: vec![Operand::Symbol(ptr), Operand::Symbol(val)],
            mem_flags: 0b10,
            mem_order: 1,
            mem_align: 0,
        });
        block.append_instruction(Instruction::ret(Operand::Value(ValueId(0))));
        function.add_block(block);
        let f = graph.add_function_symbol(function);
        graph.attach_symbol_to_namespace(ns, f).expect("attach");

        let out = codegen.compile(&graph, &opts_x86_64_v2()).expect("compile");

        let mut want = vec![0x48, 0xB9];
        want.extend_from_slice(&0i64.to_le_bytes());
        want.extend_from_slice(&[0x48, 0xB8]);
        want.extend_from_slice(&9i64.to_le_bytes());
        want.extend_from_slice(&[0x48, 0xF7, 0xD8, 0xF0, 0x48, 0x0F, 0xC1, 0x01, 0xC3]);
        assert_eq!(out.object.bytes, want);
        assert_eq!(out.relocations.len(), 1);
        assert_eq!(out.relocations[0].offset, 2);
        assert_eq!(out.relocations[0].symbol, "std.mem::p");
    }

    #[test]
    fn compile_atomic_add_i32_then_ret_is_supported() {
        let codegen = Codegen;
        let mut graph = SymbolGraph::new();
        let ns = graph.add_namespace("m");
        let ptr = graph.add_imported_value_symbol(orchid_ir::ImportedValue::new(
            "std.mem",
            "p",
            Type::RawPtr,
        ));
        let val = graph.add_constant_symbol(Constant::i32(7));
        graph.attach_symbol_to_namespace(ns, ptr).expect("attach");
        graph.attach_symbol_to_namespace(ns, val).expect("attach");

        let mut function = Function::new("f");
        let mut block = Block::new(BlockId(0));
        block.append_instruction(Instruction {
            opcode: Opcode::AtomicAdd,
            ty: Type::I32,
            result: Some(ValueId(0)),
            operands: vec![Operand::Symbol(ptr), Operand::Symbol(val)],
            mem_flags: 0b10,
            mem_order: 0,
            mem_align: 0,
        });
        block.append_instruction(Instruction::ret(Operand::Value(ValueId(0))));
        function.add_block(block);
        let f = graph.add_function_symbol(function);
        graph.attach_symbol_to_namespace(ns, f).expect("attach");

        let out = codegen.compile(&graph, &opts_x86_64_v2()).expect("compile");

        let mut want = vec![0x48, 0xB9];
        want.extend_from_slice(&0i64.to_le_bytes());
        want.extend_from_slice(&[0x48, 0xB8]);
        want.extend_from_slice(&7i64.to_le_bytes());
        want.extend_from_slice(&[0xF0, 0x0F, 0xC1, 0x01, 0xC3]);
        assert_eq!(out.object.bytes, want);
        assert_eq!(out.relocations.len(), 1);
        assert_eq!(out.relocations[0].offset, 2);
        assert_eq!(out.relocations[0].symbol, "std.mem::p");
    }

    #[test]
    fn compile_atomic_add_with_baseline_subset_uses_compat_fallback() {
        let codegen = Codegen;
        let mut graph = SymbolGraph::new();
        let ns = graph.add_namespace("m");
        let ptr = graph.add_imported_value_symbol(orchid_ir::ImportedValue::new(
            "std.mem",
            "p",
            Type::RawPtr,
        ));
        let val = graph.add_constant_symbol(Constant::i64(5));
        graph.attach_symbol_to_namespace(ns, ptr).expect("attach");
        graph.attach_symbol_to_namespace(ns, val).expect("attach");

        let mut function = Function::new("f");
        let mut block = Block::new(BlockId(0));
        block.append_instruction(Instruction {
            opcode: Opcode::AtomicAdd,
            ty: Type::I64,
            result: Some(ValueId(0)),
            operands: vec![Operand::Symbol(ptr), Operand::Symbol(val)],
            mem_flags: 0b10,
            mem_order: 0,
            mem_align: 0,
        });
        block.append_instruction(Instruction::ret(Operand::Value(ValueId(0))));
        function.add_block(block);
        let f = graph.add_function_symbol(function);
        graph.attach_symbol_to_namespace(ns, f).expect("attach");

        let out = codegen
            .compile(&graph, &CompileOptions::default())
            .expect("compile");
        let mut want = vec![0x48, 0xB9];
        want.extend_from_slice(&0i64.to_le_bytes());
        want.extend_from_slice(&[0x48, 0xB8]);
        want.extend_from_slice(&5i64.to_le_bytes());
        want.extend_from_slice(&[
            0x49, 0x89, 0xC2, // mov r10, rax
            0x48, 0x8B, 0x01, // mov rax, [rcx]
            0x48, 0x89, 0xC2, // mov rdx, rax
            0x4C, 0x01, 0xD2, // add rdx, r10
            0xF0, 0x48, 0x0F, 0xB1, 0x11, // lock cmpxchg [rcx], rdx
            0x75, 0xF3, // jne loop_start
            0xC3,
        ]);
        assert_eq!(out.object.bytes, want);
        assert_eq!(out.relocations.len(), 1);
        assert_eq!(out.relocations[0].offset, 2);
        assert_eq!(out.relocations[0].symbol, "std.mem::p");
    }

    #[test]
    fn compile_float_mul_with_baseline_subset_uses_compat_fallback() {
        let codegen = Codegen;
        let mut graph = SymbolGraph::new();
        let ns = graph.add_namespace("m");
        let a = graph.add_constant_symbol(Constant::f32(1.0));
        let b = graph.add_constant_symbol(Constant::f32(2.0));
        graph.attach_symbol_to_namespace(ns, a).expect("attach");
        graph.attach_symbol_to_namespace(ns, b).expect("attach");

        let mut function = Function::new("f");
        let mut block = Block::new(BlockId(0));
        block.append_instruction(Instruction {
            opcode: Opcode::Mul,
            ty: Type::F32,
            result: Some(ValueId(0)),
            operands: vec![Operand::Symbol(a), Operand::Symbol(b)],
            mem_flags: 0,
            mem_order: 0,
            mem_align: 0,
        });
        block.append_instruction(Instruction::ret(Operand::Value(ValueId(0))));
        function.add_block(block);
        let f = graph.add_function_symbol(function);
        graph.attach_symbol_to_namespace(ns, f).expect("attach");

        let out = codegen
            .compile(&graph, &CompileOptions::default())
            .expect("compile");
        let mut want = vec![0xB8];
        want.extend_from_slice(&(0x40000000u32 as i32).to_le_bytes()); // 1.0f * 2.0f = 2.0f
        want.push(0xC3);
        assert_eq!(out.object.bytes, want);
    }

    #[test]
    fn compile_atomic_add_without_atomic_flag_is_rejected() {
        let codegen = Codegen;
        let mut graph = SymbolGraph::new();
        let ns = graph.add_namespace("m");
        let ptr = graph.add_imported_value_symbol(orchid_ir::ImportedValue::new(
            "std.mem",
            "p",
            Type::RawPtr,
        ));
        let val = graph.add_constant_symbol(Constant::i64(3));
        graph.attach_symbol_to_namespace(ns, ptr).expect("attach");
        graph.attach_symbol_to_namespace(ns, val).expect("attach");

        let mut function = Function::new("f");
        let mut block = Block::new(BlockId(0));
        block.append_instruction(Instruction {
            opcode: Opcode::AtomicAdd,
            ty: Type::I64,
            result: Some(ValueId(0)),
            operands: vec![Operand::Symbol(ptr), Operand::Symbol(val)],
            mem_flags: 0,
            mem_order: 0,
            mem_align: 0,
        });
        block.append_instruction(Instruction::ret(Operand::Value(ValueId(0))));
        function.add_block(block);
        let f = graph.add_function_symbol(function);
        graph.attach_symbol_to_namespace(ns, f).expect("attach");

        let mut opts = CompileOptions::default();
        opts.verify_ir = false;
        opts.subset = CpuSubset::X86_64V2;
        let err = codegen.compile(&graph, &opts).expect_err("must fail");
        assert!(matches!(err, CodegenError::Unsupported { .. }));
    }

    #[test]
    fn compile_cmpxchg_then_ret_is_supported() {
        let codegen = Codegen;
        let mut graph = SymbolGraph::new();
        let ns = graph.add_namespace("m");
        let ptr = graph.add_imported_value_symbol(orchid_ir::ImportedValue::new(
            "std.mem",
            "p",
            Type::RawPtr,
        ));
        let expected = graph.add_constant_symbol(Constant::i64(11));
        let desired = graph.add_constant_symbol(Constant::i64(22));
        graph.attach_symbol_to_namespace(ns, ptr).expect("attach");
        graph
            .attach_symbol_to_namespace(ns, expected)
            .expect("attach");
        graph
            .attach_symbol_to_namespace(ns, desired)
            .expect("attach");

        let mut function = Function::new("f");
        let mut block = Block::new(BlockId(0));
        block.append_instruction(Instruction {
            opcode: Opcode::CmpXchg,
            ty: Type::I64,
            result: Some(ValueId(0)),
            operands: vec![
                Operand::Symbol(ptr),
                Operand::Symbol(expected),
                Operand::Symbol(desired),
            ],
            mem_flags: 0b10,
            mem_order: 4,
            mem_align: 0,
        });
        block.append_instruction(Instruction::ret(Operand::Value(ValueId(0))));
        function.add_block(block);
        let f = graph.add_function_symbol(function);
        graph.attach_symbol_to_namespace(ns, f).expect("attach");

        let out = codegen.compile(&graph, &opts_x86_64_v2()).expect("compile");

        let mut want = vec![0x48, 0xB9];
        want.extend_from_slice(&0i64.to_le_bytes());
        want.extend_from_slice(&[0x48, 0xB8]);
        want.extend_from_slice(&22i64.to_le_bytes());
        want.extend_from_slice(&[0x48, 0x89, 0xC2]);
        want.extend_from_slice(&[0x48, 0xB8]);
        want.extend_from_slice(&11i64.to_le_bytes());
        want.extend_from_slice(&[0xF0, 0x48, 0x0F, 0xB1, 0x11, 0xC3]);
        assert_eq!(out.object.bytes, want);
        assert_eq!(out.relocations.len(), 1);
        assert_eq!(out.relocations[0].offset, 2);
        assert_eq!(out.relocations[0].symbol, "std.mem::p");
    }

    #[test]
    fn compile_cmpxchg_i32_then_ret_is_supported() {
        let codegen = Codegen;
        let mut graph = SymbolGraph::new();
        let ns = graph.add_namespace("m");
        let ptr = graph.add_imported_value_symbol(orchid_ir::ImportedValue::new(
            "std.mem",
            "p",
            Type::RawPtr,
        ));
        let expected = graph.add_constant_symbol(Constant::i32(3));
        let desired = graph.add_constant_symbol(Constant::i32(4));
        graph.attach_symbol_to_namespace(ns, ptr).expect("attach");
        graph
            .attach_symbol_to_namespace(ns, expected)
            .expect("attach");
        graph
            .attach_symbol_to_namespace(ns, desired)
            .expect("attach");

        let mut function = Function::new("f");
        let mut block = Block::new(BlockId(0));
        block.append_instruction(Instruction {
            opcode: Opcode::CmpXchg,
            ty: Type::I32,
            result: Some(ValueId(0)),
            operands: vec![
                Operand::Symbol(ptr),
                Operand::Symbol(expected),
                Operand::Symbol(desired),
            ],
            mem_flags: 0b10,
            mem_order: 0,
            mem_align: 0,
        });
        block.append_instruction(Instruction::ret(Operand::Value(ValueId(0))));
        function.add_block(block);
        let f = graph.add_function_symbol(function);
        graph.attach_symbol_to_namespace(ns, f).expect("attach");

        let out = codegen.compile(&graph, &opts_x86_64_v2()).expect("compile");

        let mut want = vec![0x48, 0xB9];
        want.extend_from_slice(&0i64.to_le_bytes());
        want.extend_from_slice(&[0x48, 0xB8]);
        want.extend_from_slice(&4i64.to_le_bytes());
        want.extend_from_slice(&[0x48, 0x89, 0xC2]);
        want.extend_from_slice(&[0x48, 0xB8]);
        want.extend_from_slice(&3i64.to_le_bytes());
        want.extend_from_slice(&[0xF0, 0x0F, 0xB1, 0x11, 0xC3]);
        assert_eq!(out.object.bytes, want);
    }

    #[test]
    fn compile_cmpxchg_without_atomic_flag_is_rejected() {
        let codegen = Codegen;
        let mut graph = SymbolGraph::new();
        let ns = graph.add_namespace("m");
        let ptr = graph.add_imported_value_symbol(orchid_ir::ImportedValue::new(
            "std.mem",
            "p",
            Type::RawPtr,
        ));
        let expected = graph.add_constant_symbol(Constant::i64(1));
        let desired = graph.add_constant_symbol(Constant::i64(2));
        graph.attach_symbol_to_namespace(ns, ptr).expect("attach");
        graph
            .attach_symbol_to_namespace(ns, expected)
            .expect("attach");
        graph
            .attach_symbol_to_namespace(ns, desired)
            .expect("attach");

        let mut function = Function::new("f");
        let mut block = Block::new(BlockId(0));
        block.append_instruction(Instruction {
            opcode: Opcode::CmpXchg,
            ty: Type::I64,
            result: Some(ValueId(0)),
            operands: vec![
                Operand::Symbol(ptr),
                Operand::Symbol(expected),
                Operand::Symbol(desired),
            ],
            mem_flags: 0,
            mem_order: 0,
            mem_align: 0,
        });
        block.append_instruction(Instruction::ret(Operand::Value(ValueId(0))));
        function.add_block(block);
        let f = graph.add_function_symbol(function);
        graph.attach_symbol_to_namespace(ns, f).expect("attach");

        let mut opts = CompileOptions::default();
        opts.verify_ir = false;
        opts.subset = CpuSubset::X86_64V2;
        let err = codegen.compile(&graph, &opts).expect_err("must fail");
        assert!(matches!(err, CodegenError::Unsupported { .. }));
    }

    #[test]
    fn compile_load_then_cmpxchg_then_ret_allows_local_expected_value() {
        let codegen = Codegen;
        let mut graph = SymbolGraph::new();
        let ns = graph.add_namespace("m");
        let ptr = graph.add_imported_value_symbol(orchid_ir::ImportedValue::new(
            "std.mem",
            "p",
            Type::RawPtr,
        ));
        let desired = graph.add_constant_symbol(Constant::i64(22));
        graph.attach_symbol_to_namespace(ns, ptr).expect("attach");
        graph
            .attach_symbol_to_namespace(ns, desired)
            .expect("attach");

        let mut function = Function::new("f");
        let mut block = Block::new(BlockId(0));
        block.append_instruction(Instruction {
            opcode: Opcode::Load,
            ty: Type::I64,
            result: Some(ValueId(0)),
            operands: vec![Operand::Symbol(ptr)],
            mem_flags: 0,
            mem_order: 0,
            mem_align: 0,
        });
        block.append_instruction(Instruction {
            opcode: Opcode::CmpXchg,
            ty: Type::I64,
            result: Some(ValueId(1)),
            operands: vec![
                Operand::Symbol(ptr),
                Operand::Value(ValueId(0)),
                Operand::Symbol(desired),
            ],
            mem_flags: 0b10,
            mem_order: 0,
            mem_align: 0,
        });
        block.append_instruction(Instruction::ret(Operand::Value(ValueId(1))));
        function.add_block(block);
        let f = graph.add_function_symbol(function);
        graph.attach_symbol_to_namespace(ns, f).expect("attach");

        let out = codegen.compile(&graph, &opts_x86_64_v2()).expect("compile");

        let mut want = vec![0x48, 0xB9];
        want.extend_from_slice(&0i64.to_le_bytes());
        want.extend_from_slice(&[0x48, 0x8B, 0x01]);
        want.extend_from_slice(&[0x48, 0x89, 0xC2]);
        want.extend_from_slice(&[0x48, 0xB8]);
        want.extend_from_slice(&22i64.to_le_bytes());
        want.extend_from_slice(&[0x48, 0x87, 0xC2, 0xF0, 0x48, 0x0F, 0xB1, 0x11, 0xC3]);
        assert_eq!(out.object.bytes, want);
        assert_eq!(out.relocations.len(), 1);
        assert_eq!(out.relocations[0].offset, 2);
        assert_eq!(out.relocations[0].symbol, "std.mem::p");
    }

    #[test]
    fn compile_load_then_cmpxchg_then_ret_allows_local_desired_value() {
        let codegen = Codegen;
        let mut graph = SymbolGraph::new();
        let ns = graph.add_namespace("m");
        let ptr = graph.add_imported_value_symbol(orchid_ir::ImportedValue::new(
            "std.mem",
            "p",
            Type::RawPtr,
        ));
        let expected = graph.add_constant_symbol(Constant::i64(11));
        graph.attach_symbol_to_namespace(ns, ptr).expect("attach");
        graph
            .attach_symbol_to_namespace(ns, expected)
            .expect("attach");

        let mut function = Function::new("f");
        let mut block = Block::new(BlockId(0));
        block.append_instruction(Instruction {
            opcode: Opcode::Load,
            ty: Type::I64,
            result: Some(ValueId(0)),
            operands: vec![Operand::Symbol(ptr)],
            mem_flags: 0,
            mem_order: 0,
            mem_align: 0,
        });
        block.append_instruction(Instruction {
            opcode: Opcode::CmpXchg,
            ty: Type::I64,
            result: Some(ValueId(1)),
            operands: vec![
                Operand::Symbol(ptr),
                Operand::Symbol(expected),
                Operand::Value(ValueId(0)),
            ],
            mem_flags: 0b10,
            mem_order: 0,
            mem_align: 0,
        });
        block.append_instruction(Instruction::ret(Operand::Value(ValueId(1))));
        function.add_block(block);
        let f = graph.add_function_symbol(function);
        graph.attach_symbol_to_namespace(ns, f).expect("attach");

        let out = codegen.compile(&graph, &opts_x86_64_v2()).expect("compile");

        let mut want = vec![0x48, 0xB9];
        want.extend_from_slice(&0i64.to_le_bytes());
        want.extend_from_slice(&[0x48, 0x8B, 0x01]);
        want.extend_from_slice(&[0x48, 0x89, 0xC2]);
        want.extend_from_slice(&[0x48, 0xB8]);
        want.extend_from_slice(&11i64.to_le_bytes());
        want.extend_from_slice(&[0xF0, 0x48, 0x0F, 0xB1, 0x11, 0xC3]);
        assert_eq!(out.object.bytes, want);
        assert_eq!(out.relocations.len(), 1);
        assert_eq!(out.relocations[0].offset, 2);
        assert_eq!(out.relocations[0].symbol, "std.mem::p");
    }

    #[test]
    fn compile_load_then_cmpxchg_without_local_expected_or_desired_is_rejected() {
        let codegen = Codegen;
        let mut graph = SymbolGraph::new();
        let ns = graph.add_namespace("m");
        let ptr = graph.add_imported_value_symbol(orchid_ir::ImportedValue::new(
            "std.mem",
            "p",
            Type::RawPtr,
        ));
        let expected = graph.add_constant_symbol(Constant::i64(1));
        let desired = graph.add_constant_symbol(Constant::i64(2));
        graph.attach_symbol_to_namespace(ns, ptr).expect("attach");
        graph
            .attach_symbol_to_namespace(ns, expected)
            .expect("attach");
        graph
            .attach_symbol_to_namespace(ns, desired)
            .expect("attach");

        let mut function = Function::new("f");
        let mut block = Block::new(BlockId(0));
        block.append_instruction(Instruction {
            opcode: Opcode::Load,
            ty: Type::I64,
            result: Some(ValueId(0)),
            operands: vec![Operand::Symbol(ptr)],
            mem_flags: 0,
            mem_order: 0,
            mem_align: 0,
        });
        block.append_instruction(Instruction {
            opcode: Opcode::CmpXchg,
            ty: Type::I64,
            result: Some(ValueId(1)),
            operands: vec![
                Operand::Symbol(ptr),
                Operand::Symbol(expected),
                Operand::Symbol(desired),
            ],
            mem_flags: 0b10,
            mem_order: 0,
            mem_align: 0,
        });
        block.append_instruction(Instruction::ret(Operand::Value(ValueId(1))));
        function.add_block(block);
        let f = graph.add_function_symbol(function);
        graph.attach_symbol_to_namespace(ns, f).expect("attach");

        let mut opts = CompileOptions::default();
        opts.verify_ir = false;
        opts.subset = CpuSubset::X86_64V2;
        let err = codegen.compile(&graph, &opts).expect_err("must fail");
        assert!(matches!(err, CodegenError::Unsupported { .. }));
    }

    #[test]
    fn compile_atomic_seqcst_load_emits_fences() {
        let codegen = Codegen;
        let mut graph = SymbolGraph::new();
        let ns = graph.add_namespace("m");
        let ptr = graph.add_imported_value_symbol(orchid_ir::ImportedValue::new(
            "std.mem",
            "p",
            Type::RawPtr,
        ));
        graph.attach_symbol_to_namespace(ns, ptr).expect("attach");

        let mut function = Function::new("f");
        let mut block = Block::new(BlockId(0));
        block.append_instruction(Instruction {
            opcode: Opcode::Load,
            ty: Type::I64,
            result: Some(ValueId(0)),
            operands: vec![Operand::Symbol(ptr)],
            mem_flags: 0b10,
            mem_order: 4,
            mem_align: 0,
        });
        block.append_instruction(Instruction::ret(Operand::Value(ValueId(0))));
        function.add_block(block);
        let f = graph.add_function_symbol(function);
        graph.attach_symbol_to_namespace(ns, f).expect("attach");

        let out = codegen
            .compile(&graph, &CompileOptions::default())
            .expect("compile");

        let mut want = vec![0x48, 0xB9];
        want.extend_from_slice(&0i64.to_le_bytes());
        want.extend_from_slice(&[0x0F, 0xAE, 0xF0, 0x48, 0x8B, 0x01, 0x0F, 0xAE, 0xF0, 0xC3]);
        assert_eq!(out.object.bytes, want);
    }

    #[test]
    fn compile_atomic_relaxed_store_is_supported() {
        let codegen = Codegen;
        let mut graph = SymbolGraph::new();
        let ns = graph.add_namespace("m");
        let ptr = graph.add_imported_value_symbol(orchid_ir::ImportedValue::new(
            "std.mem",
            "p",
            Type::RawPtr,
        ));
        let val = graph.add_constant_symbol(Constant::i64(5));
        graph.attach_symbol_to_namespace(ns, ptr).expect("attach");
        graph.attach_symbol_to_namespace(ns, val).expect("attach");

        let mut function = Function::new("f");
        let mut block = Block::new(BlockId(0));
        block.append_instruction(Instruction {
            opcode: Opcode::Store,
            ty: Type::Void,
            result: None,
            operands: vec![Operand::Symbol(ptr), Operand::Symbol(val)],
            mem_flags: 0b10,
            mem_order: 0,
            mem_align: 0,
        });
        block.append_instruction(Instruction::ret(Operand::Symbol(ptr)));
        function.add_block(block);
        let f = graph.add_function_symbol(function);
        graph.attach_symbol_to_namespace(ns, f).expect("attach");

        let out = codegen
            .compile(&graph, &CompileOptions::default())
            .expect("compile");
        let mut want = vec![0x48, 0xB9];
        want.extend_from_slice(&0i64.to_le_bytes());
        want.extend_from_slice(&[0x48, 0xB8]);
        want.extend_from_slice(&5i64.to_le_bytes());
        want.extend_from_slice(&[0x0F, 0xAE, 0xF0, 0x48, 0x89, 0x01, 0x0F, 0xAE, 0xF0, 0xC3]);
        assert_eq!(out.object.bytes, want);
    }

    #[test]
    fn compile_non_seqcst_mem_order_is_accepted_with_fences() {
        let codegen = Codegen;
        let mut graph = SymbolGraph::new();
        let ns = graph.add_namespace("m");
        let ptr = graph.add_imported_value_symbol(orchid_ir::ImportedValue::new(
            "std.mem",
            "p",
            Type::RawPtr,
        ));
        graph.attach_symbol_to_namespace(ns, ptr).expect("attach");

        let mut function = Function::new("f");
        let mut block = Block::new(BlockId(0));
        block.append_instruction(Instruction {
            opcode: Opcode::Load,
            ty: Type::I64,
            result: Some(ValueId(0)),
            operands: vec![Operand::Symbol(ptr)],
            mem_flags: 0b10,
            mem_order: 1,
            mem_align: 0,
        });
        block.append_instruction(Instruction::ret(Operand::Value(ValueId(0))));
        function.add_block(block);
        let f = graph.add_function_symbol(function);
        graph.attach_symbol_to_namespace(ns, f).expect("attach");

        let mut opts = CompileOptions::default();
        opts.verify_ir = false;
        let out = codegen.compile(&graph, &opts).expect("compile");
        let mut want = vec![0x48, 0xB9];
        want.extend_from_slice(&0i64.to_le_bytes());
        want.extend_from_slice(&[0x0F, 0xAE, 0xF0, 0x48, 0x8B, 0x01, 0x0F, 0xAE, 0xF0, 0xC3]);
        assert_eq!(out.object.bytes, want);
    }

    #[test]
    fn compile_volatile_and_nonzero_align_are_accepted() {
        let codegen = Codegen;
        let mut graph = SymbolGraph::new();
        let ns = graph.add_namespace("m");
        let ptr = graph.add_imported_value_symbol(orchid_ir::ImportedValue::new(
            "std.mem",
            "p",
            Type::RawPtr,
        ));
        graph.attach_symbol_to_namespace(ns, ptr).expect("attach");

        let mut function = Function::new("f");
        let mut block = Block::new(BlockId(0));
        block.append_instruction(Instruction {
            opcode: Opcode::Load,
            ty: Type::I64,
            result: Some(ValueId(0)),
            operands: vec![Operand::Symbol(ptr)],
            mem_flags: 0b01,
            mem_order: 0,
            mem_align: 6,
        });
        block.append_instruction(Instruction::ret(Operand::Value(ValueId(0))));
        function.add_block(block);
        let f = graph.add_function_symbol(function);
        graph.attach_symbol_to_namespace(ns, f).expect("attach");

        let mut opts = CompileOptions::default();
        opts.verify_ir = false;
        let out = codegen.compile(&graph, &opts).expect("compile");
        let mut want = vec![0x48, 0xB9];
        want.extend_from_slice(&0i64.to_le_bytes());
        want.extend_from_slice(&[0x0F, 0xAE, 0xF0, 0x48, 0x8B, 0x01, 0x0F, 0xAE, 0xF0, 0xC3]);
        assert_eq!(out.object.bytes, want);
    }

    #[test]
    fn compile_ptradd_then_load_then_ret_is_supported() {
        let codegen = Codegen;
        let mut graph = SymbolGraph::new();
        let ns = graph.add_namespace("m");
        let base = graph.add_imported_value_symbol(orchid_ir::ImportedValue::new(
            "std.mem",
            "base",
            Type::RawPtr,
        ));
        let off = graph.add_constant_symbol(Constant::i64(8));
        graph.attach_symbol_to_namespace(ns, base).expect("attach");
        graph.attach_symbol_to_namespace(ns, off).expect("attach");

        let mut function = Function::new("f");
        let mut block = Block::new(BlockId(0));
        block.append_instruction(Instruction {
            opcode: Opcode::PtrAdd,
            ty: Type::RawPtr,
            result: Some(ValueId(0)),
            operands: vec![Operand::Symbol(base), Operand::Symbol(off)],
            mem_flags: 0,
            mem_order: 0,
            mem_align: 0,
        });
        block.append_instruction(Instruction {
            opcode: Opcode::Load,
            ty: Type::I64,
            result: Some(ValueId(1)),
            operands: vec![Operand::Value(ValueId(0))],
            mem_flags: 0,
            mem_order: 0,
            mem_align: 0,
        });
        block.append_instruction(Instruction::ret(Operand::Value(ValueId(1))));
        function.add_block(block);
        let f = graph.add_function_symbol(function);
        graph.attach_symbol_to_namespace(ns, f).expect("attach");

        let out = codegen
            .compile(&graph, &CompileOptions::default())
            .expect("compile");
        let mut want = vec![0x48, 0xB9];
        want.extend_from_slice(&0i64.to_le_bytes());
        want.extend_from_slice(&[0x48, 0x81, 0xC1]);
        want.extend_from_slice(&8i32.to_le_bytes());
        want.extend_from_slice(&[0x48, 0x8B, 0x01, 0xC3]);
        assert_eq!(out.object.bytes, want);
        assert_eq!(out.relocations.len(), 1);
        assert_eq!(out.relocations[0].symbol, "std.mem::base");
    }

    #[test]
    fn compile_f32_load_then_ret_is_supported() {
        let codegen = Codegen;
        let mut graph = SymbolGraph::new();
        let ns = graph.add_namespace("m");
        let ptr = graph.add_imported_value_symbol(orchid_ir::ImportedValue::new(
            "std.mem",
            "p",
            Type::RawPtr,
        ));
        graph.attach_symbol_to_namespace(ns, ptr).expect("attach");

        let mut function = Function::new("f");
        let mut block = Block::new(BlockId(0));
        block.append_instruction(Instruction {
            opcode: Opcode::Load,
            ty: Type::F32,
            result: Some(ValueId(0)),
            operands: vec![Operand::Symbol(ptr)],
            mem_flags: 0,
            mem_order: 0,
            mem_align: 0,
        });
        block.append_instruction(Instruction::ret(Operand::Value(ValueId(0))));
        function.add_block(block);
        let f = graph.add_function_symbol(function);
        graph.attach_symbol_to_namespace(ns, f).expect("attach");

        let out = codegen.compile(&graph, &opts_x86_64_v2()).expect("compile");
        let mut want = vec![0x48, 0xB9];
        want.extend_from_slice(&0i64.to_le_bytes());
        want.extend_from_slice(&[0x8B, 0x01, 0xC3]);
        assert_eq!(out.object.bytes, want);
    }

    #[test]
    fn compile_two_functions_concatenates_blobs() {
        let codegen = Codegen;
        let mut graph = SymbolGraph::new();
        let ns = graph.add_namespace("m");
        let a = graph.add_constant_symbol(Constant::i64(1));
        let b = graph.add_constant_symbol(Constant::i64(2));
        graph.attach_symbol_to_namespace(ns, a).expect("attach");
        graph.attach_symbol_to_namespace(ns, b).expect("attach");

        let mut f0 = Function::new("f0");
        let mut block0 = Block::new(BlockId(0));
        block0.append_instruction(Instruction::ret(Operand::Symbol(a)));
        f0.add_block(block0);

        let mut f1 = Function::new("f1");
        let mut block1 = Block::new(BlockId(0));
        block1.append_instruction(Instruction::ret(Operand::Symbol(b)));
        f1.add_block(block1);

        let s0 = graph.add_function_symbol(f0);
        let s1 = graph.add_function_symbol(f1);
        graph.attach_symbol_to_namespace(ns, s0).expect("attach");
        graph.attach_symbol_to_namespace(ns, s1).expect("attach");

        let out = codegen
            .compile(&graph, &CompileOptions::default())
            .expect("compile");

        let mut want = Vec::new();
        want.extend_from_slice(&[0x48, 0xB8]);
        want.extend_from_slice(&1i64.to_le_bytes());
        want.push(0xC3);
        want.extend_from_slice(&[0x48, 0xB8]);
        want.extend_from_slice(&2i64.to_le_bytes());
        want.push(0xC3);
        assert_eq!(out.object.bytes, want);
        assert!(out.relocations.is_empty());
        assert_eq!(out.function_symbols.len(), 2);
        assert_eq!(out.function_symbols[0].name, "f0");
        assert_eq!(out.function_symbols[0].offset, 0);
        assert_eq!(out.function_symbols[1].name, "f1");
        assert_eq!(out.function_symbols[1].offset, 11);
    }

    #[test]
    fn compile_multi_block_br_then_ret_emits_near_jmp() {
        let codegen = Codegen;
        let mut graph = SymbolGraph::new();
        let ns = graph.add_namespace("m");
        let k = graph.add_constant_symbol(Constant::i64(0));
        graph.attach_symbol_to_namespace(ns, k).expect("attach");

        let mut function = Function::new("f");
        let mut b0 = Block::new(BlockId(0));
        b0.append_instruction(Instruction::br(BlockId(1)));
        let mut b1 = Block::new(BlockId(1));
        b1.append_instruction(Instruction::ret(Operand::Symbol(k)));
        function.add_block(b0);
        function.add_block(b1);
        let f = graph.add_function_symbol(function);
        graph.attach_symbol_to_namespace(ns, f).expect("attach");

        let out = codegen.compile(&graph, &CompileOptions::default()).expect("compile");

        let mut want = Vec::new();
        want.extend_from_slice(&[0xE9, 0x00, 0x00, 0x00, 0x00]);
        want.extend_from_slice(&[0x48, 0xB8]);
        want.extend_from_slice(&0i64.to_le_bytes());
        want.push(0xC3);
        assert_eq!(out.object.bytes, want);
        assert!(out.relocations.is_empty());
    }

    #[test]
    fn aarch64_target_is_rejected_for_now() {
        let codegen = Codegen;
        let graph = graph_returning_const_i64(0);
        let mut opts = CompileOptions::default();
        opts.target = TargetIsa::Aarch64Elf;
        let err = codegen.compile(&graph, &opts).expect_err("aarch64");
        assert!(matches!(err, CodegenError::Unsupported { .. }));
    }

    #[test]
    fn verification_failure_surfaces_as_ir_error() {
        let codegen = Codegen;
        let mut graph = SymbolGraph::new();
        graph.add_namespace("");

        let err = codegen
            .compile(&graph, &CompileOptions::default())
            .expect_err("invalid graph");
        assert!(matches!(err, CodegenError::IrVerification(_)));
    }

    #[test]
    fn compile_skips_verification_when_disabled() {
        let codegen = Codegen;
        let mut graph = SymbolGraph::new();
        let ns = graph.add_namespace("m");
        let mut function = Function::new("f");
        let mut block = Block::new(BlockId(0));
        block.append_instruction(Instruction::ret(Operand::Symbol(orchid_ir::SymbolId(999))));
        function.add_block(block);
        let f = graph.add_function_symbol(function);
        graph.attach_symbol_to_namespace(ns, f).expect("attach");

        let mut opts = CompileOptions::default();
        opts.verify_ir = false;
        let err = codegen
            .compile(&graph, &opts)
            .expect_err("still fails lowering");
        assert!(matches!(err, CodegenError::Unsupported { .. }));
    }

    #[test]
    fn empty_graph_compiles_to_empty_bytes() {
        let codegen = Codegen;
        let graph = SymbolGraph::new();
        let out = codegen
            .compile(&graph, &CompileOptions::default())
            .expect("compile");
        assert!(out.object.bytes.is_empty());
        assert!(out.relocations.is_empty());
        assert!(out.function_symbols.is_empty());
    }

    #[test]
    fn non_function_symbols_do_not_emit_code() {
        let codegen = Codegen;
        let mut graph = SymbolGraph::new();
        let ns = graph.add_namespace("m");
        let _k = graph.add_constant_symbol(Constant::i64(3));
        graph.attach_symbol_to_namespace(ns, _k).expect("attach");
        let out = codegen
            .compile(&graph, &CompileOptions::default())
            .expect("compile");
        assert!(out.object.bytes.is_empty());
        assert!(out.relocations.is_empty());
        assert!(out.function_symbols.is_empty());
    }

    // --- Inline-assembly symbols -------------------------------------------------

    fn build_exit_inline_asm(
        cc: orchid_ir::InlineAsmCallConv,
    ) -> orchid_ir::InlineAsm {
        use iced_x86::code_asm::{CodeAssembler, edi, rax};
        let mut a = CodeAssembler::new(64).expect("assembler");
        a.mov(rax, 60u64).expect("mov rax, 60");
        a.xor(edi, edi).expect("xor edi, edi");
        a.syscall().expect("syscall");
        orchid_ir::InlineAsm::new("orchid_exit", cc, a.take_instructions())
    }

    #[test]
    fn inline_asm_symbol_emits_text_bytes_and_text_symbol() {
        let codegen = Codegen;
        let mut graph = SymbolGraph::new();
        let ns = graph.add_namespace("m");
        let asm = build_exit_inline_asm(orchid_ir::InlineAsmCallConv::SysVAmd64);
        let expected_bytes = asm.assemble_bytes().expect("iced encode");
        let sym = graph.add_inline_asm_symbol(asm);
        graph.attach_symbol_to_namespace(ns, sym).expect("attach");

        let out = codegen.compile(&graph, &opts_x86_64_v2()).expect("compile");

        assert_eq!(out.object.bytes, expected_bytes);
        assert!(out.relocations.is_empty());
        assert_eq!(out.function_symbols.len(), 1);
        assert_eq!(out.function_symbols[0].name, "orchid_exit");
        assert_eq!(out.function_symbols[0].offset, 0);
        assert_eq!(out.function_symbols[0].size as usize, expected_bytes.len());
    }

    #[test]
    fn inline_asm_rejects_non_sysv_call_conv_for_x86_64_sysv_target() {
        let codegen = Codegen;
        let mut graph = SymbolGraph::new();
        let ns = graph.add_namespace("m");
        let asm = build_exit_inline_asm(orchid_ir::InlineAsmCallConv::Win64);
        let sym = graph.add_inline_asm_symbol(asm);
        graph.attach_symbol_to_namespace(ns, sym).expect("attach");

        let err = codegen
            .compile(&graph, &opts_x86_64_v2())
            .expect_err("Win64 inline-asm must be rejected on SysV target");
        assert!(matches!(err, CodegenError::Unsupported { .. }));
    }

    #[test]
    fn inline_asm_can_be_called_from_a_regular_ir_function() {
        let codegen = Codegen;
        let mut graph = SymbolGraph::new();
        let ns = graph.add_namespace("m");

        let asm = build_exit_inline_asm(orchid_ir::InlineAsmCallConv::SysVAmd64);
        let asm_bytes = asm.assemble_bytes().expect("iced encode");
        let asm_sym = graph.add_inline_asm_symbol(asm);
        graph
            .attach_symbol_to_namespace(ns, asm_sym)
            .expect("attach");

        let mut caller = Function::new("entry");
        let mut block = Block::new(BlockId(0));
        block.append_instruction(Instruction {
            opcode: Opcode::Call,
            ty: Type::I64,
            result: Some(ValueId(0)),
            operands: vec![Operand::Symbol(asm_sym)],
            mem_flags: 0,
            mem_order: 0,
            mem_align: 0,
        });
        block.append_instruction(Instruction::ret(Operand::Value(ValueId(0))));
        caller.add_block(block);
        let caller_sym = graph.add_function_symbol(caller);
        graph
            .attach_symbol_to_namespace(ns, caller_sym)
            .expect("attach");

        let out = codegen.compile(&graph, &opts_x86_64_v2()).expect("compile");

        // Two TextSymbols: the inline-asm blob and the caller function.
        assert_eq!(out.function_symbols.len(), 2);
        let asm_text = out
            .function_symbols
            .iter()
            .find(|s| s.name == "orchid_exit")
            .expect("orchid_exit TextSymbol present");
        let caller_text = out
            .function_symbols
            .iter()
            .find(|s| s.name == "entry")
            .expect("entry TextSymbol present");
        assert_eq!(asm_text.size as usize, asm_bytes.len());
        assert!(caller_text.size > 0);

        // Exactly one relocation, pointing at the inline-asm link name at the indirect-call
        // imm64 slot within `entry`.
        assert_eq!(out.relocations.len(), 1);
        assert_eq!(out.relocations[0].symbol, "orchid_exit");

        // The emitted bytes must start with the inline-asm body (emitted first in symbol order).
        assert!(out.object.bytes.starts_with(&asm_bytes));
    }

    #[test]
    fn inline_asm_call_rejects_cc_mismatch_at_call_site() {
        let codegen = Codegen;
        let mut graph = SymbolGraph::new();
        let ns = graph.add_namespace("m");

        // A Win64 inline-asm symbol should be rejected at both emission and call-resolution
        // time. To exercise the call-site rejection path specifically, skip IR verification
        // and drop the symbol emission by placing the call before any function body that
        // would cause the verifier to barf on other grounds.
        let asm_sym = graph
            .add_inline_asm_symbol(build_exit_inline_asm(orchid_ir::InlineAsmCallConv::Aapcs64));
        graph
            .attach_symbol_to_namespace(ns, asm_sym)
            .expect("attach");

        let mut caller = Function::new("entry");
        let mut block = Block::new(BlockId(0));
        block.append_instruction(Instruction {
            opcode: Opcode::Call,
            ty: Type::I64,
            result: Some(ValueId(0)),
            operands: vec![Operand::Symbol(asm_sym)],
            mem_flags: 0,
            mem_order: 0,
            mem_align: 0,
        });
        block.append_instruction(Instruction::ret(Operand::Value(ValueId(0))));
        caller.add_block(block);
        let caller_sym = graph.add_function_symbol(caller);
        graph
            .attach_symbol_to_namespace(ns, caller_sym)
            .expect("attach");

        let err = codegen
            .compile(&graph, &opts_x86_64_v2())
            .expect_err("CC mismatch must be rejected");
        assert!(matches!(err, CodegenError::Unsupported { .. }));
    }
}
