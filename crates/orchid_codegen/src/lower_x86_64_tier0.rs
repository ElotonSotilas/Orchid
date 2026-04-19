//! Tier-0 x86-64 lowering: minimal, auditable subset for bring-up tests.
//!
//! Functions may contain **multiple basic blocks** when the CFG matches the
//! tier-0 multi-block subset, including **`phi`** on merge blocks; see `lower_tier0_multi_block_function`.
//! **`call`** uses System V AMD64 classification: up to **six** integer/pointer args in `rdi`…`r9`,
//! up to **eight** `f32`/`f64` args in `xmm0`…`xmm7`, **`ValueId(0)`** meaning `i64` already in `rax`,
//! and **integer overflow** (`>6` integer-class args) passed on the stack with 16-byte alignment.
//!
//! Supported per **single leaf block** (or whole function when there is only one block):
//! - **One instruction**: `ret` with [`orchid_ir::Operand::Symbol`] resolving to an `i64`
//!   [`orchid_ir::Constant`] or `i64` [`orchid_ir::ImportedValue`] (import uses `movabs`
//!   placeholder + [`orchid_obj::Relocation`]).
//! - **Two instructions**:
//!   - `add` (only [`orchid_ir::Opcode::Add`]) with `ty = i64`, `result = Some(ValueId(0))`,
//!     both operands `Operand::Symbol` to `i64` constants, followed by
//!     `ret` [`orchid_ir::Operand::Value`]`(ValueId(0))`.
//!   - `sub` / `mul` with the same `i64` constant-shape constraints as `add`, followed by
//!     `ret` [`orchid_ir::Operand::Value`]`(ValueId(0))`.
//!   - `div` / `divu` / `mod` / `modu` with `i64` constant operands and non-zero divisor.
//!   - integer bitwise/shift ops (`shl`/`shr`/`shru`/`and`/`or`/`xor`) with `i64` constants.
//!   - pointer arithmetic `ptradd` / `ptrsub` producing `ValueId(0)` then `ret ValueId(0)`.
//!   - direct `call` ([`orchid_ir::Opcode::Call`]) with callee symbol plus arguments as above, then
//!     `ret` [`orchid_ir::Operand::Value`]`(ValueId(0))`.
//!   - **One instruction** `ret ValueId(0)` (whole single-block functions only): assumes `i64` is already in `rax`.
//!   - scalar memory `load`/`store` with strict metadata:
//!     - `load` (`Opcode::Load`) with `ty = i64`, one pointer symbol operand
//!       (`ImportedValue` of `raw_ptr`/`cap_ptr`), `result = Some(ValueId(0))`, and
//!       metadata accepted conservatively, followed by `ret ValueId(0)`.
//!     - `store` (`Opcode::Store`) with `ty = void|never`, two operands
//!       (`ptr_symbol`, `i64_constant_symbol`), no result, and
//!       metadata accepted conservatively, followed by `ret ptr_symbol`.
//!   - atomic RMW `atomic_add` / `atomic_sub` with `ty = i32|i64`, result in
//!     `ValueId(0)`, symbol pointer + symbol value operands, and
//!     `MEM_FLAG_ATOMIC` metadata, followed by `ret ValueId(0)`.
//!   - `cmpxchg` with `ty = i32|i64`, result in `ValueId(0)`, symbol pointer +
//!     symbol expected/desired operands, and `MEM_FLAG_ATOMIC` metadata,
//!     followed by `ret ValueId(0)`.
//! - **Three instructions**:
//!   - `call` returning pointer in `ValueId(0)`, then `load` from `ValueId(0)` into
//!     `ValueId(1)`, then `ret ValueId(1)`.
//!   - `call` returning pointer in `ValueId(0)`, then `store` through `ValueId(0)`,
//!     then `ret ValueId(0)`.
//!   - `ptradd` producing pointer `ValueId(0)`, then `load`/`store` through `ValueId(0)`,
//!     then `ret` of loaded value / pointer.
//!   - `load (i32|i64) -> ValueId(0)`, then `cmpxchg` using local expected/desired
//!     operand `ValueId(0)` into `ValueId(1)`, then `ret ValueId(1)`.
//!
//! Emitted return path uses **RAX** per System V AMD64 for `i64`.

use crate::error::CodegenError;
use orchid_ir::ConstantValue;
use orchid_ir::block::BlockId;
use orchid_ir::function::Function;
use orchid_ir::graph::{SymbolData, SymbolGraph, SymbolId};
use orchid_ir::instruction::{Instruction, Opcode, Operand};
use orchid_ir::types::{Type, VectorDesc, VectorElem};
use orchid_ir::value::ValueId;
use orchid_obj::{Relocation, TextSymbol, rodata_symbol_mangle};

/// Hard cap on total emitted machine bytes per [`append_compiled_functions`] call.
const MAX_EMITTED_BYTES: usize = 16 * 1024 * 1024;
const MEM_FLAG_VOLATILE: u8 = 0b01;
const MEM_FLAG_ATOMIC: u8 = 0b10;

#[derive(Debug, Clone)]
pub(crate) struct Tier0MultiblockPhiRetPlan {
    /// Maps phi result value ids to stack slot indices (`0..n`), stored at `[rbp - 8*(slot+1)]`.
    pub value_to_slot: std::collections::HashMap<ValueId, u8>,
    /// Bytes subtracted from `rsp` after `push rbp` / `mov rbp,rsp` (16-byte aligned, >= 16 when non-empty).
    pub frame_bytes: u32,
}

#[derive(Debug, Clone)]
pub(crate) struct LoweringConfig {
    pub prefer_scalar_fp_fallback: bool,
    pub prefer_atomic_rmw_fallback: bool,
    pub prefer_vector_simd_native: bool,
    /// When set, emitted `ret` paths first execute the multi-block phi frame epilogue (`mov rsp,rbp` / `pop rbp`).
    pub multiblock_phi_ret: Option<Tier0MultiblockPhiRetPlan>,
}

impl Default for LoweringConfig {
    fn default() -> Self {
        Self {
            prefer_scalar_fp_fallback: false,
            prefer_atomic_rmw_fallback: false,
            prefer_vector_simd_native: true,
            multiblock_phi_ret: None,
        }
    }
}

pub(crate) fn append_compiled_functions(
    graph: &SymbolGraph,
    out: &mut Vec<u8>,
    relocations: &mut Vec<Relocation>,
    function_symbols: &mut Vec<TextSymbol>,
    config: &LoweringConfig,
) -> Result<(), CodegenError> {
    for node in graph.symbols() {
        match node.data() {
            SymbolData::Function(function) => {
                let start = out.len() as u64;
                append_function(function, graph, out, relocations, config)?;
                let end = out.len() as u64;
                function_symbols.push(TextSymbol {
                    name: function.name().to_string(),
                    offset: start,
                    size: end.saturating_sub(start),
                });
            }
            SymbolData::InlineAsm(asm) => {
                // Tier-0 SysV lowering only issues System V call sequences, so the body must
                // honor that convention. We reject any other CC up front so callers never see
                // a silently-miscompiled blob.
                if asm.call_conv() != orchid_ir::InlineAsmCallConv::SysVAmd64 {
                    return Err(CodegenError::unsupported(
                        asm.link_name(),
                        format!(
                            "tier-0 x86-64 SysV target requires inline-asm call_conv=SysVAmd64, got {:?}",
                            asm.call_conv()
                        ),
                    ));
                }
                let bytes = asm.assemble_bytes().map_err(|e| {
                    CodegenError::unsupported(
                        asm.link_name(),
                        format!("inline-asm assembler rejected body: {e}"),
                    )
                })?;
                if out.len().saturating_add(bytes.len()) > MAX_EMITTED_BYTES {
                    return Err(CodegenError::unsupported(
                        asm.link_name(),
                        "inline-asm body would exceed tier-0 emission cap",
                    ));
                }
                let start = out.len() as u64;
                out.extend_from_slice(&bytes);
                let end = out.len() as u64;
                function_symbols.push(TextSymbol {
                    name: asm.link_name().to_string(),
                    offset: start,
                    size: end.saturating_sub(start),
                });
            }
            SymbolData::Constant(_)
            | SymbolData::ImportedValue(_)
            | SymbolData::ExternalFunction(_) => {}
        }
    }
    Ok(())
}

fn import_relocation_name(source_module: &str, symbol: &str) -> String {
    format!("{source_module}::{symbol}")
}

fn append_function(
    function: &Function,
    graph: &SymbolGraph,
    out: &mut Vec<u8>,
    relocations: &mut Vec<Relocation>,
    config: &LoweringConfig,
) -> Result<(), CodegenError> {
    let name = function.name();
    match function.blocks().len() {
        0 => Err(CodegenError::unsupported(
            name,
            "tier-0 codegen requires at least one block per function",
        )),
        1 => {
            let block = &function.blocks()[0];
            lower_tier0_single_block_instructions(
                name,
                graph,
                out,
                relocations,
                block.instructions(),
                config,
            )
        }
        _ => lower_tier0_multi_block_function(name, function, graph, out, relocations, config),
    }
}

/// Lower a single block's instruction stream when it is the **entire** function body
/// (one block) or a **leaf** block in a multi-block function (always ends in `ret`).
fn lower_tier0_single_block_instructions(
    function_name: &str,
    graph: &SymbolGraph,
    out: &mut Vec<u8>,
    relocations: &mut Vec<Relocation>,
    insts: &[Instruction],
    config: &LoweringConfig,
) -> Result<(), CodegenError> {
    match insts.len() {
        1 => lower_single_ret(function_name, graph, out, relocations, &insts[0], config),
        2 => lower_two_inst_pattern(
            function_name,
            graph,
            out,
            relocations,
            &insts[0],
            &insts[1],
            config,
        ),
        3 => lower_three_inst_pattern(
            function_name,
            graph,
            out,
            relocations,
            &insts[0],
            &insts[1],
            &insts[2],
            config,
        ),
        4 => lower_four_inst_pattern(
            function_name,
            graph,
            out,
            relocations,
            &insts[0],
            &insts[1],
            &insts[2],
            &insts[3],
            config,
        ),
        _ => Err(CodegenError::unsupported(
            function_name,
            "tier-0 codegen supports only 1 (`ret`), 2 (selected patterns + `ret`), selected 3-instruction patterns, or selected 4-instruction vector patterns per leaf block",
        )),
    }
}

#[derive(Clone, Copy)]
enum Tier0BranchFixup {
    JmpNear32 {
        rel32_offset: usize,
        target: BlockId,
    },
    JnzNear32 {
        rel32_offset: usize,
        target: BlockId,
    },
}

fn patch_rel32_at(out: &mut [u8], rel32_offset: usize, displacement: i32) {
    out[rel32_offset..rel32_offset + 4].copy_from_slice(&displacement.to_le_bytes());
}

fn emit_jmp_near32_placeholder(
    out: &mut Vec<u8>,
    fixups: &mut Vec<Tier0BranchFixup>,
    target: BlockId,
) -> Result<(), CodegenError> {
    reserve(out, 5)?;
    out.push(0xE9);
    let rel32_offset = out.len();
    out.extend_from_slice(&0i32.to_le_bytes());
    fixups.push(Tier0BranchFixup::JmpNear32 {
        rel32_offset,
        target,
    });
    Ok(())
}

fn emit_jnz_near32_placeholder(
    out: &mut Vec<u8>,
    fixups: &mut Vec<Tier0BranchFixup>,
    target: BlockId,
) -> Result<(), CodegenError> {
    reserve(out, 6)?;
    out.extend_from_slice(&[0x0F, 0x85]);
    let rel32_offset = out.len();
    out.extend_from_slice(&0i32.to_le_bytes());
    fixups.push(Tier0BranchFixup::JnzNear32 {
        rel32_offset,
        target,
    });
    Ok(())
}

fn extract_block_operand(function_name: &str, op: &Operand) -> Result<BlockId, CodegenError> {
    match op {
        Operand::Block(bid) => Ok(*bid),
        _ => Err(CodegenError::unsupported(
            function_name,
            "tier-0 branch lowering expected a `BlockId` operand",
        )),
    }
}

fn lower_ret_assumes_i64_value0_in_rax(
    function_name: &str,
    ret: &Instruction,
    out: &mut Vec<u8>,
    config: &LoweringConfig,
) -> Result<(), CodegenError> {
    if ret.opcode != Opcode::Ret || ret.operands.len() != 1 {
        return Err(CodegenError::unsupported(
            function_name,
            "tier-0 multi-block leaf `ret` must be a single terminator with one operand",
        ));
    }
    if !matches!(ret.operands[0], Operand::Value(ValueId(0))) {
        return Err(CodegenError::unsupported(
            function_name,
            "tier-0 multi-block leaf `ret ValueId(0)` lowering assumes the `i64` result is already in RAX",
        ));
    }
    emit_ret_maybe_mb_phi(out, config)?;
    Ok(())
}

fn lower_leaf_block_for_multi_block(
    function_name: &str,
    graph: &SymbolGraph,
    out: &mut Vec<u8>,
    relocations: &mut Vec<Relocation>,
    insts: &[Instruction],
    config: &LoweringConfig,
) -> Result<(), CodegenError> {
    if insts.is_empty() {
        return Err(CodegenError::unsupported(
            function_name,
            "tier-0 multi-block lowering got an empty block",
        ));
    }
    if !insts
        .last()
        .is_some_and(|i| i.opcode.clone() == Opcode::Ret)
    {
        return Err(CodegenError::unsupported(
            function_name,
            "tier-0 multi-block leaf blocks must end in `ret`",
        ));
    }
    let n_phi = count_leading_phis(insts);
    if n_phi > 0 && !(n_phi + 1 == insts.len() && insts[n_phi].opcode == Opcode::Ret) {
        return Err(CodegenError::unsupported(
            function_name,
            "tier-0 multi-block leaf lowering does not support `phi` instructions except in a dedicated merge block (`phi*` then `ret`)",
        ));
    }
    match insts.len() {
        1 => {
            let ret = &insts[0];
            match &ret.operands[0] {
                Operand::Symbol(_) => {
                    lower_single_ret(function_name, graph, out, relocations, ret, config)
                }
                Operand::Value(ValueId(0)) => {
                    lower_ret_assumes_i64_value0_in_rax(function_name, ret, out, config)
                }
                _ => Err(CodegenError::unsupported(
                    function_name,
                    "tier-0 multi-block single-instruction `ret` supports only `Symbol` or `ValueId(0)`",
                )),
            }
        }
        _ => lower_tier0_single_block_instructions(
            function_name,
            graph,
            out,
            relocations,
            insts,
            config,
        ),
    }
}

fn count_leading_phis(insts: &[Instruction]) -> usize {
    insts.iter().take_while(|i| i.opcode == Opcode::Phi).count()
}

fn collect_tier0_phi_plan(
    function_name: &str,
    function: &Function,
) -> Result<Option<Tier0MultiblockPhiRetPlan>, CodegenError> {
    let mut value_to_slot: std::collections::HashMap<ValueId, u8> =
        std::collections::HashMap::new();
    let mut next_slot: u8 = 0;

    for block in function.blocks() {
        let insts = block.instructions();
        let n_phi = count_leading_phis(insts);
        if n_phi == 0 {
            continue;
        }
        if n_phi + 1 != insts.len() || insts[n_phi].opcode != Opcode::Ret {
            return Err(CodegenError::unsupported(
                function_name,
                "tier-0 multi-block `phi` lowering requires each `phi` block to be only leading `phi` instructions followed by a single `ret`",
            ));
        }
        for inst in &insts[..n_phi] {
            if inst.ty != Type::I64 {
                return Err(CodegenError::unsupported(
                    function_name,
                    "tier-0 multi-block `phi` lowering currently supports only `i64` `phi` types",
                ));
            }
            let Some(res) = inst.result else {
                return Err(CodegenError::unsupported(
                    function_name,
                    "tier-0 multi-block `phi` lowering requires each `phi` to define a result `ValueId`",
                ));
            };
            if value_to_slot.insert(res, next_slot).is_some() {
                return Err(CodegenError::unsupported(
                    function_name,
                    "tier-0 multi-block `phi` lowering found duplicate `phi` result `ValueId`",
                ));
            }
            next_slot = next_slot.checked_add(1).ok_or_else(|| {
                CodegenError::unsupported(
                    function_name,
                    "tier-0 multi-block `phi` lowering overflowed slot counter",
                )
            })?;
        }
    }

    if next_slot == 0 {
        return Ok(None);
    }
    if next_slot > 16 {
        return Err(CodegenError::unsupported(
            function_name,
            "tier-0 multi-block `phi` lowering supports at most 16 `phi` slots",
        ));
    }
    let raw = 8u32 * u32::from(next_slot);
    let frame_bytes = raw.max(16).next_multiple_of(16);
    Ok(Some(Tier0MultiblockPhiRetPlan {
        value_to_slot,
        frame_bytes,
    }))
}

fn phi_slot_rbp_disp8(function_name: &str, slot: u8) -> Result<i8, CodegenError> {
    let off = -8 * (i32::from(slot) + 1);
    i8::try_from(off).map_err(|_| {
        CodegenError::unsupported(
            function_name,
            "tier-0 phi slot displacement does not fit in `disp8`",
        )
    })
}

fn emit_mov_qword_mem_rbp_disp8_rax(out: &mut Vec<u8>, disp: i8) -> Result<(), CodegenError> {
    reserve(out, 4)?;
    out.extend_from_slice(&[0x48, 0x89, 0x45, disp as u8]);
    Ok(())
}

fn emit_mov_rax_mem_rbp_disp8(out: &mut Vec<u8>, disp: i8) -> Result<(), CodegenError> {
    reserve(out, 4)?;
    out.extend_from_slice(&[0x48, 0x8B, 0x45, disp as u8]);
    Ok(())
}

fn emit_mb_phi_frame_prologue(out: &mut Vec<u8>, frame_bytes: u32) -> Result<(), CodegenError> {
    reserve(out, 4)?;
    out.extend_from_slice(&[0x55, 0x48, 0x89, 0xE5]);
    if frame_bytes > 0 {
        emit_sub_rsp_imm32(out, frame_bytes)?;
    }
    Ok(())
}

fn emit_phi_edge_copies_for_succ(
    function_name: &str,
    graph: &SymbolGraph,
    out: &mut Vec<u8>,
    relocations: &mut Vec<Relocation>,
    function: &Function,
    plan: &Tier0MultiblockPhiRetPlan,
    pred: BlockId,
    succ: BlockId,
    pred_defines_rax_value0: bool,
    pred_is_cond_cmp: bool,
) -> Result<(), CodegenError> {
    let Some(merge_block) = function.blocks().iter().find(|b| b.id() == succ) else {
        return Err(CodegenError::unsupported(
            function_name,
            "tier-0 phi lowering could not find successor block in function",
        ));
    };
    let insts = merge_block.instructions();
    let mut i = 0usize;
    while i < insts.len() && insts[i].opcode == Opcode::Phi {
        let phi = &insts[i];
        let Some(res) = phi.result else {
            return Err(CodegenError::unsupported(
                function_name,
                "tier-0 phi lowering requires `phi` results",
            ));
        };
        let slot = *plan.value_to_slot.get(&res).ok_or_else(|| {
            CodegenError::unsupported(
                function_name,
                "tier-0 phi lowering internal error: missing slot for `phi` result",
            )
        })?;
        let disp = phi_slot_rbp_disp8(function_name, slot)?;
        let mut incoming: Option<&Operand> = None;
        for chunk in phi.operands.chunks_exact(2) {
            let Operand::Block(from) = chunk[1] else {
                continue;
            };
            if from == pred {
                incoming = Some(&chunk[0]);
                break;
            }
        }
        let Some(op) = incoming else {
            return Err(CodegenError::unsupported(
                function_name,
                format!(
                    "tier-0 phi lowering: merge block {:?} is missing an incoming for predecessor {:?}",
                    succ, pred
                ),
            ));
        };
        match op {
            Operand::Symbol(sym) => {
                let ty = resolve_symbol_ty_for_call_arg(graph, function_name, *sym)?;
                if !matches!(ty, Type::I32 | Type::I64) {
                    return Err(CodegenError::unsupported(
                        function_name,
                        "tier-0 phi incoming symbols currently support only `i32`/`i64`",
                    ));
                }
                load_store_value_into_rax(
                    graph,
                    function_name,
                    &Operand::Symbol(*sym),
                    ty,
                    out,
                    relocations,
                )?;
                emit_mov_qword_mem_rbp_disp8_rax(out, disp)?;
            }
            Operand::Value(ValueId(0)) => {
                if pred_is_cond_cmp {
                    return Err(CodegenError::unsupported(
                        function_name,
                        "tier-0 phi lowering does not support `ValueId(0)` incomings from `cmp`+`cond_br` predecessors (condition lives in `EAX`, not `RAX`)",
                    ));
                }
                if !pred_defines_rax_value0 {
                    return Err(CodegenError::unsupported(
                        function_name,
                        "tier-0 phi lowering for `ValueId(0)` incomings requires the predecessor block to end with `i64` `add`/`sub`/`mul` + `br` leaving the value in `RAX`",
                    ));
                }
                emit_mov_qword_mem_rbp_disp8_rax(out, disp)?;
            }
            _ => {
                return Err(CodegenError::unsupported(
                    function_name,
                    "tier-0 phi lowering supports only symbol or `ValueId(0)` incoming operands",
                ));
            }
        }
        i += 1;
    }
    Ok(())
}

fn lower_merge_block_phis_then_ret(
    function_name: &str,
    graph: &SymbolGraph,
    out: &mut Vec<u8>,
    relocations: &mut Vec<Relocation>,
    insts: &[Instruction],
    config: &LoweringConfig,
) -> Result<(), CodegenError> {
    let n_phi = count_leading_phis(insts);
    if n_phi + 1 != insts.len() {
        return Err(CodegenError::unsupported(
            function_name,
            "tier-0 phi merge lowering internal error: expected only `phi` instructions before `ret`",
        ));
    }
    let ret = &insts[n_phi];
    if config.multiblock_phi_ret.is_none() {
        return Err(CodegenError::unsupported(
            function_name,
            "tier-0 phi merge lowering requires an active multi-block phi frame in lowering config",
        ));
    }
    match &ret.operands[0] {
        Operand::Symbol(_) => lower_single_ret(function_name, graph, out, relocations, ret, config),
        Operand::Value(v) => {
            let plan = config.multiblock_phi_ret.as_ref().expect("checked above");
            let slot = *plan.value_to_slot.get(v).ok_or_else(|| {
                CodegenError::unsupported(
                    function_name,
                    "tier-0 phi merge `ret` value must refer to a `phi` result mapped to a stack slot",
                )
            })?;
            let disp = phi_slot_rbp_disp8(function_name, slot)?;
            emit_mov_rax_mem_rbp_disp8(out, disp)?;
            emit_ret_maybe_mb_phi(out, config)
        }
        Operand::Block(_) => Err(CodegenError::unsupported(
            function_name,
            "tier-0 phi merge `ret` cannot target a block operand",
        )),
    }
}

fn lower_tier0_multi_block_function(
    function_name: &str,
    function: &Function,
    graph: &SymbolGraph,
    out: &mut Vec<u8>,
    relocations: &mut Vec<Relocation>,
    config: &LoweringConfig,
) -> Result<(), CodegenError> {
    let phi_plan = collect_tier0_phi_plan(function_name, function)?;
    if let Some(p) = &phi_plan {
        emit_mb_phi_frame_prologue(out, p.frame_bytes)?;
    }
    let mut mb_cfg = config.clone();
    mb_cfg.multiblock_phi_ret = phi_plan;

    let mut sorted: Vec<_> = function.blocks().iter().collect();
    sorted.sort_by_key(|b| b.id().0);
    if sorted.first().map(|b| b.id().0) != Some(0) {
        return Err(CodegenError::unsupported(
            function_name,
            "tier-0 multi-block lowering requires an entry block with `BlockId(0)`",
        ));
    }

    let mut seen_ids = std::collections::BTreeSet::new();
    for b in &sorted {
        if !seen_ids.insert(b.id().0) {
            return Err(CodegenError::unsupported(
                function_name,
                "tier-0 multi-block lowering found duplicate `BlockId` values",
            ));
        }
    }

    let mut fixups: Vec<Tier0BranchFixup> = Vec::new();
    let mut block_entry: Vec<(BlockId, usize)> = Vec::new();

    for block in &sorted {
        let bid = block.id();
        block_entry.push((bid, out.len()));
        let insts = block.instructions();
        if insts.is_empty() {
            return Err(CodegenError::unsupported(
                function_name,
                "tier-0 multi-block lowering got an empty block",
            ));
        }
        let term = &insts[insts.len() - 1];
        match term.opcode {
            Opcode::Ret => {
                let n_phi = count_leading_phis(insts);
                if n_phi > 0 {
                    lower_merge_block_phis_then_ret(
                        function_name,
                        graph,
                        out,
                        relocations,
                        insts,
                        &mb_cfg,
                    )?;
                } else {
                    lower_leaf_block_for_multi_block(
                        function_name,
                        graph,
                        out,
                        relocations,
                        insts,
                        &mb_cfg,
                    )?;
                }
            }
            Opcode::Br => {
                let target = extract_block_operand(function_name, &term.operands[0])?;
                match insts.len() {
                    1 => {
                        if let Some(ref plan) = mb_cfg.multiblock_phi_ret {
                            emit_phi_edge_copies_for_succ(
                                function_name,
                                graph,
                                out,
                                relocations,
                                function,
                                plan,
                                bid,
                                target,
                                false,
                                false,
                            )?;
                        }
                        emit_jmp_near32_placeholder(out, &mut fixups, target)?;
                    }
                    2 => {
                        let pre = &insts[0];
                        match pre.opcode {
                            Opcode::Add | Opcode::Sub | Opcode::Mul => {
                                if pre.ty != Type::I64 {
                                    return Err(CodegenError::unsupported(
                                        function_name,
                                        "tier-0 `add`/`sub`/`mul` + `br` lowering currently supports only `i64`",
                                    ));
                                }
                                emit_add_sub_mul_into_value0_register(
                                    function_name,
                                    graph,
                                    out,
                                    pre,
                                    &mb_cfg,
                                )?;
                                if let Some(ref plan) = mb_cfg.multiblock_phi_ret {
                                    emit_phi_edge_copies_for_succ(
                                        function_name,
                                        graph,
                                        out,
                                        relocations,
                                        function,
                                        plan,
                                        bid,
                                        target,
                                        true,
                                        false,
                                    )?;
                                }
                                emit_jmp_near32_placeholder(out, &mut fixups, target)?;
                            }
                            _ => {
                                return Err(CodegenError::unsupported(
                                    function_name,
                                    format!(
                                        "tier-0 multi-block `br` supports only `add`/`sub`/`mul` before `br`, got {:?}",
                                        pre.opcode
                                    ),
                                ));
                            }
                        }
                    }
                    _ => {
                        return Err(CodegenError::unsupported(
                            function_name,
                            "tier-0 multi-block `br` blocks support at most one instruction before `br`",
                        ));
                    }
                }
            }
            Opcode::CondBr => {
                if insts.len() != 2 {
                    return Err(CodegenError::unsupported(
                        function_name,
                        "tier-0 multi-block `cond_br` blocks expect exactly `cmp` + `cond_br`",
                    ));
                }
                let cmp_i = &insts[0];
                if !is_cmp_opcode(&cmp_i.opcode) {
                    return Err(CodegenError::unsupported(
                        function_name,
                        "tier-0 multi-block `cond_br` requires a compare opcode as the first instruction",
                    ));
                }
                let Operand::Value(cond_v) = &term.operands[0] else {
                    return Err(CodegenError::unsupported(
                        function_name,
                        "tier-0 multi-block `cond_br` requires a value operand as the condition",
                    ));
                };
                if cmp_i.result != Some(*cond_v) {
                    return Err(CodegenError::unsupported(
                        function_name,
                        "tier-0 multi-block `cond_br` condition value must match the `cmp` result",
                    ));
                }
                let then_b = extract_block_operand(function_name, &term.operands[1])?;
                let else_b = extract_block_operand(function_name, &term.operands[2])?;
                emit_cmp_into_eax(function_name, graph, out, cmp_i, *cond_v, &mb_cfg)?;
                emit_test_eax_eax(out)?;
                if let Some(ref plan) = mb_cfg.multiblock_phi_ret {
                    emit_phi_edge_copies_for_succ(
                        function_name,
                        graph,
                        out,
                        relocations,
                        function,
                        plan,
                        bid,
                        then_b,
                        false,
                        true,
                    )?;
                }
                emit_jnz_near32_placeholder(out, &mut fixups, then_b)?;
                if let Some(ref plan) = mb_cfg.multiblock_phi_ret {
                    emit_phi_edge_copies_for_succ(
                        function_name,
                        graph,
                        out,
                        relocations,
                        function,
                        plan,
                        bid,
                        else_b,
                        false,
                        true,
                    )?;
                }
                emit_jmp_near32_placeholder(out, &mut fixups, else_b)?;
            }
            _ => {
                return Err(CodegenError::unsupported(
                    function_name,
                    format!(
                        "tier-0 multi-block lowering got unsupported terminator {:?}",
                        term.opcode
                    ),
                ));
            }
        }
    }

    let mut start_of_block: std::collections::HashMap<usize, usize> =
        std::collections::HashMap::with_capacity(block_entry.len());
    for (bid, off) in &block_entry {
        start_of_block.insert(bid.0, *off);
    }

    for fu in fixups {
        let (rel32_offset, target) = match fu {
            Tier0BranchFixup::JmpNear32 {
                rel32_offset,
                target,
            } => (rel32_offset, target),
            Tier0BranchFixup::JnzNear32 {
                rel32_offset,
                target,
            } => (rel32_offset, target),
        };
        let Some(&target_pc) = start_of_block.get(&target.0) else {
            return Err(CodegenError::unsupported(
                function_name,
                format!(
                    "tier-0 multi-block branch fixup references unknown block {:?}",
                    target
                ),
            ));
        };
        let disp = (target_pc as i64) - ((rel32_offset as i64) + 4i64);
        let disp32 = i32::try_from(disp).map_err(|_| {
            CodegenError::unsupported(
                function_name,
                "tier-0 multi-block branch displacement does not fit in `i32`",
            )
        })?;
        patch_rel32_at(out.as_mut_slice(), rel32_offset, disp32);
    }

    Ok(())
}

fn lower_three_inst_pattern(
    function_name: &str,
    graph: &SymbolGraph,
    out: &mut Vec<u8>,
    relocations: &mut Vec<Relocation>,
    first: &Instruction,
    second: &Instruction,
    third: &Instruction,
    config: &LoweringConfig,
) -> Result<(), CodegenError> {
    match (first.opcode.clone(), second.opcode.clone()) {
        (Opcode::Call, second_opcode) if is_cap_conv_opcode(&second_opcode) => {
            lower_call_then_cap_conv_then_ret(
                function_name,
                graph,
                out,
                relocations,
                first,
                second,
                third,
                config,
            )
        }
        (Opcode::Call, Opcode::Load) => lower_call_ptr_then_load_then_ret(
            function_name,
            graph,
            out,
            relocations,
            first,
            second,
            third,
            config,
        ),
        (Opcode::Call, Opcode::Store) => lower_call_ptr_then_store_then_ret(
            function_name,
            graph,
            out,
            relocations,
            first,
            second,
            third,
            config,
        ),
        (Opcode::Call, Opcode::Select) => lower_call_then_select_then_ret(
            function_name,
            graph,
            out,
            relocations,
            first,
            second,
            third,
            config,
        ),
        (Opcode::PtrAdd, Opcode::Load) => lower_ptradd_then_load_then_ret(
            function_name,
            graph,
            out,
            relocations,
            first,
            second,
            third,
            config,
        ),
        (Opcode::PtrAdd, Opcode::Store) => lower_ptradd_then_store_then_ret(
            function_name,
            graph,
            out,
            relocations,
            first,
            second,
            third,
            config,
        ),
        (Opcode::PtrSub, Opcode::Load) => lower_ptrsub_then_load_then_ret(
            function_name,
            graph,
            out,
            relocations,
            first,
            second,
            third,
            config,
        ),
        (Opcode::PtrSub, Opcode::Store) => lower_ptrsub_then_store_then_ret(
            function_name,
            graph,
            out,
            relocations,
            first,
            second,
            third,
            config,
        ),
        (cmp, Opcode::Select) if is_cmp_opcode(&cmp) => lower_cmp_then_select_then_ret(
            function_name,
            graph,
            out,
            relocations,
            first,
            second,
            third,
            config,
        ),
        (cmp, Opcode::Cast) if is_cmp_opcode(&cmp) => {
            lower_cmp_then_cast_then_ret(function_name, graph, out, first, second, third, config)
        }
        (Opcode::Load, Opcode::Cast) => lower_load_then_cast_then_ret(
            function_name,
            graph,
            out,
            relocations,
            first,
            second,
            third,
            config,
        ),
        (Opcode::Load, Opcode::Select) => lower_load_then_select_then_ret(
            function_name,
            graph,
            out,
            relocations,
            first,
            second,
            third,
            config,
        ),
        (Opcode::Load, Opcode::CmpXchg) => lower_load_then_cmpxchg_then_ret(
            function_name,
            graph,
            out,
            relocations,
            first,
            second,
            third,
            config,
        ),
        (Opcode::VBroadcast, Opcode::VStore) => lower_vbroadcast_then_vstore_then_ret(
            function_name,
            graph,
            out,
            relocations,
            first,
            second,
            third,
            config,
        ),
        (Opcode::VLoad, Opcode::VStore) => lower_vload_then_vstore_then_ret(
            function_name,
            graph,
            out,
            relocations,
            first,
            second,
            third,
            config,
        ),
        _ => Err(CodegenError::unsupported(
            function_name,
            format!(
                "tier-0 3-instruction lowering expected supported trio (`Call/PtrAdd/PtrSub + Load/Store`, `Call+Select`, `Cmp+Select`, `Cmp+Cast`, `Load+Cast`, `Load+Select`, `Load+CmpXchg`, `VBroadcast+VStore`, `VLoad+VStore`) then `Ret`, got {:?}+{:?}+{:?}",
                first.opcode, second.opcode, third.opcode
            ),
        )),
    }
}

fn lower_four_inst_pattern(
    function_name: &str,
    graph: &SymbolGraph,
    out: &mut Vec<u8>,
    relocations: &mut Vec<Relocation>,
    a: &Instruction,
    b: &Instruction,
    c: &Instruction,
    ret: &Instruction,
    config: &LoweringConfig,
) -> Result<(), CodegenError> {
    match (a.opcode.clone(), b.opcode.clone(), c.opcode.clone()) {
        (Opcode::VBroadcast, Opcode::VBroadcast, Opcode::VAdd) => {
            lower_vbroadcast_vbroadcast_vector_binop_then_ret(
                function_name,
                graph,
                out,
                relocations,
                a,
                b,
                c,
                ret,
                config,
                Opcode::VAdd,
            )
        }
        (Opcode::VBroadcast, Opcode::VBroadcast, Opcode::VSub) => {
            lower_vbroadcast_vbroadcast_vector_binop_then_ret(
                function_name,
                graph,
                out,
                relocations,
                a,
                b,
                c,
                ret,
                config,
                Opcode::VSub,
            )
        }
        (Opcode::VBroadcast, Opcode::VBroadcast, Opcode::VMul) => {
            lower_vbroadcast_vbroadcast_vector_binop_then_ret(
                function_name,
                graph,
                out,
                relocations,
                a,
                b,
                c,
                ret,
                config,
                Opcode::VMul,
            )
        }
        (Opcode::VLoad, Opcode::VLoad, Opcode::VAdd) => lower_vload_vload_vector_binop_then_ret(
            function_name,
            graph,
            out,
            relocations,
            a,
            b,
            c,
            ret,
            config,
            Opcode::VAdd,
        ),
        (Opcode::VLoad, Opcode::VLoad, Opcode::VSub) => lower_vload_vload_vector_binop_then_ret(
            function_name,
            graph,
            out,
            relocations,
            a,
            b,
            c,
            ret,
            config,
            Opcode::VSub,
        ),
        (Opcode::VLoad, Opcode::VLoad, Opcode::VMul) => lower_vload_vload_vector_binop_then_ret(
            function_name,
            graph,
            out,
            relocations,
            a,
            b,
            c,
            ret,
            config,
            Opcode::VMul,
        ),
        (Opcode::VBroadcast, Opcode::VLoad, Opcode::VAdd) => {
            lower_vbroadcast_vload_vector_binop_then_ret(
                function_name,
                graph,
                out,
                relocations,
                a,
                b,
                c,
                ret,
                config,
                Opcode::VAdd,
            )
        }
        (Opcode::VBroadcast, Opcode::VLoad, Opcode::VSub) => {
            lower_vbroadcast_vload_vector_binop_then_ret(
                function_name,
                graph,
                out,
                relocations,
                a,
                b,
                c,
                ret,
                config,
                Opcode::VSub,
            )
        }
        (Opcode::VBroadcast, Opcode::VLoad, Opcode::VMul) => {
            lower_vbroadcast_vload_vector_binop_then_ret(
                function_name,
                graph,
                out,
                relocations,
                a,
                b,
                c,
                ret,
                config,
                Opcode::VMul,
            )
        }
        (Opcode::VLoad, Opcode::VBroadcast, Opcode::VAdd) => {
            lower_vload_vbroadcast_vector_binop_then_ret(
                function_name,
                graph,
                out,
                relocations,
                a,
                b,
                c,
                ret,
                config,
                Opcode::VAdd,
            )
        }
        (Opcode::VLoad, Opcode::VBroadcast, Opcode::VSub) => {
            lower_vload_vbroadcast_vector_binop_then_ret(
                function_name,
                graph,
                out,
                relocations,
                a,
                b,
                c,
                ret,
                config,
                Opcode::VSub,
            )
        }
        (Opcode::VLoad, Opcode::VBroadcast, Opcode::VMul) => {
            lower_vload_vbroadcast_vector_binop_then_ret(
                function_name,
                graph,
                out,
                relocations,
                a,
                b,
                c,
                ret,
                config,
                Opcode::VMul,
            )
        }
        _ => Err(CodegenError::unsupported(
            function_name,
            format!(
                "tier-0 4-instruction lowering expected supported vector quad (`VBroadcast+VBroadcast|VLoad+VLoad|VBroadcast+VLoad|VLoad+VBroadcast` + `VAdd|VSub|VMul` + `Ret`), got {:?}+{:?}+{:?}+{:?}",
                a.opcode, b.opcode, c.opcode, ret.opcode
            ),
        )),
    }
}

fn is_cmp_opcode(opcode: &Opcode) -> bool {
    matches!(
        opcode,
        Opcode::CmpEq
            | Opcode::CmpNe
            | Opcode::CmpLt
            | Opcode::CmpLe
            | Opcode::CmpGt
            | Opcode::CmpGe
    )
}

fn is_cap_conv_opcode(opcode: &Opcode) -> bool {
    matches!(
        opcode,
        Opcode::CapFromRaw | Opcode::RawFromCap | Opcode::CapRestrict
    )
}

fn lower_two_inst_pattern(
    function_name: &str,
    graph: &SymbolGraph,
    out: &mut Vec<u8>,
    relocations: &mut Vec<Relocation>,
    first: &Instruction,
    second: &Instruction,
    config: &LoweringConfig,
) -> Result<(), CodegenError> {
    match first.opcode {
        Opcode::Add => lower_add_then_ret(function_name, graph, out, first, second, config),
        Opcode::Sub => lower_sub_then_ret(function_name, graph, out, first, second, config),
        Opcode::Mul => lower_mul_then_ret(function_name, graph, out, first, second, config),
        Opcode::Div => lower_divmod_then_ret(function_name, graph, out, first, second, config),
        Opcode::DivU => lower_divmod_then_ret(function_name, graph, out, first, second, config),
        Opcode::Mod => lower_divmod_then_ret(function_name, graph, out, first, second, config),
        Opcode::ModU => lower_divmod_then_ret(function_name, graph, out, first, second, config),
        Opcode::And => lower_bitwise_then_ret(function_name, graph, out, first, second, config),
        Opcode::Or => lower_bitwise_then_ret(function_name, graph, out, first, second, config),
        Opcode::Xor => lower_bitwise_then_ret(function_name, graph, out, first, second, config),
        Opcode::Shl => lower_shift_then_ret(function_name, graph, out, first, second, config),
        Opcode::Shr => lower_shift_then_ret(function_name, graph, out, first, second, config),
        Opcode::ShrU => lower_shift_then_ret(function_name, graph, out, first, second, config),
        Opcode::CmpEq
        | Opcode::CmpNe
        | Opcode::CmpLt
        | Opcode::CmpLe
        | Opcode::CmpGt
        | Opcode::CmpGe => lower_cmp_then_ret(function_name, graph, out, first, second, config),
        Opcode::Select => lower_select_then_ret(
            function_name,
            graph,
            out,
            relocations,
            first,
            second,
            config,
        ),
        Opcode::Cast => lower_cast_then_ret(function_name, graph, out, first, second, config),
        Opcode::PtrAdd => lower_ptr_arith_then_ret(
            function_name,
            graph,
            out,
            relocations,
            first,
            second,
            config,
        ),
        Opcode::PtrSub => lower_ptr_arith_then_ret(
            function_name,
            graph,
            out,
            relocations,
            first,
            second,
            config,
        ),
        Opcode::Call => lower_call_then_ret(
            function_name,
            graph,
            out,
            relocations,
            first,
            second,
            config,
        ),
        Opcode::Load => lower_load_then_ret(
            function_name,
            graph,
            out,
            relocations,
            first,
            second,
            config,
        ),
        Opcode::Store => lower_store_then_ret(
            function_name,
            graph,
            out,
            relocations,
            first,
            second,
            config,
        ),
        Opcode::AtomicAdd | Opcode::AtomicSub => lower_atomic_rmw_then_ret(
            function_name,
            graph,
            out,
            relocations,
            first,
            second,
            config,
        ),
        Opcode::CmpXchg => lower_cmpxchg_then_ret(
            function_name,
            graph,
            out,
            relocations,
            first,
            second,
            config,
        ),
        Opcode::VLoad => lower_vload_then_ret(
            function_name,
            graph,
            out,
            relocations,
            first,
            second,
            config,
        ),
        Opcode::VBroadcast => lower_vbroadcast_then_ret(
            function_name,
            graph,
            out,
            relocations,
            first,
            second,
            config,
        ),
        Opcode::CapFromRaw | Opcode::RawFromCap | Opcode::CapRestrict => lower_cap_conv_then_ret(
            function_name,
            graph,
            out,
            relocations,
            first,
            second,
            config,
        ),
        _ => Err(CodegenError::unsupported(
            function_name,
            format!(
                "tier-0 two-instruction lowering got unsupported first opcode {:?}",
                first.opcode
            ),
        )),
    }
}

fn lower_add_then_ret(
    function_name: &str,
    graph: &SymbolGraph,
    out: &mut Vec<u8>,
    add: &Instruction,
    ret: &Instruction,
    config: &LoweringConfig,
) -> Result<(), CodegenError> {
    lower_add_sub_mul_then_ret(function_name, graph, out, add, ret, config)
}

fn lower_sub_then_ret(
    function_name: &str,
    graph: &SymbolGraph,
    out: &mut Vec<u8>,
    sub: &Instruction,
    ret: &Instruction,
    config: &LoweringConfig,
) -> Result<(), CodegenError> {
    lower_add_sub_mul_then_ret(function_name, graph, out, sub, ret, config)
}

fn lower_mul_then_ret(
    function_name: &str,
    graph: &SymbolGraph,
    out: &mut Vec<u8>,
    mul: &Instruction,
    ret: &Instruction,
    config: &LoweringConfig,
) -> Result<(), CodegenError> {
    lower_add_sub_mul_then_ret(function_name, graph, out, mul, ret, config)
}

fn emit_add_sub_mul_into_value0_register(
    function_name: &str,
    graph: &SymbolGraph,
    out: &mut Vec<u8>,
    inst: &Instruction,
    config: &LoweringConfig,
) -> Result<(), CodegenError> {
    let op_name = match inst.opcode {
        Opcode::Add => "add",
        Opcode::Sub => "sub",
        Opcode::Mul => "mul",
        _ => {
            return Err(CodegenError::unsupported(
                function_name,
                format!("tier-0 add/sub/mul lowering got {:?}", inst.opcode),
            ));
        }
    };
    if !matches!(inst.ty, Type::I32 | Type::I64 | Type::F32 | Type::F64) {
        return Err(CodegenError::unsupported(
            function_name,
            format!("tier-0 `{op_name}` lowering requires i32/i64/f32/f64 result type"),
        ));
    }
    if inst.result != Some(ValueId(0)) || inst.operands.len() != 2 {
        return Err(CodegenError::unsupported(
            function_name,
            format!("tier-0 `{op_name}` lowering requires result ValueId(0) and arity=2"),
        ));
    }
    let (Operand::Symbol(sa), Operand::Symbol(sb)) = (&inst.operands[0], &inst.operands[1]) else {
        return Err(CodegenError::unsupported(
            function_name,
            format!("tier-0 `{op_name}` lowering requires symbol operands"),
        ));
    };
    let a = resolve_constant_bits_for_type(graph, function_name, sa, inst.ty)?;
    let b = resolve_constant_bits_for_type(graph, function_name, sb, inst.ty)?;

    match inst.ty {
        Type::I64 => {
            let a64 = a as i64;
            let b64 = b as i64;
            emit_mov_rax_imm64(out, a64)?;
            if (b64 as i32) as i64 == b64 {
                match inst.opcode {
                    Opcode::Add => emit_add_rax_imm32_sign_extended(out, b64 as i32)?,
                    Opcode::Sub => emit_sub_rax_imm32_sign_extended(out, b64 as i32)?,
                    Opcode::Mul => emit_imul_rax_imm32(out, b64 as i32)?,
                    _ => unreachable!(),
                }
            } else {
                emit_mov_rcx_imm64(out, b64)?;
                match inst.opcode {
                    Opcode::Add => emit_add_rax_rcx(out)?,
                    Opcode::Sub => emit_sub_rax_rcx(out)?,
                    Opcode::Mul => emit_imul_rax_rcx(out)?,
                    _ => unreachable!(),
                }
            }
        }
        Type::I32 => {
            let a32 = a as i32;
            let b32 = b as i32;
            emit_mov_eax_imm32(out, a32)?;
            match inst.opcode {
                Opcode::Add => emit_add_eax_imm32(out, b32)?,
                Opcode::Sub => emit_sub_eax_imm32(out, b32)?,
                Opcode::Mul => emit_imul_eax_imm32(out, b32)?,
                _ => unreachable!(),
            }
        }
        Type::F32 => {
            if config.prefer_scalar_fp_fallback {
                let out_bits = fold_f32_binop(inst.opcode.clone(), a as u32, b as u32)?;
                emit_mov_eax_imm32(out, out_bits as i32)?;
            } else {
                emit_mov_eax_imm32(out, a as i32)?;
                emit_mov_ecx_imm32(out, b as i32)?;
                emit_movd_xmm0_eax(out)?;
                emit_movd_xmm1_ecx(out)?;
                match inst.opcode {
                    Opcode::Add => emit_addss_xmm0_xmm1(out)?,
                    Opcode::Sub => emit_subss_xmm0_xmm1(out)?,
                    Opcode::Mul => emit_mulss_xmm0_xmm1(out)?,
                    _ => unreachable!(),
                }
                emit_movd_eax_xmm0(out)?;
            }
        }
        Type::F64 => {
            if config.prefer_scalar_fp_fallback {
                let out_bits = fold_f64_binop(inst.opcode.clone(), a, b)?;
                emit_mov_rax_imm64(out, out_bits as i64)?;
            } else {
                emit_mov_rax_imm64(out, a as i64)?;
                emit_mov_rcx_imm64(out, b as i64)?;
                emit_movq_xmm0_rax(out)?;
                emit_movq_xmm1_rcx(out)?;
                match inst.opcode {
                    Opcode::Add => emit_addsd_xmm0_xmm1(out)?,
                    Opcode::Sub => emit_subsd_xmm0_xmm1(out)?,
                    Opcode::Mul => emit_mulsd_xmm0_xmm1(out)?,
                    _ => unreachable!(),
                }
                emit_movq_rax_xmm0(out)?;
            }
        }
        _ => unreachable!(),
    }
    Ok(())
}

fn lower_add_sub_mul_then_ret(
    function_name: &str,
    graph: &SymbolGraph,
    out: &mut Vec<u8>,
    inst: &Instruction,
    ret: &Instruction,
    config: &LoweringConfig,
) -> Result<(), CodegenError> {
    let op_name = match inst.opcode {
        Opcode::Add => "add",
        Opcode::Sub => "sub",
        Opcode::Mul => "mul",
        _ => {
            return Err(CodegenError::unsupported(
                function_name,
                format!("tier-0 add/sub/mul lowering got {:?}", inst.opcode),
            ));
        }
    };
    emit_add_sub_mul_into_value0_register(function_name, graph, out, inst, config)?;

    if ret.opcode != Opcode::Ret
        || ret.operands.len() != 1
        || !matches!(ret.operands[0], Operand::Value(ValueId(0)))
    {
        return Err(CodegenError::unsupported(
            function_name,
            format!("tier-0 `{op_name}`+`ret` lowering requires `ret ValueId(0)`"),
        ));
    }
    emit_ret_maybe_mb_phi(out, config)?;
    Ok(())
}

fn lower_divmod_then_ret(
    function_name: &str,
    graph: &SymbolGraph,
    out: &mut Vec<u8>,
    inst: &Instruction,
    ret: &Instruction,
    config: &LoweringConfig,
) -> Result<(), CodegenError> {
    let op_name = match inst.opcode {
        Opcode::Div => "div",
        Opcode::DivU => "divu",
        Opcode::Mod => "mod",
        Opcode::ModU => "modu",
        _ => {
            return Err(CodegenError::unsupported(
                function_name,
                format!(
                    "tier-0 div/mod lowering expected div-like opcode, got {:?}",
                    inst.opcode
                ),
            ));
        }
    };
    let valid_ty = match inst.opcode {
        Opcode::Div => matches!(inst.ty, Type::I32 | Type::I64 | Type::F32 | Type::F64),
        Opcode::DivU | Opcode::Mod | Opcode::ModU => matches!(inst.ty, Type::I32 | Type::I64),
        _ => false,
    };
    if !valid_ty {
        return Err(CodegenError::unsupported(
            function_name,
            format!(
                "tier-0 `{op_name}` lowering has unsupported result type {:?}",
                inst.ty
            ),
        ));
    }
    if inst.result != Some(ValueId(0)) {
        return Err(CodegenError::unsupported(
            function_name,
            format!("tier-0 `{op_name}` lowering requires result `ValueId(0)`"),
        ));
    }
    if inst.operands.len() != 2 {
        return Err(CodegenError::unsupported(
            function_name,
            format!("malformed `{op_name}` arity"),
        ));
    }
    let (Operand::Symbol(sa), Operand::Symbol(sb)) = (&inst.operands[0], &inst.operands[1]) else {
        return Err(CodegenError::unsupported(
            function_name,
            format!(
                "tier-0 `{op_name}` lowering requires both operands as `Operand::Symbol` i64 constants"
            ),
        ));
    };
    let a = resolve_constant_bits_for_type(graph, function_name, sa, inst.ty)?;
    let b = resolve_constant_bits_for_type(graph, function_name, sb, inst.ty)?;
    if matches!(inst.ty, Type::I32 | Type::I64) && b == 0 {
        return Err(CodegenError::unsupported(
            function_name,
            format!("tier-0 `{op_name}` lowering rejects divisor=0"),
        ));
    }

    match inst.ty {
        Type::I64 => {
            emit_mov_rax_imm64(out, a as i64)?;
            emit_mov_rcx_imm64(out, b as i64)?;
            match inst.opcode {
                Opcode::Div | Opcode::Mod => {
                    emit_cqo(out)?;
                    emit_idiv_rcx(out)?;
                    if inst.opcode == Opcode::Mod {
                        emit_mov_rax_rdx(out)?;
                    }
                }
                Opcode::DivU | Opcode::ModU => {
                    emit_xor_edx_edx(out)?;
                    emit_div_rcx(out)?;
                    if inst.opcode == Opcode::ModU {
                        emit_mov_rax_rdx(out)?;
                    }
                }
                _ => unreachable!(),
            }
        }
        Type::I32 => {
            let a32 = a as i32;
            let b32 = b as i32;
            emit_mov_eax_imm32(out, a32)?;
            emit_mov_ecx_imm32(out, b32)?;
            match inst.opcode {
                Opcode::Div | Opcode::Mod => {
                    emit_cdq(out)?;
                    emit_idiv_ecx(out)?;
                    if inst.opcode == Opcode::Mod {
                        emit_mov_eax_edx(out)?;
                    }
                }
                Opcode::DivU | Opcode::ModU => {
                    emit_xor_edx_edx(out)?;
                    emit_div_ecx(out)?;
                    if inst.opcode == Opcode::ModU {
                        emit_mov_eax_edx(out)?;
                    }
                }
                _ => unreachable!(),
            }
        }
        Type::F32 => {
            if config.prefer_scalar_fp_fallback {
                let out_bits = fold_f32_div(a as u32, b as u32);
                emit_mov_eax_imm32(out, out_bits as i32)?;
            } else {
                emit_mov_eax_imm32(out, a as i32)?;
                emit_mov_ecx_imm32(out, b as i32)?;
                emit_movd_xmm0_eax(out)?;
                emit_movd_xmm1_ecx(out)?;
                emit_divss_xmm0_xmm1(out)?;
                emit_movd_eax_xmm0(out)?;
            }
        }
        Type::F64 => {
            if config.prefer_scalar_fp_fallback {
                let out_bits = fold_f64_div(a, b);
                emit_mov_rax_imm64(out, out_bits as i64)?;
            } else {
                emit_mov_rax_imm64(out, a as i64)?;
                emit_mov_rcx_imm64(out, b as i64)?;
                emit_movq_xmm0_rax(out)?;
                emit_movq_xmm1_rcx(out)?;
                emit_divsd_xmm0_xmm1(out)?;
                emit_movq_rax_xmm0(out)?;
            }
        }
        _ => unreachable!(),
    }

    if ret.opcode != Opcode::Ret
        || ret.operands.len() != 1
        || !matches!(ret.operands[0], Operand::Value(ValueId(0)))
    {
        return Err(CodegenError::unsupported(
            function_name,
            format!("tier-0 `{op_name}`+`ret` lowering requires `ret ValueId(0)`"),
        ));
    }
    emit_ret_maybe_mb_phi(out, config)?;
    Ok(())
}

fn lower_bitwise_then_ret(
    function_name: &str,
    graph: &SymbolGraph,
    out: &mut Vec<u8>,
    inst: &Instruction,
    ret: &Instruction,
    config: &LoweringConfig,
) -> Result<(), CodegenError> {
    let op_name = match inst.opcode {
        Opcode::And => "and",
        Opcode::Or => "or",
        Opcode::Xor => "xor",
        _ => {
            return Err(CodegenError::unsupported(
                function_name,
                format!(
                    "tier-0 bitwise lowering expected and/or/xor opcode, got {:?}",
                    inst.opcode
                ),
            ));
        }
    };
    if !matches!(inst.ty, Type::I32 | Type::I64) {
        return Err(CodegenError::unsupported(
            function_name,
            format!("tier-0 `{op_name}` lowering requires `i32`/`i64` result type"),
        ));
    }
    if inst.result != Some(ValueId(0)) || inst.operands.len() != 2 {
        return Err(CodegenError::unsupported(
            function_name,
            format!("tier-0 `{op_name}` lowering requires result `ValueId(0)` and arity=2"),
        ));
    }
    let (Operand::Symbol(sa), Operand::Symbol(sb)) = (&inst.operands[0], &inst.operands[1]) else {
        return Err(CodegenError::unsupported(
            function_name,
            format!(
                "tier-0 `{op_name}` lowering requires both operands as `Operand::Symbol` i64 constants"
            ),
        ));
    };
    let a = resolve_constant_bits_for_type(graph, function_name, sa, inst.ty)?;
    let b = resolve_constant_bits_for_type(graph, function_name, sb, inst.ty)?;

    match inst.ty {
        Type::I64 => {
            let a64 = a as i64;
            let b64 = b as i64;
            emit_mov_rax_imm64(out, a64)?;
            if (b64 as i32) as i64 == b64 {
                match inst.opcode {
                    Opcode::And => emit_and_rax_imm32_sign_extended(out, b64 as i32)?,
                    Opcode::Or => emit_or_rax_imm32_sign_extended(out, b64 as i32)?,
                    Opcode::Xor => emit_xor_rax_imm32_sign_extended(out, b64 as i32)?,
                    _ => unreachable!(),
                }
            } else {
                emit_mov_rcx_imm64(out, b64)?;
                match inst.opcode {
                    Opcode::And => emit_and_rax_rcx(out)?,
                    Opcode::Or => emit_or_rax_rcx(out)?,
                    Opcode::Xor => emit_xor_rax_rcx(out)?,
                    _ => unreachable!(),
                }
            }
        }
        Type::I32 => {
            let a32 = a as i32;
            let b32 = b as i32;
            emit_mov_eax_imm32(out, a32)?;
            match inst.opcode {
                Opcode::And => emit_and_eax_imm32(out, b32)?,
                Opcode::Or => emit_or_eax_imm32(out, b32)?,
                Opcode::Xor => emit_xor_eax_imm32(out, b32)?,
                _ => unreachable!(),
            }
        }
        _ => unreachable!(),
    }

    if ret.opcode != Opcode::Ret
        || ret.operands.len() != 1
        || !matches!(ret.operands[0], Operand::Value(ValueId(0)))
    {
        return Err(CodegenError::unsupported(
            function_name,
            format!("tier-0 `{op_name}`+`ret` lowering requires `ret ValueId(0)`"),
        ));
    }
    emit_ret_maybe_mb_phi(out, config)?;
    Ok(())
}

fn lower_shift_then_ret(
    function_name: &str,
    graph: &SymbolGraph,
    out: &mut Vec<u8>,
    inst: &Instruction,
    ret: &Instruction,
    config: &LoweringConfig,
) -> Result<(), CodegenError> {
    let op_name = match inst.opcode {
        Opcode::Shl => "shl",
        Opcode::Shr => "shr",
        Opcode::ShrU => "shru",
        _ => {
            return Err(CodegenError::unsupported(
                function_name,
                format!(
                    "tier-0 shift lowering expected shl/shr/shru opcode, got {:?}",
                    inst.opcode
                ),
            ));
        }
    };
    if !matches!(inst.ty, Type::I32 | Type::I64) {
        return Err(CodegenError::unsupported(
            function_name,
            format!("tier-0 `{op_name}` lowering requires `i32`/`i64` result type"),
        ));
    }
    if inst.result != Some(ValueId(0)) || inst.operands.len() != 2 {
        return Err(CodegenError::unsupported(
            function_name,
            format!("tier-0 `{op_name}` lowering requires result `ValueId(0)` and arity=2"),
        ));
    }
    let (Operand::Symbol(sa), Operand::Symbol(sb)) = (&inst.operands[0], &inst.operands[1]) else {
        return Err(CodegenError::unsupported(
            function_name,
            format!(
                "tier-0 `{op_name}` lowering requires both operands as `Operand::Symbol` i64 constants"
            ),
        ));
    };
    let a = resolve_constant_bits_for_type(graph, function_name, sa, inst.ty)?;
    let shift = resolve_constant_bits_for_type(graph, function_name, sb, inst.ty)?;
    match inst.ty {
        Type::I64 => {
            let a64 = a as i64;
            let s64 = shift as i64;
            emit_mov_rax_imm64(out, a64)?;
            emit_mov_rcx_imm64(out, s64)?;
            match inst.opcode {
                Opcode::Shl => emit_shl_rax_cl(out)?,
                Opcode::Shr => emit_sar_rax_cl(out)?,
                Opcode::ShrU => emit_shr_rax_cl(out)?,
                _ => unreachable!(),
            }
        }
        Type::I32 => {
            let a32 = a as i32;
            let s32 = shift as i32;
            emit_mov_eax_imm32(out, a32)?;
            emit_mov_ecx_imm32(out, s32)?;
            match inst.opcode {
                Opcode::Shl => emit_shl_eax_cl(out)?,
                Opcode::Shr => emit_sar_eax_cl(out)?,
                Opcode::ShrU => emit_shr_eax_cl(out)?,
                _ => unreachable!(),
            }
        }
        _ => unreachable!(),
    }

    if ret.opcode != Opcode::Ret
        || ret.operands.len() != 1
        || !matches!(ret.operands[0], Operand::Value(ValueId(0)))
    {
        return Err(CodegenError::unsupported(
            function_name,
            format!("tier-0 `{op_name}`+`ret` lowering requires `ret ValueId(0)`"),
        ));
    }
    emit_ret_maybe_mb_phi(out, config)?;
    Ok(())
}

fn lower_cmp_then_ret(
    function_name: &str,
    graph: &SymbolGraph,
    out: &mut Vec<u8>,
    inst: &Instruction,
    ret: &Instruction,
    config: &LoweringConfig,
) -> Result<(), CodegenError> {
    emit_cmp_into_eax(function_name, graph, out, inst, ValueId(0), config)?;
    if ret.opcode != Opcode::Ret
        || ret.operands.len() != 1
        || !matches!(ret.operands[0], Operand::Value(ValueId(0)))
    {
        return Err(CodegenError::unsupported(
            function_name,
            "tier-0 cmp+ret lowering requires `ret ValueId(0)`",
        ));
    }
    emit_ret_maybe_mb_phi(out, config)?;
    Ok(())
}

fn emit_cmp_into_eax(
    function_name: &str,
    graph: &SymbolGraph,
    out: &mut Vec<u8>,
    inst: &Instruction,
    expected_result: ValueId,
    config: &LoweringConfig,
) -> Result<(), CodegenError> {
    let cc = match inst.opcode {
        Opcode::CmpEq => 0x94, // sete
        Opcode::CmpNe => 0x95, // setne
        Opcode::CmpLt => 0x9C, // setl (signed/int), also "below" for some fp flag combos
        Opcode::CmpLe => 0x9E, // setle
        Opcode::CmpGt => 0x9F, // setg
        Opcode::CmpGe => 0x9D, // setge
        _ => {
            return Err(CodegenError::unsupported(
                function_name,
                format!("tier-0 cmp lowering got {:?}", inst.opcode),
            ));
        }
    };
    if inst.ty != Type::I32 {
        return Err(CodegenError::unsupported(
            function_name,
            "tier-0 cmp lowering requires result type i32",
        ));
    }
    if inst.result != Some(expected_result) || inst.operands.len() != 2 {
        return Err(CodegenError::unsupported(
            function_name,
            "tier-0 cmp lowering requires expected result value id and arity=2",
        ));
    }
    let (Operand::Symbol(sa), Operand::Symbol(sb)) = (&inst.operands[0], &inst.operands[1]) else {
        return Err(CodegenError::unsupported(
            function_name,
            "tier-0 cmp lowering requires symbol operands",
        ));
    };
    let (ta, a) = resolve_scalar_constant_bits(graph, function_name, sa)?;
    let (tb, b) = resolve_scalar_constant_bits(graph, function_name, sb)?;
    if ta != tb {
        return Err(CodegenError::unsupported(
            function_name,
            format!(
                "tier-0 cmp lowering requires same operand type, got {:?} vs {:?}",
                ta, tb
            ),
        ));
    }
    if !matches!(ta, Type::I32 | Type::I64 | Type::F32 | Type::F64) {
        return Err(CodegenError::unsupported(
            function_name,
            format!("tier-0 cmp lowering does not support operand type {:?}", ta),
        ));
    }

    match ta {
        Type::I32 => {
            emit_mov_eax_imm32(out, a as i32)?;
            emit_mov_ecx_imm32(out, b as i32)?;
            emit_cmp_eax_ecx(out)?;
        }
        Type::I64 => {
            emit_mov_rax_imm64(out, a as i64)?;
            emit_mov_rcx_imm64(out, b as i64)?;
            emit_cmp_rax_rcx(out)?;
        }
        Type::F32 => {
            if config.prefer_scalar_fp_fallback {
                let folded = fold_float_cmp(
                    inst.opcode.clone(),
                    f32::from_bits(a as u32) as f64,
                    f32::from_bits(b as u32) as f64,
                );
                emit_mov_eax_imm32(out, i32::from(folded))?;
                return Ok(());
            }
            emit_mov_eax_imm32(out, a as i32)?;
            emit_mov_ecx_imm32(out, b as i32)?;
            emit_movd_xmm0_eax(out)?;
            emit_movd_xmm1_ecx(out)?;
            emit_ucomiss_xmm0_xmm1(out)?;
        }
        Type::F64 => {
            if config.prefer_scalar_fp_fallback {
                let folded =
                    fold_float_cmp(inst.opcode.clone(), f64::from_bits(a), f64::from_bits(b));
                emit_mov_eax_imm32(out, i32::from(folded))?;
                return Ok(());
            }
            emit_mov_rax_imm64(out, a as i64)?;
            emit_mov_rcx_imm64(out, b as i64)?;
            emit_movq_xmm0_rax(out)?;
            emit_movq_xmm1_rcx(out)?;
            emit_ucomisd_xmm0_xmm1(out)?;
        }
        _ => unreachable!(),
    }

    emit_setcc_al(out, cc)?;
    emit_movzx_eax_al(out)?;
    Ok(())
}

fn lower_cmp_then_select_then_ret(
    function_name: &str,
    graph: &SymbolGraph,
    out: &mut Vec<u8>,
    relocations: &mut Vec<Relocation>,
    cmp: &Instruction,
    select: &Instruction,
    ret: &Instruction,
    config: &LoweringConfig,
) -> Result<(), CodegenError> {
    emit_cmp_into_eax(function_name, graph, out, cmp, ValueId(0), config)?;
    emit_select_from_local_condition(
        function_name,
        graph,
        out,
        relocations,
        select,
        ValueId(0),
        ValueId(1),
    )?;
    require_ret_value(
        function_name,
        ret,
        ValueId(1),
        "tier-0 cmp+select+ret lowering",
    )?;
    emit_ret_maybe_mb_phi(out, config)?;
    Ok(())
}

fn lower_select_then_ret(
    function_name: &str,
    graph: &SymbolGraph,
    out: &mut Vec<u8>,
    relocations: &mut Vec<Relocation>,
    inst: &Instruction,
    ret: &Instruction,
    config: &LoweringConfig,
) -> Result<(), CodegenError> {
    validate_select_instruction_shape(function_name, inst, ValueId(0), "tier-0 select lowering")?;
    let (Operand::Symbol(cond_sym), Operand::Symbol(then_sym), Operand::Symbol(else_sym)) =
        (&inst.operands[0], &inst.operands[1], &inst.operands[2])
    else {
        return Err(CodegenError::unsupported(
            function_name,
            "tier-0 select lowering requires symbol operands (cond/then/else)",
        ));
    };
    emit_condition_test_from_symbol(
        function_name,
        graph,
        out,
        *cond_sym,
        "tier-0 select lowering",
    )?;

    match inst.ty {
        Type::I32 | Type::F32 => {
            let then_bits =
                resolve_constant_bits_for_type(graph, function_name, then_sym, inst.ty)?;
            let else_bits =
                resolve_constant_bits_for_type(graph, function_name, else_sym, inst.ty)?;
            emit_mov_eax_imm32(out, else_bits as i32)?;
            emit_mov_edx_imm32(out, then_bits as i32)?;
            emit_cmovne_eax_edx(out)?;
        }
        Type::I64 | Type::F64 | Type::RawPtr | Type::CapPtr => emit_symbol_select_into_rax_rdx(
            function_name,
            graph,
            out,
            relocations,
            inst.ty,
            *then_sym,
            *else_sym,
        )?,
        _ => unreachable!(),
    }

    require_ret_value(function_name, ret, ValueId(0), "tier-0 select+ret lowering")?;
    emit_ret_maybe_mb_phi(out, config)?;
    Ok(())
}

fn lower_cast_then_ret(
    function_name: &str,
    graph: &SymbolGraph,
    out: &mut Vec<u8>,
    inst: &Instruction,
    ret: &Instruction,
    config: &LoweringConfig,
) -> Result<(), CodegenError> {
    if inst.opcode != Opcode::Cast {
        return Err(CodegenError::unsupported(
            function_name,
            format!("tier-0 cast lowering got {:?}", inst.opcode),
        ));
    }
    if inst.result != Some(ValueId(0)) || inst.operands.len() != 1 {
        return Err(CodegenError::unsupported(
            function_name,
            "tier-0 cast lowering requires result ValueId(0) and arity=1",
        ));
    }
    let Operand::Symbol(src_sym) = &inst.operands[0] else {
        return Err(CodegenError::unsupported(
            function_name,
            "tier-0 cast lowering currently requires symbol source operand",
        ));
    };
    let (src_ty, src_bits) = resolve_scalar_constant_bits(graph, function_name, src_sym)?;
    let Some(out_bits) = cast_constant_bits(src_ty, inst.ty, src_bits) else {
        return Err(CodegenError::unsupported(
            function_name,
            format!(
                "tier-0 cast lowering does not support conversion {:?} -> {:?}",
                src_ty, inst.ty
            ),
        ));
    };

    match inst.ty {
        Type::I32 | Type::F32 => emit_mov_eax_imm32(out, out_bits as i32)?,
        Type::I64 | Type::F64 | Type::RawPtr | Type::CapPtr => {
            emit_mov_rax_imm64(out, out_bits as i64)?
        }
        _ => {
            return Err(CodegenError::unsupported(
                function_name,
                format!(
                    "tier-0 cast lowering has unsupported result type {:?}",
                    inst.ty
                ),
            ));
        }
    }

    require_ret_value(function_name, ret, ValueId(0), "tier-0 cast+ret lowering")?;
    emit_ret_maybe_mb_phi(out, config)?;
    Ok(())
}

fn lower_cmp_then_cast_then_ret(
    function_name: &str,
    graph: &SymbolGraph,
    out: &mut Vec<u8>,
    cmp: &Instruction,
    cast: &Instruction,
    ret: &Instruction,
    config: &LoweringConfig,
) -> Result<(), CodegenError> {
    emit_cmp_into_eax(function_name, graph, out, cmp, ValueId(0), config)?;
    emit_cast_from_local_value(function_name, out, cast, Type::I32, ValueId(0), ValueId(1))?;
    require_ret_value(
        function_name,
        ret,
        ValueId(1),
        "tier-0 cmp+cast+ret lowering",
    )?;
    emit_ret_maybe_mb_phi(out, config)?;
    Ok(())
}

fn lower_load_then_cast_then_ret(
    function_name: &str,
    graph: &SymbolGraph,
    out: &mut Vec<u8>,
    relocations: &mut Vec<Relocation>,
    load: &Instruction,
    cast: &Instruction,
    ret: &Instruction,
    config: &LoweringConfig,
) -> Result<(), CodegenError> {
    if load.opcode != Opcode::Load {
        return Err(CodegenError::unsupported(
            function_name,
            format!(
                "tier-0 three-instruction lowering expected first opcode `Load`, got {:?}",
                load.opcode
            ),
        ));
    }
    if !is_supported_scalar_mem_type(load.ty) {
        return Err(CodegenError::unsupported(
            function_name,
            "tier-0 `load+cast` lowering requires scalar load type i32/i64/f32/f64",
        ));
    }
    if load.result != Some(ValueId(0)) {
        return Err(CodegenError::unsupported(
            function_name,
            "tier-0 `load+cast` lowering requires load result `ValueId(0)`",
        ));
    }
    let seq_cst = validate_scalar_mem_metadata(function_name, "load", load)?;
    if load.operands.len() != 1 {
        return Err(CodegenError::unsupported(
            function_name,
            "tier-0 `load+cast` lowering requires exactly one load pointer operand",
        ));
    }
    load_pointer_operand_into_rcx(
        function_name,
        graph,
        &load.operands[0],
        out,
        relocations,
        None,
    )?;
    if seq_cst {
        emit_mfence(out)?;
    }
    emit_load_scalar_from_ptr_rcx(out, load.ty)?;
    if seq_cst {
        emit_mfence(out)?;
    }

    emit_cast_from_local_value(function_name, out, cast, load.ty, ValueId(0), ValueId(1))?;
    require_ret_value(
        function_name,
        ret,
        ValueId(1),
        "tier-0 load+cast+ret lowering",
    )?;
    emit_ret_maybe_mb_phi(out, config)?;
    Ok(())
}

fn lower_load_then_select_then_ret(
    function_name: &str,
    graph: &SymbolGraph,
    out: &mut Vec<u8>,
    relocations: &mut Vec<Relocation>,
    load: &Instruction,
    select: &Instruction,
    ret: &Instruction,
    config: &LoweringConfig,
) -> Result<(), CodegenError> {
    if load.opcode != Opcode::Load {
        return Err(CodegenError::unsupported(
            function_name,
            format!(
                "tier-0 three-instruction lowering expected first opcode `Load`, got {:?}",
                load.opcode
            ),
        ));
    }
    if !is_supported_scalar_mem_type(load.ty) {
        return Err(CodegenError::unsupported(
            function_name,
            "tier-0 `load+select` lowering requires scalar load type i32/i64/f32/f64",
        ));
    }
    if load.result != Some(ValueId(0)) {
        return Err(CodegenError::unsupported(
            function_name,
            "tier-0 `load+select` lowering requires load result `ValueId(0)`",
        ));
    }
    let seq_cst = validate_scalar_mem_metadata(function_name, "load", load)?;
    if load.operands.len() != 1 {
        return Err(CodegenError::unsupported(
            function_name,
            "tier-0 `load+select` lowering requires exactly one load pointer operand",
        ));
    }
    load_pointer_operand_into_rcx(
        function_name,
        graph,
        &load.operands[0],
        out,
        relocations,
        None,
    )?;
    if seq_cst {
        emit_mfence(out)?;
    }
    emit_load_scalar_from_ptr_rcx(out, load.ty)?;
    if seq_cst {
        emit_mfence(out)?;
    }

    validate_select_instruction_shape(
        function_name,
        select,
        ValueId(1),
        "tier-0 `load+select` lowering",
    )?;
    if select.ty != load.ty {
        return Err(CodegenError::unsupported(
            function_name,
            format!(
                "tier-0 `load+select` lowering requires select type to match load type ({:?}), got {:?}",
                load.ty, select.ty
            ),
        ));
    }
    let cond_sym = select_condition_symbol(function_name, select, "tier-0 `load+select` lowering")?;
    emit_condition_test_from_symbol(
        function_name,
        graph,
        out,
        cond_sym,
        "tier-0 `load+select` lowering",
    )?;
    match select.ty {
        Type::I32 | Type::F32 => emit_select32_from_value0_or_symbols(
            function_name,
            graph,
            out,
            select.ty,
            &select.operands[1],
            &select.operands[2],
            true,
            false,
            "tier-0 `load+select` lowering",
        )?,
        Type::I64 | Type::F64 => emit_select64_from_value0_or_symbols(
            function_name,
            graph,
            out,
            relocations,
            select.ty,
            &select.operands[1],
            &select.operands[2],
            true,
            "tier-0 `load+select` lowering",
        )?,
        _ => {
            return Err(CodegenError::unsupported(
                function_name,
                format!(
                    "tier-0 `load+select` lowering does not support select type {:?}",
                    select.ty
                ),
            ));
        }
    }

    require_ret_value(
        function_name,
        ret,
        ValueId(1),
        "tier-0 load+select+ret lowering",
    )?;
    emit_ret_maybe_mb_phi(out, config)?;
    Ok(())
}

fn emit_select_from_local_condition(
    function_name: &str,
    graph: &SymbolGraph,
    out: &mut Vec<u8>,
    relocations: &mut Vec<Relocation>,
    select: &Instruction,
    cond_value_id: ValueId,
    result_value_id: ValueId,
) -> Result<(), CodegenError> {
    validate_select_instruction_shape(
        function_name,
        select,
        result_value_id,
        "tier-0 local select lowering",
    )?;
    if !matches!(select.operands[0], Operand::Value(value) if value == cond_value_id) {
        return Err(CodegenError::unsupported(
            function_name,
            "tier-0 local select lowering requires condition operand `ValueId(0)`",
        ));
    }
    emit_test_eax_eax(out)?;
    match select.ty {
        Type::I32 | Type::F32 => emit_select32_from_value0_or_symbols(
            function_name,
            graph,
            out,
            select.ty,
            &select.operands[1],
            &select.operands[2],
            true,
            true,
            "tier-0 local select lowering",
        )?,
        Type::I64 | Type::F64 | Type::RawPtr | Type::CapPtr => {
            let (Operand::Symbol(then_sym), Operand::Symbol(else_sym)) =
                (&select.operands[1], &select.operands[2])
            else {
                return Err(CodegenError::unsupported(
                    function_name,
                    "tier-0 local select then/else values for non-i32 currently require symbol operands",
                ));
            };
            emit_symbol_select_into_rax_rdx(
                function_name,
                graph,
                out,
                relocations,
                select.ty,
                *then_sym,
                *else_sym,
            )?;
        }
        _ => unreachable!(),
    }
    Ok(())
}

fn emit_select32_from_value0_or_symbols(
    function_name: &str,
    graph: &SymbolGraph,
    out: &mut Vec<u8>,
    select_ty: Type,
    then_operand: &Operand,
    else_operand: &Operand,
    require_local_value0: bool,
    require_i32_for_local_value0: bool,
    context: &str,
) -> Result<(), CodegenError> {
    let then_is_local = matches!(then_operand, Operand::Value(ValueId(0)));
    let else_is_local = matches!(else_operand, Operand::Value(ValueId(0)));

    if require_local_value0 && !then_is_local && !else_is_local {
        return Err(CodegenError::unsupported(
            function_name,
            format!("{context} requires at least one local arm operand `ValueId(0)`"),
        ));
    }
    if require_i32_for_local_value0 && (then_is_local || else_is_local) && select_ty != Type::I32 {
        return Err(CodegenError::unsupported(
            function_name,
            format!("{context} local then/else values currently require select result type i32"),
        ));
    }

    let then_bits = match then_operand {
        Operand::Symbol(sym) => {
            Some(resolve_constant_bits_for_type(graph, function_name, sym, select_ty)? as i32)
        }
        Operand::Value(ValueId(0)) => None,
        _ => {
            return Err(CodegenError::unsupported(
                function_name,
                format!("{context} then operand must be symbol or ValueId(0)"),
            ));
        }
    };
    let else_bits = match else_operand {
        Operand::Symbol(sym) => {
            Some(resolve_constant_bits_for_type(graph, function_name, sym, select_ty)? as i32)
        }
        Operand::Value(ValueId(0)) => None,
        _ => {
            return Err(CodegenError::unsupported(
                function_name,
                format!("{context} else operand must be symbol or ValueId(0)"),
            ));
        }
    };

    match (then_bits, else_bits) {
        (Some(then_imm), Some(else_imm)) => {
            emit_mov_eax_imm32(out, else_imm)?;
            emit_mov_edx_imm32(out, then_imm)?;
        }
        (None, Some(else_imm)) => {
            emit_mov_edx_eax(out)?;
            emit_mov_eax_imm32(out, else_imm)?;
        }
        (Some(then_imm), None) => {
            emit_mov_edx_imm32(out, then_imm)?;
        }
        (None, None) => {
            emit_mov_edx_eax(out)?;
        }
    }
    emit_cmovne_eax_edx(out)?;
    Ok(())
}

fn emit_symbol_select_into_rax_rdx(
    function_name: &str,
    graph: &SymbolGraph,
    out: &mut Vec<u8>,
    relocations: &mut Vec<Relocation>,
    select_ty: Type,
    then_symbol_id: SymbolId,
    else_symbol_id: SymbolId,
) -> Result<(), CodegenError> {
    match select_ty {
        Type::I64 | Type::F64 => {
            let then_bits =
                resolve_constant_bits_for_type(graph, function_name, &then_symbol_id, select_ty)?;
            let else_bits =
                resolve_constant_bits_for_type(graph, function_name, &else_symbol_id, select_ty)?;
            emit_mov_rax_imm64(out, else_bits as i64)?;
            emit_mov_rdx_imm64(out, then_bits as i64)?;
        }
        Type::RawPtr | Type::CapPtr => {
            let then_symbol =
                resolve_pointer_import_symbol_name(graph, function_name, then_symbol_id)?;
            let else_symbol =
                resolve_pointer_import_symbol_name(graph, function_name, else_symbol_id)?;
            emit_mov_rax_imm64_reloc_placeholder(out, relocations, else_symbol)?;
            emit_mov_rdx_imm64_reloc_placeholder(out, relocations, then_symbol)?;
        }
        _ => {
            return Err(CodegenError::unsupported(
                function_name,
                format!(
                    "tier-0 symbol-arm select emission does not support result type {:?}",
                    select_ty
                ),
            ));
        }
    }
    emit_cmovne_rax_rdx(out)?;
    Ok(())
}

fn emit_cast_from_local_value(
    function_name: &str,
    out: &mut Vec<u8>,
    cast: &Instruction,
    src_ty: Type,
    src_value_id: ValueId,
    result_value_id: ValueId,
) -> Result<(), CodegenError> {
    if cast.opcode != Opcode::Cast {
        return Err(CodegenError::unsupported(
            function_name,
            format!("tier-0 cast lowering got {:?}", cast.opcode),
        ));
    }
    if cast.result != Some(result_value_id) || cast.operands.len() != 1 {
        return Err(CodegenError::unsupported(
            function_name,
            "tier-0 cast lowering requires expected result value id and arity=1",
        ));
    }
    if !matches!(cast.operands[0], Operand::Value(value) if value == src_value_id) {
        return Err(CodegenError::unsupported(
            function_name,
            "tier-0 local cast lowering requires source operand `ValueId(0)`",
        ));
    }
    emit_runtime_cast(out, src_ty, cast.ty).map_err(|message| {
        CodegenError::unsupported(
            function_name,
            format!(
                "tier-0 local cast lowering does not support conversion {:?} -> {:?}: {message}",
                src_ty, cast.ty
            ),
        )
    })
}

fn resolve_call_arg_operand_ty(
    graph: &SymbolGraph,
    function_name: &str,
    operand: &Operand,
) -> Result<Type, CodegenError> {
    match operand {
        Operand::Symbol(sym) => resolve_symbol_ty_for_call_arg(graph, function_name, *sym),
        Operand::Value(ValueId(0)) => Ok(Type::I64),
        Operand::Value(_) => Err(CodegenError::unsupported(
            function_name,
            "tier-0 `call` argument lowering supports `ValueId(0)` operands only (meaning `i64` already in `RAX`)",
        )),
        Operand::Block(_) => Err(CodegenError::unsupported(
            function_name,
            "tier-0 `call` arguments cannot be block operands",
        )),
    }
}

fn load_call_argument_into_rax(
    graph: &SymbolGraph,
    function_name: &str,
    operand: &Operand,
    ty: Type,
    out: &mut Vec<u8>,
    relocations: &mut Vec<Relocation>,
) -> Result<(), CodegenError> {
    match operand {
        Operand::Value(ValueId(0)) => {
            let _ = ty;
            Ok(())
        }
        _ => load_store_value_into_rax(graph, function_name, operand, ty, out, relocations),
    }
}

fn emit_movd_xmmn_eax(out: &mut Vec<u8>, xmm: u8) -> Result<(), CodegenError> {
    if xmm > 7 {
        return Err(CodegenError::unsupported(
            "",
            "internal: xmm index out of range for tier-0 SysV lowering",
        ));
    }
    reserve(out, 4)?;
    out.extend_from_slice(&[0xF3, 0x0F, 0x6E, 0xC0 | ((xmm & 7) << 3)]);
    Ok(())
}

fn emit_movq_xmmn_rax(out: &mut Vec<u8>, xmm: u8) -> Result<(), CodegenError> {
    if xmm > 7 {
        return Err(CodegenError::unsupported(
            "",
            "internal: xmm index out of range for tier-0 SysV lowering",
        ));
    }
    reserve(out, 5)?;
    out.extend_from_slice(&[0x66, 0x48, 0x0F, 0x6E, 0xC0 | ((xmm & 7) << 3)]);
    Ok(())
}

fn emit_push_rax(out: &mut Vec<u8>) -> Result<(), CodegenError> {
    reserve(out, 1)?;
    out.push(0x50);
    Ok(())
}

fn resolve_symbol_ty_for_call_arg(
    graph: &SymbolGraph,
    function_name: &str,
    sym: SymbolId,
) -> Result<Type, CodegenError> {
    let Some(node) = graph.symbols().iter().find(|n| n.id() == sym) else {
        return Err(CodegenError::unsupported(
            function_name,
            "tier-0 `call` argument symbol not found in graph",
        ));
    };
    match node.data() {
        SymbolData::Constant(c) => Ok(c.ty()),
        SymbolData::ImportedValue(i) => Ok(i.ty()),
        SymbolData::Function(_)
        | SymbolData::ExternalFunction(_)
        | SymbolData::InlineAsm(_) => Err(CodegenError::unsupported(
            function_name,
            "tier-0 `call` arguments cannot be function, extern, or inline-asm symbols",
        )),
    }
}

fn emit_mov_sysv_int_arg_register_from_rax(
    function_name: &str,
    out: &mut Vec<u8>,
    arg_index: usize,
) -> Result<(), CodegenError> {
    reserve(out, 3)?;
    match arg_index {
        0 => out.extend_from_slice(&[0x48, 0x89, 0xC7]),
        1 => out.extend_from_slice(&[0x48, 0x89, 0xC6]),
        2 => out.extend_from_slice(&[0x48, 0x89, 0xC2]),
        3 => out.extend_from_slice(&[0x48, 0x89, 0xC1]),
        4 => out.extend_from_slice(&[0x49, 0x89, 0xC0]),
        5 => out.extend_from_slice(&[0x49, 0x89, 0xC1]),
        _ => {
            return Err(CodegenError::unsupported(
                function_name,
                format!(
                    "tier-0 SysV `call` lowering supports at most 6 integer/pointer arguments (arg index {})",
                    arg_index
                ),
            ));
        }
    }
    Ok(())
}

fn emit_tier0_sysv64_call_with_symbol_args(
    function_name: &str,
    graph: &SymbolGraph,
    out: &mut Vec<u8>,
    relocations: &mut Vec<Relocation>,
    callee_id: SymbolId,
    arg_operands: &[Operand],
) -> Result<(), CodegenError> {
    let mut arg_tys: Vec<Type> = Vec::with_capacity(arg_operands.len());
    for op in arg_operands {
        arg_tys.push(resolve_call_arg_operand_ty(graph, function_name, op)?);
    }

    let mut next_int_reg: usize = 0;
    let mut next_sse_reg: usize = 0;
    let mut int_stack_indices: Vec<usize> = Vec::new();

    for (i, ty) in arg_tys.iter().enumerate() {
        let op = &arg_operands[i];
        if matches!(*ty, Type::I32 | Type::I64 | Type::RawPtr | Type::CapPtr) {
            if next_int_reg < 6 {
                load_call_argument_into_rax(graph, function_name, op, *ty, out, relocations)?;
                emit_mov_sysv_int_arg_register_from_rax(function_name, out, next_int_reg)?;
                next_int_reg += 1;
            } else {
                int_stack_indices.push(i);
            }
        } else if matches!(*ty, Type::F32 | Type::F64) {
            if next_sse_reg >= 8 {
                return Err(CodegenError::unsupported(
                    function_name,
                    "tier-0 SysV `call` lowering supports at most 8 SSE-class arguments",
                ));
            }
            load_call_argument_into_rax(graph, function_name, op, *ty, out, relocations)?;
            match *ty {
                Type::F32 => emit_movd_xmmn_eax(out, next_sse_reg as u8)?,
                Type::F64 => emit_movq_xmmn_rax(out, next_sse_reg as u8)?,
                _ => unreachable!(),
            }
            next_sse_reg += 1;
        } else {
            return Err(CodegenError::unsupported(
                function_name,
                format!(
                    "tier-0 `call` argument lowering does not support argument type {:?}",
                    ty
                ),
            ));
        }
    }

    let stack_cnt = int_stack_indices.len();
    let mut stack_pad = 0u32;
    if stack_cnt > 0 {
        if stack_cnt % 2 == 1 {
            emit_sub_rsp_imm32(out, 8)?;
            stack_pad = 8;
        }
        for &idx in int_stack_indices.iter().rev() {
            load_call_argument_into_rax(
                graph,
                function_name,
                &arg_operands[idx],
                arg_tys[idx],
                out,
                relocations,
            )?;
            emit_push_rax(out)?;
        }
    }

    let callee_name = resolve_function_symbol_name(graph, function_name, callee_id)?;
    emit_mov_rax_imm64_reloc_placeholder(out, relocations, callee_name)?;
    emit_call_rax(out)?;

    if stack_cnt > 0 {
        emit_add_rsp_imm32(out, 8 * stack_cnt as u32 + stack_pad)?;
    }
    Ok(())
}

fn lower_ptr_arith_then_ret(
    function_name: &str,
    graph: &SymbolGraph,
    out: &mut Vec<u8>,
    relocations: &mut Vec<Relocation>,
    inst: &Instruction,
    ret: &Instruction,
    config: &LoweringConfig,
) -> Result<(), CodegenError> {
    lower_ptr_math_to_rcx(
        function_name,
        graph,
        out,
        relocations,
        inst,
        Some(ValueId(0)),
    )?;
    if ret.opcode != Opcode::Ret
        || ret.operands.len() != 1
        || !matches!(ret.operands[0], Operand::Value(ValueId(0)))
    {
        return Err(CodegenError::unsupported(
            function_name,
            "tier-0 ptr arithmetic + ret pattern requires `ret ValueId(0)`",
        ));
    }
    emit_mov_rax_rcx(out)?;
    emit_ret_maybe_mb_phi(out, config)?;
    Ok(())
}

fn lower_call_then_ret(
    function_name: &str,
    graph: &SymbolGraph,
    out: &mut Vec<u8>,
    relocations: &mut Vec<Relocation>,
    call: &Instruction,
    ret: &Instruction,
    config: &LoweringConfig,
) -> Result<(), CodegenError> {
    if call.opcode != Opcode::Call {
        return Err(CodegenError::unsupported(
            function_name,
            format!(
                "tier-0 two-instruction lowering expected first opcode `Call`, got {:?}",
                call.opcode
            ),
        ));
    }
    if call.ty != Type::I64 {
        return Err(CodegenError::unsupported(
            function_name,
            "tier-0 `call` lowering requires `i64` result type",
        ));
    }
    if call.result != Some(ValueId(0)) {
        return Err(CodegenError::unsupported(
            function_name,
            "tier-0 `call` lowering requires result `ValueId(0)`",
        ));
    }
    if call.operands.is_empty() {
        return Err(CodegenError::unsupported(
            function_name,
            "malformed `call` arity",
        ));
    }
    let Operand::Symbol(callee_id) = call.operands[0] else {
        return Err(CodegenError::unsupported(
            function_name,
            "tier-0 `call` lowering requires symbol callee operand",
        ));
    };

    emit_tier0_sysv64_call_with_symbol_args(
        function_name,
        graph,
        out,
        relocations,
        callee_id,
        &call.operands[1..],
    )?;

    if ret.opcode != Opcode::Ret {
        return Err(CodegenError::unsupported(
            function_name,
            format!(
                "tier-0 two-instruction lowering expected `ret`, got {:?}",
                ret.opcode
            ),
        ));
    }
    if ret.operands.len() != 1 {
        return Err(CodegenError::unsupported(
            function_name,
            "malformed `ret` arity",
        ));
    }
    if !matches!(ret.operands[0], Operand::Value(ValueId(0))) {
        return Err(CodegenError::unsupported(
            function_name,
            "tier-0 `call`+`ret` lowering requires `ret` of `ValueId(0)`",
        ));
    }
    emit_ret_maybe_mb_phi(out, config)?;
    Ok(())
}

fn lower_cap_conv_then_ret(
    function_name: &str,
    graph: &SymbolGraph,
    out: &mut Vec<u8>,
    relocations: &mut Vec<Relocation>,
    conv: &Instruction,
    ret: &Instruction,
    config: &LoweringConfig,
) -> Result<(), CodegenError> {
    emit_pointer_conversion_from_symbol(
        function_name,
        graph,
        out,
        relocations,
        conv,
        ValueId(0),
        "tier-0 pointer conversion lowering",
    )?;
    require_ret_value(
        function_name,
        ret,
        ValueId(0),
        "tier-0 pointer conversion lowering",
    )?;
    emit_ret_maybe_mb_phi(out, config)?;
    Ok(())
}

fn lower_call_then_cap_conv_then_ret(
    function_name: &str,
    graph: &SymbolGraph,
    out: &mut Vec<u8>,
    relocations: &mut Vec<Relocation>,
    call: &Instruction,
    conv: &Instruction,
    ret: &Instruction,
    config: &LoweringConfig,
) -> Result<(), CodegenError> {
    if call.opcode != Opcode::Call {
        return Err(CodegenError::unsupported(
            function_name,
            "tier-0 call+pointer-conversion pattern must start with `call`",
        ));
    }
    if !matches!(call.ty, Type::RawPtr | Type::CapPtr) {
        return Err(CodegenError::unsupported(
            function_name,
            "tier-0 call+pointer-conversion pattern requires pointer-typed call result",
        ));
    }
    if call.result != Some(ValueId(0)) {
        return Err(CodegenError::unsupported(
            function_name,
            "tier-0 call+pointer-conversion pattern requires call result `ValueId(0)`",
        ));
    }
    let Operand::Symbol(callee_id) = call.operands[0] else {
        return Err(CodegenError::unsupported(
            function_name,
            "tier-0 call+pointer-conversion pattern requires symbol callee operand",
        ));
    };
    emit_tier0_sysv64_call_with_symbol_args(
        function_name,
        graph,
        out,
        relocations,
        callee_id,
        &call.operands[1..],
    )?;

    emit_pointer_conversion_from_value0(
        function_name,
        out,
        conv,
        call.ty,
        ValueId(1),
        "tier-0 call+pointer-conversion pattern",
    )?;
    require_ret_value(
        function_name,
        ret,
        ValueId(1),
        "tier-0 call+pointer-conversion pattern",
    )?;
    emit_ret_maybe_mb_phi(out, config)?;
    Ok(())
}

fn lower_load_then_ret(
    function_name: &str,
    graph: &SymbolGraph,
    out: &mut Vec<u8>,
    relocations: &mut Vec<Relocation>,
    load: &Instruction,
    ret: &Instruction,
    config: &LoweringConfig,
) -> Result<(), CodegenError> {
    if load.opcode != Opcode::Load {
        return Err(CodegenError::unsupported(
            function_name,
            format!(
                "tier-0 two-instruction lowering expected first opcode `Load`, got {:?}",
                load.opcode
            ),
        ));
    }
    if !is_supported_scalar_mem_type(load.ty) {
        return Err(CodegenError::unsupported(
            function_name,
            "tier-0 `load` lowering requires scalar type i32/i64/f32/f64",
        ));
    }
    if load.result != Some(ValueId(0)) {
        return Err(CodegenError::unsupported(
            function_name,
            "tier-0 `load` lowering requires result `ValueId(0)`",
        ));
    }
    let seq_cst = validate_scalar_mem_metadata(function_name, "load", load)?;
    if load.operands.len() != 1 {
        return Err(CodegenError::unsupported(
            function_name,
            "tier-0 `load` lowering requires exactly one pointer operand",
        ));
    }
    load_pointer_operand_into_rcx(
        function_name,
        graph,
        &load.operands[0],
        out,
        relocations,
        None,
    )?;
    if seq_cst {
        emit_mfence(out)?;
    }
    emit_load_scalar_from_ptr_rcx(out, load.ty)?;
    if seq_cst {
        emit_mfence(out)?;
    }

    if ret.opcode != Opcode::Ret {
        return Err(CodegenError::unsupported(
            function_name,
            format!(
                "tier-0 two-instruction lowering expected `ret`, got {:?}",
                ret.opcode
            ),
        ));
    }
    if ret.operands.len() != 1 || !matches!(ret.operands[0], Operand::Value(ValueId(0))) {
        return Err(CodegenError::unsupported(
            function_name,
            "tier-0 `load`+`ret` lowering requires `ret` of `ValueId(0)`",
        ));
    }
    emit_ret_maybe_mb_phi(out, config)?;
    Ok(())
}

fn lower_store_then_ret(
    function_name: &str,
    graph: &SymbolGraph,
    out: &mut Vec<u8>,
    relocations: &mut Vec<Relocation>,
    store: &Instruction,
    ret: &Instruction,
    config: &LoweringConfig,
) -> Result<(), CodegenError> {
    if store.opcode != Opcode::Store {
        return Err(CodegenError::unsupported(
            function_name,
            format!(
                "tier-0 two-instruction lowering expected first opcode `Store`, got {:?}",
                store.opcode
            ),
        ));
    }
    if !matches!(store.ty, Type::Void | Type::Never) {
        return Err(CodegenError::unsupported(
            function_name,
            "tier-0 `store` lowering requires `void|never` result type",
        ));
    }
    if store.result.is_some() {
        return Err(CodegenError::unsupported(
            function_name,
            "tier-0 `store` lowering requires no result value",
        ));
    }
    let seq_cst = validate_scalar_mem_metadata(function_name, "store", store)?;
    if store.operands.len() != 2 {
        return Err(CodegenError::unsupported(
            function_name,
            "tier-0 `store` lowering requires exactly two operands",
        ));
    }
    let ptr_operand = &store.operands[0];
    let value_operand = &store.operands[1];
    load_pointer_operand_into_rcx(function_name, graph, ptr_operand, out, relocations, None)?;
    let value_ty = resolve_store_value_type(graph, function_name, value_operand)?;
    load_store_value_into_rax(
        graph,
        function_name,
        value_operand,
        value_ty,
        out,
        relocations,
    )?;
    if seq_cst {
        emit_mfence(out)?;
    }
    emit_store_scalar_to_ptr_rcx(out, value_ty)?;
    if seq_cst {
        emit_mfence(out)?;
    }

    if ret.opcode != Opcode::Ret {
        return Err(CodegenError::unsupported(
            function_name,
            format!(
                "tier-0 two-instruction lowering expected `ret`, got {:?}",
                ret.opcode
            ),
        ));
    }
    if ret.operands.len() != 1 || ret.operands[0] != *ptr_operand {
        return Err(CodegenError::unsupported(
            function_name,
            "tier-0 `store`+`ret` lowering requires `ret` of the same pointer operand",
        ));
    }
    emit_ret_maybe_mb_phi(out, config)?;
    Ok(())
}

// --- Vector (128-bit XMM0) tier-0 lowering ---------------------------------

fn tier0_vector_128_desc(function_name: &str, ty: Type) -> Result<VectorDesc, CodegenError> {
    let Type::Vector(desc) = ty else {
        return Err(CodegenError::unsupported(
            function_name,
            format!("tier-0 vector lowering expected vector type, got {:?}", ty),
        ));
    };
    let bytes = vector_byte_len(desc);
    if bytes != 16 {
        return Err(CodegenError::unsupported(
            function_name,
            format!(
                "tier-0 vector lowering currently supports only 16-byte (128-bit) vectors, got {} bytes ({:?})",
                bytes, desc
            ),
        ));
    }
    Ok(desc)
}

fn vector_byte_len(desc: VectorDesc) -> usize {
    let lane = match desc.elem {
        VectorElem::I32 | VectorElem::F32 => 4,
        VectorElem::I64 | VectorElem::F64 => 8,
    };
    lane * desc.lanes as usize
}

fn require_ret_vector_xmm0(
    function_name: &str,
    ret: &Instruction,
    expected: ValueId,
    context: &str,
) -> Result<(), CodegenError> {
    if ret.opcode != Opcode::Ret || ret.operands.len() != 1 {
        return Err(CodegenError::unsupported(
            function_name,
            format!("{context} requires `ret` with one operand"),
        ));
    }
    if !matches!(ret.operands[0], Operand::Value(v) if v == expected) {
        return Err(CodegenError::unsupported(
            function_name,
            format!(
                "{context} requires `ret {:?}` (vector result lives in XMM0)",
                expected
            ),
        ));
    }
    Ok(())
}

fn lower_vload_then_ret(
    function_name: &str,
    graph: &SymbolGraph,
    out: &mut Vec<u8>,
    relocations: &mut Vec<Relocation>,
    vload: &Instruction,
    ret: &Instruction,
    config: &LoweringConfig,
) -> Result<(), CodegenError> {
    if vload.opcode != Opcode::VLoad {
        return Err(CodegenError::unsupported(
            function_name,
            format!("tier-0 expected `VLoad`, got {:?}", vload.opcode),
        ));
    }
    let desc = tier0_vector_128_desc(function_name, vload.ty)?;
    if vload.result != Some(ValueId(0)) || vload.operands.len() != 1 {
        return Err(CodegenError::unsupported(
            function_name,
            "tier-0 `vload` lowering requires `ValueId(0)` result and one pointer operand",
        ));
    }
    let seq_cst = validate_scalar_mem_metadata(function_name, "vload", vload)?;
    load_pointer_operand_into_rcx(
        function_name,
        graph,
        &vload.operands[0],
        out,
        relocations,
        None,
    )?;
    if seq_cst {
        emit_mfence(out)?;
    }
    emit_vload_into_xmm0(function_name, out, desc, config)?;
    if seq_cst {
        emit_mfence(out)?;
    }
    require_ret_vector_xmm0(function_name, ret, ValueId(0), "tier-0 vload+ret")?;
    emit_ret_maybe_mb_phi(out, config)?;
    Ok(())
}

fn lower_vbroadcast_then_ret(
    function_name: &str,
    graph: &SymbolGraph,
    out: &mut Vec<u8>,
    relocations: &mut Vec<Relocation>,
    vb: &Instruction,
    ret: &Instruction,
    config: &LoweringConfig,
) -> Result<(), CodegenError> {
    if vb.opcode != Opcode::VBroadcast {
        return Err(CodegenError::unsupported(
            function_name,
            format!("tier-0 expected `VBroadcast`, got {:?}", vb.opcode),
        ));
    }
    let desc = tier0_vector_128_desc(function_name, vb.ty)?;
    if vb.result != Some(ValueId(0)) || vb.operands.len() != 1 {
        return Err(CodegenError::unsupported(
            function_name,
            "tier-0 `vbroadcast` lowering requires `ValueId(0)` result and one scalar operand",
        ));
    }
    let Operand::Symbol(sym) = &vb.operands[0] else {
        return Err(CodegenError::unsupported(
            function_name,
            "tier-0 `vbroadcast` lowering requires a constant symbol operand",
        ));
    };
    let lane_ty = desc.lane_type();
    load_scalar_constant_for_vector_broadcast(
        graph,
        function_name,
        sym,
        lane_ty,
        out,
        relocations,
    )?;
    emit_vbroadcast_splat_current_rax_eax_into_xmm0(out, desc, config)?;
    require_ret_vector_xmm0(function_name, ret, ValueId(0), "tier-0 vbroadcast+ret")?;
    emit_ret_maybe_mb_phi(out, config)?;
    Ok(())
}

fn load_scalar_constant_for_vector_broadcast(
    graph: &SymbolGraph,
    function_name: &str,
    sym: &SymbolId,
    lane_ty: Type,
    out: &mut Vec<u8>,
    relocations: &mut Vec<Relocation>,
) -> Result<(), CodegenError> {
    load_store_value_into_rax(
        graph,
        function_name,
        &Operand::Symbol(*sym),
        lane_ty,
        out,
        relocations,
    )?;
    match lane_ty {
        Type::I32 | Type::F32 | Type::I64 | Type::F64 => Ok(()),
        _ => Err(CodegenError::unsupported(
            function_name,
            format!("tier-0 vbroadcast unsupported lane type {:?}", lane_ty),
        )),
    }
}

fn lower_vbroadcast_then_vstore_then_ret(
    function_name: &str,
    graph: &SymbolGraph,
    out: &mut Vec<u8>,
    relocations: &mut Vec<Relocation>,
    vb: &Instruction,
    vstore: &Instruction,
    ret: &Instruction,
    config: &LoweringConfig,
) -> Result<(), CodegenError> {
    if vb.opcode != Opcode::VBroadcast || vstore.opcode != Opcode::VStore {
        return Err(CodegenError::unsupported(
            function_name,
            "tier-0 `vbroadcast+vstore+ret` expects `VBroadcast` then `VStore`",
        ));
    }
    let vdesc = tier0_vector_128_desc(function_name, vb.ty)?;
    if vb.ty != vstore.ty {
        return Err(CodegenError::unsupported(
            function_name,
            "tier-0 `vbroadcast+vstore` requires matching vector types",
        ));
    }
    if vb.result != Some(ValueId(0))
        || vb.operands.len() != 1
        || vstore.result.is_some()
        || vstore.operands.len() != 2
    {
        return Err(CodegenError::unsupported(
            function_name,
            "tier-0 `vbroadcast+vstore` requires vbroadcast->`ValueId(0)` and vstore(ptr, ValueId(0))",
        ));
    }
    if !matches!(vstore.operands[1], Operand::Value(ValueId(0))) {
        return Err(CodegenError::unsupported(
            function_name,
            "tier-0 `vbroadcast+vstore` requires vstore value operand `ValueId(0)`",
        ));
    }
    let ptr_operand = &vstore.operands[0];
    let Operand::Symbol(sym) = &vb.operands[0] else {
        return Err(CodegenError::unsupported(
            function_name,
            "tier-0 `vbroadcast` requires constant symbol operand",
        ));
    };
    let lane_ty = vdesc.lane_type();
    load_scalar_constant_for_vector_broadcast(
        graph,
        function_name,
        sym,
        lane_ty,
        out,
        relocations,
    )?;
    emit_vbroadcast_splat_current_rax_eax_into_xmm0(out, vdesc, config)?;

    let seq_cst = validate_scalar_mem_metadata(function_name, "vstore", vstore)?;
    load_pointer_operand_into_rcx(function_name, graph, ptr_operand, out, relocations, None)?;
    if seq_cst {
        emit_mfence(out)?;
    }
    emit_vstore_from_xmm0(function_name, out, vdesc, config)?;
    if seq_cst {
        emit_mfence(out)?;
    }

    if ret.opcode != Opcode::Ret || ret.operands.len() != 1 || ret.operands[0] != *ptr_operand {
        return Err(CodegenError::unsupported(
            function_name,
            "tier-0 `vbroadcast+vstore+ret` requires `ret` of the same pointer operand as `vstore`",
        ));
    }
    emit_ret_maybe_mb_phi(out, config)?;
    Ok(())
}

fn lower_vload_then_vstore_then_ret(
    function_name: &str,
    graph: &SymbolGraph,
    out: &mut Vec<u8>,
    relocations: &mut Vec<Relocation>,
    vload: &Instruction,
    vstore: &Instruction,
    ret: &Instruction,
    config: &LoweringConfig,
) -> Result<(), CodegenError> {
    if vload.opcode != Opcode::VLoad || vstore.opcode != Opcode::VStore {
        return Err(CodegenError::unsupported(
            function_name,
            "tier-0 `vload+vstore+ret` expects `VLoad` then `VStore`",
        ));
    }
    let vdesc = tier0_vector_128_desc(function_name, vload.ty)?;
    if vload.ty != vstore.ty {
        return Err(CodegenError::unsupported(
            function_name,
            "tier-0 `vload+vstore` requires matching vector types",
        ));
    }
    if vload.result != Some(ValueId(0))
        || vload.operands.len() != 1
        || vstore.result.is_some()
        || vstore.operands.len() != 2
    {
        return Err(CodegenError::unsupported(
            function_name,
            "tier-0 `vload+vstore` requires vload->`ValueId(0)` and vstore(ptr, ValueId(0))",
        ));
    }
    if !matches!(vstore.operands[1], Operand::Value(ValueId(0))) {
        return Err(CodegenError::unsupported(
            function_name,
            "tier-0 `vload+vstore` requires vstore value operand `ValueId(0)`",
        ));
    }
    let ptr_operand = &vstore.operands[0];
    let seq_ld = validate_scalar_mem_metadata(function_name, "vload", vload)?;
    load_pointer_operand_into_rcx(
        function_name,
        graph,
        &vload.operands[0],
        out,
        relocations,
        None,
    )?;
    if seq_ld {
        emit_mfence(out)?;
    }
    emit_vload_into_xmm0(function_name, out, vdesc, config)?;
    if seq_ld {
        emit_mfence(out)?;
    }

    let seq_st = validate_scalar_mem_metadata(function_name, "vstore", vstore)?;
    load_pointer_operand_into_rcx(function_name, graph, ptr_operand, out, relocations, None)?;
    if seq_st {
        emit_mfence(out)?;
    }
    emit_vstore_from_xmm0(function_name, out, vdesc, config)?;
    if seq_st {
        emit_mfence(out)?;
    }

    if ret.opcode != Opcode::Ret || ret.operands.len() != 1 || ret.operands[0] != *ptr_operand {
        return Err(CodegenError::unsupported(
            function_name,
            "tier-0 `vload+vstore+ret` requires `ret` of the same pointer operand as `vstore`",
        ));
    }
    emit_ret_maybe_mb_phi(out, config)?;
    Ok(())
}

fn lower_vbroadcast_vbroadcast_vector_binop_then_ret(
    function_name: &str,
    graph: &SymbolGraph,
    out: &mut Vec<u8>,
    relocations: &mut Vec<Relocation>,
    vb0: &Instruction,
    vb1: &Instruction,
    vbin: &Instruction,
    ret: &Instruction,
    config: &LoweringConfig,
    binop: Opcode,
) -> Result<(), CodegenError> {
    let vdesc = tier0_vector_128_desc(function_name, vb0.ty)?;
    if vb0.ty != vb1.ty || vb1.ty != vbin.ty {
        return Err(CodegenError::unsupported(
            function_name,
            "tier-0 vector binop lowering requires identical vector types",
        ));
    }
    if vb0.opcode != Opcode::VBroadcast
        || vb1.opcode != Opcode::VBroadcast
        || vb0.result != Some(ValueId(0))
        || vb1.result != Some(ValueId(1))
        || vb0.operands.len() != 1
        || vb1.operands.len() != 1
    {
        return Err(CodegenError::unsupported(
            function_name,
            "tier-0 vector binop lowering expects first two ops as `VBroadcast` -> ValueId(0) and ValueId(1)",
        ));
    }
    if vbin.result != Some(ValueId(2))
        || vbin.operands.len() != 2
        || vbin.operands[0] != Operand::Value(ValueId(0))
        || vbin.operands[1] != Operand::Value(ValueId(1))
    {
        return Err(CodegenError::unsupported(
            function_name,
            "tier-0 vector binop lowering expects third op to combine `ValueId(0)` and `ValueId(1)` into `ValueId(2)`",
        ));
    }
    if vbin.opcode != binop {
        return Err(CodegenError::unsupported(
            function_name,
            format!(
                "tier-0 vector binop lowering opcode mismatch: expected {:?}",
                binop
            ),
        ));
    }

    let Operand::Symbol(sym0) = &vb0.operands[0] else {
        return Err(CodegenError::unsupported(
            function_name,
            "tier-0 vbroadcast requires constant symbol operand",
        ));
    };
    let Operand::Symbol(sym1) = &vb1.operands[0] else {
        return Err(CodegenError::unsupported(
            function_name,
            "tier-0 vbroadcast requires constant symbol operand",
        ));
    };
    let lane_ty = vdesc.lane_type();
    load_scalar_constant_for_vector_broadcast(
        graph,
        function_name,
        sym0,
        lane_ty,
        out,
        relocations,
    )?;
    emit_vbroadcast_splat_current_rax_eax_into_xmm0(out, vdesc, config)?;
    load_scalar_constant_for_vector_broadcast(
        graph,
        function_name,
        sym1,
        lane_ty,
        out,
        relocations,
    )?;
    emit_vbroadcast_splat_current_rax_eax_into_xmm1(out, vdesc, config)?;

    let force_scalar_int_mul =
        matches!(binop, Opcode::VMul) && matches!(vdesc.elem, VectorElem::I32 | VectorElem::I64);
    if config.prefer_vector_simd_native && !force_scalar_int_mul {
        emit_vector_binop_native_xmm0_xmm1(function_name, out, vdesc, binop)?;
    } else {
        emit_vector_binop_scalar_fallback(function_name, out, vdesc, binop)?;
    }

    require_ret_vector_xmm0(function_name, ret, ValueId(2), "tier-0 vector binop+ret")?;
    emit_ret_maybe_mb_phi(out, config)?;
    Ok(())
}

fn lower_vload_vload_vector_binop_then_ret(
    function_name: &str,
    graph: &SymbolGraph,
    out: &mut Vec<u8>,
    relocations: &mut Vec<Relocation>,
    vl0: &Instruction,
    vl1: &Instruction,
    vbin: &Instruction,
    ret: &Instruction,
    config: &LoweringConfig,
    binop: Opcode,
) -> Result<(), CodegenError> {
    if !config.prefer_vector_simd_native {
        return Err(CodegenError::unsupported(
            function_name,
            "tier-0 `vload+vload` vector binop lowering currently requires native SIMD (`prefer_vector_simd_native`)",
        ));
    }
    let vdesc = tier0_vector_128_desc(function_name, vl0.ty)?;
    if vl0.ty != vl1.ty || vl1.ty != vbin.ty {
        return Err(CodegenError::unsupported(
            function_name,
            "tier-0 vector binop lowering requires identical vector types",
        ));
    }
    if vl0.opcode != Opcode::VLoad
        || vl1.opcode != Opcode::VLoad
        || vl0.result != Some(ValueId(0))
        || vl1.result != Some(ValueId(1))
        || vl0.operands.len() != 1
        || vl1.operands.len() != 1
    {
        return Err(CodegenError::unsupported(
            function_name,
            "tier-0 `vload+vload` binop lowering expects two `VLoad` ops -> `ValueId(0)` and `ValueId(1)`",
        ));
    }
    if vbin.result != Some(ValueId(2))
        || vbin.operands.len() != 2
        || vbin.operands[0] != Operand::Value(ValueId(0))
        || vbin.operands[1] != Operand::Value(ValueId(1))
        || vbin.opcode != binop
    {
        return Err(CodegenError::unsupported(
            function_name,
            "tier-0 `vload+vload` binop lowering expects `VAdd|VSub|VMul` combining `ValueId(0)` and `ValueId(1)` into `ValueId(2)`",
        ));
    }

    let force_scalar_int_mul =
        matches!(binop, Opcode::VMul) && matches!(vdesc.elem, VectorElem::I32 | VectorElem::I64);
    if force_scalar_int_mul {
        return Err(CodegenError::unsupported(
            function_name,
            "tier-0 `vload+vload` lowering does not support scalar fallback for `i32`/`i64` `vmul` (use `vbroadcast` operands or `VBroadcast+VLoad` instead)",
        ));
    }

    let seq0 = validate_scalar_mem_metadata(function_name, "vload", vl0)?;
    load_pointer_operand_into_rcx(
        function_name,
        graph,
        &vl0.operands[0],
        out,
        relocations,
        None,
    )?;
    if seq0 {
        emit_mfence(out)?;
    }
    emit_vload_into_xmm0(function_name, out, vdesc, config)?;
    if seq0 {
        emit_mfence(out)?;
    }

    let seq1 = validate_scalar_mem_metadata(function_name, "vload", vl1)?;
    load_pointer_operand_into_rcx(
        function_name,
        graph,
        &vl1.operands[0],
        out,
        relocations,
        None,
    )?;
    if seq1 {
        emit_mfence(out)?;
    }
    emit_movups_xmm1_mem_rcx(out)?;
    if seq1 {
        emit_mfence(out)?;
    }

    emit_vector_binop_native_xmm0_xmm1(function_name, out, vdesc, binop)?;

    require_ret_vector_xmm0(
        function_name,
        ret,
        ValueId(2),
        "tier-0 vload+vload vector binop+ret",
    )?;
    emit_ret_maybe_mb_phi(out, config)?;
    Ok(())
}

fn lower_vbroadcast_vload_vector_binop_then_ret(
    function_name: &str,
    graph: &SymbolGraph,
    out: &mut Vec<u8>,
    relocations: &mut Vec<Relocation>,
    vb: &Instruction,
    vl: &Instruction,
    vbin: &Instruction,
    ret: &Instruction,
    config: &LoweringConfig,
    binop: Opcode,
) -> Result<(), CodegenError> {
    if !config.prefer_vector_simd_native {
        return Err(CodegenError::unsupported(
            function_name,
            "tier-0 `vbroadcast+vload` vector binop lowering currently requires native SIMD (`prefer_vector_simd_native`)",
        ));
    }
    let vdesc = tier0_vector_128_desc(function_name, vb.ty)?;
    if vb.ty != vl.ty || vl.ty != vbin.ty {
        return Err(CodegenError::unsupported(
            function_name,
            "tier-0 vector binop lowering requires identical vector types",
        ));
    }
    if vb.opcode != Opcode::VBroadcast
        || vl.opcode != Opcode::VLoad
        || vb.result != Some(ValueId(0))
        || vl.result != Some(ValueId(1))
        || vb.operands.len() != 1
        || vl.operands.len() != 1
    {
        return Err(CodegenError::unsupported(
            function_name,
            "tier-0 `vbroadcast+vload` binop lowering expects `VBroadcast`->`ValueId(0)` then `VLoad`->`ValueId(1)`",
        ));
    }
    if vbin.result != Some(ValueId(2))
        || vbin.operands.len() != 2
        || vbin.operands[0] != Operand::Value(ValueId(0))
        || vbin.operands[1] != Operand::Value(ValueId(1))
        || vbin.opcode != binop
    {
        return Err(CodegenError::unsupported(
            function_name,
            "tier-0 `vbroadcast+vload` binop lowering expects third op to combine `ValueId(0)` and `ValueId(1)` into `ValueId(2)`",
        ));
    }

    let Operand::Symbol(sym0) = &vb.operands[0] else {
        return Err(CodegenError::unsupported(
            function_name,
            "tier-0 vbroadcast requires constant symbol operand",
        ));
    };
    let lane_ty = vdesc.lane_type();
    load_scalar_constant_for_vector_broadcast(
        graph,
        function_name,
        sym0,
        lane_ty,
        out,
        relocations,
    )?;
    emit_vbroadcast_splat_current_rax_eax_into_xmm0(out, vdesc, config)?;

    let seq1 = validate_scalar_mem_metadata(function_name, "vload", vl)?;
    load_pointer_operand_into_rcx(
        function_name,
        graph,
        &vl.operands[0],
        out,
        relocations,
        None,
    )?;
    if seq1 {
        emit_mfence(out)?;
    }
    emit_movups_xmm1_mem_rcx(out)?;
    if seq1 {
        emit_mfence(out)?;
    }

    let force_scalar_int_mul =
        matches!(binop, Opcode::VMul) && matches!(vdesc.elem, VectorElem::I32 | VectorElem::I64);
    if !force_scalar_int_mul {
        emit_vector_binop_native_xmm0_xmm1(function_name, out, vdesc, binop)?;
    } else {
        emit_vector_binop_scalar_fallback(function_name, out, vdesc, binop)?;
    }

    require_ret_vector_xmm0(
        function_name,
        ret,
        ValueId(2),
        "tier-0 vbroadcast+vload vector binop+ret",
    )?;
    emit_ret_maybe_mb_phi(out, config)?;
    Ok(())
}

fn lower_vload_vbroadcast_vector_binop_then_ret(
    function_name: &str,
    graph: &SymbolGraph,
    out: &mut Vec<u8>,
    relocations: &mut Vec<Relocation>,
    vl: &Instruction,
    vb: &Instruction,
    vbin: &Instruction,
    ret: &Instruction,
    config: &LoweringConfig,
    binop: Opcode,
) -> Result<(), CodegenError> {
    if !config.prefer_vector_simd_native {
        return Err(CodegenError::unsupported(
            function_name,
            "tier-0 `vload+vbroadcast` vector binop lowering currently requires native SIMD (`prefer_vector_simd_native`)",
        ));
    }
    let vdesc = tier0_vector_128_desc(function_name, vl.ty)?;
    if vl.ty != vb.ty || vb.ty != vbin.ty {
        return Err(CodegenError::unsupported(
            function_name,
            "tier-0 vector binop lowering requires identical vector types",
        ));
    }
    if vl.opcode != Opcode::VLoad
        || vb.opcode != Opcode::VBroadcast
        || vl.result != Some(ValueId(0))
        || vb.result != Some(ValueId(1))
        || vl.operands.len() != 1
        || vb.operands.len() != 1
    {
        return Err(CodegenError::unsupported(
            function_name,
            "tier-0 `vload+vbroadcast` binop lowering expects `VLoad`->`ValueId(0)` then `VBroadcast`->`ValueId(1)`",
        ));
    }
    if vbin.result != Some(ValueId(2))
        || vbin.operands.len() != 2
        || vbin.operands[0] != Operand::Value(ValueId(0))
        || vbin.operands[1] != Operand::Value(ValueId(1))
        || vbin.opcode != binop
    {
        return Err(CodegenError::unsupported(
            function_name,
            "tier-0 `vload+vbroadcast` binop lowering expects third op to combine `ValueId(0)` and `ValueId(1)` into `ValueId(2)`",
        ));
    }

    let seq0 = validate_scalar_mem_metadata(function_name, "vload", vl)?;
    load_pointer_operand_into_rcx(
        function_name,
        graph,
        &vl.operands[0],
        out,
        relocations,
        None,
    )?;
    if seq0 {
        emit_mfence(out)?;
    }
    emit_movups_xmm0_mem_rcx(out)?;
    if seq0 {
        emit_mfence(out)?;
    }
    emit_sub_rsp_imm32(out, 16)?;
    emit_movdqu_mem_rsp0_xmm0(out)?;

    let Operand::Symbol(sym1) = &vb.operands[0] else {
        return Err(CodegenError::unsupported(
            function_name,
            "tier-0 vbroadcast requires constant symbol operand",
        ));
    };
    let lane_ty = vdesc.lane_type();
    load_scalar_constant_for_vector_broadcast(
        graph,
        function_name,
        sym1,
        lane_ty,
        out,
        relocations,
    )?;
    emit_vbroadcast_splat_current_rax_eax_into_xmm1(out, vdesc, config)?;

    emit_movdqu_xmm0_mem_rsp0(out)?;
    emit_add_rsp_imm32(out, 16)?;

    let force_scalar_int_mul =
        matches!(binop, Opcode::VMul) && matches!(vdesc.elem, VectorElem::I32 | VectorElem::I64);
    if !force_scalar_int_mul {
        emit_vector_binop_native_xmm0_xmm1(function_name, out, vdesc, binop)?;
    } else {
        emit_vector_binop_scalar_fallback(function_name, out, vdesc, binop)?;
    }

    require_ret_vector_xmm0(
        function_name,
        ret,
        ValueId(2),
        "tier-0 vload+vbroadcast vector binop+ret",
    )?;
    emit_ret_maybe_mb_phi(out, config)?;
    Ok(())
}

fn validate_atomic_rmw_metadata(
    function_name: &str,
    inst: &Instruction,
) -> Result<(), CodegenError> {
    if (inst.mem_flags & MEM_FLAG_ATOMIC) == 0 {
        return Err(CodegenError::unsupported(
            function_name,
            "tier-0 atomic RMW lowering requires MEM_FLAG_ATOMIC",
        ));
    }
    Ok(())
}

fn lower_atomic_rmw_then_ret(
    function_name: &str,
    graph: &SymbolGraph,
    out: &mut Vec<u8>,
    relocations: &mut Vec<Relocation>,
    atomic: &Instruction,
    ret: &Instruction,
    config: &LoweringConfig,
) -> Result<(), CodegenError> {
    if !matches!(atomic.opcode, Opcode::AtomicAdd | Opcode::AtomicSub) {
        return Err(CodegenError::unsupported(
            function_name,
            format!(
                "tier-0 atomic lowering got unsupported opcode {:?}",
                atomic.opcode
            ),
        ));
    }
    if !matches!(atomic.ty, Type::I32 | Type::I64) {
        return Err(CodegenError::unsupported(
            function_name,
            "tier-0 atomic RMW lowering supports only i32/i64 result types",
        ));
    }
    if atomic.result != Some(ValueId(0)) || atomic.operands.len() != 2 {
        return Err(CodegenError::unsupported(
            function_name,
            "tier-0 atomic RMW lowering requires result ValueId(0) and arity=2",
        ));
    }
    validate_atomic_rmw_metadata(function_name, atomic)?;

    let ptr_operand = &atomic.operands[0];
    let value_operand = &atomic.operands[1];
    let Operand::Symbol(_) = ptr_operand else {
        return Err(CodegenError::unsupported(
            function_name,
            "tier-0 atomic RMW lowering currently requires symbol pointer operand",
        ));
    };
    let Operand::Symbol(_) = value_operand else {
        return Err(CodegenError::unsupported(
            function_name,
            "tier-0 atomic RMW lowering currently requires symbol value operand",
        ));
    };
    load_pointer_operand_into_rcx(function_name, graph, ptr_operand, out, relocations, None)?;
    let value_ty = resolve_store_value_type(graph, function_name, value_operand)?;
    if value_ty != atomic.ty {
        return Err(CodegenError::unsupported(
            function_name,
            format!(
                "tier-0 atomic RMW lowering requires value type {:?} to match instruction type {:?}",
                value_ty, atomic.ty
            ),
        ));
    }
    load_store_value_into_rax(
        graph,
        function_name,
        value_operand,
        value_ty,
        out,
        relocations,
    )?;

    if config.prefer_atomic_rmw_fallback {
        emit_atomic_rmw_cmpxchg_loop_fallback(
            function_name,
            out,
            atomic.opcode.clone(),
            atomic.ty,
        )?;
    } else {
        if matches!(atomic.opcode, Opcode::AtomicSub) {
            match atomic.ty {
                Type::I32 => emit_neg_eax(out)?,
                Type::I64 => emit_neg_rax(out)?,
                _ => unreachable!(),
            }
        }
        match atomic.ty {
            Type::I32 => emit_lock_xadd_ptr_rcx_eax(out)?,
            Type::I64 => emit_lock_xadd_ptr_rcx_rax(out)?,
            _ => unreachable!(),
        }
    }

    require_ret_value(function_name, ret, ValueId(0), "tier-0 atomic RMW lowering")?;
    emit_ret_maybe_mb_phi(out, config)?;
    Ok(())
}

fn emit_atomic_rmw_cmpxchg_loop_fallback(
    function_name: &str,
    out: &mut Vec<u8>,
    opcode: Opcode,
    ty: Type,
) -> Result<(), CodegenError> {
    match ty {
        Type::I32 => {
            emit_mov_r10d_eax(out)?; // preserve increment/decrement value
            emit_load_scalar_from_ptr_rcx(out, Type::I32)?; // eax = expected old
            let loop_start = out.len();
            emit_mov_edx_eax(out)?; // desired = expected
            match opcode {
                Opcode::AtomicAdd => emit_add_edx_r10d(out)?,
                Opcode::AtomicSub => emit_sub_edx_r10d(out)?,
                _ => {
                    return Err(CodegenError::unsupported(
                        function_name,
                        format!("tier-0 atomic fallback got unsupported opcode {:?}", opcode),
                    ));
                }
            }
            emit_lock_cmpxchg_ptr_rcx_edx(out)?;
            emit_jne_short_back_to(out, loop_start)?;
            Ok(())
        }
        Type::I64 => {
            emit_mov_r10_rax(out)?; // preserve increment/decrement value
            emit_mov_rax_ptr_rcx(out)?; // rax = *ptr
            let loop_start = out.len();
            emit_mov_rdx_rax(out)?; // desired = expected
            match opcode {
                Opcode::AtomicAdd => emit_add_rdx_r10(out)?,
                Opcode::AtomicSub => emit_sub_rdx_r10(out)?,
                _ => {
                    return Err(CodegenError::unsupported(
                        function_name,
                        format!("tier-0 atomic fallback got unsupported opcode {:?}", opcode),
                    ));
                }
            }
            emit_lock_cmpxchg_ptr_rcx_rdx(out)?;
            emit_jne_short_back_to(out, loop_start)?;
            Ok(())
        }
        _ => Err(CodegenError::unsupported(
            function_name,
            "atomic fallback supports only i32/i64",
        )),
    }
}

fn lower_cmpxchg_then_ret(
    function_name: &str,
    graph: &SymbolGraph,
    out: &mut Vec<u8>,
    relocations: &mut Vec<Relocation>,
    cmpxchg: &Instruction,
    ret: &Instruction,
    config: &LoweringConfig,
) -> Result<(), CodegenError> {
    if cmpxchg.opcode != Opcode::CmpXchg {
        return Err(CodegenError::unsupported(
            function_name,
            format!(
                "tier-0 cmpxchg lowering got unsupported opcode {:?}",
                cmpxchg.opcode
            ),
        ));
    }
    if !matches!(cmpxchg.ty, Type::I32 | Type::I64) {
        return Err(CodegenError::unsupported(
            function_name,
            "tier-0 cmpxchg lowering supports only i32/i64 result types",
        ));
    }
    if cmpxchg.result != Some(ValueId(0)) || cmpxchg.operands.len() != 3 {
        return Err(CodegenError::unsupported(
            function_name,
            "tier-0 cmpxchg lowering requires result ValueId(0) and arity=3",
        ));
    }
    validate_atomic_rmw_metadata(function_name, cmpxchg)?;

    let ptr_operand = &cmpxchg.operands[0];
    let expected_operand = &cmpxchg.operands[1];
    let desired_operand = &cmpxchg.operands[2];
    let Operand::Symbol(_) = ptr_operand else {
        return Err(CodegenError::unsupported(
            function_name,
            "tier-0 cmpxchg lowering currently requires symbol pointer operand",
        ));
    };
    let Operand::Symbol(_) = expected_operand else {
        return Err(CodegenError::unsupported(
            function_name,
            "tier-0 cmpxchg lowering currently requires symbol expected operand",
        ));
    };
    let Operand::Symbol(_) = desired_operand else {
        return Err(CodegenError::unsupported(
            function_name,
            "tier-0 cmpxchg lowering currently requires symbol desired operand",
        ));
    };

    load_pointer_operand_into_rcx(function_name, graph, ptr_operand, out, relocations, None)?;

    let expected_ty = resolve_store_value_type(graph, function_name, expected_operand)?;
    let desired_ty = resolve_store_value_type(graph, function_name, desired_operand)?;
    if expected_ty != cmpxchg.ty || desired_ty != cmpxchg.ty {
        return Err(CodegenError::unsupported(
            function_name,
            format!(
                "tier-0 cmpxchg lowering requires expected/desired types {:?}/{:?} to match instruction type {:?}",
                expected_ty, desired_ty, cmpxchg.ty
            ),
        ));
    }

    load_store_value_into_rax(
        graph,
        function_name,
        desired_operand,
        desired_ty,
        out,
        relocations,
    )?;
    emit_mov_rdx_rax(out)?;
    load_store_value_into_rax(
        graph,
        function_name,
        expected_operand,
        expected_ty,
        out,
        relocations,
    )?;

    match cmpxchg.ty {
        Type::I32 => emit_lock_cmpxchg_ptr_rcx_edx(out)?,
        Type::I64 => emit_lock_cmpxchg_ptr_rcx_rdx(out)?,
        _ => unreachable!(),
    }

    require_ret_value(function_name, ret, ValueId(0), "tier-0 cmpxchg lowering")?;
    emit_ret_maybe_mb_phi(out, config)?;
    Ok(())
}

fn load_cmpxchg_symbol_operand_into_rax(
    function_name: &str,
    graph: &SymbolGraph,
    out: &mut Vec<u8>,
    relocations: &mut Vec<Relocation>,
    operand: &Operand,
    ty: Type,
    context: &str,
) -> Result<(), CodegenError> {
    let Operand::Symbol(_) = operand else {
        return Err(CodegenError::unsupported(
            function_name,
            format!("{context} requires symbol operand"),
        ));
    };
    let operand_ty = resolve_store_value_type(graph, function_name, operand)?;
    if operand_ty != ty {
        return Err(CodegenError::unsupported(
            function_name,
            format!(
                "{context} requires operand type {:?} to match cmpxchg type {:?}",
                operand_ty, ty
            ),
        ));
    }
    load_store_value_into_rax(graph, function_name, operand, operand_ty, out, relocations)
}

fn lower_load_then_cmpxchg_then_ret(
    function_name: &str,
    graph: &SymbolGraph,
    out: &mut Vec<u8>,
    relocations: &mut Vec<Relocation>,
    load: &Instruction,
    cmpxchg: &Instruction,
    ret: &Instruction,
    config: &LoweringConfig,
) -> Result<(), CodegenError> {
    if load.opcode != Opcode::Load {
        return Err(CodegenError::unsupported(
            function_name,
            format!(
                "tier-0 three-instruction lowering expected first opcode `Load`, got {:?}",
                load.opcode
            ),
        ));
    }
    if !matches!(load.ty, Type::I32 | Type::I64) {
        return Err(CodegenError::unsupported(
            function_name,
            "tier-0 `load+cmpxchg` lowering requires load type i32/i64",
        ));
    }
    if load.result != Some(ValueId(0)) {
        return Err(CodegenError::unsupported(
            function_name,
            "tier-0 `load+cmpxchg` lowering requires load result `ValueId(0)`",
        ));
    }
    if load.operands.len() != 1 {
        return Err(CodegenError::unsupported(
            function_name,
            "tier-0 `load+cmpxchg` lowering requires exactly one load pointer operand",
        ));
    }
    let seq_cst = validate_scalar_mem_metadata(function_name, "load", load)?;
    load_pointer_operand_into_rcx(
        function_name,
        graph,
        &load.operands[0],
        out,
        relocations,
        None,
    )?;
    if seq_cst {
        emit_mfence(out)?;
    }
    emit_load_scalar_from_ptr_rcx(out, load.ty)?;
    if seq_cst {
        emit_mfence(out)?;
    }

    if cmpxchg.opcode != Opcode::CmpXchg {
        return Err(CodegenError::unsupported(
            function_name,
            format!(
                "tier-0 three-instruction lowering expected second opcode `CmpXchg`, got {:?}",
                cmpxchg.opcode
            ),
        ));
    }
    if cmpxchg.ty != load.ty {
        return Err(CodegenError::unsupported(
            function_name,
            format!(
                "tier-0 `load+cmpxchg` lowering requires cmpxchg type to match load type ({:?}), got {:?}",
                load.ty, cmpxchg.ty
            ),
        ));
    }
    if cmpxchg.result != Some(ValueId(1)) || cmpxchg.operands.len() != 3 {
        return Err(CodegenError::unsupported(
            function_name,
            "tier-0 `load+cmpxchg` lowering requires `cmpxchg` result `ValueId(1)` and arity=3",
        ));
    }
    validate_atomic_rmw_metadata(function_name, cmpxchg)?;

    if cmpxchg.operands[0] != load.operands[0] {
        return Err(CodegenError::unsupported(
            function_name,
            "tier-0 `load+cmpxchg` lowering requires cmpxchg pointer operand to match prior load pointer operand",
        ));
    }

    let expected_operand = &cmpxchg.operands[1];
    let desired_operand = &cmpxchg.operands[2];
    let expected_is_local = matches!(expected_operand, Operand::Value(ValueId(0)));
    let desired_is_local = matches!(desired_operand, Operand::Value(ValueId(0)));
    if !expected_is_local && !desired_is_local {
        return Err(CodegenError::unsupported(
            function_name,
            "tier-0 `load+cmpxchg` lowering requires at least one local expected/desired operand `ValueId(0)`",
        ));
    }
    if !expected_is_local && !matches!(expected_operand, Operand::Symbol(_)) {
        return Err(CodegenError::unsupported(
            function_name,
            "tier-0 `load+cmpxchg` expected operand must be symbol or `ValueId(0)`",
        ));
    }
    if !desired_is_local && !matches!(desired_operand, Operand::Symbol(_)) {
        return Err(CodegenError::unsupported(
            function_name,
            "tier-0 `load+cmpxchg` desired operand must be symbol or `ValueId(0)`",
        ));
    }

    match (expected_is_local, desired_is_local) {
        (true, true) => {
            emit_mov_rdx_rax(out)?;
        }
        (false, true) => {
            emit_mov_rdx_rax(out)?;
            load_cmpxchg_symbol_operand_into_rax(
                function_name,
                graph,
                out,
                relocations,
                expected_operand,
                cmpxchg.ty,
                "tier-0 `load+cmpxchg` expected operand",
            )?;
        }
        (true, false) => {
            emit_mov_rdx_rax(out)?;
            load_cmpxchg_symbol_operand_into_rax(
                function_name,
                graph,
                out,
                relocations,
                desired_operand,
                cmpxchg.ty,
                "tier-0 `load+cmpxchg` desired operand",
            )?;
            match cmpxchg.ty {
                Type::I32 => emit_xchg_eax_edx(out)?,
                Type::I64 => emit_xchg_rax_rdx(out)?,
                _ => unreachable!(),
            }
        }
        (false, false) => unreachable!(),
    }

    match cmpxchg.ty {
        Type::I32 => emit_lock_cmpxchg_ptr_rcx_edx(out)?,
        Type::I64 => emit_lock_cmpxchg_ptr_rcx_rdx(out)?,
        _ => unreachable!(),
    }

    require_ret_value(
        function_name,
        ret,
        ValueId(1),
        "tier-0 load+cmpxchg lowering",
    )?;
    emit_ret_maybe_mb_phi(out, config)?;
    Ok(())
}

fn lower_call_ptr_then_load_then_ret(
    function_name: &str,
    graph: &SymbolGraph,
    out: &mut Vec<u8>,
    relocations: &mut Vec<Relocation>,
    call: &Instruction,
    load: &Instruction,
    ret: &Instruction,
    config: &LoweringConfig,
) -> Result<(), CodegenError> {
    if call.opcode != Opcode::Call {
        return Err(CodegenError::unsupported(
            function_name,
            "tier-0 call+load pattern must start with `call`",
        ));
    }
    if !matches!(call.ty, Type::RawPtr | Type::CapPtr) {
        return Err(CodegenError::unsupported(
            function_name,
            "tier-0 call+load pattern requires pointer-typed call result",
        ));
    }
    if call.result != Some(ValueId(0)) {
        return Err(CodegenError::unsupported(
            function_name,
            "tier-0 call+load pattern requires call result `ValueId(0)`",
        ));
    }
    if call.operands.len() != 1 {
        return Err(CodegenError::unsupported(
            function_name,
            "tier-0 call+load pattern currently supports zero call arguments",
        ));
    }
    let Operand::Symbol(callee_id) = call.operands[0] else {
        return Err(CodegenError::unsupported(
            function_name,
            "tier-0 call+load pattern requires symbol callee operand",
        ));
    };
    let callee_name = resolve_function_symbol_name(graph, function_name, callee_id)?;
    emit_mov_rax_imm64_reloc_placeholder(out, relocations, callee_name)?;
    emit_call_rax(out)?;
    emit_mov_rcx_rax(out)?;

    if load.opcode != Opcode::Load {
        return Err(CodegenError::unsupported(
            function_name,
            "tier-0 call+load pattern requires second instruction `load`",
        ));
    }
    if !is_supported_scalar_mem_type(load.ty) || load.result != Some(ValueId(1)) {
        return Err(CodegenError::unsupported(
            function_name,
            "tier-0 call+load pattern requires `load (i32/i64/f32/f64) -> ValueId(1)`",
        ));
    }
    let seq_cst = validate_scalar_mem_metadata(function_name, "load", load)?;
    if load.operands.len() != 1 || !matches!(load.operands[0], Operand::Value(ValueId(0))) {
        return Err(CodegenError::unsupported(
            function_name,
            "tier-0 call+load pattern requires load pointer operand `ValueId(0)`",
        ));
    }
    if seq_cst {
        emit_mfence(out)?;
    }
    emit_load_scalar_from_ptr_rcx(out, load.ty)?;
    if seq_cst {
        emit_mfence(out)?;
    }

    if ret.opcode != Opcode::Ret
        || ret.operands.len() != 1
        || !matches!(ret.operands[0], Operand::Value(ValueId(1)))
    {
        return Err(CodegenError::unsupported(
            function_name,
            "tier-0 call+load pattern requires `ret ValueId(1)`",
        ));
    }
    emit_ret_maybe_mb_phi(out, config)?;
    Ok(())
}

fn lower_call_ptr_then_store_then_ret(
    function_name: &str,
    graph: &SymbolGraph,
    out: &mut Vec<u8>,
    relocations: &mut Vec<Relocation>,
    call: &Instruction,
    store: &Instruction,
    ret: &Instruction,
    config: &LoweringConfig,
) -> Result<(), CodegenError> {
    if call.opcode != Opcode::Call {
        return Err(CodegenError::unsupported(
            function_name,
            "tier-0 call+store pattern must start with `call`",
        ));
    }
    if !matches!(call.ty, Type::RawPtr | Type::CapPtr) {
        return Err(CodegenError::unsupported(
            function_name,
            "tier-0 call+store pattern requires pointer-typed call result",
        ));
    }
    if call.result != Some(ValueId(0)) {
        return Err(CodegenError::unsupported(
            function_name,
            "tier-0 call+store pattern requires call result `ValueId(0)`",
        ));
    }
    if call.operands.len() != 1 {
        return Err(CodegenError::unsupported(
            function_name,
            "tier-0 call+store pattern currently supports zero call arguments",
        ));
    }
    let Operand::Symbol(callee_id) = call.operands[0] else {
        return Err(CodegenError::unsupported(
            function_name,
            "tier-0 call+store pattern requires symbol callee operand",
        ));
    };
    let callee_name = resolve_function_symbol_name(graph, function_name, callee_id)?;
    emit_mov_rax_imm64_reloc_placeholder(out, relocations, callee_name)?;
    emit_call_rax(out)?;
    emit_mov_rcx_rax(out)?;

    if store.opcode != Opcode::Store {
        return Err(CodegenError::unsupported(
            function_name,
            "tier-0 call+store pattern requires second instruction `store`",
        ));
    }
    if !matches!(store.ty, Type::Void | Type::Never) || store.result.is_some() {
        return Err(CodegenError::unsupported(
            function_name,
            "tier-0 call+store pattern requires `store` with `void|never` and no result",
        ));
    }
    let seq_cst = validate_scalar_mem_metadata(function_name, "store", store)?;
    if store.operands.len() != 2 || !matches!(store.operands[0], Operand::Value(ValueId(0))) {
        return Err(CodegenError::unsupported(
            function_name,
            "tier-0 call+store pattern requires store pointer operand `ValueId(0)`",
        ));
    }
    let value_operand = &store.operands[1];
    let value_ty = resolve_store_value_type(graph, function_name, value_operand)?;
    load_store_value_into_rax(
        graph,
        function_name,
        value_operand,
        value_ty,
        out,
        relocations,
    )?;
    if seq_cst {
        emit_mfence(out)?;
    }
    emit_store_scalar_to_ptr_rcx(out, value_ty)?;
    if seq_cst {
        emit_mfence(out)?;
    }

    if ret.opcode != Opcode::Ret
        || ret.operands.len() != 1
        || !matches!(ret.operands[0], Operand::Value(ValueId(0)))
    {
        return Err(CodegenError::unsupported(
            function_name,
            "tier-0 call+store pattern requires `ret ValueId(0)`",
        ));
    }
    emit_mov_rax_rcx(out)?;
    emit_ret_maybe_mb_phi(out, config)?;
    Ok(())
}

fn lower_call_then_select_then_ret(
    function_name: &str,
    graph: &SymbolGraph,
    out: &mut Vec<u8>,
    relocations: &mut Vec<Relocation>,
    call: &Instruction,
    select: &Instruction,
    ret: &Instruction,
    config: &LoweringConfig,
) -> Result<(), CodegenError> {
    if call.opcode != Opcode::Call {
        return Err(CodegenError::unsupported(
            function_name,
            "tier-0 call+select pattern must start with `call`",
        ));
    }
    if !matches!(call.ty, Type::I64 | Type::RawPtr | Type::CapPtr) {
        return Err(CodegenError::unsupported(
            function_name,
            "tier-0 call+select pattern requires call result type i64/raw_ptr/cap_ptr",
        ));
    }
    if call.result != Some(ValueId(0)) {
        return Err(CodegenError::unsupported(
            function_name,
            "tier-0 call+select pattern requires call result `ValueId(0)`",
        ));
    }
    if call.operands.len() != 1 {
        return Err(CodegenError::unsupported(
            function_name,
            "tier-0 call+select pattern currently supports zero call arguments",
        ));
    }
    let Operand::Symbol(callee_id) = call.operands[0] else {
        return Err(CodegenError::unsupported(
            function_name,
            "tier-0 call+select pattern requires symbol callee operand",
        ));
    };
    let callee_name = resolve_function_symbol_name(graph, function_name, callee_id)?;
    emit_mov_rax_imm64_reloc_placeholder(out, relocations, callee_name)?;
    emit_call_rax(out)?;

    validate_select_instruction_shape(
        function_name,
        select,
        ValueId(1),
        "tier-0 call+select pattern",
    )?;
    if select.ty != call.ty {
        return Err(CodegenError::unsupported(
            function_name,
            "tier-0 call+select pattern requires select type to match call result type",
        ));
    }
    let cond_sym = select_condition_symbol(function_name, select, "tier-0 call+select pattern")?;
    emit_condition_test_from_symbol(
        function_name,
        graph,
        out,
        cond_sym,
        "tier-0 call+select pattern",
    )?;
    emit_select64_from_value0_or_symbols(
        function_name,
        graph,
        out,
        relocations,
        select.ty,
        &select.operands[1],
        &select.operands[2],
        true,
        "tier-0 call+select pattern",
    )?;

    require_ret_value(function_name, ret, ValueId(1), "tier-0 call+select pattern")?;
    emit_ret_maybe_mb_phi(out, config)?;
    Ok(())
}

#[derive(Debug, Clone)]
enum SelectArm64Source {
    LocalValue0,
    ImmI64(i64),
    RelocSymbol(String),
}

fn validate_select_instruction_shape(
    function_name: &str,
    select: &Instruction,
    expected_result: ValueId,
    context: &str,
) -> Result<(), CodegenError> {
    if select.opcode != Opcode::Select {
        return Err(CodegenError::unsupported(
            function_name,
            format!("{context} expected `Select`, got {:?}", select.opcode),
        ));
    }
    if select.result != Some(expected_result) || select.operands.len() != 3 {
        return Err(CodegenError::unsupported(
            function_name,
            format!(
                "{context} requires result {:?} and arity=3",
                expected_result
            ),
        ));
    }
    if !matches!(
        select.ty,
        Type::I32 | Type::I64 | Type::F32 | Type::F64 | Type::RawPtr | Type::CapPtr
    ) {
        return Err(CodegenError::unsupported(
            function_name,
            format!("{context} does not support result type {:?}", select.ty),
        ));
    }
    Ok(())
}

fn select_condition_symbol(
    function_name: &str,
    select: &Instruction,
    context: &str,
) -> Result<SymbolId, CodegenError> {
    let Operand::Symbol(cond_sym) = &select.operands[0] else {
        return Err(CodegenError::unsupported(
            function_name,
            format!("{context} requires symbol condition operand"),
        ));
    };
    Ok(*cond_sym)
}

fn require_ret_value(
    function_name: &str,
    ret: &Instruction,
    expected: ValueId,
    context: &str,
) -> Result<(), CodegenError> {
    if ret.opcode != Opcode::Ret
        || ret.operands.len() != 1
        || !matches!(ret.operands[0], Operand::Value(value) if value == expected)
    {
        return Err(CodegenError::unsupported(
            function_name,
            format!("{context} requires `ret {:?}`", expected),
        ));
    }
    Ok(())
}

fn emit_condition_test_from_symbol(
    function_name: &str,
    graph: &SymbolGraph,
    out: &mut Vec<u8>,
    cond_sym: SymbolId,
    context: &str,
) -> Result<(), CodegenError> {
    let (cond_ty, cond_bits) = resolve_scalar_constant_bits(graph, function_name, &cond_sym)?;
    match cond_ty {
        Type::I32 => {
            emit_mov_ecx_imm32(out, cond_bits as i32)?;
            emit_test_ecx_ecx(out)?;
            Ok(())
        }
        Type::I64 => {
            emit_mov_rcx_imm64(out, cond_bits as i64)?;
            emit_test_rcx_rcx(out)?;
            Ok(())
        }
        _ => Err(CodegenError::unsupported(
            function_name,
            format!("{context} requires integer condition symbol (i32/i64)"),
        )),
    }
}

fn resolve_select64_arm_source(
    graph: &SymbolGraph,
    function_name: &str,
    operand: &Operand,
    select_ty: Type,
    arm_name: &str,
) -> Result<SelectArm64Source, CodegenError> {
    match operand {
        Operand::Value(ValueId(0)) => Ok(SelectArm64Source::LocalValue0),
        Operand::Symbol(sym) => {
            match select_ty {
                Type::I64 | Type::F64 => Ok(SelectArm64Source::ImmI64(
                    resolve_constant_bits_for_type(graph, function_name, sym, select_ty)? as i64,
                )),
                Type::RawPtr | Type::CapPtr => {
                    let symbol = resolve_pointer_import_symbol_name(graph, function_name, *sym)?;
                    Ok(SelectArm64Source::RelocSymbol(symbol))
                }
                _ => Err(CodegenError::unsupported(
                    function_name,
                    format!(
                        "tier-0 64-bit select {arm_name} operand does not support select type {:?}",
                        select_ty
                    ),
                )),
            }
        }
        _ => Err(CodegenError::unsupported(
            function_name,
            format!("tier-0 64-bit select {arm_name} operand must be symbol or ValueId(0)"),
        )),
    }
}

fn emit_select64_arm_into_rax(
    out: &mut Vec<u8>,
    relocations: &mut Vec<Relocation>,
    arm: &SelectArm64Source,
) -> Result<(), CodegenError> {
    match arm {
        SelectArm64Source::LocalValue0 => Ok(()),
        SelectArm64Source::ImmI64(imm) => emit_mov_rax_imm64(out, *imm),
        SelectArm64Source::RelocSymbol(symbol) => {
            emit_mov_rax_imm64_reloc_placeholder(out, relocations, symbol.clone())
        }
    }
}

fn emit_select64_arm_into_rdx(
    out: &mut Vec<u8>,
    relocations: &mut Vec<Relocation>,
    arm: &SelectArm64Source,
) -> Result<(), CodegenError> {
    match arm {
        SelectArm64Source::LocalValue0 => emit_mov_rdx_rax(out),
        SelectArm64Source::ImmI64(imm) => emit_mov_rdx_imm64(out, *imm),
        SelectArm64Source::RelocSymbol(symbol) => {
            emit_mov_rdx_imm64_reloc_placeholder(out, relocations, symbol.clone())
        }
    }
}

fn emit_select64_from_value0_or_symbols(
    function_name: &str,
    graph: &SymbolGraph,
    out: &mut Vec<u8>,
    relocations: &mut Vec<Relocation>,
    select_ty: Type,
    then_operand: &Operand,
    else_operand: &Operand,
    require_local_value0: bool,
    context: &str,
) -> Result<(), CodegenError> {
    let then_arm =
        resolve_select64_arm_source(graph, function_name, then_operand, select_ty, "then")?;
    let else_arm =
        resolve_select64_arm_source(graph, function_name, else_operand, select_ty, "else")?;

    if require_local_value0
        && !matches!(then_arm, SelectArm64Source::LocalValue0)
        && !matches!(else_arm, SelectArm64Source::LocalValue0)
    {
        return Err(CodegenError::unsupported(
            function_name,
            format!("{context} requires at least one local arm operand `ValueId(0)`"),
        ));
    }

    match (&then_arm, &else_arm) {
        (SelectArm64Source::LocalValue0, SelectArm64Source::LocalValue0) => {
            emit_mov_rdx_rax(out)?;
        }
        (SelectArm64Source::LocalValue0, _) => {
            emit_mov_rdx_rax(out)?;
            emit_select64_arm_into_rax(out, relocations, &else_arm)?;
        }
        (_, SelectArm64Source::LocalValue0) => {
            emit_select64_arm_into_rdx(out, relocations, &then_arm)?;
        }
        (SelectArm64Source::ImmI64(_), SelectArm64Source::ImmI64(_))
        | (SelectArm64Source::ImmI64(_), SelectArm64Source::RelocSymbol(_))
        | (SelectArm64Source::RelocSymbol(_), SelectArm64Source::ImmI64(_))
        | (SelectArm64Source::RelocSymbol(_), SelectArm64Source::RelocSymbol(_)) => {
            emit_select64_arm_into_rax(out, relocations, &else_arm)?;
            emit_select64_arm_into_rdx(out, relocations, &then_arm)?;
        }
    }
    emit_cmovne_rax_rdx(out)?;
    Ok(())
}

fn lower_ptradd_then_load_then_ret(
    function_name: &str,
    graph: &SymbolGraph,
    out: &mut Vec<u8>,
    relocations: &mut Vec<Relocation>,
    ptradd: &Instruction,
    load: &Instruction,
    ret: &Instruction,
    config: &LoweringConfig,
) -> Result<(), CodegenError> {
    lower_ptr_math_to_rcx(
        function_name,
        graph,
        out,
        relocations,
        ptradd,
        Some(ValueId(0)),
    )?;

    if load.opcode != Opcode::Load {
        return Err(CodegenError::unsupported(
            function_name,
            "tier-0 ptradd+load pattern requires second instruction `load`",
        ));
    }
    if !is_supported_scalar_mem_type(load.ty) || load.result != Some(ValueId(1)) {
        return Err(CodegenError::unsupported(
            function_name,
            "tier-0 ptradd+load pattern requires `load (i32/i64/f32/f64) -> ValueId(1)`",
        ));
    }
    let seq_cst = validate_scalar_mem_metadata(function_name, "load", load)?;
    if load.operands.len() != 1 || !matches!(load.operands[0], Operand::Value(ValueId(0))) {
        return Err(CodegenError::unsupported(
            function_name,
            "tier-0 ptradd+load pattern requires load pointer operand `ValueId(0)`",
        ));
    }
    if seq_cst {
        emit_mfence(out)?;
    }
    emit_load_scalar_from_ptr_rcx(out, load.ty)?;
    if seq_cst {
        emit_mfence(out)?;
    }

    if ret.opcode != Opcode::Ret
        || ret.operands.len() != 1
        || !matches!(ret.operands[0], Operand::Value(ValueId(1)))
    {
        return Err(CodegenError::unsupported(
            function_name,
            "tier-0 ptradd+load pattern requires `ret ValueId(1)`",
        ));
    }
    emit_ret_maybe_mb_phi(out, config)?;
    Ok(())
}

fn lower_ptradd_then_store_then_ret(
    function_name: &str,
    graph: &SymbolGraph,
    out: &mut Vec<u8>,
    relocations: &mut Vec<Relocation>,
    ptradd: &Instruction,
    store: &Instruction,
    ret: &Instruction,
    config: &LoweringConfig,
) -> Result<(), CodegenError> {
    lower_ptr_math_to_rcx(
        function_name,
        graph,
        out,
        relocations,
        ptradd,
        Some(ValueId(0)),
    )?;

    if store.opcode != Opcode::Store {
        return Err(CodegenError::unsupported(
            function_name,
            "tier-0 ptradd+store pattern requires second instruction `store`",
        ));
    }
    if !matches!(store.ty, Type::Void | Type::Never) || store.result.is_some() {
        return Err(CodegenError::unsupported(
            function_name,
            "tier-0 ptradd+store pattern requires `store` with `void|never` and no result",
        ));
    }
    let seq_cst = validate_scalar_mem_metadata(function_name, "store", store)?;
    if store.operands.len() != 2 || !matches!(store.operands[0], Operand::Value(ValueId(0))) {
        return Err(CodegenError::unsupported(
            function_name,
            "tier-0 ptradd+store pattern requires store pointer operand `ValueId(0)`",
        ));
    }
    let value_operand = &store.operands[1];
    let value_ty = resolve_store_value_type(graph, function_name, value_operand)?;
    load_store_value_into_rax(
        graph,
        function_name,
        value_operand,
        value_ty,
        out,
        relocations,
    )?;
    if seq_cst {
        emit_mfence(out)?;
    }
    emit_store_scalar_to_ptr_rcx(out, value_ty)?;
    if seq_cst {
        emit_mfence(out)?;
    }

    if ret.opcode != Opcode::Ret
        || ret.operands.len() != 1
        || !matches!(ret.operands[0], Operand::Value(ValueId(0)))
    {
        return Err(CodegenError::unsupported(
            function_name,
            "tier-0 ptradd+store pattern requires `ret ValueId(0)`",
        ));
    }
    emit_mov_rax_rcx(out)?;
    emit_ret_maybe_mb_phi(out, config)?;
    Ok(())
}

fn lower_ptrsub_then_load_then_ret(
    function_name: &str,
    graph: &SymbolGraph,
    out: &mut Vec<u8>,
    relocations: &mut Vec<Relocation>,
    ptrsub: &Instruction,
    load: &Instruction,
    ret: &Instruction,
    config: &LoweringConfig,
) -> Result<(), CodegenError> {
    lower_ptr_math_to_rcx(
        function_name,
        graph,
        out,
        relocations,
        ptrsub,
        Some(ValueId(0)),
    )?;

    if load.opcode != Opcode::Load {
        return Err(CodegenError::unsupported(
            function_name,
            "tier-0 ptrsub+load pattern requires second instruction `load`",
        ));
    }
    if !is_supported_scalar_mem_type(load.ty) || load.result != Some(ValueId(1)) {
        return Err(CodegenError::unsupported(
            function_name,
            "tier-0 ptrsub+load pattern requires `load (i32/i64/f32/f64) -> ValueId(1)`",
        ));
    }
    let seq_cst = validate_scalar_mem_metadata(function_name, "load", load)?;
    if load.operands.len() != 1 || !matches!(load.operands[0], Operand::Value(ValueId(0))) {
        return Err(CodegenError::unsupported(
            function_name,
            "tier-0 ptrsub+load pattern requires load pointer operand `ValueId(0)`",
        ));
    }
    if seq_cst {
        emit_mfence(out)?;
    }
    emit_load_scalar_from_ptr_rcx(out, load.ty)?;
    if seq_cst {
        emit_mfence(out)?;
    }

    if ret.opcode != Opcode::Ret
        || ret.operands.len() != 1
        || !matches!(ret.operands[0], Operand::Value(ValueId(1)))
    {
        return Err(CodegenError::unsupported(
            function_name,
            "tier-0 ptrsub+load pattern requires `ret ValueId(1)`",
        ));
    }
    emit_ret_maybe_mb_phi(out, config)?;
    Ok(())
}

fn lower_ptrsub_then_store_then_ret(
    function_name: &str,
    graph: &SymbolGraph,
    out: &mut Vec<u8>,
    relocations: &mut Vec<Relocation>,
    ptrsub: &Instruction,
    store: &Instruction,
    ret: &Instruction,
    config: &LoweringConfig,
) -> Result<(), CodegenError> {
    lower_ptr_math_to_rcx(
        function_name,
        graph,
        out,
        relocations,
        ptrsub,
        Some(ValueId(0)),
    )?;

    if store.opcode != Opcode::Store {
        return Err(CodegenError::unsupported(
            function_name,
            "tier-0 ptrsub+store pattern requires second instruction `store`",
        ));
    }
    if !matches!(store.ty, Type::Void | Type::Never) || store.result.is_some() {
        return Err(CodegenError::unsupported(
            function_name,
            "tier-0 ptrsub+store pattern requires `store` with `void|never` and no result",
        ));
    }
    let seq_cst = validate_scalar_mem_metadata(function_name, "store", store)?;
    if store.operands.len() != 2 || !matches!(store.operands[0], Operand::Value(ValueId(0))) {
        return Err(CodegenError::unsupported(
            function_name,
            "tier-0 ptrsub+store pattern requires store pointer operand `ValueId(0)`",
        ));
    }
    let value_operand = &store.operands[1];
    let value_ty = resolve_store_value_type(graph, function_name, value_operand)?;
    load_store_value_into_rax(
        graph,
        function_name,
        value_operand,
        value_ty,
        out,
        relocations,
    )?;
    if seq_cst {
        emit_mfence(out)?;
    }
    emit_store_scalar_to_ptr_rcx(out, value_ty)?;
    if seq_cst {
        emit_mfence(out)?;
    }

    if ret.opcode != Opcode::Ret
        || ret.operands.len() != 1
        || !matches!(ret.operands[0], Operand::Value(ValueId(0)))
    {
        return Err(CodegenError::unsupported(
            function_name,
            "tier-0 ptrsub+store pattern requires `ret ValueId(0)`",
        ));
    }
    emit_mov_rax_rcx(out)?;
    emit_ret_maybe_mb_phi(out, config)?;
    Ok(())
}

fn lower_ptr_math_to_rcx(
    function_name: &str,
    graph: &SymbolGraph,
    out: &mut Vec<u8>,
    relocations: &mut Vec<Relocation>,
    ptr_math: &Instruction,
    expected_result: Option<ValueId>,
) -> Result<(), CodegenError> {
    let is_add = match ptr_math.opcode {
        Opcode::PtrAdd => true,
        Opcode::PtrSub => false,
        _ => {
            return Err(CodegenError::unsupported(
                function_name,
                "tier-0 pointer-local memory pattern requires first instruction `ptradd` or `ptrsub`",
            ));
        }
    };
    if !matches!(ptr_math.ty, Type::RawPtr | Type::CapPtr) {
        return Err(CodegenError::unsupported(
            function_name,
            "tier-0 ptr arithmetic pattern requires pointer result type",
        ));
    }
    if ptr_math.result != expected_result {
        return Err(CodegenError::unsupported(
            function_name,
            "tier-0 ptr arithmetic pattern has unexpected result value id",
        ));
    }
    if ptr_math.operands.len() != 2 {
        return Err(CodegenError::unsupported(
            function_name,
            "tier-0 ptr arithmetic pattern requires exactly two operands",
        ));
    }
    let base_ptr = &ptr_math.operands[0];
    let offset_operand = &ptr_math.operands[1];
    load_pointer_operand_into_rcx(function_name, graph, base_ptr, out, relocations, None)?;
    let offset = resolve_i64_from_operand(graph, function_name, offset_operand)?;
    if (offset as i32) as i64 == offset {
        if is_add {
            emit_add_rcx_imm32_sign_extended(out, offset as i32)?;
        } else {
            emit_sub_rcx_imm32_sign_extended(out, offset as i32)?;
        }
    } else {
        emit_mov_rdx_imm64(out, offset)?;
        if is_add {
            emit_add_rcx_rdx(out)?;
        } else {
            emit_sub_rcx_rdx(out)?;
        }
    }
    Ok(())
}

fn resolve_i64_constant_symbol(
    graph: &SymbolGraph,
    function_name: &str,
    sym: &SymbolId,
) -> Result<i64, CodegenError> {
    let bits = resolve_constant_bits_for_type(graph, function_name, sym, Type::I64)?;
    Ok(bits as i64)
}

fn resolve_constant_bits_for_type(
    graph: &SymbolGraph,
    function_name: &str,
    sym: &SymbolId,
    expected_ty: Type,
) -> Result<u64, CodegenError> {
    let Some(sym_node) = graph.symbols().iter().find(|n| n.id() == *sym) else {
        return Err(CodegenError::unsupported(
            function_name,
            "symbol not found in graph",
        ));
    };
    let SymbolData::Constant(c) = sym_node.data() else {
        return Err(CodegenError::unsupported(
            function_name,
            "tier-0 lowering requires constant symbol operands",
        ));
    };
    if c.ty() != expected_ty {
        return Err(CodegenError::unsupported(
            function_name,
            format!(
                "tier-0 lowering constant type mismatch: expected {:?}, got {:?}",
                expected_ty,
                c.ty()
            ),
        ));
    }
    match c.value() {
        ConstantValue::I32(v) if expected_ty == Type::I32 => Ok((*v as u32) as u64),
        ConstantValue::I64(v) if expected_ty == Type::I64 => Ok(*v as u64),
        ConstantValue::F32(bits) if expected_ty == Type::F32 => Ok(*bits as u64),
        ConstantValue::F64(bits) if expected_ty == Type::F64 => Ok(*bits),
        ConstantValue::Bytes(_) => Err(CodegenError::unsupported(
            function_name,
            "tier-0 lowering does not use byte constants as scalar immediates",
        )),
        _ => Err(CodegenError::unsupported(
            function_name,
            format!(
                "tier-0 lowering constant payload does not match expected type {:?}",
                expected_ty
            ),
        )),
    }
}

fn resolve_scalar_constant_bits(
    graph: &SymbolGraph,
    function_name: &str,
    sym: &SymbolId,
) -> Result<(Type, u64), CodegenError> {
    let Some(sym_node) = graph.symbols().iter().find(|n| n.id() == *sym) else {
        return Err(CodegenError::unsupported(
            function_name,
            "symbol not found in graph",
        ));
    };
    let SymbolData::Constant(c) = sym_node.data() else {
        return Err(CodegenError::unsupported(
            function_name,
            "tier-0 lowering requires constant symbol operands",
        ));
    };
    let ty = c.ty();
    let bits = match c.value() {
        ConstantValue::I32(v) => (*v as u32) as u64,
        ConstantValue::I64(v) => *v as u64,
        ConstantValue::F32(v) => *v as u64,
        ConstantValue::F64(v) => *v,
        ConstantValue::Bytes(_) => {
            return Err(CodegenError::unsupported(
                function_name,
                "tier-0 lowering does not treat byte constants as scalar bits",
            ));
        }
    };
    Ok((ty, bits))
}

fn cast_constant_bits(src_ty: Type, dst_ty: Type, src_bits: u64) -> Option<u64> {
    if src_ty == dst_ty {
        return Some(src_bits);
    }
    match (src_ty, dst_ty) {
        (Type::I32, Type::I64) => Some(((src_bits as u32 as i32) as i64) as u64),
        (Type::I64, Type::I32) => Some((src_bits as u32) as u64),

        (Type::I32, Type::F32) => Some(((src_bits as u32 as i32) as f32).to_bits() as u64),
        (Type::I64, Type::F32) => Some(((src_bits as i64) as f32).to_bits() as u64),
        (Type::F32, Type::I32) => Some(((f32::from_bits(src_bits as u32)) as i32 as u32) as u64),
        (Type::F32, Type::I64) => Some((f32::from_bits(src_bits as u32) as i64) as u64),

        (Type::I32, Type::F64) => Some(((src_bits as u32 as i32) as f64).to_bits()),
        (Type::I64, Type::F64) => Some(((src_bits as i64) as f64).to_bits()),
        (Type::F64, Type::I32) => Some((f64::from_bits(src_bits) as i32 as u32) as u64),
        (Type::F64, Type::I64) => Some((f64::from_bits(src_bits) as i64) as u64),

        (Type::F32, Type::F64) => Some((f32::from_bits(src_bits as u32) as f64).to_bits()),
        (Type::F64, Type::F32) => Some((f64::from_bits(src_bits) as f32).to_bits() as u64),

        (Type::I64, Type::RawPtr) | (Type::I64, Type::CapPtr) => Some(src_bits),
        (Type::RawPtr, Type::I64) | (Type::CapPtr, Type::I64) => Some(src_bits),
        (Type::RawPtr, Type::CapPtr) | (Type::CapPtr, Type::RawPtr) => Some(src_bits),
        _ => None,
    }
}

fn fold_f32_binop(opcode: Opcode, a_bits: u32, b_bits: u32) -> Result<u32, CodegenError> {
    let a = f32::from_bits(a_bits);
    let b = f32::from_bits(b_bits);
    let out = match opcode {
        Opcode::Add => a + b,
        Opcode::Sub => a - b,
        Opcode::Mul => a * b,
        _ => {
            return Err(CodegenError::unsupported(
                "",
                format!("unsupported f32 fold opcode {:?}", opcode),
            ));
        }
    };
    Ok(out.to_bits())
}

fn fold_f64_binop(opcode: Opcode, a_bits: u64, b_bits: u64) -> Result<u64, CodegenError> {
    let a = f64::from_bits(a_bits);
    let b = f64::from_bits(b_bits);
    let out = match opcode {
        Opcode::Add => a + b,
        Opcode::Sub => a - b,
        Opcode::Mul => a * b,
        _ => {
            return Err(CodegenError::unsupported(
                "",
                format!("unsupported f64 fold opcode {:?}", opcode),
            ));
        }
    };
    Ok(out.to_bits())
}

fn fold_f32_div(a_bits: u32, b_bits: u32) -> u32 {
    (f32::from_bits(a_bits) / f32::from_bits(b_bits)).to_bits()
}

fn fold_f64_div(a_bits: u64, b_bits: u64) -> u64 {
    (f64::from_bits(a_bits) / f64::from_bits(b_bits)).to_bits()
}

fn fold_float_cmp(opcode: Opcode, a: f64, b: f64) -> bool {
    match opcode {
        Opcode::CmpEq => a == b,
        Opcode::CmpNe => a != b,
        Opcode::CmpLt => a < b,
        Opcode::CmpLe => a <= b,
        Opcode::CmpGt => a > b,
        Opcode::CmpGe => a >= b,
        _ => false,
    }
}

fn emit_runtime_cast(out: &mut Vec<u8>, src_ty: Type, dst_ty: Type) -> Result<(), &'static str> {
    if src_ty == dst_ty {
        return Ok(());
    }
    match (src_ty, dst_ty) {
        (Type::I32, Type::I64) => emit_cdqe(out).map_err(|_| "failed to emit cdqe"),
        (Type::I64, Type::I32) => Ok(()),

        (Type::I32, Type::F32) => {
            emit_cvtsi2ss_xmm0_eax(out).map_err(|_| "failed to emit cvtsi2ss xmm0,eax")?;
            emit_movd_eax_xmm0(out).map_err(|_| "failed to emit movd eax,xmm0")
        }
        (Type::I64, Type::F32) => {
            emit_cvtsi2ss_xmm0_rax(out).map_err(|_| "failed to emit cvtsi2ss xmm0,rax")?;
            emit_movd_eax_xmm0(out).map_err(|_| "failed to emit movd eax,xmm0")
        }
        (Type::F32, Type::I32) => {
            emit_movd_xmm0_eax(out).map_err(|_| "failed to emit movd xmm0,eax")?;
            emit_cvttss2si_eax_xmm0(out).map_err(|_| "failed to emit cvttss2si eax,xmm0")
        }
        (Type::F32, Type::I64) => {
            emit_movd_xmm0_eax(out).map_err(|_| "failed to emit movd xmm0,eax")?;
            emit_cvttss2si_rax_xmm0(out).map_err(|_| "failed to emit cvttss2si rax,xmm0")
        }

        (Type::I32, Type::F64) => {
            emit_cvtsi2sd_xmm0_eax(out).map_err(|_| "failed to emit cvtsi2sd xmm0,eax")?;
            emit_movq_rax_xmm0(out).map_err(|_| "failed to emit movq rax,xmm0")
        }
        (Type::I64, Type::F64) => {
            emit_cvtsi2sd_xmm0_rax(out).map_err(|_| "failed to emit cvtsi2sd xmm0,rax")?;
            emit_movq_rax_xmm0(out).map_err(|_| "failed to emit movq rax,xmm0")
        }
        (Type::F64, Type::I32) => {
            emit_movq_xmm0_rax(out).map_err(|_| "failed to emit movq xmm0,rax")?;
            emit_cvttsd2si_eax_xmm0(out).map_err(|_| "failed to emit cvttsd2si eax,xmm0")
        }
        (Type::F64, Type::I64) => {
            emit_movq_xmm0_rax(out).map_err(|_| "failed to emit movq xmm0,rax")?;
            emit_cvttsd2si_rax_xmm0(out).map_err(|_| "failed to emit cvttsd2si rax,xmm0")
        }

        (Type::F32, Type::F64) => {
            emit_movd_xmm0_eax(out).map_err(|_| "failed to emit movd xmm0,eax")?;
            emit_cvtss2sd_xmm0_xmm0(out).map_err(|_| "failed to emit cvtss2sd xmm0,xmm0")?;
            emit_movq_rax_xmm0(out).map_err(|_| "failed to emit movq rax,xmm0")
        }
        (Type::F64, Type::F32) => {
            emit_movq_xmm0_rax(out).map_err(|_| "failed to emit movq xmm0,rax")?;
            emit_cvtsd2ss_xmm0_xmm0(out).map_err(|_| "failed to emit cvtsd2ss xmm0,xmm0")?;
            emit_movd_eax_xmm0(out).map_err(|_| "failed to emit movd eax,xmm0")
        }

        (Type::I64, Type::RawPtr) | (Type::I64, Type::CapPtr) => Ok(()),
        (Type::RawPtr, Type::I64) | (Type::CapPtr, Type::I64) => Ok(()),
        (Type::RawPtr, Type::CapPtr) | (Type::CapPtr, Type::RawPtr) => Ok(()),
        _ => Err("unsupported conversion"),
    }
}

fn resolve_i64_from_operand(
    graph: &SymbolGraph,
    function_name: &str,
    operand: &Operand,
) -> Result<i64, CodegenError> {
    let Operand::Symbol(sym) = operand else {
        return Err(CodegenError::unsupported(
            function_name,
            "tier-0 immediate operand must be a constant symbol",
        ));
    };
    resolve_i64_constant_symbol(graph, function_name, sym)
}

fn is_supported_scalar_mem_type(ty: Type) -> bool {
    matches!(ty, Type::I32 | Type::I64 | Type::F32 | Type::F64)
}

fn resolve_store_value_type(
    graph: &SymbolGraph,
    function_name: &str,
    operand: &Operand,
) -> Result<Type, CodegenError> {
    match operand {
        Operand::Symbol(sym) => {
            let Some(sym_node) = graph.symbols().iter().find(|n| n.id() == *sym) else {
                return Err(CodegenError::unsupported(
                    function_name,
                    "store value symbol not found in graph",
                ));
            };
            let ty = match sym_node.data() {
                SymbolData::Constant(c) => c.ty(),
                SymbolData::ImportedValue(i) => i.ty(),
                SymbolData::Function(_)
                | SymbolData::ExternalFunction(_)
                | SymbolData::InlineAsm(_) => {
                    return Err(CodegenError::unsupported(
                        function_name,
                        "store value cannot be a function, extern, or inline-asm symbol",
                    ));
                }
            };
            if !is_supported_scalar_mem_type(ty) {
                return Err(CodegenError::unsupported(
                    function_name,
                    "tier-0 store supports scalar value types i32/i64/f32/f64",
                ));
            }
            Ok(ty)
        }
        Operand::Value(id) => match id.0 {
            1 => Ok(Type::I64), // loaded scalar in supported patterns (currently i64 for value flows)
            _ => Err(CodegenError::unsupported(
                function_name,
                "tier-0 store value from local SSA currently supports only ValueId(1)",
            )),
        },
        Operand::Block(_) => Err(CodegenError::unsupported(
            function_name,
            "store value cannot be a block operand",
        )),
    }
}

fn load_store_value_into_rax(
    graph: &SymbolGraph,
    function_name: &str,
    operand: &Operand,
    ty: Type,
    out: &mut Vec<u8>,
    relocations: &mut Vec<Relocation>,
) -> Result<(), CodegenError> {
    match operand {
        Operand::Symbol(sym) => {
            let Some(sym_node) = graph.symbols().iter().find(|n| n.id() == *sym) else {
                return Err(CodegenError::unsupported(
                    function_name,
                    "store value symbol not found in graph",
                ));
            };
            match sym_node.data() {
                SymbolData::Constant(c) => {
                    if matches!(c.ty(), Type::RawPtr | Type::CapPtr)
                        && matches!(c.value(), ConstantValue::Bytes(_))
                    {
                        emit_mov_rax_imm64_reloc_placeholder(
                            out,
                            relocations,
                            rodata_symbol_mangle(sym.0),
                        )?;
                        return Ok(());
                    }
                    match (c.ty(), c.value()) {
                        (Type::I32, ConstantValue::I32(v)) => emit_mov_rax_imm64(out, (*v) as i64)?,
                        (Type::I64, ConstantValue::I64(v)) => emit_mov_rax_imm64(out, *v)?,
                        (Type::F32, ConstantValue::F32(bits)) => {
                            emit_mov_rax_imm64(out, (*bits as u64) as i64)?
                        }
                        (Type::F64, ConstantValue::F64(bits)) => {
                            emit_mov_rax_imm64(out, (*bits) as i64)?
                        }
                        _ => {
                            return Err(CodegenError::unsupported(
                                function_name,
                                "tier-0 store constant payload/type mismatch",
                            ));
                        }
                    }
                    Ok(())
                }
                SymbolData::ImportedValue(import) => {
                    if matches!(import.ty(), Type::RawPtr | Type::CapPtr) {
                        emit_mov_rax_imm64_reloc_placeholder(
                            out,
                            relocations,
                            import_relocation_name(import.source_module(), import.symbol()),
                        )?;
                        return Ok(());
                    }
                    if !is_supported_scalar_mem_type(import.ty()) {
                        return Err(CodegenError::unsupported(
                            function_name,
                            "tier-0 imported store value must be scalar i32/i64/f32/f64",
                        ));
                    }
                    emit_mov_rax_imm64_reloc_placeholder(
                        out,
                        relocations,
                        import_relocation_name(import.source_module(), import.symbol()),
                    )?;
                    Ok(())
                }
                SymbolData::Function(_)
                | SymbolData::ExternalFunction(_)
                | SymbolData::InlineAsm(_) => Err(CodegenError::unsupported(
                    function_name,
                    "store value cannot be a function, extern, or inline-asm symbol",
                )),
            }
        }
        Operand::Value(value_id) => match value_id.0 {
            // In supported local-pointer patterns, ValueId(1) is already in RAX after prior load.
            1 => {
                let _ = ty;
                Ok(())
            }
            _ => Err(CodegenError::unsupported(
                function_name,
                "tier-0 store from local SSA supports only ValueId(1)",
            )),
        },
        Operand::Block(_) => Err(CodegenError::unsupported(
            function_name,
            "store value cannot be a block operand",
        )),
    }
}

fn resolve_function_symbol_name(
    graph: &SymbolGraph,
    function_name: &str,
    sym: SymbolId,
) -> Result<String, CodegenError> {
    let Some(sym_node) = graph.symbols().iter().find(|n| n.id() == sym) else {
        return Err(CodegenError::unsupported(
            function_name,
            "callee symbol not found in graph",
        ));
    };
    match sym_node.data() {
        SymbolData::Function(callee) => Ok(callee.name().to_string()),
        SymbolData::ExternalFunction(ext) => Ok(ext.link_name().to_string()),
        SymbolData::InlineAsm(asm) => {
            // The tier-0 x86-64 SysV backend emits SysV call sequences; refuse to lower a call
            // to an inline-asm symbol whose advertised CC disagrees.
            if asm.call_conv() != orchid_ir::InlineAsmCallConv::SysVAmd64 {
                return Err(CodegenError::unsupported(
                    function_name,
                    format!(
                        "tier-0 x86-64 SysV `call` to inline-asm `{}` requires call_conv=SysVAmd64, got {:?}",
                        asm.link_name(),
                        asm.call_conv()
                    ),
                ));
            }
            Ok(asm.link_name().to_string())
        }
        SymbolData::Constant(_) | SymbolData::ImportedValue(_) => Err(CodegenError::unsupported(
            function_name,
            "tier-0 `call` callee must be a function, extern, or inline-asm symbol",
        )),
    }
}

fn resolve_pointer_import_symbol_name(
    graph: &SymbolGraph,
    function_name: &str,
    sym: SymbolId,
) -> Result<String, CodegenError> {
    let Some(sym_node) = graph.symbols().iter().find(|n| n.id() == sym) else {
        return Err(CodegenError::unsupported(
            function_name,
            "pointer symbol not found in graph",
        ));
    };
    let SymbolData::ImportedValue(import) = sym_node.data() else {
        return Err(CodegenError::unsupported(
            function_name,
            "tier-0 memory lowering requires pointer operand to be imported pointer symbol",
        ));
    };
    if !matches!(import.ty(), Type::RawPtr | Type::CapPtr) {
        return Err(CodegenError::unsupported(
            function_name,
            "tier-0 memory lowering requires pointer type raw_ptr/cap_ptr",
        ));
    }
    Ok(import_relocation_name(
        import.source_module(),
        import.symbol(),
    ))
}

fn pointer_conversion_types(opcode: &Opcode) -> Option<(Type, Type, &'static str)> {
    match opcode {
        Opcode::CapFromRaw => Some((Type::RawPtr, Type::CapPtr, "cap_from_raw")),
        Opcode::RawFromCap => Some((Type::CapPtr, Type::RawPtr, "raw_from_cap")),
        Opcode::CapRestrict => Some((Type::CapPtr, Type::CapPtr, "cap_restrict")),
        _ => None,
    }
}

fn emit_pointer_conversion_from_symbol(
    function_name: &str,
    graph: &SymbolGraph,
    out: &mut Vec<u8>,
    relocations: &mut Vec<Relocation>,
    inst: &Instruction,
    expected_result: ValueId,
    context: &str,
) -> Result<(), CodegenError> {
    let Some((src_ty, dst_ty, op_name)) = pointer_conversion_types(&inst.opcode) else {
        return Err(CodegenError::unsupported(
            function_name,
            format!("{context} got unsupported opcode {:?}", inst.opcode),
        ));
    };
    if inst.result != Some(expected_result) || inst.operands.len() != 1 {
        return Err(CodegenError::unsupported(
            function_name,
            format!(
                "{context} requires `{op_name} -> {:?}` with result {:?} and arity=1",
                dst_ty, expected_result
            ),
        ));
    }
    if inst.ty != dst_ty {
        return Err(CodegenError::unsupported(
            function_name,
            format!(
                "{context} requires `{op_name}` result type {:?}, got {:?}",
                dst_ty, inst.ty
            ),
        ));
    }
    let Operand::Symbol(source_ptr) = inst.operands[0] else {
        return Err(CodegenError::unsupported(
            function_name,
            format!("{context} requires imported-pointer symbol source"),
        ));
    };
    let Some(sym_node) = graph.symbols().iter().find(|n| n.id() == source_ptr) else {
        return Err(CodegenError::unsupported(
            function_name,
            "pointer source symbol not found in graph",
        ));
    };
    let SymbolData::ImportedValue(import) = sym_node.data() else {
        return Err(CodegenError::unsupported(
            function_name,
            format!("{context} requires source to be an imported pointer symbol"),
        ));
    };
    if import.ty() != src_ty {
        return Err(CodegenError::unsupported(
            function_name,
            format!(
                "{context} requires source pointer type {:?}, got {:?}",
                src_ty,
                import.ty()
            ),
        ));
    }
    emit_mov_rax_imm64_reloc_placeholder(
        out,
        relocations,
        import_relocation_name(import.source_module(), import.symbol()),
    )?;
    Ok(())
}

fn emit_pointer_conversion_from_value0(
    function_name: &str,
    out: &mut Vec<u8>,
    inst: &Instruction,
    source_ty: Type,
    expected_result: ValueId,
    context: &str,
) -> Result<(), CodegenError> {
    let Some((required_src_ty, dst_ty, op_name)) = pointer_conversion_types(&inst.opcode) else {
        return Err(CodegenError::unsupported(
            function_name,
            format!("{context} got unsupported opcode {:?}", inst.opcode),
        ));
    };
    if source_ty != required_src_ty {
        return Err(CodegenError::unsupported(
            function_name,
            format!(
                "{context} requires source type {:?} for `{op_name}`, got {:?}",
                required_src_ty, source_ty
            ),
        ));
    }
    if inst.result != Some(expected_result) || inst.operands.len() != 1 {
        return Err(CodegenError::unsupported(
            function_name,
            format!(
                "{context} requires `{op_name} -> {:?}` with result {:?} and arity=1",
                dst_ty, expected_result
            ),
        ));
    }
    if inst.ty != dst_ty {
        return Err(CodegenError::unsupported(
            function_name,
            format!(
                "{context} requires `{op_name}` result type {:?}, got {:?}",
                dst_ty, inst.ty
            ),
        ));
    }
    if !matches!(inst.operands[0], Operand::Value(ValueId(0))) {
        return Err(CodegenError::unsupported(
            function_name,
            format!("{context} requires conversion source operand `ValueId(0)`"),
        ));
    }
    // Raw/cap conversions are representational identity in this tier-0 backend.
    let _ = out;
    Ok(())
}

fn validate_scalar_mem_metadata(
    function_name: &str,
    op_name: &str,
    instruction: &Instruction,
) -> Result<bool, CodegenError> {
    let _ = (function_name, op_name);
    let has_atomic = (instruction.mem_flags & MEM_FLAG_ATOMIC) != 0;
    let has_volatile = (instruction.mem_flags & MEM_FLAG_VOLATILE) != 0;
    let has_unknown_flags = instruction.mem_flags & !(MEM_FLAG_VOLATILE | MEM_FLAG_ATOMIC) != 0;
    Ok(has_atomic
        || has_volatile
        || has_unknown_flags
        || instruction.mem_order != 0
        || instruction.mem_align != 0)
}

fn load_pointer_operand_into_rcx(
    function_name: &str,
    graph: &SymbolGraph,
    operand: &Operand,
    out: &mut Vec<u8>,
    relocations: &mut Vec<Relocation>,
    expected_value_id: Option<ValueId>,
) -> Result<(), CodegenError> {
    match operand {
        Operand::Symbol(ptr_id) => {
            let ptr_reloc = resolve_pointer_import_symbol_name(graph, function_name, *ptr_id)?;
            emit_mov_rcx_imm64_reloc_placeholder(out, relocations, ptr_reloc)?;
            Ok(())
        }
        Operand::Value(value_id) => {
            if Some(*value_id) != expected_value_id {
                return Err(CodegenError::unsupported(
                    function_name,
                    "tier-0 pointer operand ValueId does not match expected local-pointer pattern",
                ));
            }
            emit_mov_rcx_rax(out)?;
            Ok(())
        }
        Operand::Block(_) => Err(CodegenError::unsupported(
            function_name,
            "pointer operand cannot be a block",
        )),
    }
}

fn lower_single_ret(
    function_name: &str,
    graph: &SymbolGraph,
    out: &mut Vec<u8>,
    relocations: &mut Vec<Relocation>,
    inst: &Instruction,
    config: &LoweringConfig,
) -> Result<(), CodegenError> {
    if inst.opcode != Opcode::Ret {
        return Err(CodegenError::unsupported(
            function_name,
            format!(
                "tier-0 codegen expected `ret` as the only instruction, got {:?}",
                inst.opcode
            ),
        ));
    }
    if inst.operands.len() != 1 {
        return Err(CodegenError::unsupported(
            function_name,
            "malformed `ret` (wrong arity) — should have been rejected by the verifier",
        ));
    }
    match &inst.operands[0] {
        Operand::Symbol(sym) => {
            let Some(sym_node) = graph.symbols().iter().find(|n| n.id() == *sym) else {
                return Err(CodegenError::unsupported(
                    function_name,
                    "`ret` symbol operand not found in graph",
                ));
            };
            match sym_node.data() {
                SymbolData::Constant(c) => {
                    if c.ty() != Type::I64 {
                        return Err(CodegenError::unsupported(
                            function_name,
                            "tier-0 `ret` only supports `i64` constant symbols",
                        ));
                    }
                    let ConstantValue::I64(imm) = c.value() else {
                        return Err(CodegenError::unsupported(
                            function_name,
                            "tier-0 `ret` constant payload/type mismatch",
                        ));
                    };
                    emit_mov_rax_imm64(out, *imm)?;
                    emit_ret_maybe_mb_phi(out, config)?;
                }
                SymbolData::ImportedValue(import) => {
                    if import.ty() != Type::I64 {
                        return Err(CodegenError::unsupported(
                            function_name,
                            "tier-0 `ret` only supports imported values of type `i64`",
                        ));
                    }
                    emit_mov_rax_imm64_reloc_placeholder(
                        out,
                        relocations,
                        import_relocation_name(import.source_module(), import.symbol()),
                    )?;
                    emit_ret_maybe_mb_phi(out, config)?;
                }
                SymbolData::Function(_)
                | SymbolData::ExternalFunction(_)
                | SymbolData::InlineAsm(_) => {
                    return Err(CodegenError::unsupported(
                        function_name,
                        "tier-0 `ret` does not support function, extern, or inline-asm symbols as return operands",
                    ));
                }
            }
        }
        Operand::Value(ValueId(0)) => {
            emit_ret_maybe_mb_phi(out, config)?;
        }
        Operand::Value(_) | Operand::Block(_) => {
            return Err(CodegenError::unsupported(
                function_name,
                "tier-0 single-instruction `ret` with a value operand supports only `ValueId(0)` (caller convention: `i64` already in `RAX`)",
            ));
        }
    }
    Ok(())
}

fn emit_mov_rax_imm64(out: &mut Vec<u8>, imm: i64) -> Result<(), CodegenError> {
    reserve(out, 10)?;
    out.extend_from_slice(&[0x48, 0xB8]);
    out.extend_from_slice(&imm.to_le_bytes());
    Ok(())
}

fn emit_mov_eax_imm32(out: &mut Vec<u8>, imm: i32) -> Result<(), CodegenError> {
    reserve(out, 5)?;
    out.push(0xB8);
    out.extend_from_slice(&imm.to_le_bytes());
    Ok(())
}

fn emit_mov_rcx_imm64(out: &mut Vec<u8>, imm: i64) -> Result<(), CodegenError> {
    reserve(out, 10)?;
    // REX.W + MOV r/m, Iv for RCX (reg 1): opcode B8+1 = B9
    out.extend_from_slice(&[0x48, 0xB9]);
    out.extend_from_slice(&imm.to_le_bytes());
    Ok(())
}

fn emit_mov_ecx_imm32(out: &mut Vec<u8>, imm: i32) -> Result<(), CodegenError> {
    reserve(out, 5)?;
    out.push(0xB9);
    out.extend_from_slice(&imm.to_le_bytes());
    Ok(())
}

fn emit_mov_edx_imm32(out: &mut Vec<u8>, imm: i32) -> Result<(), CodegenError> {
    reserve(out, 5)?;
    out.push(0xBA);
    out.extend_from_slice(&imm.to_le_bytes());
    Ok(())
}

/// `add rax, sign_extend(imm32)` — `REX.W + 05 + imm32`.
fn emit_add_rax_imm32_sign_extended(out: &mut Vec<u8>, imm: i32) -> Result<(), CodegenError> {
    reserve(out, 6)?;
    out.extend_from_slice(&[0x48, 0x05]);
    out.extend_from_slice(&imm.to_le_bytes());
    Ok(())
}

fn emit_add_eax_imm32(out: &mut Vec<u8>, imm: i32) -> Result<(), CodegenError> {
    reserve(out, 5)?;
    out.push(0x05);
    out.extend_from_slice(&imm.to_le_bytes());
    Ok(())
}

/// `add rax, rcx` — clobbers RCX only after we've loaded it; safe in this leaf return sequence.
fn emit_add_rax_rcx(out: &mut Vec<u8>) -> Result<(), CodegenError> {
    reserve(out, 3)?;
    out.extend_from_slice(&[0x48, 0x01, 0xC8]);
    Ok(())
}

/// `sub rax, sign_extend(imm32)` — `REX.W + 2D + imm32`.
fn emit_sub_rax_imm32_sign_extended(out: &mut Vec<u8>, imm: i32) -> Result<(), CodegenError> {
    reserve(out, 6)?;
    out.extend_from_slice(&[0x48, 0x2D]);
    out.extend_from_slice(&imm.to_le_bytes());
    Ok(())
}

fn emit_sub_eax_imm32(out: &mut Vec<u8>, imm: i32) -> Result<(), CodegenError> {
    reserve(out, 5)?;
    out.push(0x2D);
    out.extend_from_slice(&imm.to_le_bytes());
    Ok(())
}

/// `sub rax, rcx`.
fn emit_sub_rax_rcx(out: &mut Vec<u8>) -> Result<(), CodegenError> {
    reserve(out, 3)?;
    out.extend_from_slice(&[0x48, 0x29, 0xC8]);
    Ok(())
}

/// `imul rax, sign_extend(imm32)` — `REX.W + 69 /r + imm32`.
fn emit_imul_rax_imm32(out: &mut Vec<u8>, imm: i32) -> Result<(), CodegenError> {
    reserve(out, 7)?;
    out.extend_from_slice(&[0x48, 0x69, 0xC0]);
    out.extend_from_slice(&imm.to_le_bytes());
    Ok(())
}

fn emit_imul_eax_imm32(out: &mut Vec<u8>, imm: i32) -> Result<(), CodegenError> {
    reserve(out, 6)?;
    out.extend_from_slice(&[0x69, 0xC0]);
    out.extend_from_slice(&imm.to_le_bytes());
    Ok(())
}

/// `imul rax, rcx` — `REX.W + 0F AF /r`.
fn emit_imul_rax_rcx(out: &mut Vec<u8>) -> Result<(), CodegenError> {
    reserve(out, 4)?;
    out.extend_from_slice(&[0x48, 0x0F, 0xAF, 0xC1]);
    Ok(())
}

fn emit_add_rcx_imm32_sign_extended(out: &mut Vec<u8>, imm: i32) -> Result<(), CodegenError> {
    reserve(out, 7)?;
    out.extend_from_slice(&[0x48, 0x81, 0xC1]);
    out.extend_from_slice(&imm.to_le_bytes());
    Ok(())
}

fn emit_sub_rcx_imm32_sign_extended(out: &mut Vec<u8>, imm: i32) -> Result<(), CodegenError> {
    reserve(out, 7)?;
    out.extend_from_slice(&[0x48, 0x81, 0xE9]);
    out.extend_from_slice(&imm.to_le_bytes());
    Ok(())
}

fn emit_mov_rdx_imm64(out: &mut Vec<u8>, imm: i64) -> Result<(), CodegenError> {
    reserve(out, 10)?;
    out.extend_from_slice(&[0x48, 0xBA]);
    out.extend_from_slice(&imm.to_le_bytes());
    Ok(())
}

fn emit_test_ecx_ecx(out: &mut Vec<u8>) -> Result<(), CodegenError> {
    reserve(out, 2)?;
    out.extend_from_slice(&[0x85, 0xC9]);
    Ok(())
}

fn emit_test_eax_eax(out: &mut Vec<u8>) -> Result<(), CodegenError> {
    reserve(out, 2)?;
    out.extend_from_slice(&[0x85, 0xC0]);
    Ok(())
}

fn emit_test_rcx_rcx(out: &mut Vec<u8>) -> Result<(), CodegenError> {
    reserve(out, 3)?;
    out.extend_from_slice(&[0x48, 0x85, 0xC9]);
    Ok(())
}

fn emit_cmovne_eax_edx(out: &mut Vec<u8>) -> Result<(), CodegenError> {
    reserve(out, 3)?;
    out.extend_from_slice(&[0x0F, 0x45, 0xC2]);
    Ok(())
}

fn emit_cmovne_rax_rdx(out: &mut Vec<u8>) -> Result<(), CodegenError> {
    reserve(out, 4)?;
    out.extend_from_slice(&[0x48, 0x0F, 0x45, 0xC2]);
    Ok(())
}

fn emit_add_rcx_rdx(out: &mut Vec<u8>) -> Result<(), CodegenError> {
    reserve(out, 3)?;
    out.extend_from_slice(&[0x48, 0x01, 0xD1]);
    Ok(())
}

fn emit_sub_rcx_rdx(out: &mut Vec<u8>) -> Result<(), CodegenError> {
    reserve(out, 3)?;
    out.extend_from_slice(&[0x48, 0x29, 0xD1]);
    Ok(())
}

fn emit_cqo(out: &mut Vec<u8>) -> Result<(), CodegenError> {
    reserve(out, 2)?;
    out.extend_from_slice(&[0x48, 0x99]);
    Ok(())
}

fn emit_cdq(out: &mut Vec<u8>) -> Result<(), CodegenError> {
    reserve(out, 1)?;
    out.push(0x99);
    Ok(())
}

fn emit_xor_edx_edx(out: &mut Vec<u8>) -> Result<(), CodegenError> {
    reserve(out, 2)?;
    out.extend_from_slice(&[0x31, 0xD2]);
    Ok(())
}

fn emit_idiv_rcx(out: &mut Vec<u8>) -> Result<(), CodegenError> {
    reserve(out, 3)?;
    out.extend_from_slice(&[0x48, 0xF7, 0xF9]);
    Ok(())
}

fn emit_idiv_ecx(out: &mut Vec<u8>) -> Result<(), CodegenError> {
    reserve(out, 2)?;
    out.extend_from_slice(&[0xF7, 0xF9]);
    Ok(())
}

fn emit_div_rcx(out: &mut Vec<u8>) -> Result<(), CodegenError> {
    reserve(out, 3)?;
    out.extend_from_slice(&[0x48, 0xF7, 0xF1]);
    Ok(())
}

fn emit_div_ecx(out: &mut Vec<u8>) -> Result<(), CodegenError> {
    reserve(out, 2)?;
    out.extend_from_slice(&[0xF7, 0xF1]);
    Ok(())
}

fn emit_mov_rax_rdx(out: &mut Vec<u8>) -> Result<(), CodegenError> {
    reserve(out, 3)?;
    out.extend_from_slice(&[0x48, 0x89, 0xD0]);
    Ok(())
}

fn emit_mov_eax_edx(out: &mut Vec<u8>) -> Result<(), CodegenError> {
    reserve(out, 2)?;
    out.extend_from_slice(&[0x89, 0xD0]);
    Ok(())
}

fn emit_mov_edx_eax(out: &mut Vec<u8>) -> Result<(), CodegenError> {
    reserve(out, 2)?;
    out.extend_from_slice(&[0x89, 0xC2]);
    Ok(())
}

fn emit_mov_rdx_rax(out: &mut Vec<u8>) -> Result<(), CodegenError> {
    reserve(out, 3)?;
    out.extend_from_slice(&[0x48, 0x89, 0xC2]);
    Ok(())
}

fn emit_mov_r10_rax(out: &mut Vec<u8>) -> Result<(), CodegenError> {
    reserve(out, 3)?;
    out.extend_from_slice(&[0x49, 0x89, 0xC2]);
    Ok(())
}

fn emit_mov_r10d_eax(out: &mut Vec<u8>) -> Result<(), CodegenError> {
    reserve(out, 3)?;
    out.extend_from_slice(&[0x41, 0x89, 0xC2]);
    Ok(())
}

fn emit_add_rdx_r10(out: &mut Vec<u8>) -> Result<(), CodegenError> {
    reserve(out, 3)?;
    out.extend_from_slice(&[0x4C, 0x01, 0xD2]);
    Ok(())
}

fn emit_sub_rdx_r10(out: &mut Vec<u8>) -> Result<(), CodegenError> {
    reserve(out, 3)?;
    out.extend_from_slice(&[0x4C, 0x29, 0xD2]);
    Ok(())
}

fn emit_add_edx_r10d(out: &mut Vec<u8>) -> Result<(), CodegenError> {
    reserve(out, 3)?;
    out.extend_from_slice(&[0x44, 0x01, 0xD2]);
    Ok(())
}

fn emit_sub_edx_r10d(out: &mut Vec<u8>) -> Result<(), CodegenError> {
    reserve(out, 3)?;
    out.extend_from_slice(&[0x44, 0x29, 0xD2]);
    Ok(())
}

fn emit_jne_short_back_to(out: &mut Vec<u8>, target: usize) -> Result<(), CodegenError> {
    reserve(out, 2)?;
    let jcc_pos = out.len();
    out.extend_from_slice(&[0x75, 0x00]);
    let disp = target as isize - (jcc_pos as isize + 2);
    if !(-128..=127).contains(&disp) {
        return Err(CodegenError::unsupported(
            "",
            "short backward branch displacement out of range",
        ));
    }
    out[jcc_pos + 1] = disp as i8 as u8;
    Ok(())
}

fn emit_neg_rax(out: &mut Vec<u8>) -> Result<(), CodegenError> {
    reserve(out, 3)?;
    out.extend_from_slice(&[0x48, 0xF7, 0xD8]);
    Ok(())
}

fn emit_neg_eax(out: &mut Vec<u8>) -> Result<(), CodegenError> {
    reserve(out, 2)?;
    out.extend_from_slice(&[0xF7, 0xD8]);
    Ok(())
}

fn emit_lock_xadd_ptr_rcx_rax(out: &mut Vec<u8>) -> Result<(), CodegenError> {
    reserve(out, 5)?;
    out.extend_from_slice(&[0xF0, 0x48, 0x0F, 0xC1, 0x01]);
    Ok(())
}

fn emit_lock_xadd_ptr_rcx_eax(out: &mut Vec<u8>) -> Result<(), CodegenError> {
    reserve(out, 4)?;
    out.extend_from_slice(&[0xF0, 0x0F, 0xC1, 0x01]);
    Ok(())
}

fn emit_lock_cmpxchg_ptr_rcx_rdx(out: &mut Vec<u8>) -> Result<(), CodegenError> {
    reserve(out, 5)?;
    out.extend_from_slice(&[0xF0, 0x48, 0x0F, 0xB1, 0x11]);
    Ok(())
}

fn emit_lock_cmpxchg_ptr_rcx_edx(out: &mut Vec<u8>) -> Result<(), CodegenError> {
    reserve(out, 4)?;
    out.extend_from_slice(&[0xF0, 0x0F, 0xB1, 0x11]);
    Ok(())
}

fn emit_xchg_rax_rdx(out: &mut Vec<u8>) -> Result<(), CodegenError> {
    reserve(out, 3)?;
    out.extend_from_slice(&[0x48, 0x87, 0xC2]);
    Ok(())
}

fn emit_xchg_eax_edx(out: &mut Vec<u8>) -> Result<(), CodegenError> {
    reserve(out, 2)?;
    out.extend_from_slice(&[0x87, 0xC2]);
    Ok(())
}

fn emit_and_rax_imm32_sign_extended(out: &mut Vec<u8>, imm: i32) -> Result<(), CodegenError> {
    reserve(out, 6)?;
    out.extend_from_slice(&[0x48, 0x25]);
    out.extend_from_slice(&imm.to_le_bytes());
    Ok(())
}

fn emit_and_eax_imm32(out: &mut Vec<u8>, imm: i32) -> Result<(), CodegenError> {
    reserve(out, 5)?;
    out.push(0x25);
    out.extend_from_slice(&imm.to_le_bytes());
    Ok(())
}

fn emit_or_rax_imm32_sign_extended(out: &mut Vec<u8>, imm: i32) -> Result<(), CodegenError> {
    reserve(out, 6)?;
    out.extend_from_slice(&[0x48, 0x0D]);
    out.extend_from_slice(&imm.to_le_bytes());
    Ok(())
}

fn emit_or_eax_imm32(out: &mut Vec<u8>, imm: i32) -> Result<(), CodegenError> {
    reserve(out, 5)?;
    out.push(0x0D);
    out.extend_from_slice(&imm.to_le_bytes());
    Ok(())
}

fn emit_xor_rax_imm32_sign_extended(out: &mut Vec<u8>, imm: i32) -> Result<(), CodegenError> {
    reserve(out, 6)?;
    out.extend_from_slice(&[0x48, 0x35]);
    out.extend_from_slice(&imm.to_le_bytes());
    Ok(())
}

fn emit_xor_eax_imm32(out: &mut Vec<u8>, imm: i32) -> Result<(), CodegenError> {
    reserve(out, 5)?;
    out.push(0x35);
    out.extend_from_slice(&imm.to_le_bytes());
    Ok(())
}

fn emit_and_rax_rcx(out: &mut Vec<u8>) -> Result<(), CodegenError> {
    reserve(out, 3)?;
    out.extend_from_slice(&[0x48, 0x21, 0xC8]);
    Ok(())
}

fn emit_or_rax_rcx(out: &mut Vec<u8>) -> Result<(), CodegenError> {
    reserve(out, 3)?;
    out.extend_from_slice(&[0x48, 0x09, 0xC8]);
    Ok(())
}

fn emit_xor_rax_rcx(out: &mut Vec<u8>) -> Result<(), CodegenError> {
    reserve(out, 3)?;
    out.extend_from_slice(&[0x48, 0x31, 0xC8]);
    Ok(())
}

fn emit_shl_rax_cl(out: &mut Vec<u8>) -> Result<(), CodegenError> {
    reserve(out, 3)?;
    out.extend_from_slice(&[0x48, 0xD3, 0xE0]);
    Ok(())
}

fn emit_shl_eax_cl(out: &mut Vec<u8>) -> Result<(), CodegenError> {
    reserve(out, 2)?;
    out.extend_from_slice(&[0xD3, 0xE0]);
    Ok(())
}

fn emit_sar_rax_cl(out: &mut Vec<u8>) -> Result<(), CodegenError> {
    reserve(out, 3)?;
    out.extend_from_slice(&[0x48, 0xD3, 0xF8]);
    Ok(())
}

fn emit_sar_eax_cl(out: &mut Vec<u8>) -> Result<(), CodegenError> {
    reserve(out, 2)?;
    out.extend_from_slice(&[0xD3, 0xF8]);
    Ok(())
}

fn emit_shr_rax_cl(out: &mut Vec<u8>) -> Result<(), CodegenError> {
    reserve(out, 3)?;
    out.extend_from_slice(&[0x48, 0xD3, 0xE8]);
    Ok(())
}

fn emit_shr_eax_cl(out: &mut Vec<u8>) -> Result<(), CodegenError> {
    reserve(out, 2)?;
    out.extend_from_slice(&[0xD3, 0xE8]);
    Ok(())
}

fn emit_cmp_eax_ecx(out: &mut Vec<u8>) -> Result<(), CodegenError> {
    reserve(out, 2)?;
    out.extend_from_slice(&[0x39, 0xC8]);
    Ok(())
}

fn emit_cmp_rax_rcx(out: &mut Vec<u8>) -> Result<(), CodegenError> {
    reserve(out, 3)?;
    out.extend_from_slice(&[0x48, 0x39, 0xC8]);
    Ok(())
}

fn emit_ucomiss_xmm0_xmm1(out: &mut Vec<u8>) -> Result<(), CodegenError> {
    reserve(out, 3)?;
    out.extend_from_slice(&[0x0F, 0x2E, 0xC1]);
    Ok(())
}

fn emit_ucomisd_xmm0_xmm1(out: &mut Vec<u8>) -> Result<(), CodegenError> {
    reserve(out, 4)?;
    out.extend_from_slice(&[0x66, 0x0F, 0x2E, 0xC1]);
    Ok(())
}

fn emit_setcc_al(out: &mut Vec<u8>, cc_opcode_suffix: u8) -> Result<(), CodegenError> {
    reserve(out, 3)?;
    out.extend_from_slice(&[0x0F, cc_opcode_suffix, 0xC0]);
    Ok(())
}

fn emit_movzx_eax_al(out: &mut Vec<u8>) -> Result<(), CodegenError> {
    reserve(out, 3)?;
    out.extend_from_slice(&[0x0F, 0xB6, 0xC0]);
    Ok(())
}

fn emit_movd_xmm0_eax(out: &mut Vec<u8>) -> Result<(), CodegenError> {
    reserve(out, 4)?;
    out.extend_from_slice(&[0x66, 0x0F, 0x6E, 0xC0]);
    Ok(())
}

fn emit_movd_xmm1_ecx(out: &mut Vec<u8>) -> Result<(), CodegenError> {
    reserve(out, 4)?;
    out.extend_from_slice(&[0x66, 0x0F, 0x6E, 0xC9]);
    Ok(())
}

fn emit_movd_eax_xmm0(out: &mut Vec<u8>) -> Result<(), CodegenError> {
    reserve(out, 4)?;
    out.extend_from_slice(&[0x66, 0x0F, 0x7E, 0xC0]);
    Ok(())
}

fn emit_movq_xmm0_rax(out: &mut Vec<u8>) -> Result<(), CodegenError> {
    reserve(out, 5)?;
    out.extend_from_slice(&[0x66, 0x48, 0x0F, 0x6E, 0xC0]);
    Ok(())
}

fn emit_movq_xmm1_rcx(out: &mut Vec<u8>) -> Result<(), CodegenError> {
    reserve(out, 5)?;
    out.extend_from_slice(&[0x66, 0x48, 0x0F, 0x6E, 0xC9]);
    Ok(())
}

fn emit_movq_rax_xmm0(out: &mut Vec<u8>) -> Result<(), CodegenError> {
    reserve(out, 5)?;
    out.extend_from_slice(&[0x66, 0x48, 0x0F, 0x7E, 0xC0]);
    Ok(())
}

fn emit_cvtsi2ss_xmm0_eax(out: &mut Vec<u8>) -> Result<(), CodegenError> {
    reserve(out, 4)?;
    out.extend_from_slice(&[0xF3, 0x0F, 0x2A, 0xC0]);
    Ok(())
}

fn emit_cvtsi2ss_xmm0_rax(out: &mut Vec<u8>) -> Result<(), CodegenError> {
    reserve(out, 5)?;
    out.extend_from_slice(&[0xF3, 0x48, 0x0F, 0x2A, 0xC0]);
    Ok(())
}

fn emit_cvtsi2sd_xmm0_eax(out: &mut Vec<u8>) -> Result<(), CodegenError> {
    reserve(out, 4)?;
    out.extend_from_slice(&[0xF2, 0x0F, 0x2A, 0xC0]);
    Ok(())
}

fn emit_cvtsi2sd_xmm0_rax(out: &mut Vec<u8>) -> Result<(), CodegenError> {
    reserve(out, 5)?;
    out.extend_from_slice(&[0xF2, 0x48, 0x0F, 0x2A, 0xC0]);
    Ok(())
}

fn emit_cvttss2si_eax_xmm0(out: &mut Vec<u8>) -> Result<(), CodegenError> {
    reserve(out, 4)?;
    out.extend_from_slice(&[0xF3, 0x0F, 0x2C, 0xC0]);
    Ok(())
}

fn emit_cvttss2si_rax_xmm0(out: &mut Vec<u8>) -> Result<(), CodegenError> {
    reserve(out, 5)?;
    out.extend_from_slice(&[0xF3, 0x48, 0x0F, 0x2C, 0xC0]);
    Ok(())
}

fn emit_cvttsd2si_eax_xmm0(out: &mut Vec<u8>) -> Result<(), CodegenError> {
    reserve(out, 4)?;
    out.extend_from_slice(&[0xF2, 0x0F, 0x2C, 0xC0]);
    Ok(())
}

fn emit_cvttsd2si_rax_xmm0(out: &mut Vec<u8>) -> Result<(), CodegenError> {
    reserve(out, 5)?;
    out.extend_from_slice(&[0xF2, 0x48, 0x0F, 0x2C, 0xC0]);
    Ok(())
}

fn emit_cvtss2sd_xmm0_xmm0(out: &mut Vec<u8>) -> Result<(), CodegenError> {
    reserve(out, 4)?;
    out.extend_from_slice(&[0xF3, 0x0F, 0x5A, 0xC0]);
    Ok(())
}

fn emit_cvtsd2ss_xmm0_xmm0(out: &mut Vec<u8>) -> Result<(), CodegenError> {
    reserve(out, 4)?;
    out.extend_from_slice(&[0xF2, 0x0F, 0x5A, 0xC0]);
    Ok(())
}

fn emit_cdqe(out: &mut Vec<u8>) -> Result<(), CodegenError> {
    reserve(out, 2)?;
    out.extend_from_slice(&[0x48, 0x98]);
    Ok(())
}

fn emit_addss_xmm0_xmm1(out: &mut Vec<u8>) -> Result<(), CodegenError> {
    reserve(out, 4)?;
    out.extend_from_slice(&[0xF3, 0x0F, 0x58, 0xC1]);
    Ok(())
}

fn emit_subss_xmm0_xmm1(out: &mut Vec<u8>) -> Result<(), CodegenError> {
    reserve(out, 4)?;
    out.extend_from_slice(&[0xF3, 0x0F, 0x5C, 0xC1]);
    Ok(())
}

fn emit_mulss_xmm0_xmm1(out: &mut Vec<u8>) -> Result<(), CodegenError> {
    reserve(out, 4)?;
    out.extend_from_slice(&[0xF3, 0x0F, 0x59, 0xC1]);
    Ok(())
}

fn emit_divss_xmm0_xmm1(out: &mut Vec<u8>) -> Result<(), CodegenError> {
    reserve(out, 4)?;
    out.extend_from_slice(&[0xF3, 0x0F, 0x5E, 0xC1]);
    Ok(())
}

fn emit_addsd_xmm0_xmm1(out: &mut Vec<u8>) -> Result<(), CodegenError> {
    reserve(out, 4)?;
    out.extend_from_slice(&[0xF2, 0x0F, 0x58, 0xC1]);
    Ok(())
}

fn emit_subsd_xmm0_xmm1(out: &mut Vec<u8>) -> Result<(), CodegenError> {
    reserve(out, 4)?;
    out.extend_from_slice(&[0xF2, 0x0F, 0x5C, 0xC1]);
    Ok(())
}

fn emit_mulsd_xmm0_xmm1(out: &mut Vec<u8>) -> Result<(), CodegenError> {
    reserve(out, 4)?;
    out.extend_from_slice(&[0xF2, 0x0F, 0x59, 0xC1]);
    Ok(())
}

fn emit_divsd_xmm0_xmm1(out: &mut Vec<u8>) -> Result<(), CodegenError> {
    reserve(out, 4)?;
    out.extend_from_slice(&[0xF2, 0x0F, 0x5E, 0xC1]);
    Ok(())
}

/// `call rax` (near absolute-indirect through register).
fn emit_call_rax(out: &mut Vec<u8>) -> Result<(), CodegenError> {
    reserve(out, 2)?;
    out.extend_from_slice(&[0xFF, 0xD0]);
    Ok(())
}

fn emit_mov_rcx_rax(out: &mut Vec<u8>) -> Result<(), CodegenError> {
    reserve(out, 3)?;
    out.extend_from_slice(&[0x48, 0x89, 0xC1]);
    Ok(())
}

fn emit_mov_rax_rcx(out: &mut Vec<u8>) -> Result<(), CodegenError> {
    reserve(out, 3)?;
    out.extend_from_slice(&[0x48, 0x89, 0xC8]);
    Ok(())
}

/// `mov rax, [rcx]`
fn emit_mov_rax_ptr_rcx(out: &mut Vec<u8>) -> Result<(), CodegenError> {
    reserve(out, 3)?;
    out.extend_from_slice(&[0x48, 0x8B, 0x01]);
    Ok(())
}

/// `mov [rcx], rax`
fn emit_mov_ptr_rcx_rax(out: &mut Vec<u8>) -> Result<(), CodegenError> {
    reserve(out, 3)?;
    out.extend_from_slice(&[0x48, 0x89, 0x01]);
    Ok(())
}

fn emit_load_scalar_from_ptr_rcx(out: &mut Vec<u8>, ty: Type) -> Result<(), CodegenError> {
    match ty {
        Type::I32 | Type::F32 => {
            reserve(out, 2)?;
            out.extend_from_slice(&[0x8B, 0x01]); // mov eax, [rcx]
            Ok(())
        }
        Type::I64 | Type::F64 => emit_mov_rax_ptr_rcx(out),
        _ => Err(CodegenError::unsupported(
            "",
            "unsupported scalar load type in emitter",
        )),
    }
}

fn emit_store_scalar_to_ptr_rcx(out: &mut Vec<u8>, ty: Type) -> Result<(), CodegenError> {
    match ty {
        Type::I32 | Type::F32 => {
            reserve(out, 2)?;
            out.extend_from_slice(&[0x89, 0x01]); // mov [rcx], eax
            Ok(())
        }
        Type::I64 | Type::F64 => emit_mov_ptr_rcx_rax(out),
        _ => Err(CodegenError::unsupported(
            "",
            "unsupported scalar store type in emitter",
        )),
    }
}

fn emit_mfence(out: &mut Vec<u8>) -> Result<(), CodegenError> {
    reserve(out, 3)?;
    out.extend_from_slice(&[0x0F, 0xAE, 0xF0]);
    Ok(())
}

fn emit_sub_rsp_imm32(out: &mut Vec<u8>, imm: u32) -> Result<(), CodegenError> {
    reserve(out, 7)?;
    out.extend_from_slice(&[0x48, 0x81, 0xEC]);
    out.extend_from_slice(&imm.to_le_bytes());
    Ok(())
}

fn emit_add_rsp_imm32(out: &mut Vec<u8>, imm: u32) -> Result<(), CodegenError> {
    reserve(out, 7)?;
    out.extend_from_slice(&[0x48, 0x81, 0xC4]);
    out.extend_from_slice(&imm.to_le_bytes());
    Ok(())
}

fn emit_mov_eax_mem_rcx_disp8(out: &mut Vec<u8>, disp: i8) -> Result<(), CodegenError> {
    reserve(out, 3)?;
    out.extend_from_slice(&[0x8B, 0x41, disp as u8]);
    Ok(())
}

fn emit_mov_rax_mem_rcx_disp8(out: &mut Vec<u8>, disp: i8) -> Result<(), CodegenError> {
    reserve(out, 4)?;
    out.extend_from_slice(&[0x48, 0x8B, 0x41, disp as u8]);
    Ok(())
}

fn emit_mov_dword_rsp_disp8_eax(out: &mut Vec<u8>, disp: i8) -> Result<(), CodegenError> {
    reserve(out, 4)?;
    out.extend_from_slice(&[0x89, 0x44, 0x24, disp as u8]);
    Ok(())
}

fn emit_mov_qword_rsp_disp8_rax(out: &mut Vec<u8>, disp: i8) -> Result<(), CodegenError> {
    reserve(out, 5)?;
    out.extend_from_slice(&[0x48, 0x89, 0x44, 0x24, disp as u8]);
    Ok(())
}

fn emit_mov_eax_mem_rsp_disp8(out: &mut Vec<u8>, disp: i8) -> Result<(), CodegenError> {
    reserve(out, 4)?;
    out.extend_from_slice(&[0x8B, 0x44, 0x24, disp as u8]);
    Ok(())
}

fn emit_mov_rax_mem_rsp_disp8(out: &mut Vec<u8>, disp: i8) -> Result<(), CodegenError> {
    reserve(out, 5)?;
    out.extend_from_slice(&[0x48, 0x8B, 0x44, 0x24, disp as u8]);
    Ok(())
}

fn emit_mov_dword_rcx_disp8_eax(out: &mut Vec<u8>, disp: i8) -> Result<(), CodegenError> {
    reserve(out, 3)?;
    out.extend_from_slice(&[0x89, 0x41, disp as u8]);
    Ok(())
}

fn emit_mov_qword_rcx_disp8_rax(out: &mut Vec<u8>, disp: i8) -> Result<(), CodegenError> {
    reserve(out, 4)?;
    out.extend_from_slice(&[0x48, 0x89, 0x41, disp as u8]);
    Ok(())
}

fn emit_movdqu_xmm0_mem_rsp0(out: &mut Vec<u8>) -> Result<(), CodegenError> {
    reserve(out, 5)?;
    out.extend_from_slice(&[0xF3, 0x0F, 0x6F, 0x04, 0x24]);
    Ok(())
}

fn emit_movdqu_xmm1_mem_rsp0(out: &mut Vec<u8>) -> Result<(), CodegenError> {
    reserve(out, 6)?;
    out.extend_from_slice(&[0xF3, 0x0F, 0x6F, 0x4C, 0x24, 0x00]);
    Ok(())
}

fn emit_movdqu_mem_rsp0_xmm0(out: &mut Vec<u8>) -> Result<(), CodegenError> {
    reserve(out, 5)?;
    out.extend_from_slice(&[0xF3, 0x0F, 0x7F, 0x04, 0x24]);
    Ok(())
}

fn emit_movups_xmm0_mem_rcx(out: &mut Vec<u8>) -> Result<(), CodegenError> {
    reserve(out, 4)?;
    out.extend_from_slice(&[0xF3, 0x0F, 0x10, 0x01]);
    Ok(())
}

fn emit_movups_xmm1_mem_rcx(out: &mut Vec<u8>) -> Result<(), CodegenError> {
    reserve(out, 4)?;
    out.extend_from_slice(&[0xF3, 0x0F, 0x10, 0x09]);
    Ok(())
}

fn emit_movups_mem_rcx_xmm0(out: &mut Vec<u8>) -> Result<(), CodegenError> {
    reserve(out, 4)?;
    out.extend_from_slice(&[0xF3, 0x0F, 0x11, 0x01]);
    Ok(())
}

fn emit_shufps_xmm0_xmm0_imm8(out: &mut Vec<u8>, imm: u8) -> Result<(), CodegenError> {
    reserve(out, 5)?;
    out.extend_from_slice(&[0x0F, 0xC0, 0xC0, imm]);
    Ok(())
}

fn emit_shufps_xmm1_xmm1_imm8(out: &mut Vec<u8>, imm: u8) -> Result<(), CodegenError> {
    reserve(out, 5)?;
    out.extend_from_slice(&[0x0F, 0xC0, 0xC9, imm]);
    Ok(())
}

fn emit_pshufd_xmm0_xmm0_imm8(out: &mut Vec<u8>, imm: u8) -> Result<(), CodegenError> {
    reserve(out, 6)?;
    out.extend_from_slice(&[0x66, 0x0F, 0x70, 0xC0, imm]);
    Ok(())
}

fn emit_pshufd_xmm1_xmm1_imm8(out: &mut Vec<u8>, imm: u8) -> Result<(), CodegenError> {
    reserve(out, 6)?;
    out.extend_from_slice(&[0x66, 0x0F, 0x70, 0xC9, imm]);
    Ok(())
}

fn emit_punpcklqdq_xmm0_xmm0(out: &mut Vec<u8>) -> Result<(), CodegenError> {
    reserve(out, 4)?;
    out.extend_from_slice(&[0x66, 0x0F, 0x6C, 0xC0]);
    Ok(())
}

fn emit_punpcklqdq_xmm1_xmm1(out: &mut Vec<u8>) -> Result<(), CodegenError> {
    reserve(out, 4)?;
    out.extend_from_slice(&[0x66, 0x0F, 0x6C, 0xC9]);
    Ok(())
}

fn emit_movd_xmm1_eax(out: &mut Vec<u8>) -> Result<(), CodegenError> {
    reserve(out, 4)?;
    out.extend_from_slice(&[0x66, 0x0F, 0x6E, 0xC8]);
    Ok(())
}

fn emit_movq_xmm1_rax(out: &mut Vec<u8>) -> Result<(), CodegenError> {
    reserve(out, 5)?;
    out.extend_from_slice(&[0x66, 0x48, 0x0F, 0x6E, 0xC8]);
    Ok(())
}

fn emit_addps_xmm0_xmm1(out: &mut Vec<u8>) -> Result<(), CodegenError> {
    reserve(out, 3)?;
    out.extend_from_slice(&[0x0F, 0x58, 0xC1]);
    Ok(())
}

fn emit_subps_xmm0_xmm1(out: &mut Vec<u8>) -> Result<(), CodegenError> {
    reserve(out, 3)?;
    out.extend_from_slice(&[0x0F, 0x5C, 0xC1]);
    Ok(())
}

fn emit_mulps_xmm0_xmm1(out: &mut Vec<u8>) -> Result<(), CodegenError> {
    reserve(out, 3)?;
    out.extend_from_slice(&[0x0F, 0x59, 0xC1]);
    Ok(())
}

fn emit_addpd_xmm0_xmm1(out: &mut Vec<u8>) -> Result<(), CodegenError> {
    reserve(out, 4)?;
    out.extend_from_slice(&[0x66, 0x0F, 0x58, 0xC1]);
    Ok(())
}

fn emit_subpd_xmm0_xmm1(out: &mut Vec<u8>) -> Result<(), CodegenError> {
    reserve(out, 4)?;
    out.extend_from_slice(&[0x66, 0x0F, 0x5C, 0xC1]);
    Ok(())
}

fn emit_mulpd_xmm0_xmm1(out: &mut Vec<u8>) -> Result<(), CodegenError> {
    reserve(out, 4)?;
    out.extend_from_slice(&[0x66, 0x0F, 0x59, 0xC1]);
    Ok(())
}

fn emit_paddd_xmm0_xmm1(out: &mut Vec<u8>) -> Result<(), CodegenError> {
    reserve(out, 4)?;
    out.extend_from_slice(&[0x66, 0x0F, 0xFE, 0xC1]);
    Ok(())
}

fn emit_psubd_xmm0_xmm1(out: &mut Vec<u8>) -> Result<(), CodegenError> {
    reserve(out, 4)?;
    out.extend_from_slice(&[0x66, 0x0F, 0xFA, 0xC1]);
    Ok(())
}

fn emit_paddq_xmm0_xmm1(out: &mut Vec<u8>) -> Result<(), CodegenError> {
    reserve(out, 4)?;
    out.extend_from_slice(&[0x66, 0x0F, 0xD4, 0xC1]);
    Ok(())
}

fn emit_psubq_xmm0_xmm1(out: &mut Vec<u8>) -> Result<(), CodegenError> {
    reserve(out, 4)?;
    out.extend_from_slice(&[0x66, 0x0F, 0xFB, 0xC1]);
    Ok(())
}

fn emit_imul_eax_ebx(out: &mut Vec<u8>) -> Result<(), CodegenError> {
    reserve(out, 3)?;
    out.extend_from_slice(&[0x0F, 0xAF, 0xC3]);
    Ok(())
}

fn emit_imul_rax_rbx(out: &mut Vec<u8>) -> Result<(), CodegenError> {
    reserve(out, 4)?;
    out.extend_from_slice(&[0x48, 0x0F, 0xAF, 0xC3]);
    Ok(())
}

fn emit_mov_rbx_mem_rsp_disp8(out: &mut Vec<u8>, disp: i8) -> Result<(), CodegenError> {
    reserve(out, 5)?;
    out.extend_from_slice(&[0x48, 0x8B, 0x5C, 0x24, disp as u8]);
    Ok(())
}

fn emit_mov_ebx_mem_rsp_disp8(out: &mut Vec<u8>, disp: i8) -> Result<(), CodegenError> {
    reserve(out, 4)?;
    out.extend_from_slice(&[0x8B, 0x5C, 0x24, disp as u8]);
    Ok(())
}

fn emit_add_eax_ebx(out: &mut Vec<u8>) -> Result<(), CodegenError> {
    reserve(out, 2)?;
    out.extend_from_slice(&[0x01, 0xD8]);
    Ok(())
}

fn emit_sub_eax_ebx(out: &mut Vec<u8>) -> Result<(), CodegenError> {
    reserve(out, 2)?;
    out.extend_from_slice(&[0x29, 0xD8]);
    Ok(())
}

fn emit_add_rax_rbx(out: &mut Vec<u8>) -> Result<(), CodegenError> {
    reserve(out, 3)?;
    out.extend_from_slice(&[0x48, 0x01, 0xD8]);
    Ok(())
}

fn emit_sub_rax_rbx(out: &mut Vec<u8>) -> Result<(), CodegenError> {
    reserve(out, 3)?;
    out.extend_from_slice(&[0x48, 0x29, 0xD8]);
    Ok(())
}

fn emit_movss_xmm2_mem_rsp_disp8(out: &mut Vec<u8>, disp: i8) -> Result<(), CodegenError> {
    reserve(out, 6)?;
    out.extend_from_slice(&[0xF3, 0x0F, 0x10, 0x54, 0x24, disp as u8]);
    Ok(())
}

fn emit_movss_xmm3_mem_rsp_disp8(out: &mut Vec<u8>, disp: i8) -> Result<(), CodegenError> {
    reserve(out, 6)?;
    out.extend_from_slice(&[0xF3, 0x0F, 0x10, 0x5C, 0x24, disp as u8]);
    Ok(())
}

fn emit_addss_xmm2_xmm3(out: &mut Vec<u8>) -> Result<(), CodegenError> {
    reserve(out, 4)?;
    out.extend_from_slice(&[0xF3, 0x0F, 0x58, 0xD3]);
    Ok(())
}

fn emit_subss_xmm2_xmm3(out: &mut Vec<u8>) -> Result<(), CodegenError> {
    reserve(out, 4)?;
    out.extend_from_slice(&[0xF3, 0x0F, 0x5C, 0xD3]);
    Ok(())
}

fn emit_mulss_xmm2_xmm3(out: &mut Vec<u8>) -> Result<(), CodegenError> {
    reserve(out, 4)?;
    out.extend_from_slice(&[0xF3, 0x0F, 0x59, 0xD3]);
    Ok(())
}

fn emit_movss_mem_rsp_disp8_xmm2(out: &mut Vec<u8>, disp: i8) -> Result<(), CodegenError> {
    reserve(out, 6)?;
    out.extend_from_slice(&[0xF3, 0x0F, 0x11, 0x54, 0x24, disp as u8]);
    Ok(())
}

fn emit_movsd_xmm2_mem_rsp_disp8(out: &mut Vec<u8>, disp: i8) -> Result<(), CodegenError> {
    reserve(out, 6)?;
    out.extend_from_slice(&[0xF2, 0x0F, 0x10, 0x54, 0x24, disp as u8]);
    Ok(())
}

fn emit_movsd_xmm3_mem_rsp_disp8(out: &mut Vec<u8>, disp: i8) -> Result<(), CodegenError> {
    reserve(out, 6)?;
    out.extend_from_slice(&[0xF2, 0x0F, 0x10, 0x5C, 0x24, disp as u8]);
    Ok(())
}

fn emit_addsd_xmm2_xmm3(out: &mut Vec<u8>) -> Result<(), CodegenError> {
    reserve(out, 4)?;
    out.extend_from_slice(&[0xF2, 0x0F, 0x58, 0xD3]);
    Ok(())
}

fn emit_subsd_xmm2_xmm3(out: &mut Vec<u8>) -> Result<(), CodegenError> {
    reserve(out, 4)?;
    out.extend_from_slice(&[0xF2, 0x0F, 0x5C, 0xD3]);
    Ok(())
}

fn emit_mulsd_xmm2_xmm3(out: &mut Vec<u8>) -> Result<(), CodegenError> {
    reserve(out, 4)?;
    out.extend_from_slice(&[0xF2, 0x0F, 0x59, 0xD3]);
    Ok(())
}

fn emit_movsd_mem_rsp_disp8_xmm2(out: &mut Vec<u8>, disp: i8) -> Result<(), CodegenError> {
    reserve(out, 6)?;
    out.extend_from_slice(&[0xF2, 0x0F, 0x11, 0x54, 0x24, disp as u8]);
    Ok(())
}

fn emit_movdqu_mem_rsp_disp8_xmm1(out: &mut Vec<u8>, disp: i8) -> Result<(), CodegenError> {
    reserve(out, 6)?;
    out.extend_from_slice(&[0xF3, 0x0F, 0x7F, 0x4C, 0x24, disp as u8]);
    Ok(())
}

fn emit_movdqu_xmm0_mem_rsp_disp8(out: &mut Vec<u8>, disp: i8) -> Result<(), CodegenError> {
    reserve(out, 6)?;
    out.extend_from_slice(&[0xF3, 0x0F, 0x6F, 0x44, 0x24, disp as u8]);
    Ok(())
}

fn emit_vector_binop_native_xmm0_xmm1(
    function_name: &str,
    out: &mut Vec<u8>,
    desc: VectorDesc,
    binop: Opcode,
) -> Result<(), CodegenError> {
    match (desc.elem, &binop) {
        (VectorElem::F32, Opcode::VAdd) => emit_addps_xmm0_xmm1(out),
        (VectorElem::F32, Opcode::VSub) => emit_subps_xmm0_xmm1(out),
        (VectorElem::F32, Opcode::VMul) => emit_mulps_xmm0_xmm1(out),
        (VectorElem::F64, Opcode::VAdd) => emit_addpd_xmm0_xmm1(out),
        (VectorElem::F64, Opcode::VSub) => emit_subpd_xmm0_xmm1(out),
        (VectorElem::F64, Opcode::VMul) => emit_mulpd_xmm0_xmm1(out),
        (VectorElem::I32, Opcode::VAdd) => emit_paddd_xmm0_xmm1(out),
        (VectorElem::I32, Opcode::VSub) => emit_psubd_xmm0_xmm1(out),
        (VectorElem::I64, Opcode::VAdd) => emit_paddq_xmm0_xmm1(out),
        (VectorElem::I64, Opcode::VSub) => emit_psubq_xmm0_xmm1(out),
        (VectorElem::I32 | VectorElem::I64, Opcode::VMul) => Err(CodegenError::unsupported(
            function_name,
            "tier-0 internal: integer `VMul` must use scalar lane lowering",
        )),
        _ => Err(CodegenError::unsupported(
            function_name,
            format!(
                "tier-0 native vector lowering does not support {:?} with {:?}",
                &binop, desc.elem
            ),
        )),
    }
}

fn emit_vector_binop_scalar_fallback(
    function_name: &str,
    out: &mut Vec<u8>,
    desc: VectorDesc,
    binop: Opcode,
) -> Result<(), CodegenError> {
    let lane_w = match desc.elem {
        VectorElem::I32 | VectorElem::F32 => 4usize,
        VectorElem::I64 | VectorElem::F64 => 8usize,
    };
    if lane_w * desc.lanes as usize != 16 {
        return Err(CodegenError::unsupported(
            function_name,
            "tier-0 vector binop scalar fallback expects 16-byte vectors",
        ));
    }
    emit_sub_rsp_imm32(out, 48)?;
    emit_movdqu_mem_rsp0_xmm0(out)?;
    emit_movdqu_mem_rsp_disp8_xmm1(out, 16)?;
    for lane in 0..desc.lanes as usize {
        let off = (lane * lane_w) as i8;
        let dst = (32 + lane * lane_w) as i8;
        match (desc.elem, &binop) {
            (VectorElem::I32, Opcode::VAdd) => {
                emit_mov_eax_mem_rsp_disp8(out, off)?;
                emit_mov_ebx_mem_rsp_disp8(out, 16 + off)?;
                emit_add_eax_ebx(out)?;
                emit_mov_dword_rsp_disp8_eax(out, dst)?;
            }
            (VectorElem::I32, Opcode::VSub) => {
                emit_mov_eax_mem_rsp_disp8(out, off)?;
                emit_mov_ebx_mem_rsp_disp8(out, 16 + off)?;
                emit_sub_eax_ebx(out)?;
                emit_mov_dword_rsp_disp8_eax(out, dst)?;
            }
            (VectorElem::I32, Opcode::VMul) => {
                emit_mov_eax_mem_rsp_disp8(out, off)?;
                emit_mov_ebx_mem_rsp_disp8(out, 16 + off)?;
                emit_imul_eax_ebx(out)?;
                emit_mov_dword_rsp_disp8_eax(out, dst)?;
            }
            (VectorElem::I64, Opcode::VAdd) => {
                emit_mov_rax_mem_rsp_disp8(out, off)?;
                emit_mov_rbx_mem_rsp_disp8(out, 16 + off)?;
                emit_add_rax_rbx(out)?;
                emit_mov_qword_rsp_disp8_rax(out, dst)?;
            }
            (VectorElem::I64, Opcode::VSub) => {
                emit_mov_rax_mem_rsp_disp8(out, off)?;
                emit_mov_rbx_mem_rsp_disp8(out, 16 + off)?;
                emit_sub_rax_rbx(out)?;
                emit_mov_qword_rsp_disp8_rax(out, dst)?;
            }
            (VectorElem::I64, Opcode::VMul) => {
                emit_mov_rax_mem_rsp_disp8(out, off)?;
                emit_mov_rbx_mem_rsp_disp8(out, 16 + off)?;
                emit_imul_rax_rbx(out)?;
                emit_mov_qword_rsp_disp8_rax(out, dst)?;
            }
            (VectorElem::F32, Opcode::VAdd) => {
                emit_movss_xmm2_mem_rsp_disp8(out, off)?;
                emit_movss_xmm3_mem_rsp_disp8(out, 16 + off)?;
                emit_addss_xmm2_xmm3(out)?;
                emit_movss_mem_rsp_disp8_xmm2(out, dst)?;
            }
            (VectorElem::F32, Opcode::VSub) => {
                emit_movss_xmm2_mem_rsp_disp8(out, off)?;
                emit_movss_xmm3_mem_rsp_disp8(out, 16 + off)?;
                emit_subss_xmm2_xmm3(out)?;
                emit_movss_mem_rsp_disp8_xmm2(out, dst)?;
            }
            (VectorElem::F32, Opcode::VMul) => {
                emit_movss_xmm2_mem_rsp_disp8(out, off)?;
                emit_movss_xmm3_mem_rsp_disp8(out, 16 + off)?;
                emit_mulss_xmm2_xmm3(out)?;
                emit_movss_mem_rsp_disp8_xmm2(out, dst)?;
            }
            (VectorElem::F64, Opcode::VAdd) => {
                emit_movsd_xmm2_mem_rsp_disp8(out, off)?;
                emit_movsd_xmm3_mem_rsp_disp8(out, 16 + off)?;
                emit_addsd_xmm2_xmm3(out)?;
                emit_movsd_mem_rsp_disp8_xmm2(out, dst)?;
            }
            (VectorElem::F64, Opcode::VSub) => {
                emit_movsd_xmm2_mem_rsp_disp8(out, off)?;
                emit_movsd_xmm3_mem_rsp_disp8(out, 16 + off)?;
                emit_subsd_xmm2_xmm3(out)?;
                emit_movsd_mem_rsp_disp8_xmm2(out, dst)?;
            }
            (VectorElem::F64, Opcode::VMul) => {
                emit_movsd_xmm2_mem_rsp_disp8(out, off)?;
                emit_movsd_xmm3_mem_rsp_disp8(out, 16 + off)?;
                emit_mulsd_xmm2_xmm3(out)?;
                emit_movsd_mem_rsp_disp8_xmm2(out, dst)?;
            }
            _ => {
                return Err(CodegenError::unsupported(
                    function_name,
                    format!(
                        "tier-0 vector binop scalar fallback: {:?} not supported for {:?}",
                        &binop, desc.elem
                    ),
                ));
            }
        }
    }
    emit_movdqu_xmm0_mem_rsp_disp8(out, 32)?;
    emit_add_rsp_imm32(out, 48)?;
    Ok(())
}

fn emit_vload_into_xmm0(
    function_name: &str,
    out: &mut Vec<u8>,
    desc: VectorDesc,
    config: &LoweringConfig,
) -> Result<(), CodegenError> {
    if config.prefer_vector_simd_native {
        emit_movups_xmm0_mem_rcx(out)?;
    } else {
        emit_vload_scalar_lane_fallback(function_name, out, desc)?;
    }
    Ok(())
}

fn emit_vstore_from_xmm0(
    function_name: &str,
    out: &mut Vec<u8>,
    desc: VectorDesc,
    config: &LoweringConfig,
) -> Result<(), CodegenError> {
    if config.prefer_vector_simd_native {
        emit_movups_mem_rcx_xmm0(out)?;
    } else {
        emit_vstore_scalar_lane_fallback(function_name, out, desc)?;
    }
    Ok(())
}

fn emit_vload_scalar_lane_fallback(
    function_name: &str,
    out: &mut Vec<u8>,
    desc: VectorDesc,
) -> Result<(), CodegenError> {
    let lane_w = match desc.elem {
        VectorElem::I32 | VectorElem::F32 => 4,
        VectorElem::I64 | VectorElem::F64 => 8,
    };
    let total = lane_w * desc.lanes as usize;
    if total > 16 {
        return Err(CodegenError::unsupported(
            function_name,
            "tier-0 scalar vload fallback internal size error",
        ));
    }
    emit_sub_rsp_imm32(out, 16)?;
    for lane in 0..desc.lanes as usize {
        let disp = (lane * lane_w) as i8;
        match desc.elem {
            VectorElem::I32 | VectorElem::F32 => emit_mov_eax_mem_rcx_disp8(out, disp)?,
            VectorElem::I64 | VectorElem::F64 => emit_mov_rax_mem_rcx_disp8(out, disp)?,
        }
        let sdisp = (lane * lane_w) as i8;
        match desc.elem {
            VectorElem::I32 | VectorElem::F32 => emit_mov_dword_rsp_disp8_eax(out, sdisp)?,
            VectorElem::I64 | VectorElem::F64 => emit_mov_qword_rsp_disp8_rax(out, sdisp)?,
        }
    }
    emit_movdqu_xmm0_mem_rsp0(out)?;
    emit_add_rsp_imm32(out, 16)?;
    Ok(())
}

fn emit_vstore_scalar_lane_fallback(
    _function_name: &str,
    out: &mut Vec<u8>,
    desc: VectorDesc,
) -> Result<(), CodegenError> {
    let lane_w = match desc.elem {
        VectorElem::I32 | VectorElem::F32 => 4,
        VectorElem::I64 | VectorElem::F64 => 8,
    };
    emit_sub_rsp_imm32(out, 16)?;
    emit_movdqu_mem_rsp0_xmm0(out)?;
    for lane in 0..desc.lanes as usize {
        let sdisp = (lane * lane_w) as i8;
        let cdisp = (lane * lane_w) as i8;
        match desc.elem {
            VectorElem::I32 | VectorElem::F32 => {
                emit_mov_eax_mem_rsp_disp8(out, sdisp)?;
                emit_mov_dword_rcx_disp8_eax(out, cdisp)?;
            }
            VectorElem::I64 | VectorElem::F64 => {
                emit_mov_rax_mem_rsp_disp8(out, sdisp)?;
                emit_mov_qword_rcx_disp8_rax(out, cdisp)?;
            }
        }
    }
    emit_add_rsp_imm32(out, 16)?;
    Ok(())
}

fn emit_vbroadcast_splat_current_rax_eax_into_xmm0(
    out: &mut Vec<u8>,
    desc: VectorDesc,
    config: &LoweringConfig,
) -> Result<(), CodegenError> {
    if config.prefer_vector_simd_native {
        match desc.elem {
            VectorElem::F32 => {
                emit_movd_xmm0_eax(out)?;
                emit_shufps_xmm0_xmm0_imm8(out, 0x00)?;
            }
            VectorElem::I32 => {
                emit_movd_xmm0_eax(out)?;
                emit_pshufd_xmm0_xmm0_imm8(out, 0x00)?;
            }
            VectorElem::F64 | VectorElem::I64 => {
                emit_movq_xmm0_rax(out)?;
                emit_punpcklqdq_xmm0_xmm0(out)?;
            }
        }
    } else {
        emit_vbroadcast_scalar_stack_splat_xmm0(out, desc)?;
    }
    Ok(())
}

fn emit_vbroadcast_splat_current_rax_eax_into_xmm1(
    out: &mut Vec<u8>,
    desc: VectorDesc,
    config: &LoweringConfig,
) -> Result<(), CodegenError> {
    if config.prefer_vector_simd_native {
        match desc.elem {
            VectorElem::F32 => {
                emit_movd_xmm1_eax(out)?;
                emit_shufps_xmm1_xmm1_imm8(out, 0x00)?;
            }
            VectorElem::I32 => {
                emit_movd_xmm1_eax(out)?;
                emit_pshufd_xmm1_xmm1_imm8(out, 0x00)?;
            }
            VectorElem::F64 | VectorElem::I64 => {
                emit_movq_xmm1_rax(out)?;
                emit_punpcklqdq_xmm1_xmm1(out)?;
            }
        }
    } else {
        emit_vbroadcast_scalar_stack_splat_xmm1(out, desc)?;
    }
    Ok(())
}

fn emit_vbroadcast_scalar_stack_splat_xmm0(
    out: &mut Vec<u8>,
    desc: VectorDesc,
) -> Result<(), CodegenError> {
    let lane_w = match desc.elem {
        VectorElem::I32 | VectorElem::F32 => 4,
        VectorElem::I64 | VectorElem::F64 => 8,
    };
    emit_sub_rsp_imm32(out, 16)?;
    for lane in 0..desc.lanes as usize {
        let sdisp = (lane * lane_w) as i8;
        match desc.elem {
            VectorElem::I32 | VectorElem::F32 => emit_mov_dword_rsp_disp8_eax(out, sdisp)?,
            VectorElem::I64 | VectorElem::F64 => emit_mov_qword_rsp_disp8_rax(out, sdisp)?,
        }
    }
    emit_movdqu_xmm0_mem_rsp0(out)?;
    emit_add_rsp_imm32(out, 16)?;
    Ok(())
}

fn emit_vbroadcast_scalar_stack_splat_xmm1(
    out: &mut Vec<u8>,
    desc: VectorDesc,
) -> Result<(), CodegenError> {
    let lane_w = match desc.elem {
        VectorElem::I32 | VectorElem::F32 => 4,
        VectorElem::I64 | VectorElem::F64 => 8,
    };
    emit_sub_rsp_imm32(out, 16)?;
    for lane in 0..desc.lanes as usize {
        let sdisp = (lane * lane_w) as i8;
        match desc.elem {
            VectorElem::I32 | VectorElem::F32 => emit_mov_dword_rsp_disp8_eax(out, sdisp)?,
            VectorElem::I64 | VectorElem::F64 => emit_mov_qword_rsp_disp8_rax(out, sdisp)?,
        }
    }
    emit_movdqu_xmm1_mem_rsp0(out)?;
    emit_add_rsp_imm32(out, 16)?;
    Ok(())
}

/// `movabs rax, 0` with a [`Relocation`] covering the 8-byte immediate (offset of first imm byte).
fn emit_mov_rax_imm64_reloc_placeholder(
    out: &mut Vec<u8>,
    relocations: &mut Vec<Relocation>,
    symbol: String,
) -> Result<(), CodegenError> {
    reserve(out, 10)?;
    out.extend_from_slice(&[0x48, 0xB8]);
    let offset = out.len() as u64;
    out.extend_from_slice(&0i64.to_le_bytes());
    relocations.push(Relocation { offset, symbol });
    Ok(())
}

/// `movabs rcx, 0` with relocation on the 8-byte immediate.
fn emit_mov_rcx_imm64_reloc_placeholder(
    out: &mut Vec<u8>,
    relocations: &mut Vec<Relocation>,
    symbol: String,
) -> Result<(), CodegenError> {
    reserve(out, 10)?;
    out.extend_from_slice(&[0x48, 0xB9]);
    let offset = out.len() as u64;
    out.extend_from_slice(&0i64.to_le_bytes());
    relocations.push(Relocation { offset, symbol });
    Ok(())
}

/// `movabs rdx, 0` with relocation on the 8-byte immediate.
fn emit_mov_rdx_imm64_reloc_placeholder(
    out: &mut Vec<u8>,
    relocations: &mut Vec<Relocation>,
    symbol: String,
) -> Result<(), CodegenError> {
    reserve(out, 10)?;
    out.extend_from_slice(&[0x48, 0xBA]);
    let offset = out.len() as u64;
    out.extend_from_slice(&0i64.to_le_bytes());
    relocations.push(Relocation { offset, symbol });
    Ok(())
}

fn emit_ret_maybe_mb_phi(out: &mut Vec<u8>, config: &LoweringConfig) -> Result<(), CodegenError> {
    if config.multiblock_phi_ret.is_some() {
        reserve(out, 4)?;
        // `mov rsp, rbp` then `pop rbp` — tears down the tier-0 multi-block phi frame prologue.
        out.extend_from_slice(&[0x48, 0x89, 0xEC, 0x5D]);
    }
    emit_ret(out)
}

fn emit_ret(out: &mut Vec<u8>) -> Result<(), CodegenError> {
    reserve(out, 1)?;
    out.push(0xC3);
    Ok(())
}

fn reserve(out: &Vec<u8>, additional: usize) -> Result<(), CodegenError> {
    if out.len().saturating_add(additional) > MAX_EMITTED_BYTES {
        return Err(CodegenError::Unsupported {
            function_name: String::new(),
            message: format!("machine code size would exceed limit ({MAX_EMITTED_BYTES} bytes)"),
        });
    }
    Ok(())
}
