//! Verification orchestration over the IR graph.

use crate::diagnostics::{VerifyError, VerifyLocation, code};
use orchid_ir::block::Block;
use orchid_ir::block::BlockId;
use orchid_ir::graph::SymbolGraph;
use orchid_ir::instruction::{Opcode, Operand};
use orchid_ir::types::{Type, VectorElem};
use orchid_ir::value::ValueId;
use std::collections::{HashMap, HashSet};

#[derive(Debug, Default, Clone)]
pub struct Verifier;

impl Verifier {
    pub fn verify(&self, graph: &SymbolGraph) -> Result<(), VerifyError> {
        for namespace in graph.namespaces() {
            if namespace.name().is_empty() {
                return Err(VerifyError::new(
                    code::MODULE_NAME_EMPTY,
                    "namespace name cannot be empty",
                ));
            }
        }

        for symbol in graph.symbols() {
            if let orchid_ir::SymbolData::Constant(c) = symbol.data() {
                if let orchid_ir::ConstantValue::Bytes(_) = c.value() {
                    if !matches!(c.ty(), orchid_ir::types::Type::RawPtr | orchid_ir::types::Type::CapPtr)
                    {
                        return Err(VerifyError::new(
                            code::CONSTANT_BYTES_TYPE_INVALID,
                            format!(
                                "constant symbol {:?} uses `Bytes` payload but type is {:?} (expected RawPtr or CapPtr)",
                                symbol.id(),
                                c.ty()
                            ),
                        ));
                    }
                }
            }
        }

        let functions: Vec<_> = graph
            .symbols()
            .iter()
            .filter_map(|symbol| match symbol.data() {
                orchid_ir::SymbolData::Function(function) => Some(function),
                _ => None,
            })
            .collect();

        let mut function_names = HashSet::new();
        for (function_index, function) in functions.iter().enumerate() {
            let function_name = function.name().to_string();
            let block_ids: HashSet<BlockId> =
                function.blocks().iter().map(|block| block.id()).collect();
            let predecessor_map = build_predecessor_map(function.blocks(), &block_ids);
            let dominators = compute_dominators(function.blocks(), &predecessor_map);
            let value_defs =
                collect_value_definitions(function.name(), function_index, function.blocks())?;
            if !function_names.insert(function.name()) {
                return Err(VerifyError::new(
                    code::DUPLICATE_FUNCTION_NAME,
                    format!("duplicate function name '{}'", function.name()),
                )
                .with_location(location(
                    Some(function_name),
                    Some(function_index),
                    None,
                    None,
                )));
            }

            if function.blocks().is_empty() {
                return Err(VerifyError::new(
                    code::FUNCTION_HAS_NO_BLOCKS,
                    format!(
                        "function '{}' must contain at least one block",
                        function.name()
                    ),
                )
                .with_location(location(
                    Some(function.name().to_string()),
                    Some(function_index),
                    None,
                    None,
                )));
            }

            for (block_index, block) in function.blocks().iter().enumerate() {
                validate_phi_placement(function.name(), function_index, block_index, block)?;

                let predecessors = predecessor_map
                    .get(&block.id())
                    .cloned()
                    .unwrap_or_default();
                if block.instructions().is_empty() {
                    return Err(VerifyError::new(
                        code::EMPTY_BLOCK,
                        format!(
                            "function '{}' contains an empty block {:?}",
                            function.name(),
                            block.id()
                        ),
                    )
                    .with_location(location(
                        Some(function.name().to_string()),
                        Some(function_index),
                        Some(block_index),
                        None,
                    )));
                }

                if !block.is_terminated() {
                    return Err(VerifyError::new(
                        code::BLOCK_MISSING_TERMINATOR,
                        format!(
                            "block {:?} in function '{}' is missing a terminator",
                            block.id(),
                            function.name()
                        ),
                    )
                    .with_location(location(
                        Some(function.name().to_string()),
                        Some(function_index),
                        Some(block_index),
                        None,
                    )));
                }

                for (index, instruction) in block.instructions().iter().enumerate() {
                    validate_instruction_semantics(
                        function.name(),
                        function_index,
                        block_index,
                        index,
                        block.id(),
                        &predecessors,
                        &block_ids,
                        &dominators,
                        &value_defs,
                        graph,
                        instruction,
                    )?;

                    let last = index + 1 == block.instructions().len();
                    if instruction.is_terminator() && !last {
                        return Err(VerifyError::new(
                            code::BLOCK_INSTRUCTION_AFTER_TERMINATOR,
                            format!(
                                "block {:?} in function '{}' has instructions after a terminator",
                                block.id(),
                                function.name()
                            ),
                        )
                        .with_location(location(
                            Some(function.name().to_string()),
                            Some(function_index),
                            Some(block_index),
                            Some(index),
                        )));
                    }
                }
            }
        }

        Ok(())
    }
}

fn validate_instruction_semantics(
    function_name: &str,
    function_index: usize,
    block_index: usize,
    instruction_index: usize,
    current_block_id: BlockId,
    predecessors: &HashSet<BlockId>,
    block_ids: &HashSet<BlockId>,
    dominators: &HashMap<BlockId, HashSet<BlockId>>,
    value_defs: &HashMap<ValueId, ValueDef>,
    graph: &SymbolGraph,
    instruction: &orchid_ir::instruction::Instruction,
) -> Result<(), VerifyError> {
    if matches!(
        instruction.opcode,
        Opcode::Br | Opcode::CondBr | Opcode::Ret
    ) && instruction.result.is_some()
    {
        return Err(VerifyError::new(
            code::RESULT_PRESENCE_INVALID,
            format!(
                "function '{}' has {:?} with unexpected result value",
                function_name, instruction.opcode
            ),
        )
        .with_location(location(
            Some(function_name.to_string()),
            Some(function_index),
            Some(block_index),
            Some(instruction_index),
        )));
    }

    // Memory op metadata is only meaningful for explicit memory instructions.
    if !matches!(
        instruction.opcode,
        Opcode::Load
            | Opcode::Store
            | Opcode::VLoad
            | Opcode::VStore
            | Opcode::AtomicAdd
            | Opcode::AtomicSub
            | Opcode::CmpXchg
    ) {
        if instruction.mem_flags != 0 || instruction.mem_order != 0 {
            return Err(VerifyError::new(
                code::OPERAND_KIND_INVALID,
                format!(
                    "function '{}' has {:?} with unexpected memory metadata (flags={} order={})",
                    function_name, instruction.opcode, instruction.mem_flags, instruction.mem_order
                ),
            )
            .with_location(location(
                Some(function_name.to_string()),
                Some(function_index),
                Some(block_index),
                Some(instruction_index),
            )));
        }
    }

    // Invariant: non-relaxed memory ordering (mem_order != 0) always implies an atomic access.
    // Without this, IR could encode "acquire/release/..." on a plain load/store bit-pattern.
    if matches!(
        instruction.opcode,
        Opcode::VLoad
            | Opcode::VStore
            | Opcode::AtomicAdd
            | Opcode::AtomicSub
            | Opcode::CmpXchg
    ) && instruction.mem_order != 0
        && (instruction.mem_flags & MEM_FLAG_ATOMIC) == 0
    {
        return Err(VerifyError::new(
            code::OPERAND_KIND_INVALID,
            format!(
                "function '{}' has {:?} with mem_order={} but MEM_FLAG_ATOMIC is not set (ordering implies atomic)",
                function_name, instruction.opcode, instruction.mem_order
            ),
        )
        .with_location(location(
            Some(function_name.to_string()),
            Some(function_index),
            Some(block_index),
            Some(instruction_index),
        )));
    }

    // `mem_align` is currently accepted for memory loads/stores.
    let mem_align_allowed = matches!(
        instruction.opcode,
        Opcode::Load | Opcode::Store | Opcode::VLoad | Opcode::VStore
    );
    if !mem_align_allowed && instruction.mem_align != 0 {
        return Err(VerifyError::new(
            code::OPERAND_KIND_INVALID,
            format!(
                "function '{}' has {:?} with unexpected mem_align={}",
                function_name, instruction.opcode, instruction.mem_align
            ),
        )
        .with_location(location(
            Some(function_name.to_string()),
            Some(function_index),
            Some(block_index),
            Some(instruction_index),
        )));
    }

    match instruction.opcode {
        Opcode::Add | Opcode::Sub | Opcode::Mul | Opcode::VAdd | Opcode::VSub | Opcode::VMul => {
            if instruction.operands.len() != 2 {
                return Err(VerifyError::new(
                    code::OPCODE_OPERAND_ARITY,
                    format!(
                        "function '{}' has {:?} with {} operands; expected 2",
                        function_name,
                        instruction.opcode,
                        instruction.operands.len()
                    ),
                )
                .with_location(location(
                    Some(function_name.to_string()),
                    Some(function_index),
                    Some(block_index),
                    Some(instruction_index),
                )));
            }

            let is_vector_op = matches!(
                instruction.opcode,
                Opcode::VAdd | Opcode::VSub | Opcode::VMul
            );
            if is_vector_op {
                if !is_vector_type(instruction.ty) {
                    return Err(VerifyError::new(
                        code::ARITHMETIC_RESULT_TYPE_INVALID,
                        format!(
                            "function '{}' has {:?} with invalid result type {:?}",
                            function_name, instruction.opcode, instruction.ty
                        ),
                    )
                    .with_location(location(
                        Some(function_name.to_string()),
                        Some(function_index),
                        Some(block_index),
                        Some(instruction_index),
                    )));
                }
            } else if !is_arithmetic_type(instruction.ty) {
                return Err(VerifyError::new(
                    code::ARITHMETIC_RESULT_TYPE_INVALID,
                    format!(
                        "function '{}' has {:?} with invalid result type {:?}",
                        function_name, instruction.opcode, instruction.ty
                    ),
                )
                .with_location(location(
                    Some(function_name.to_string()),
                    Some(function_index),
                    Some(block_index),
                    Some(instruction_index),
                )));
            }

            for operand in &instruction.operands {
                if !is_value_like_operand(operand) {
                    return Err(VerifyError::new(
                        code::OPERAND_KIND_INVALID,
                        format!(
                            "function '{}' has {:?} with non-value operand kind",
                            function_name, instruction.opcode
                        ),
                    )
                    .with_location(location(
                        Some(function_name.to_string()),
                        Some(function_index),
                        Some(block_index),
                        Some(instruction_index),
                    )));
                }

                validate_value_operand_domination(
                    function_name,
                    function_index,
                    block_index,
                    instruction_index,
                    current_block_id,
                    Some(instruction_index),
                    operand,
                    dominators,
                    value_defs,
                )?;
            }

            if is_vector_op {
                for operand in &instruction.operands {
                    let op_ty = operand_type(operand, value_defs, graph).ok_or_else(|| {
                        VerifyError::new(
                            code::OPERAND_KIND_INVALID,
                            format!(
                                "function '{}' has {:?} with untyped operand",
                                function_name, instruction.opcode
                            ),
                        )
                        .with_location(location(
                            Some(function_name.to_string()),
                            Some(function_index),
                            Some(block_index),
                            Some(instruction_index),
                        ))
                    })?;
                    if op_ty != instruction.ty {
                        return Err(VerifyError::new(
                            code::OPERAND_KIND_INVALID,
                            format!(
                                "function '{}' has {:?} whose operand type {:?} must match result type {:?}",
                                function_name, instruction.opcode, op_ty, instruction.ty
                            ),
                        )
                        .with_location(location(
                            Some(function_name.to_string()),
                            Some(function_index),
                            Some(block_index),
                            Some(instruction_index),
                        )));
                    }
                }
            }
        }
        Opcode::Div => {
            if instruction.operands.len() != 2 {
                return Err(VerifyError::new(
                    code::OPCODE_OPERAND_ARITY,
                    format!(
                        "function '{}' has {:?} with {} operands; expected 2",
                        function_name,
                        instruction.opcode,
                        instruction.operands.len()
                    ),
                )
                .with_location(location(
                    Some(function_name.to_string()),
                    Some(function_index),
                    Some(block_index),
                    Some(instruction_index),
                )));
            }

            if !is_arithmetic_type(instruction.ty) {
                return Err(VerifyError::new(
                    code::ARITHMETIC_RESULT_TYPE_INVALID,
                    format!(
                        "function '{}' has {:?} with invalid result type {:?}",
                        function_name, instruction.opcode, instruction.ty
                    ),
                )
                .with_location(location(
                    Some(function_name.to_string()),
                    Some(function_index),
                    Some(block_index),
                    Some(instruction_index),
                )));
            }

            for operand in &instruction.operands {
                if !is_value_like_operand(operand) {
                    return Err(VerifyError::new(
                        code::OPERAND_KIND_INVALID,
                        format!(
                            "function '{}' has {:?} with non-value operand kind",
                            function_name, instruction.opcode
                        ),
                    )
                    .with_location(location(
                        Some(function_name.to_string()),
                        Some(function_index),
                        Some(block_index),
                        Some(instruction_index),
                    )));
                }

                validate_value_operand_domination(
                    function_name,
                    function_index,
                    block_index,
                    instruction_index,
                    current_block_id,
                    Some(instruction_index),
                    operand,
                    dominators,
                    value_defs,
                )?;
            }
        }
        Opcode::DivU | Opcode::Mod | Opcode::ModU => {
            if instruction.operands.len() != 2 {
                return Err(VerifyError::new(
                    code::OPCODE_OPERAND_ARITY,
                    format!(
                        "function '{}' has {:?} with {} operands; expected 2",
                        function_name,
                        instruction.opcode,
                        instruction.operands.len()
                    ),
                )
                .with_location(location(
                    Some(function_name.to_string()),
                    Some(function_index),
                    Some(block_index),
                    Some(instruction_index),
                )));
            }

            if !is_int_type(instruction.ty) {
                return Err(VerifyError::new(
                    code::ARITHMETIC_RESULT_TYPE_INVALID,
                    format!(
                        "function '{}' has {:?} with invalid result type {:?}",
                        function_name, instruction.opcode, instruction.ty
                    ),
                )
                .with_location(location(
                    Some(function_name.to_string()),
                    Some(function_index),
                    Some(block_index),
                    Some(instruction_index),
                )));
            }

            for operand in &instruction.operands {
                if !is_value_like_operand(operand) {
                    return Err(VerifyError::new(
                        code::OPERAND_KIND_INVALID,
                        format!(
                            "function '{}' has {:?} with non-value operand kind",
                            function_name, instruction.opcode
                        ),
                    )
                    .with_location(location(
                        Some(function_name.to_string()),
                        Some(function_index),
                        Some(block_index),
                        Some(instruction_index),
                    )));
                }

                validate_value_operand_domination(
                    function_name,
                    function_index,
                    block_index,
                    instruction_index,
                    current_block_id,
                    Some(instruction_index),
                    operand,
                    dominators,
                    value_defs,
                )?;
            }
        }
        Opcode::Shr | Opcode::ShrU => {
            if instruction.operands.len() != 2 {
                return Err(VerifyError::new(
                    code::OPCODE_OPERAND_ARITY,
                    format!(
                        "function '{}' has {:?} with {} operands; expected 2",
                        function_name,
                        instruction.opcode,
                        instruction.operands.len()
                    ),
                )
                .with_location(location(
                    Some(function_name.to_string()),
                    Some(function_index),
                    Some(block_index),
                    Some(instruction_index),
                )));
            }

            if !is_int_type(instruction.ty) {
                return Err(VerifyError::new(
                    code::ARITHMETIC_RESULT_TYPE_INVALID,
                    format!(
                        "function '{}' has {:?} with invalid result type {:?}",
                        function_name, instruction.opcode, instruction.ty
                    ),
                )
                .with_location(location(
                    Some(function_name.to_string()),
                    Some(function_index),
                    Some(block_index),
                    Some(instruction_index),
                )));
            }

            for operand in &instruction.operands {
                if !is_value_like_operand(operand) {
                    return Err(VerifyError::new(
                        code::OPERAND_KIND_INVALID,
                        format!(
                            "function '{}' has {:?} with non-value operand kind",
                            function_name, instruction.opcode
                        ),
                    )
                    .with_location(location(
                        Some(function_name.to_string()),
                        Some(function_index),
                        Some(block_index),
                        Some(instruction_index),
                    )));
                }

                validate_value_operand_domination(
                    function_name,
                    function_index,
                    block_index,
                    instruction_index,
                    current_block_id,
                    Some(instruction_index),
                    operand,
                    dominators,
                    value_defs,
                )?;
            }
        }
        Opcode::Shl | Opcode::And | Opcode::Or | Opcode::Xor => {
            if instruction.operands.len() != 2 {
                return Err(VerifyError::new(
                    code::OPCODE_OPERAND_ARITY,
                    format!(
                        "function '{}' has {:?} with {} operands; expected 2",
                        function_name,
                        instruction.opcode,
                        instruction.operands.len()
                    ),
                )
                .with_location(location(
                    Some(function_name.to_string()),
                    Some(function_index),
                    Some(block_index),
                    Some(instruction_index),
                )));
            }

            if !is_int_type(instruction.ty) {
                return Err(VerifyError::new(
                    code::ARITHMETIC_RESULT_TYPE_INVALID,
                    format!(
                        "function '{}' has {:?} with invalid result type {:?}",
                        function_name, instruction.opcode, instruction.ty
                    ),
                )
                .with_location(location(
                    Some(function_name.to_string()),
                    Some(function_index),
                    Some(block_index),
                    Some(instruction_index),
                )));
            }

            for operand in &instruction.operands {
                if !is_value_like_operand(operand) {
                    return Err(VerifyError::new(
                        code::OPERAND_KIND_INVALID,
                        format!(
                            "function '{}' has {:?} with non-value operand kind",
                            function_name, instruction.opcode
                        ),
                    )
                    .with_location(location(
                        Some(function_name.to_string()),
                        Some(function_index),
                        Some(block_index),
                        Some(instruction_index),
                    )));
                }

                validate_value_operand_domination(
                    function_name,
                    function_index,
                    block_index,
                    instruction_index,
                    current_block_id,
                    Some(instruction_index),
                    operand,
                    dominators,
                    value_defs,
                )?;
            }
        }
        Opcode::CmpEq
        | Opcode::CmpNe
        | Opcode::CmpLt
        | Opcode::CmpLe
        | Opcode::CmpGt
        | Opcode::CmpGe => {
            if instruction.operands.len() != 2 {
                return Err(VerifyError::new(
                    code::OPCODE_OPERAND_ARITY,
                    format!(
                        "function '{}' has {:?} with {} operands; expected 2",
                        function_name,
                        instruction.opcode,
                        instruction.operands.len()
                    ),
                )
                .with_location(location(
                    Some(function_name.to_string()),
                    Some(function_index),
                    Some(block_index),
                    Some(instruction_index),
                )));
            }

            // Comparisons produce a boolean-ish `i32` (0/1) to drive `cond_br`.
            if instruction.ty != Type::I32 {
                return Err(VerifyError::new(
                    code::ARITHMETIC_RESULT_TYPE_INVALID,
                    format!(
                        "function '{}' has {:?} with invalid result type {:?}",
                        function_name, instruction.opcode, instruction.ty
                    ),
                )
                .with_location(location(
                    Some(function_name.to_string()),
                    Some(function_index),
                    Some(block_index),
                    Some(instruction_index),
                )));
            }

            for operand in &instruction.operands {
                if !is_value_like_operand(operand) {
                    return Err(VerifyError::new(
                        code::OPERAND_KIND_INVALID,
                        format!(
                            "function '{}' has {:?} with non-value operand kind",
                            function_name, instruction.opcode
                        ),
                    )
                    .with_location(location(
                        Some(function_name.to_string()),
                        Some(function_index),
                        Some(block_index),
                        Some(instruction_index),
                    )));
                }

                validate_value_operand_domination(
                    function_name,
                    function_index,
                    block_index,
                    instruction_index,
                    current_block_id,
                    Some(instruction_index),
                    operand,
                    dominators,
                    value_defs,
                )?;
            }
        }
        Opcode::CapFromRaw => {
            if instruction.operands.len() != 1 {
                return Err(VerifyError::new(
                    code::OPCODE_OPERAND_ARITY,
                    format!(
                        "function '{}' has {:?} with {} operands; expected 1",
                        function_name,
                        instruction.opcode,
                        instruction.operands.len()
                    ),
                )
                .with_location(location(
                    Some(function_name.to_string()),
                    Some(function_index),
                    Some(block_index),
                    Some(instruction_index),
                )));
            }
            if instruction.ty != Type::CapPtr {
                return Err(VerifyError::new(
                    code::ARITHMETIC_RESULT_TYPE_INVALID,
                    format!(
                        "function '{}' has {:?} with invalid result type {:?}",
                        function_name, instruction.opcode, instruction.ty
                    ),
                )
                .with_location(location(
                    Some(function_name.to_string()),
                    Some(function_index),
                    Some(block_index),
                    Some(instruction_index),
                )));
            }
            for operand in &instruction.operands {
                if !is_value_like_operand(operand) {
                    return Err(VerifyError::new(
                        code::OPERAND_KIND_INVALID,
                        format!(
                            "function '{}' has {:?} with non-value operand kind",
                            function_name, instruction.opcode
                        ),
                    )
                    .with_location(location(
                        Some(function_name.to_string()),
                        Some(function_index),
                        Some(block_index),
                        Some(instruction_index),
                    )));
                }
                validate_value_operand_domination(
                    function_name,
                    function_index,
                    block_index,
                    instruction_index,
                    current_block_id,
                    Some(instruction_index),
                    operand,
                    dominators,
                    value_defs,
                )?;
            }
        }
        Opcode::RawFromCap => {
            if instruction.operands.len() != 1 {
                return Err(VerifyError::new(
                    code::OPCODE_OPERAND_ARITY,
                    format!(
                        "function '{}' has {:?} with {} operands; expected 1",
                        function_name,
                        instruction.opcode,
                        instruction.operands.len()
                    ),
                )
                .with_location(location(
                    Some(function_name.to_string()),
                    Some(function_index),
                    Some(block_index),
                    Some(instruction_index),
                )));
            }
            if instruction.ty != Type::RawPtr {
                return Err(VerifyError::new(
                    code::ARITHMETIC_RESULT_TYPE_INVALID,
                    format!(
                        "function '{}' has {:?} with invalid result type {:?}",
                        function_name, instruction.opcode, instruction.ty
                    ),
                )
                .with_location(location(
                    Some(function_name.to_string()),
                    Some(function_index),
                    Some(block_index),
                    Some(instruction_index),
                )));
            }
            for operand in &instruction.operands {
                if !is_value_like_operand(operand) {
                    return Err(VerifyError::new(
                        code::OPERAND_KIND_INVALID,
                        format!(
                            "function '{}' has {:?} with non-value operand kind",
                            function_name, instruction.opcode
                        ),
                    )
                    .with_location(location(
                        Some(function_name.to_string()),
                        Some(function_index),
                        Some(block_index),
                        Some(instruction_index),
                    )));
                }
                validate_value_operand_domination(
                    function_name,
                    function_index,
                    block_index,
                    instruction_index,
                    current_block_id,
                    Some(instruction_index),
                    operand,
                    dominators,
                    value_defs,
                )?;
            }
        }
        Opcode::CapRestrict => {
            if instruction.operands.len() != 1 {
                return Err(VerifyError::new(
                    code::OPCODE_OPERAND_ARITY,
                    format!(
                        "function '{}' has {:?} with {} operands; expected 1",
                        function_name,
                        instruction.opcode,
                        instruction.operands.len()
                    ),
                )
                .with_location(location(
                    Some(function_name.to_string()),
                    Some(function_index),
                    Some(block_index),
                    Some(instruction_index),
                )));
            }
            if instruction.ty != Type::CapPtr {
                return Err(VerifyError::new(
                    code::ARITHMETIC_RESULT_TYPE_INVALID,
                    format!(
                        "function '{}' has {:?} with invalid result type {:?}",
                        function_name, instruction.opcode, instruction.ty
                    ),
                )
                .with_location(location(
                    Some(function_name.to_string()),
                    Some(function_index),
                    Some(block_index),
                    Some(instruction_index),
                )));
            }
            for operand in &instruction.operands {
                if !is_value_like_operand(operand) {
                    return Err(VerifyError::new(
                        code::OPERAND_KIND_INVALID,
                        format!(
                            "function '{}' has {:?} with non-value operand kind",
                            function_name, instruction.opcode
                        ),
                    )
                    .with_location(location(
                        Some(function_name.to_string()),
                        Some(function_index),
                        Some(block_index),
                        Some(instruction_index),
                    )));
                }
                validate_value_operand_domination(
                    function_name,
                    function_index,
                    block_index,
                    instruction_index,
                    current_block_id,
                    Some(instruction_index),
                    operand,
                    dominators,
                    value_defs,
                )?;
            }
        }
        Opcode::PtrAdd | Opcode::PtrSub => {
            if instruction.operands.len() != 2 {
                return Err(VerifyError::new(
                    code::OPCODE_OPERAND_ARITY,
                    format!(
                        "function '{}' has {:?} with {} operands; expected 2",
                        function_name,
                        instruction.opcode,
                        instruction.operands.len()
                    ),
                )
                .with_location(location(
                    Some(function_name.to_string()),
                    Some(function_index),
                    Some(block_index),
                    Some(instruction_index),
                )));
            }
            if !is_ptr_type(instruction.ty) {
                return Err(VerifyError::new(
                    code::ARITHMETIC_RESULT_TYPE_INVALID,
                    format!(
                        "function '{}' has {:?} with invalid result type {:?}",
                        function_name, instruction.opcode, instruction.ty
                    ),
                )
                .with_location(location(
                    Some(function_name.to_string()),
                    Some(function_index),
                    Some(block_index),
                    Some(instruction_index),
                )));
            }
            for operand in &instruction.operands {
                if !is_value_like_operand(operand) {
                    return Err(VerifyError::new(
                        code::OPERAND_KIND_INVALID,
                        format!(
                            "function '{}' has {:?} with non-value operand kind",
                            function_name, instruction.opcode
                        ),
                    )
                    .with_location(location(
                        Some(function_name.to_string()),
                        Some(function_index),
                        Some(block_index),
                        Some(instruction_index),
                    )));
                }
                validate_value_operand_domination(
                    function_name,
                    function_index,
                    block_index,
                    instruction_index,
                    current_block_id,
                    Some(instruction_index),
                    operand,
                    dominators,
                    value_defs,
                )?;
            }
        }
        Opcode::Load => {
            if instruction.operands.len() != 1 {
                return Err(VerifyError::new(
                    code::OPCODE_OPERAND_ARITY,
                    format!(
                        "function '{}' has {:?} with {} operands; expected 1",
                        function_name,
                        instruction.opcode,
                        instruction.operands.len()
                    ),
                )
                .with_location(location(
                    Some(function_name.to_string()),
                    Some(function_index),
                    Some(block_index),
                    Some(instruction_index),
                )));
            }

            if !is_arithmetic_type(instruction.ty) {
                return Err(VerifyError::new(
                    code::ARITHMETIC_RESULT_TYPE_INVALID,
                    format!(
                        "function '{}' has {:?} with invalid result type {:?}",
                        function_name, instruction.opcode, instruction.ty
                    ),
                )
                .with_location(location(
                    Some(function_name.to_string()),
                    Some(function_index),
                    Some(block_index),
                    Some(instruction_index),
                )));
            }
            for operand in &instruction.operands {
                if !is_value_like_operand(operand) {
                    return Err(VerifyError::new(
                        code::OPERAND_KIND_INVALID,
                        format!(
                            "function '{}' has {:?} with non-value operand kind",
                            function_name, instruction.opcode
                        ),
                    )
                    .with_location(location(
                        Some(function_name.to_string()),
                        Some(function_index),
                        Some(block_index),
                        Some(instruction_index),
                    )));
                }
                validate_value_operand_domination(
                    function_name,
                    function_index,
                    block_index,
                    instruction_index,
                    current_block_id,
                    Some(instruction_index),
                    operand,
                    dominators,
                    value_defs,
                )?;
            }
        }
        Opcode::Store => {
            if instruction.operands.len() != 2 {
                return Err(VerifyError::new(
                    code::OPCODE_OPERAND_ARITY,
                    format!(
                        "function '{}' has {:?} with {} operands; expected 2",
                        function_name,
                        instruction.opcode,
                        instruction.operands.len()
                    ),
                )
                .with_location(location(
                    Some(function_name.to_string()),
                    Some(function_index),
                    Some(block_index),
                    Some(instruction_index),
                )));
            }

            if !is_void_or_never(instruction.ty) {
                return Err(VerifyError::new(
                    code::TERMINATOR_RESULT_TYPE_INVALID,
                    format!(
                        "function '{}' has {:?} with invalid result type {:?}",
                        function_name, instruction.opcode, instruction.ty
                    ),
                )
                .with_location(location(
                    Some(function_name.to_string()),
                    Some(function_index),
                    Some(block_index),
                    Some(instruction_index),
                )));
            }
            for operand in &instruction.operands {
                if !is_value_like_operand(operand) {
                    return Err(VerifyError::new(
                        code::OPERAND_KIND_INVALID,
                        format!(
                            "function '{}' has {:?} with non-value operand kind",
                            function_name, instruction.opcode
                        ),
                    )
                    .with_location(location(
                        Some(function_name.to_string()),
                        Some(function_index),
                        Some(block_index),
                        Some(instruction_index),
                    )));
                }
                validate_value_operand_domination(
                    function_name,
                    function_index,
                    block_index,
                    instruction_index,
                    current_block_id,
                    Some(instruction_index),
                    operand,
                    dominators,
                    value_defs,
                )?;
            }
        }
        Opcode::VLoad => {
            if instruction.operands.len() != 1 {
                return Err(VerifyError::new(
                    code::OPCODE_OPERAND_ARITY,
                    format!(
                        "function '{}' has {:?} with {} operands; expected 1",
                        function_name,
                        instruction.opcode,
                        instruction.operands.len()
                    ),
                )
                .with_location(location(
                    Some(function_name.to_string()),
                    Some(function_index),
                    Some(block_index),
                    Some(instruction_index),
                )));
            }

            if instruction.mem_flags & !MEM_FLAG_ALLOWED_MASK != 0 {
                return Err(VerifyError::new(
                    code::OPERAND_KIND_INVALID,
                    format!(
                        "function '{}' has {:?} with invalid memory flags {}",
                        function_name, instruction.opcode, instruction.mem_flags
                    ),
                )
                .with_location(location(
                    Some(function_name.to_string()),
                    Some(function_index),
                    Some(block_index),
                    Some(instruction_index),
                )));
            }
            if instruction.mem_order > MEM_ORDER_MAX {
                return Err(VerifyError::new(
                    code::OPERAND_KIND_INVALID,
                    format!(
                        "function '{}' has {:?} with invalid memory order {}",
                        function_name, instruction.opcode, instruction.mem_order
                    ),
                )
                .with_location(location(
                    Some(function_name.to_string()),
                    Some(function_index),
                    Some(block_index),
                    Some(instruction_index),
                )));
            }

            if !is_vector_type(instruction.ty) {
                return Err(VerifyError::new(
                    code::ARITHMETIC_RESULT_TYPE_INVALID,
                    format!(
                        "function '{}' has {:?} with invalid result type {:?}",
                        function_name, instruction.opcode, instruction.ty
                    ),
                )
                .with_location(location(
                    Some(function_name.to_string()),
                    Some(function_index),
                    Some(block_index),
                    Some(instruction_index),
                )));
            }

            validate_vector_mem_access_align(
                function_name,
                function_index,
                block_index,
                instruction_index,
                &instruction.opcode,
                instruction.mem_align,
                instruction.ty,
            )?;

            if instruction.result.is_none() {
                return Err(VerifyError::new(
                    code::RESULT_PRESENCE_INVALID,
                    format!(
                        "function '{}' has {:?} without a result value",
                        function_name, instruction.opcode
                    ),
                )
                .with_location(location(
                    Some(function_name.to_string()),
                    Some(function_index),
                    Some(block_index),
                    Some(instruction_index),
                )));
            }

            for operand in &instruction.operands {
                if !is_value_like_operand(operand) {
                    return Err(VerifyError::new(
                        code::OPERAND_KIND_INVALID,
                        format!(
                            "function '{}' has {:?} with non-value operand kind",
                            function_name, instruction.opcode
                        ),
                    )
                    .with_location(location(
                        Some(function_name.to_string()),
                        Some(function_index),
                        Some(block_index),
                        Some(instruction_index),
                    )));
                }
                validate_value_operand_domination(
                    function_name,
                    function_index,
                    block_index,
                    instruction_index,
                    current_block_id,
                    Some(instruction_index),
                    operand,
                    dominators,
                    value_defs,
                )?;
            }

            let ptr_ty =
                operand_type(&instruction.operands[0], value_defs, graph).ok_or_else(|| {
                    VerifyError::new(
                        code::OPERAND_KIND_INVALID,
                        format!(
                            "function '{}' has {:?} with untyped pointer operand",
                            function_name, instruction.opcode
                        ),
                    )
                    .with_location(location(
                        Some(function_name.to_string()),
                        Some(function_index),
                        Some(block_index),
                        Some(instruction_index),
                    ))
                })?;
            if !is_ptr_type(ptr_ty) {
                return Err(VerifyError::new(
                    code::OPERAND_KIND_INVALID,
                    format!(
                        "function '{}' has {:?} whose operand must be a pointer type; got {:?}",
                        function_name, instruction.opcode, ptr_ty
                    ),
                )
                .with_location(location(
                    Some(function_name.to_string()),
                    Some(function_index),
                    Some(block_index),
                    Some(instruction_index),
                )));
            }
        }
        Opcode::VStore => {
            if instruction.operands.len() != 2 {
                return Err(VerifyError::new(
                    code::OPCODE_OPERAND_ARITY,
                    format!(
                        "function '{}' has {:?} with {} operands; expected 2",
                        function_name,
                        instruction.opcode,
                        instruction.operands.len()
                    ),
                )
                .with_location(location(
                    Some(function_name.to_string()),
                    Some(function_index),
                    Some(block_index),
                    Some(instruction_index),
                )));
            }

            if instruction.mem_flags & !MEM_FLAG_ALLOWED_MASK != 0 {
                return Err(VerifyError::new(
                    code::OPERAND_KIND_INVALID,
                    format!(
                        "function '{}' has {:?} with invalid memory flags {}",
                        function_name, instruction.opcode, instruction.mem_flags
                    ),
                )
                .with_location(location(
                    Some(function_name.to_string()),
                    Some(function_index),
                    Some(block_index),
                    Some(instruction_index),
                )));
            }
            if instruction.mem_order > MEM_ORDER_MAX {
                return Err(VerifyError::new(
                    code::OPERAND_KIND_INVALID,
                    format!(
                        "function '{}' has {:?} with invalid memory order {}",
                        function_name, instruction.opcode, instruction.mem_order
                    ),
                )
                .with_location(location(
                    Some(function_name.to_string()),
                    Some(function_index),
                    Some(block_index),
                    Some(instruction_index),
                )));
            }

            if !is_vector_type(instruction.ty) {
                return Err(VerifyError::new(
                    code::ARITHMETIC_RESULT_TYPE_INVALID,
                    format!(
                        "function '{}' has {:?} with invalid vector store type {:?} (expected `Type::Vector` matching the stored value)",
                        function_name, instruction.opcode, instruction.ty
                    ),
                )
                .with_location(location(
                    Some(function_name.to_string()),
                    Some(function_index),
                    Some(block_index),
                    Some(instruction_index),
                )));
            }

            if instruction.result.is_some() {
                return Err(VerifyError::new(
                    code::RESULT_PRESENCE_INVALID,
                    format!(
                        "function '{}' has {:?} with a result value; stores must not define a value",
                        function_name, instruction.opcode
                    ),
                )
                .with_location(location(
                    Some(function_name.to_string()),
                    Some(function_index),
                    Some(block_index),
                    Some(instruction_index),
                )));
            }

            validate_vector_mem_access_align(
                function_name,
                function_index,
                block_index,
                instruction_index,
                &instruction.opcode,
                instruction.mem_align,
                instruction.ty,
            )?;

            for operand in &instruction.operands {
                if !is_value_like_operand(operand) {
                    return Err(VerifyError::new(
                        code::OPERAND_KIND_INVALID,
                        format!(
                            "function '{}' has {:?} with non-value operand kind",
                            function_name, instruction.opcode
                        ),
                    )
                    .with_location(location(
                        Some(function_name.to_string()),
                        Some(function_index),
                        Some(block_index),
                        Some(instruction_index),
                    )));
                }
                validate_value_operand_domination(
                    function_name,
                    function_index,
                    block_index,
                    instruction_index,
                    current_block_id,
                    Some(instruction_index),
                    operand,
                    dominators,
                    value_defs,
                )?;
            }

            let ptr_ty =
                operand_type(&instruction.operands[0], value_defs, graph).ok_or_else(|| {
                    VerifyError::new(
                        code::OPERAND_KIND_INVALID,
                        format!(
                            "function '{}' has {:?} with untyped pointer operand",
                            function_name, instruction.opcode
                        ),
                    )
                    .with_location(location(
                        Some(function_name.to_string()),
                        Some(function_index),
                        Some(block_index),
                        Some(instruction_index),
                    ))
                })?;
            if !is_ptr_type(ptr_ty) {
                return Err(VerifyError::new(
                    code::OPERAND_KIND_INVALID,
                    format!(
                        "function '{}' has {:?} whose first operand must be a pointer type; got {:?}",
                        function_name, instruction.opcode, ptr_ty
                    ),
                )
                .with_location(location(
                    Some(function_name.to_string()),
                    Some(function_index),
                    Some(block_index),
                    Some(instruction_index),
                )));
            }

            let val_ty =
                operand_type(&instruction.operands[1], value_defs, graph).ok_or_else(|| {
                    VerifyError::new(
                        code::OPERAND_KIND_INVALID,
                        format!(
                            "function '{}' has {:?} with untyped value operand",
                            function_name, instruction.opcode
                        ),
                    )
                    .with_location(location(
                        Some(function_name.to_string()),
                        Some(function_index),
                        Some(block_index),
                        Some(instruction_index),
                    ))
                })?;
            if val_ty != instruction.ty {
                return Err(VerifyError::new(
                    code::OPERAND_KIND_INVALID,
                    format!(
                        "function '{}' has {:?} whose value operand type {:?} does not match instruction vector type {:?}",
                        function_name, instruction.opcode, val_ty, instruction.ty
                    ),
                )
                .with_location(location(
                    Some(function_name.to_string()),
                    Some(function_index),
                    Some(block_index),
                    Some(instruction_index),
                )));
            }
        }
        Opcode::AtomicAdd | Opcode::AtomicSub => {
            if instruction.operands.len() != 2 {
                return Err(VerifyError::new(
                    code::OPCODE_OPERAND_ARITY,
                    format!(
                        "function '{}' has {:?} with {} operands; expected 2",
                        function_name,
                        instruction.opcode,
                        instruction.operands.len()
                    ),
                )
                .with_location(location(
                    Some(function_name.to_string()),
                    Some(function_index),
                    Some(block_index),
                    Some(instruction_index),
                )));
            }

            validate_atomic_rmw_mem_metadata(
                function_name,
                function_index,
                block_index,
                instruction_index,
                instruction,
            )?;

            if instruction.result.is_none() {
                return Err(VerifyError::new(
                    code::RESULT_PRESENCE_INVALID,
                    format!(
                        "function '{}' has {:?} without a result value (expected previous memory word)",
                        function_name, instruction.opcode
                    ),
                )
                .with_location(location(
                    Some(function_name.to_string()),
                    Some(function_index),
                    Some(block_index),
                    Some(instruction_index),
                )));
            }

            if !is_int_type(instruction.ty) {
                return Err(VerifyError::new(
                    code::ARITHMETIC_RESULT_TYPE_INVALID,
                    format!(
                        "function '{}' has {:?} with invalid result type {:?}",
                        function_name, instruction.opcode, instruction.ty
                    ),
                )
                .with_location(location(
                    Some(function_name.to_string()),
                    Some(function_index),
                    Some(block_index),
                    Some(instruction_index),
                )));
            }

            for operand in &instruction.operands {
                if !is_value_like_operand(operand) {
                    return Err(VerifyError::new(
                        code::OPERAND_KIND_INVALID,
                        format!(
                            "function '{}' has {:?} with non-value operand kind",
                            function_name, instruction.opcode
                        ),
                    )
                    .with_location(location(
                        Some(function_name.to_string()),
                        Some(function_index),
                        Some(block_index),
                        Some(instruction_index),
                    )));
                }
                validate_value_operand_domination(
                    function_name,
                    function_index,
                    block_index,
                    instruction_index,
                    current_block_id,
                    Some(instruction_index),
                    operand,
                    dominators,
                    value_defs,
                )?;
            }

            let ptr_ty =
                operand_type(&instruction.operands[0], value_defs, graph).ok_or_else(|| {
                    VerifyError::new(
                        code::OPERAND_KIND_INVALID,
                        format!(
                            "function '{}' has {:?} with untyped pointer operand",
                            function_name, instruction.opcode
                        ),
                    )
                    .with_location(location(
                        Some(function_name.to_string()),
                        Some(function_index),
                        Some(block_index),
                        Some(instruction_index),
                    ))
                })?;
            if !is_ptr_type(ptr_ty) {
                return Err(VerifyError::new(
                    code::OPERAND_KIND_INVALID,
                    format!(
                        "function '{}' has {:?} whose first operand must be a pointer type; got {:?}",
                        function_name, instruction.opcode, ptr_ty
                    ),
                )
                .with_location(location(
                    Some(function_name.to_string()),
                    Some(function_index),
                    Some(block_index),
                    Some(instruction_index),
                )));
            }

            let val_ty =
                operand_type(&instruction.operands[1], value_defs, graph).ok_or_else(|| {
                    VerifyError::new(
                        code::OPERAND_KIND_INVALID,
                        format!(
                            "function '{}' has {:?} with untyped value operand",
                            function_name, instruction.opcode
                        ),
                    )
                    .with_location(location(
                        Some(function_name.to_string()),
                        Some(function_index),
                        Some(block_index),
                        Some(instruction_index),
                    ))
                })?;
            if val_ty != instruction.ty {
                return Err(VerifyError::new(
                    code::OPERAND_KIND_INVALID,
                    format!(
                        "function '{}' has {:?} whose value operand type {:?} must match result type {:?}",
                        function_name, instruction.opcode, val_ty, instruction.ty
                    ),
                )
                .with_location(location(
                    Some(function_name.to_string()),
                    Some(function_index),
                    Some(block_index),
                    Some(instruction_index),
                )));
            }
        }
        Opcode::CmpXchg => {
            if instruction.operands.len() != 3 {
                return Err(VerifyError::new(
                    code::OPCODE_OPERAND_ARITY,
                    format!(
                        "function '{}' has {:?} with {} operands; expected 3",
                        function_name,
                        instruction.opcode,
                        instruction.operands.len()
                    ),
                )
                .with_location(location(
                    Some(function_name.to_string()),
                    Some(function_index),
                    Some(block_index),
                    Some(instruction_index),
                )));
            }

            validate_atomic_rmw_mem_metadata(
                function_name,
                function_index,
                block_index,
                instruction_index,
                instruction,
            )?;

            if instruction.result.is_none() {
                return Err(VerifyError::new(
                    code::RESULT_PRESENCE_INVALID,
                    format!(
                        "function '{}' has {:?} without a result value (expected word read from memory)",
                        function_name, instruction.opcode
                    ),
                )
                .with_location(location(
                    Some(function_name.to_string()),
                    Some(function_index),
                    Some(block_index),
                    Some(instruction_index),
                )));
            }

            if !is_int_type(instruction.ty) {
                return Err(VerifyError::new(
                    code::ARITHMETIC_RESULT_TYPE_INVALID,
                    format!(
                        "function '{}' has {:?} with invalid result type {:?}",
                        function_name, instruction.opcode, instruction.ty
                    ),
                )
                .with_location(location(
                    Some(function_name.to_string()),
                    Some(function_index),
                    Some(block_index),
                    Some(instruction_index),
                )));
            }

            for operand in &instruction.operands {
                if !is_value_like_operand(operand) {
                    return Err(VerifyError::new(
                        code::OPERAND_KIND_INVALID,
                        format!(
                            "function '{}' has {:?} with non-value operand kind",
                            function_name, instruction.opcode
                        ),
                    )
                    .with_location(location(
                        Some(function_name.to_string()),
                        Some(function_index),
                        Some(block_index),
                        Some(instruction_index),
                    )));
                }
                validate_value_operand_domination(
                    function_name,
                    function_index,
                    block_index,
                    instruction_index,
                    current_block_id,
                    Some(instruction_index),
                    operand,
                    dominators,
                    value_defs,
                )?;
            }

            let ptr_ty =
                operand_type(&instruction.operands[0], value_defs, graph).ok_or_else(|| {
                    VerifyError::new(
                        code::OPERAND_KIND_INVALID,
                        format!(
                            "function '{}' has {:?} with untyped pointer operand",
                            function_name, instruction.opcode
                        ),
                    )
                    .with_location(location(
                        Some(function_name.to_string()),
                        Some(function_index),
                        Some(block_index),
                        Some(instruction_index),
                    ))
                })?;
            if !is_ptr_type(ptr_ty) {
                return Err(VerifyError::new(
                    code::OPERAND_KIND_INVALID,
                    format!(
                        "function '{}' has {:?} whose first operand must be a pointer type; got {:?}",
                        function_name, instruction.opcode, ptr_ty
                    ),
                )
                .with_location(location(
                    Some(function_name.to_string()),
                    Some(function_index),
                    Some(block_index),
                    Some(instruction_index),
                )));
            }

            let expected_ty = operand_type(&instruction.operands[1], value_defs, graph)
                .ok_or_else(|| {
                    VerifyError::new(
                        code::OPERAND_KIND_INVALID,
                        format!(
                            "function '{}' has {:?} with untyped expected operand",
                            function_name, instruction.opcode
                        ),
                    )
                    .with_location(location(
                        Some(function_name.to_string()),
                        Some(function_index),
                        Some(block_index),
                        Some(instruction_index),
                    ))
                })?;
            let desired_ty =
                operand_type(&instruction.operands[2], value_defs, graph).ok_or_else(|| {
                    VerifyError::new(
                        code::OPERAND_KIND_INVALID,
                        format!(
                            "function '{}' has {:?} with untyped desired operand",
                            function_name, instruction.opcode
                        ),
                    )
                    .with_location(location(
                        Some(function_name.to_string()),
                        Some(function_index),
                        Some(block_index),
                        Some(instruction_index),
                    ))
                })?;
            if expected_ty != instruction.ty || desired_ty != instruction.ty {
                return Err(VerifyError::new(
                    code::OPERAND_KIND_INVALID,
                    format!(
                        "function '{}' has {:?} whose expected/desired operand types {:?}/{:?} must match result type {:?}",
                        function_name, instruction.opcode, expected_ty, desired_ty, instruction.ty
                    ),
                )
                .with_location(location(
                    Some(function_name.to_string()),
                    Some(function_index),
                    Some(block_index),
                    Some(instruction_index),
                )));
            }
        }
        Opcode::VBroadcast => {
            if instruction.operands.len() != 1 {
                return Err(VerifyError::new(
                    code::OPCODE_OPERAND_ARITY,
                    format!(
                        "function '{}' has {:?} with {} operands; expected 1",
                        function_name,
                        instruction.opcode,
                        instruction.operands.len()
                    ),
                )
                .with_location(location(
                    Some(function_name.to_string()),
                    Some(function_index),
                    Some(block_index),
                    Some(instruction_index),
                )));
            }

            if instruction.result.is_none() {
                return Err(VerifyError::new(
                    code::RESULT_PRESENCE_INVALID,
                    format!(
                        "function '{}' has {:?} without a result value",
                        function_name, instruction.opcode
                    ),
                )
                .with_location(location(
                    Some(function_name.to_string()),
                    Some(function_index),
                    Some(block_index),
                    Some(instruction_index),
                )));
            }

            let lane_ty = vector_lane_scalar_ty(instruction.ty).ok_or_else(|| {
                VerifyError::new(
                    code::ARITHMETIC_RESULT_TYPE_INVALID,
                    format!(
                        "function '{}' has {:?} with invalid result type {:?}",
                        function_name, instruction.opcode, instruction.ty
                    ),
                )
                .with_location(location(
                    Some(function_name.to_string()),
                    Some(function_index),
                    Some(block_index),
                    Some(instruction_index),
                ))
            })?;

            for operand in &instruction.operands {
                if !is_value_like_operand(operand) {
                    return Err(VerifyError::new(
                        code::OPERAND_KIND_INVALID,
                        format!(
                            "function '{}' has {:?} with non-value operand kind",
                            function_name, instruction.opcode
                        ),
                    )
                    .with_location(location(
                        Some(function_name.to_string()),
                        Some(function_index),
                        Some(block_index),
                        Some(instruction_index),
                    )));
                }
                validate_value_operand_domination(
                    function_name,
                    function_index,
                    block_index,
                    instruction_index,
                    current_block_id,
                    Some(instruction_index),
                    operand,
                    dominators,
                    value_defs,
                )?;
            }

            let scalar_ty =
                operand_type(&instruction.operands[0], value_defs, graph).ok_or_else(|| {
                    VerifyError::new(
                        code::OPERAND_KIND_INVALID,
                        format!(
                            "function '{}' has {:?} with untyped operand",
                            function_name, instruction.opcode
                        ),
                    )
                    .with_location(location(
                        Some(function_name.to_string()),
                        Some(function_index),
                        Some(block_index),
                        Some(instruction_index),
                    ))
                })?;
            if scalar_ty != lane_ty {
                return Err(VerifyError::new(
                    code::OPERAND_KIND_INVALID,
                    format!(
                        "function '{}' has {:?} whose operand type {:?} must match vector lane type {:?}",
                        function_name, instruction.opcode, scalar_ty, lane_ty
                    ),
                )
                .with_location(location(
                    Some(function_name.to_string()),
                    Some(function_index),
                    Some(block_index),
                    Some(instruction_index),
                )));
            }
        }
        Opcode::Call => {
            if instruction.operands.is_empty() {
                return Err(VerifyError::new(
                    code::OPCODE_OPERAND_ARITY,
                    format!(
                        "function '{}' has Call with {} operands; expected >= 1",
                        function_name,
                        instruction.operands.len()
                    ),
                )
                .with_location(location(
                    Some(function_name.to_string()),
                    Some(function_index),
                    Some(block_index),
                    Some(instruction_index),
                )));
            }

            // Operand[0] is the callee symbol.
            let callee_symbol_id = match instruction.operands[0] {
                Operand::Symbol(id) => id,
                _ => {
                    return Err(VerifyError::new(
                        code::OPERAND_KIND_INVALID,
                        format!(
                            "function '{}' has Call with non-symbol callee operand",
                            function_name
                        ),
                    )
                    .with_location(location(
                        Some(function_name.to_string()),
                        Some(function_index),
                        Some(block_index),
                        Some(instruction_index),
                    )));
                }
            };

            // Callee must be a function symbol, and its reserved call-effect tags (if any)
            // must contain valid values.
            let callee_symbol = graph
                .symbols()
                .iter()
                .find(|s| s.id() == callee_symbol_id)
                .ok_or_else(|| {
                    VerifyError::new(
                        code::CALL_CALLEE_NOT_FUNCTION,
                        format!(
                            "function '{}' Call refers to unknown callee {:?}",
                            function_name, callee_symbol_id
                        ),
                    )
                    .with_location(location(
                        Some(function_name.to_string()),
                        Some(function_index),
                        Some(block_index),
                        Some(instruction_index),
                    ))
                })?;

            match callee_symbol.data() {
                orchid_ir::SymbolData::Function(_)
                | orchid_ir::SymbolData::ExternalFunction(_)
                | orchid_ir::SymbolData::InlineAsm(_) => {}
                _ => {
                    return Err(VerifyError::new(
                        code::CALL_CALLEE_NOT_FUNCTION,
                        format!(
                            "function '{}' has Call to callee {:?} that is not a function, extern, or inline-asm declaration",
                            function_name, callee_symbol_id
                        ),
                    )
                    .with_location(location(
                        Some(function_name.to_string()),
                        Some(function_index),
                        Some(block_index),
                        Some(instruction_index),
                    )));
                }
            }

            // Validate call-effect tag values if present.
            let effect_kind = orchid_ir::call_effect_kind_from_symbol_tags(callee_symbol.tags())
                .map_err(|err| {
                    VerifyError::new(
                        code::CALL_EFFECT_TAG_INVALID,
                        format!(
                            "function '{}' Call callee {:?} has invalid call effect tag: {err:?}",
                            function_name, callee_symbol_id
                        ),
                    )
                    .with_location(location(
                        Some(function_name.to_string()),
                        Some(function_index),
                        Some(block_index),
                        Some(instruction_index),
                    ))
                })?;
            let _barrier =
                orchid_ir::call_barrier_from_symbol_tags(callee_symbol.tags(), effect_kind)
                    .map_err(|err| {
                        VerifyError::new(
                        code::CALL_EFFECT_TAG_INVALID,
                        format!(
                            "function '{}' Call callee {:?} has invalid call barrier tag: {err:?}",
                            function_name, callee_symbol_id
                        ),
                    )
                    .with_location(location(
                        Some(function_name.to_string()),
                        Some(function_index),
                        Some(block_index),
                        Some(instruction_index),
                    ))
                    })?;

            for operand in instruction.operands.iter().skip(1) {
                if !is_value_like_operand(operand) {
                    return Err(VerifyError::new(
                        code::OPERAND_KIND_INVALID,
                        format!(
                            "function '{}' has Call with non-value argument operand",
                            function_name
                        ),
                    )
                    .with_location(location(
                        Some(function_name.to_string()),
                        Some(function_index),
                        Some(block_index),
                        Some(instruction_index),
                    )));
                }

                validate_value_operand_domination(
                    function_name,
                    function_index,
                    block_index,
                    instruction_index,
                    current_block_id,
                    Some(instruction_index),
                    operand,
                    dominators,
                    value_defs,
                )?;
            }
        }
        Opcode::Cast => {
            if instruction.operands.len() != 1 {
                return Err(VerifyError::new(
                    code::OPCODE_OPERAND_ARITY,
                    format!(
                        "function '{}' has Cast with {} operands; expected 1",
                        function_name,
                        instruction.operands.len()
                    ),
                )
                .with_location(location(
                    Some(function_name.to_string()),
                    Some(function_index),
                    Some(block_index),
                    Some(instruction_index),
                )));
            }

            if instruction.ty == Type::Void || instruction.ty == Type::Never {
                return Err(VerifyError::new(
                    code::ARITHMETIC_RESULT_TYPE_INVALID,
                    format!(
                        "function '{}' has Cast with invalid result type {:?}",
                        function_name, instruction.ty
                    ),
                )
                .with_location(location(
                    Some(function_name.to_string()),
                    Some(function_index),
                    Some(block_index),
                    Some(instruction_index),
                )));
            }

            let operand = &instruction.operands[0];
            if !is_value_like_operand(operand) {
                return Err(VerifyError::new(
                    code::OPERAND_KIND_INVALID,
                    format!(
                        "function '{}' has Cast with non-value operand",
                        function_name
                    ),
                )
                .with_location(location(
                    Some(function_name.to_string()),
                    Some(function_index),
                    Some(block_index),
                    Some(instruction_index),
                )));
            }

            validate_value_operand_domination(
                function_name,
                function_index,
                block_index,
                instruction_index,
                current_block_id,
                Some(instruction_index),
                operand,
                dominators,
                value_defs,
            )?;
        }
        Opcode::Select => {
            if instruction.operands.len() != 3 {
                return Err(VerifyError::new(
                    code::OPCODE_OPERAND_ARITY,
                    format!(
                        "function '{}' has Select with {} operands; expected 3",
                        function_name,
                        instruction.operands.len()
                    ),
                )
                .with_location(location(
                    Some(function_name.to_string()),
                    Some(function_index),
                    Some(block_index),
                    Some(instruction_index),
                )));
            }

            if instruction.ty == Type::Void || instruction.ty == Type::Never {
                return Err(VerifyError::new(
                    code::ARITHMETIC_RESULT_TYPE_INVALID,
                    format!(
                        "function '{}' has Select with invalid result type {:?}",
                        function_name, instruction.ty
                    ),
                )
                .with_location(location(
                    Some(function_name.to_string()),
                    Some(function_index),
                    Some(block_index),
                    Some(instruction_index),
                )));
            }

            for operand in &instruction.operands {
                if !is_value_like_operand(operand) {
                    return Err(VerifyError::new(
                        code::OPERAND_KIND_INVALID,
                        format!(
                            "function '{}' has Select with non-value operand",
                            function_name
                        ),
                    )
                    .with_location(location(
                        Some(function_name.to_string()),
                        Some(function_index),
                        Some(block_index),
                        Some(instruction_index),
                    )));
                }

                validate_value_operand_domination(
                    function_name,
                    function_index,
                    block_index,
                    instruction_index,
                    current_block_id,
                    Some(instruction_index),
                    operand,
                    dominators,
                    value_defs,
                )?;
            }

            // Operand meaning for Select (dataflow mux):
            //   operands[0] = condition (must be i32/i64)
            //   operands[1] = then value
            //   operands[2] = else value
            let cond_ty =
                operand_type(&instruction.operands[0], value_defs, graph).ok_or_else(|| {
                    VerifyError::new(
                        code::SELECT_CONDITION_TYPE_INVALID,
                        format!(
                            "function '{}' has Select with invalid condition operand {:?}",
                            function_name, instruction.operands[0]
                        ),
                    )
                    .with_location(location(
                        Some(function_name.to_string()),
                        Some(function_index),
                        Some(block_index),
                        Some(instruction_index),
                    ))
                })?;
            if !is_int_type(cond_ty) {
                return Err(VerifyError::new(
                    code::SELECT_CONDITION_TYPE_INVALID,
                    format!(
                        "function '{}' has Select with invalid condition type {:?}; expected i32 or i64",
                        function_name, cond_ty
                    ),
                )
                .with_location(location(
                    Some(function_name.to_string()),
                    Some(function_index),
                    Some(block_index),
                    Some(instruction_index),
                )));
            }

            let then_ty =
                operand_type(&instruction.operands[1], value_defs, graph).ok_or_else(|| {
                    VerifyError::new(
                        code::SELECT_ARM_TYPE_MISMATCH,
                        format!(
                            "function '{}' has Select with invalid then operand {:?}",
                            function_name, instruction.operands[1]
                        ),
                    )
                    .with_location(location(
                        Some(function_name.to_string()),
                        Some(function_index),
                        Some(block_index),
                        Some(instruction_index),
                    ))
                })?;
            let else_ty =
                operand_type(&instruction.operands[2], value_defs, graph).ok_or_else(|| {
                    VerifyError::new(
                        code::SELECT_ARM_TYPE_MISMATCH,
                        format!(
                            "function '{}' has Select with invalid else operand {:?}",
                            function_name, instruction.operands[2]
                        ),
                    )
                    .with_location(location(
                        Some(function_name.to_string()),
                        Some(function_index),
                        Some(block_index),
                        Some(instruction_index),
                    ))
                })?;

            if then_ty != instruction.ty || else_ty != instruction.ty {
                return Err(VerifyError::new(
                    code::SELECT_ARM_TYPE_MISMATCH,
                    format!(
                        "function '{}' has Select with arm type mismatch: then={:?} else={:?} result={:?}",
                        function_name, then_ty, else_ty, instruction.ty
                    ),
                )
                .with_location(location(
                    Some(function_name.to_string()),
                    Some(function_index),
                    Some(block_index),
                    Some(instruction_index),
                )));
            }
        }
        Opcode::Br => {
            if instruction.operands.len() != 1 {
                return Err(VerifyError::new(
                    code::OPCODE_OPERAND_ARITY,
                    format!(
                        "function '{}' has br with {} operands; expected 1",
                        function_name,
                        instruction.operands.len()
                    ),
                )
                .with_location(location(
                    Some(function_name.to_string()),
                    Some(function_index),
                    Some(block_index),
                    Some(instruction_index),
                )));
            }

            if instruction.ty != Type::Never {
                return Err(VerifyError::new(
                    code::BRANCH_RESULT_TYPE_INVALID,
                    format!(
                        "function '{}' has br with invalid result type {:?}",
                        function_name, instruction.ty
                    ),
                )
                .with_location(location(
                    Some(function_name.to_string()),
                    Some(function_index),
                    Some(block_index),
                    Some(instruction_index),
                )));
            }

            let target = extract_block_operand(&instruction.operands[0]).ok_or_else(|| {
                VerifyError::new(
                    code::OPERAND_KIND_INVALID,
                    format!(
                        "function '{}' has br with non-block target operand",
                        function_name
                    ),
                )
                .with_location(location(
                    Some(function_name.to_string()),
                    Some(function_index),
                    Some(block_index),
                    Some(instruction_index),
                ))
            })?;

            if !block_ids.contains(&target) {
                return Err(VerifyError::new(
                    code::BRANCH_TARGET_UNKNOWN,
                    format!(
                        "function '{}' has br to unknown block {:?}",
                        function_name, target
                    ),
                )
                .with_location(location(
                    Some(function_name.to_string()),
                    Some(function_index),
                    Some(block_index),
                    Some(instruction_index),
                )));
            }
        }
        Opcode::CondBr => {
            if instruction.operands.len() != 3 {
                return Err(VerifyError::new(
                    code::OPCODE_OPERAND_ARITY,
                    format!(
                        "function '{}' has cond_br with {} operands; expected 3",
                        function_name,
                        instruction.operands.len()
                    ),
                )
                .with_location(location(
                    Some(function_name.to_string()),
                    Some(function_index),
                    Some(block_index),
                    Some(instruction_index),
                )));
            }

            if instruction.ty != Type::Never {
                return Err(VerifyError::new(
                    code::BRANCH_RESULT_TYPE_INVALID,
                    format!(
                        "function '{}' has cond_br with invalid result type {:?}",
                        function_name, instruction.ty
                    ),
                )
                .with_location(location(
                    Some(function_name.to_string()),
                    Some(function_index),
                    Some(block_index),
                    Some(instruction_index),
                )));
            }

            if !is_value_like_operand(&instruction.operands[0]) {
                return Err(VerifyError::new(
                    code::OPERAND_KIND_INVALID,
                    format!(
                        "function '{}' has cond_br with non-value condition operand",
                        function_name
                    ),
                )
                .with_location(location(
                    Some(function_name.to_string()),
                    Some(function_index),
                    Some(block_index),
                    Some(instruction_index),
                )));
            }

            validate_value_operand_domination(
                function_name,
                function_index,
                block_index,
                instruction_index,
                current_block_id,
                Some(instruction_index),
                &instruction.operands[0],
                dominators,
                value_defs,
            )?;

            let cond_ty =
                operand_type(&instruction.operands[0], value_defs, graph).ok_or_else(|| {
                    VerifyError::new(
                        code::COND_BR_CONDITION_TYPE_INVALID,
                        format!(
                            "function '{}' has cond_br with invalid condition operand {:?}",
                            function_name, instruction.operands[0]
                        ),
                    )
                    .with_location(location(
                        Some(function_name.to_string()),
                        Some(function_index),
                        Some(block_index),
                        Some(instruction_index),
                    ))
                })?;
            if !is_int_type(cond_ty) {
                return Err(VerifyError::new(
                    code::COND_BR_CONDITION_TYPE_INVALID,
                    format!(
                        "function '{}' has cond_br with invalid condition type {:?}; expected i32 or i64",
                        function_name, cond_ty
                    ),
                )
                .with_location(location(
                    Some(function_name.to_string()),
                    Some(function_index),
                    Some(block_index),
                    Some(instruction_index),
                )));
            }

            for operand in instruction.operands.iter().skip(1) {
                let Some(target) = extract_block_operand(operand) else {
                    return Err(VerifyError::new(
                        code::OPERAND_KIND_INVALID,
                        format!(
                            "function '{}' has cond_br with non-block target operand",
                            function_name
                        ),
                    )
                    .with_location(location(
                        Some(function_name.to_string()),
                        Some(function_index),
                        Some(block_index),
                        Some(instruction_index),
                    )));
                };

                if !block_ids.contains(&target) {
                    return Err(VerifyError::new(
                        code::BRANCH_TARGET_UNKNOWN,
                        format!(
                            "function '{}' has cond_br to unknown block {:?}",
                            function_name, target
                        ),
                    )
                    .with_location(location(
                        Some(function_name.to_string()),
                        Some(function_index),
                        Some(block_index),
                        Some(instruction_index),
                    )));
                }
            }
        }
        Opcode::Phi => {
            if instruction.ty == Type::Void || instruction.ty == Type::Never {
                return Err(VerifyError::new(
                    code::PHI_RESULT_TYPE_INVALID,
                    format!(
                        "function '{}' has phi with invalid result type {:?}",
                        function_name, instruction.ty
                    ),
                )
                .with_location(location(
                    Some(function_name.to_string()),
                    Some(function_index),
                    Some(block_index),
                    Some(instruction_index),
                )));
            }

            if instruction.operands.len() < 2 || instruction.operands.len() % 2 != 0 {
                return Err(VerifyError::new(
                    code::PHI_OPERAND_SHAPE_INVALID,
                    format!(
                        "function '{}' has phi with invalid operand shape ({} operands)",
                        function_name,
                        instruction.operands.len()
                    ),
                )
                .with_location(location(
                    Some(function_name.to_string()),
                    Some(function_index),
                    Some(block_index),
                    Some(instruction_index),
                )));
            }

            let incoming_count = instruction.operands.len() / 2;
            if incoming_count != predecessors.len() {
                return Err(VerifyError::new(
                    code::PHI_INCOMING_COUNT_MISMATCH,
                    format!(
                        "function '{}' block {:?} has phi incoming count {} but predecessor count {}",
                        function_name,
                        current_block_id,
                        incoming_count,
                        predecessors.len()
                    ),
                )
                .with_location(location(
                    Some(function_name.to_string()),
                    Some(function_index),
                    Some(block_index),
                    Some(instruction_index),
                )));
            }

            for pair in instruction.operands.chunks_exact(2) {
                if !is_value_like_operand(&pair[0]) {
                    return Err(VerifyError::new(
                        code::PHI_OPERAND_SHAPE_INVALID,
                        format!(
                            "function '{}' has phi with non-value incoming operand",
                            function_name
                        ),
                    )
                    .with_location(location(
                        Some(function_name.to_string()),
                        Some(function_index),
                        Some(block_index),
                        Some(instruction_index),
                    )));
                }

                let incoming_for_use = extract_block_operand(&pair[1]).unwrap_or(current_block_id);
                validate_value_operand_domination(
                    function_name,
                    function_index,
                    block_index,
                    instruction_index,
                    incoming_for_use,
                    None,
                    &pair[0],
                    dominators,
                    value_defs,
                )?;

                let Some(incoming_block) = extract_block_operand(&pair[1]) else {
                    return Err(VerifyError::new(
                        code::PHI_OPERAND_SHAPE_INVALID,
                        format!(
                            "function '{}' has phi with non-block incoming label operand",
                            function_name
                        ),
                    )
                    .with_location(location(
                        Some(function_name.to_string()),
                        Some(function_index),
                        Some(block_index),
                        Some(instruction_index),
                    )));
                };

                if !predecessors.contains(&incoming_block) {
                    return Err(VerifyError::new(
                        code::PHI_INCOMING_NOT_PREDECESSOR,
                        format!(
                            "function '{}' has phi incoming block {:?} that is not a predecessor of {:?}",
                            function_name, incoming_block, current_block_id
                        ),
                    )
                    .with_location(location(
                        Some(function_name.to_string()),
                        Some(function_index),
                        Some(block_index),
                        Some(instruction_index),
                    )));
                }
            }
        }
        Opcode::Ret => {
            if instruction.operands.len() != 1 {
                return Err(VerifyError::new(
                    code::OPCODE_OPERAND_ARITY,
                    format!(
                        "function '{}' has ret with {} operands; expected 1",
                        function_name,
                        instruction.operands.len()
                    ),
                )
                .with_location(location(
                    Some(function_name.to_string()),
                    Some(function_index),
                    Some(block_index),
                    Some(instruction_index),
                )));
            }

            if instruction.ty != Type::Void && instruction.ty != Type::Never {
                return Err(VerifyError::new(
                    code::TERMINATOR_RESULT_TYPE_INVALID,
                    format!(
                        "function '{}' has ret with invalid result type {:?}",
                        function_name, instruction.ty
                    ),
                )
                .with_location(location(
                    Some(function_name.to_string()),
                    Some(function_index),
                    Some(block_index),
                    Some(instruction_index),
                )));
            }

            if !is_value_like_operand(&instruction.operands[0]) {
                return Err(VerifyError::new(
                    code::OPERAND_KIND_INVALID,
                    format!(
                        "function '{}' has ret with non-value operand",
                        function_name
                    ),
                )
                .with_location(location(
                    Some(function_name.to_string()),
                    Some(function_index),
                    Some(block_index),
                    Some(instruction_index),
                )));
            }

            validate_value_operand_domination(
                function_name,
                function_index,
                block_index,
                instruction_index,
                current_block_id,
                Some(instruction_index),
                &instruction.operands[0],
                dominators,
                value_defs,
            )?;
        }
    }

    Ok(())
}

fn is_arithmetic_type(ty: Type) -> bool {
    matches!(ty, Type::I32 | Type::I64 | Type::F32 | Type::F64)
}

fn is_int_type(ty: Type) -> bool {
    matches!(ty, Type::I32 | Type::I64)
}

fn is_ptr_type(ty: Type) -> bool {
    matches!(ty, Type::RawPtr | Type::CapPtr)
}

fn is_vector_type(ty: Type) -> bool {
    matches!(ty, Type::Vector(_))
}

fn vector_lane_scalar_ty(ty: Type) -> Option<Type> {
    match ty {
        Type::Vector(desc) => Some(desc.lane_type()),
        _ => None,
    }
}

fn is_void_or_never(ty: Type) -> bool {
    matches!(ty, Type::Void | Type::Never)
}

fn vector_lane_byte_size(elem: VectorElem) -> usize {
    match elem {
        VectorElem::I32 | VectorElem::F32 => 4,
        VectorElem::I64 | VectorElem::F64 => 8,
    }
}

fn vector_access_byte_size(vector_ty: Type) -> Option<usize> {
    match vector_ty {
        Type::Vector(desc) => Some(
            vector_lane_byte_size(desc.elem)
                .saturating_mul(desc.lanes as usize),
        ),
        _ => None,
    }
}

fn validate_vector_mem_access_align(
    function_name: &str,
    function_index: usize,
    block_index: usize,
    instruction_index: usize,
    opcode: &Opcode,
    mem_align: u8,
    vector_ty: Type,
) -> Result<(), VerifyError> {
    let Some(access_bytes) = vector_access_byte_size(vector_ty) else {
        return Err(VerifyError::new(
            code::OPERAND_KIND_INVALID,
            format!(
                "function '{}' has {:?} with vector memory alignment metadata on non-vector type {:?}",
                function_name, opcode, vector_ty
            ),
        )
        .with_location(location(
            Some(function_name.to_string()),
            Some(function_index),
            Some(block_index),
            Some(instruction_index),
        )));
    };

    if mem_align == 0 {
        return Err(VerifyError::new(
            code::OPERAND_KIND_INVALID,
            format!(
                "function '{}' has {:?} with mem_align=0; vector loads/stores require explicit access alignment (log2 of alignment in bytes)",
                function_name, opcode
            ),
        )
        .with_location(location(
            Some(function_name.to_string()),
            Some(function_index),
            Some(block_index),
            Some(instruction_index),
        )));
    }

    if mem_align > 31 {
        return Err(VerifyError::new(
            code::OPERAND_KIND_INVALID,
            format!(
                "function '{}' has {:?} with mem_align={} out of range (must be <= 31)",
                function_name, opcode, mem_align
            ),
        )
        .with_location(location(
            Some(function_name.to_string()),
            Some(function_index),
            Some(block_index),
            Some(instruction_index),
        )));
    }

    let align_bytes = 1usize << (mem_align as usize);
    if align_bytes < access_bytes {
        return Err(VerifyError::new(
            code::OPERAND_KIND_INVALID,
            format!(
                "function '{}' has {:?} with mem_align={} ({} byte alignment) smaller than vector access size {} bytes",
                function_name, opcode, mem_align, align_bytes, access_bytes
            ),
        )
        .with_location(location(
            Some(function_name.to_string()),
            Some(function_index),
            Some(block_index),
            Some(instruction_index),
        )));
    }

    Ok(())
}

const MEM_FLAG_VOLATILE: u8 = 0b01;
const MEM_FLAG_ATOMIC: u8 = 0b10;
const MEM_FLAG_ALLOWED_MASK: u8 = MEM_FLAG_VOLATILE | MEM_FLAG_ATOMIC;
const MEM_ORDER_MAX: u8 = 4;

fn validate_atomic_rmw_mem_metadata(
    function_name: &str,
    function_index: usize,
    block_index: usize,
    instruction_index: usize,
    instruction: &orchid_ir::instruction::Instruction,
) -> Result<(), VerifyError> {
    if instruction.mem_flags & !MEM_FLAG_ALLOWED_MASK != 0 {
        return Err(VerifyError::new(
            code::OPERAND_KIND_INVALID,
            format!(
                "function '{}' has {:?} with invalid memory flags {}",
                function_name, instruction.opcode, instruction.mem_flags
            ),
        )
        .with_location(location(
            Some(function_name.to_string()),
            Some(function_index),
            Some(block_index),
            Some(instruction_index),
        )));
    }
    if instruction.mem_order > MEM_ORDER_MAX {
        return Err(VerifyError::new(
            code::OPERAND_KIND_INVALID,
            format!(
                "function '{}' has {:?} with invalid memory order {}",
                function_name, instruction.opcode, instruction.mem_order
            ),
        )
        .with_location(location(
            Some(function_name.to_string()),
            Some(function_index),
            Some(block_index),
            Some(instruction_index),
        )));
    }
    let is_atomic = (instruction.mem_flags & MEM_FLAG_ATOMIC) != 0;
    if !is_atomic {
        return Err(VerifyError::new(
            code::OPERAND_KIND_INVALID,
            format!(
                "function '{}' has {:?} without MEM_FLAG_ATOMIC (atomic RMW requires atomic metadata)",
                function_name, instruction.opcode
            ),
        )
        .with_location(location(
            Some(function_name.to_string()),
            Some(function_index),
            Some(block_index),
            Some(instruction_index),
        )));
    }
    Ok(())
}

fn is_value_like_operand(operand: &Operand) -> bool {
    matches!(operand, Operand::Value(_) | Operand::Symbol(_))
}

fn extract_block_operand(operand: &Operand) -> Option<BlockId> {
    match operand {
        Operand::Block(block_id) => Some(*block_id),
        _ => None,
    }
}

fn operand_type(
    operand: &Operand,
    value_defs: &HashMap<ValueId, ValueDef>,
    graph: &SymbolGraph,
) -> Option<Type> {
    match operand {
        Operand::Value(value_id) => value_defs.get(value_id).map(|def| def.ty),
        Operand::Symbol(symbol_id) => graph
            .symbols()
            .iter()
            .find(|n| n.id() == *symbol_id)
            .and_then(|n| match n.data() {
                orchid_ir::SymbolData::Constant(c) => Some(c.ty()),
                orchid_ir::SymbolData::ImportedValue(i) => Some(i.ty()),
                orchid_ir::SymbolData::Function(_)
                | orchid_ir::SymbolData::ExternalFunction(_)
                | orchid_ir::SymbolData::InlineAsm(_) => None,
            }),
        Operand::Block(_) => None,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct ValueDef {
    block_id: BlockId,
    instruction_index: usize,
    ty: Type,
}

fn collect_value_definitions(
    function_name: &str,
    function_index: usize,
    blocks: &[Block],
) -> Result<HashMap<ValueId, ValueDef>, VerifyError> {
    let mut defs = HashMap::new();
    for (block_index, block) in blocks.iter().enumerate() {
        for (instruction_index, instruction) in block.instructions().iter().enumerate() {
            let Some(value_id) = instruction.result else {
                continue;
            };

            if defs.contains_key(&value_id) {
                return Err(VerifyError::new(
                    code::VALUE_REDEFINED,
                    format!(
                        "function '{}' redefines value {:?} in block {:?}",
                        function_name,
                        value_id,
                        block.id()
                    ),
                )
                .with_location(location(
                    Some(function_name.to_string()),
                    Some(function_index),
                    Some(block_index),
                    Some(instruction_index),
                )));
            }

            defs.insert(
                value_id,
                ValueDef {
                    block_id: block.id(),
                    instruction_index,
                    ty: instruction.ty,
                },
            );
        }
    }

    Ok(defs)
}

fn compute_dominators(
    blocks: &[Block],
    predecessors: &HashMap<BlockId, HashSet<BlockId>>,
) -> HashMap<BlockId, HashSet<BlockId>> {
    if blocks.is_empty() {
        return HashMap::new();
    }

    let entry = blocks[0].id();
    let all_ids: HashSet<BlockId> = blocks.iter().map(|block| block.id()).collect();
    let mut dom = HashMap::new();

    for block in blocks {
        let id = block.id();
        let initial = if id == entry {
            let mut set = HashSet::new();
            set.insert(id);
            set
        } else if predecessors.get(&id).map(|p| p.is_empty()).unwrap_or(true) {
            let mut set = HashSet::new();
            set.insert(id);
            set
        } else {
            all_ids.clone()
        };
        dom.insert(id, initial);
    }

    let mut changed = true;
    while changed {
        changed = false;
        for block in blocks.iter().skip(1) {
            let id = block.id();
            let preds = predecessors.get(&id).cloned().unwrap_or_default();
            let mut new_set = if preds.is_empty() {
                HashSet::new()
            } else {
                let mut iter = preds.iter();
                let first = iter
                    .next()
                    .and_then(|pred| dom.get(pred).cloned())
                    .unwrap_or_default();
                let mut intersection = first;
                for pred in iter {
                    if let Some(pred_dom) = dom.get(pred) {
                        intersection.retain(|candidate| pred_dom.contains(candidate));
                    }
                }
                intersection
            };
            new_set.insert(id);

            if dom.get(&id) != Some(&new_set) {
                dom.insert(id, new_set);
                changed = true;
            }
        }
    }

    dom
}

fn validate_value_operand_domination(
    function_name: &str,
    function_index: usize,
    block_index: usize,
    instruction_index: usize,
    use_block_id: BlockId,
    use_instruction_index: Option<usize>,
    operand: &Operand,
    dominators: &HashMap<BlockId, HashSet<BlockId>>,
    value_defs: &HashMap<ValueId, ValueDef>,
) -> Result<(), VerifyError> {
    let Operand::Value(value_id) = operand else {
        return Ok(());
    };

    let Some(def) = value_defs.get(value_id).copied() else {
        return Err(VerifyError::new(
            code::UNDEFINED_VALUE_USE,
            format!(
                "function '{}' uses value {:?} in block {:?} but no local definition or module import exists",
                function_name, value_id, use_block_id
            ),
        )
        .with_location(location(
            Some(function_name.to_string()),
            Some(function_index),
            Some(block_index),
            Some(instruction_index),
        )));
    };

    let dominated = dominators
        .get(&use_block_id)
        .map(|doms| doms.contains(&def.block_id))
        .unwrap_or(false);
    if !dominated {
        return Err(VerifyError::new(
            code::VALUE_USE_NOT_DOMINATED,
            format!(
                "function '{}' uses value {:?} in block {:?} without dominance from defining block {:?}",
                function_name, value_id, use_block_id, def.block_id
            ),
        )
        .with_location(location(
            Some(function_name.to_string()),
            Some(function_index),
            Some(block_index),
            Some(instruction_index),
        )));
    }

    if def.block_id == use_block_id {
        if let Some(use_index) = use_instruction_index {
            if def.instruction_index >= use_index {
                return Err(VerifyError::new(
                    code::VALUE_USE_NOT_DOMINATED,
                    format!(
                        "function '{}' uses value {:?} before its definition in block {:?}",
                        function_name, value_id, use_block_id
                    ),
                )
                .with_location(location(
                    Some(function_name.to_string()),
                    Some(function_index),
                    Some(block_index),
                    Some(instruction_index),
                )));
            }
        }
    }

    Ok(())
}

fn build_predecessor_map(
    blocks: &[Block],
    block_ids: &HashSet<BlockId>,
) -> HashMap<BlockId, HashSet<BlockId>> {
    let mut predecessors = HashMap::new();
    for block in blocks {
        predecessors.entry(block.id()).or_insert_with(HashSet::new);
    }

    for block in blocks {
        let Some(terminator) = block.instructions().last() else {
            continue;
        };

        match terminator.opcode {
            Opcode::Br => {
                if let Some(target) = terminator.operands.first().and_then(extract_block_operand) {
                    if block_ids.contains(&target) {
                        predecessors
                            .entry(target)
                            .or_insert_with(HashSet::new)
                            .insert(block.id());
                    }
                }
            }
            Opcode::CondBr => {
                for operand in terminator.operands.iter().skip(1).take(2) {
                    if let Some(target) = extract_block_operand(operand) {
                        if block_ids.contains(&target) {
                            predecessors
                                .entry(target)
                                .or_insert_with(HashSet::new)
                                .insert(block.id());
                        }
                    }
                }
            }
            _ => {}
        }
    }

    predecessors
}

fn validate_phi_placement(
    function_name: &str,
    function_index: usize,
    block_index: usize,
    block: &Block,
) -> Result<(), VerifyError> {
    let mut seen_non_phi = false;
    for (instruction_index, instruction) in block.instructions().iter().enumerate() {
        if matches!(instruction.opcode, Opcode::Phi) {
            if seen_non_phi {
                return Err(VerifyError::new(
                    code::PHI_POSITION_INVALID,
                    format!(
                        "function '{}' block {:?} has phi after non-phi instruction",
                        function_name,
                        block.id()
                    ),
                )
                .with_location(location(
                    Some(function_name.to_string()),
                    Some(function_index),
                    Some(block_index),
                    Some(instruction_index),
                )));
            }
        } else {
            seen_non_phi = true;
        }
    }

    Ok(())
}

fn location(
    function_name: Option<String>,
    function_index: Option<usize>,
    block_index: Option<usize>,
    instruction_index: Option<usize>,
) -> VerifyLocation {
    VerifyLocation {
        function_name,
        function_index,
        block_index,
        instruction_index,
    }
}

#[cfg(test)]
mod tests {
    use super::Verifier;
    use crate::diagnostics::code;
    use orchid_ir::block::{Block, BlockId};
    use orchid_ir::function::Function;
    use orchid_ir::graph::SymbolGraph;
    use orchid_ir::instruction::{Instruction, Opcode, Operand};
    use orchid_ir::types::{Type, VectorDesc, VectorElem};
    use orchid_ir::value::ValueId;

    fn graph_with_function(namespace: &str, function: Function) -> SymbolGraph {
        let mut graph = SymbolGraph::new();
        let ns = graph.add_namespace(namespace);
        let sym = graph.add_function_symbol(function);
        graph
            .attach_symbol_to_namespace(ns, sym)
            .expect("namespace attach");
        graph
    }

    #[test]
    fn empty_name_module_is_rejected() {
        let verifier = Verifier;
        let mut graph = SymbolGraph::new();
        graph.add_namespace("");
        assert!(verifier.verify(&graph).is_err());
    }

    #[test]
    fn duplicate_function_names_are_rejected() {
        let verifier = Verifier;
        let mut graph = SymbolGraph::new();
        let ns = graph.add_namespace("m");
        let f0 = graph.add_function_symbol(Function::new("f"));
        let f1 = graph.add_function_symbol(Function::new("f"));
        graph.attach_symbol_to_namespace(ns, f0).expect("attach");
        graph.attach_symbol_to_namespace(ns, f1).expect("attach");
        assert!(verifier.verify(&graph).is_err());
    }

    #[test]
    fn missing_terminator_is_rejected() {
        let verifier = Verifier;
        let mut function = Function::new("f");
        let block = Block::new(BlockId(0));
        function.add_block(block);
        let graph = graph_with_function("m", function);
        assert!(verifier.verify(&graph).is_err());
    }

    #[test]
    fn terminated_block_is_accepted() {
        let verifier = Verifier;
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
        let sym = graph.add_function_symbol(function);
        graph.attach_symbol_to_namespace(ns, sym).expect("attach");
        assert!(verifier.verify(&graph).is_ok());
    }

    #[test]
    fn arithmetic_instruction_with_wrong_arity_is_rejected() {
        let verifier = Verifier;
        let mut function = Function::new("f");
        let mut block = Block::new(BlockId(0));
        block.append_instruction(Instruction {
            opcode: Opcode::Add,
            ty: Type::I64,
            result: None,
            operands: vec![Operand::Value(ValueId(0))],
            mem_flags: 0,
            mem_order: 0,
            mem_align: 0,
        });
        block.append_instruction(Instruction::ret(Operand::Value(ValueId(0))));
        function.add_block(block);
        let graph = graph_with_function("m", function);

        assert!(verifier.verify(&graph).is_err());
    }

    #[test]
    fn arithmetic_instruction_with_invalid_type_is_rejected() {
        let verifier = Verifier;
        let mut function = Function::new("f");
        let mut block = Block::new(BlockId(0));
        block.append_instruction(Instruction {
            opcode: Opcode::Mul,
            ty: Type::Void,
            result: None,
            operands: vec![Operand::Value(ValueId(0)), Operand::Value(ValueId(1))],
            mem_flags: 0,
            mem_order: 0,
            mem_align: 0,
        });
        block.append_instruction(Instruction::ret(Operand::Value(ValueId(0))));
        function.add_block(block);
        let graph = graph_with_function("m", function);

        assert!(verifier.verify(&graph).is_err());
    }

    #[test]
    fn ret_with_non_void_non_never_type_is_rejected() {
        let verifier = Verifier;
        let mut function = Function::new("f");
        let mut block = Block::new(BlockId(0));
        block.append_instruction(Instruction {
            opcode: Opcode::Ret,
            ty: Type::I64,
            result: None,
            operands: vec![Operand::Value(ValueId(0))],
            mem_flags: 0,
            mem_order: 0,
            mem_align: 0,
        });
        function.add_block(block);
        let graph = graph_with_function("m", function);

        assert!(verifier.verify(&graph).is_err());
    }

    #[test]
    fn semantic_error_contains_location() {
        let verifier = Verifier;
        let mut function = Function::new("f");
        let mut block = Block::new(BlockId(0));
        block.append_instruction(Instruction {
            opcode: Opcode::Add,
            ty: Type::I64,
            result: None,
            operands: vec![Operand::Value(ValueId(0))],
            mem_flags: 0,
            mem_order: 0,
            mem_align: 0,
        });
        block.append_instruction(Instruction::ret(Operand::Value(ValueId(0))));
        function.add_block(block);
        let graph = graph_with_function("m", function);

        let error = verifier.verify(&graph).expect_err("must fail");
        assert_eq!(error.code, code::OPCODE_OPERAND_ARITY);
        assert!(error.location.is_some());
    }

    #[test]
    fn branch_to_unknown_block_is_rejected() {
        let verifier = Verifier;
        let mut function = Function::new("f");
        let mut block = Block::new(BlockId(0));
        block.append_instruction(Instruction::br(BlockId(9)));
        function.add_block(block);
        let graph = graph_with_function("m", function);

        let error = verifier.verify(&graph).expect_err("must fail");
        assert_eq!(error.code, code::BRANCH_TARGET_UNKNOWN);
    }

    #[test]
    fn cond_branch_with_invalid_operand_shape_is_rejected() {
        let verifier = Verifier;
        let mut function = Function::new("f");
        let mut entry = Block::new(BlockId(0));
        let mut next = Block::new(BlockId(1));
        entry.append_instruction(Instruction {
            opcode: Opcode::CondBr,
            ty: Type::Never,
            result: None,
            operands: vec![
                Operand::Block(BlockId(0)),
                Operand::Block(BlockId(1)),
                Operand::Block(BlockId(1)),
            ],
            mem_flags: 0,
            mem_order: 0,
            mem_align: 0,
        });
        next.append_instruction(Instruction::ret(Operand::Value(ValueId(0))));
        function.add_block(entry);
        function.add_block(next);
        let graph = graph_with_function("m", function);

        let error = verifier.verify(&graph).expect_err("must fail");
        assert_eq!(error.code, code::OPERAND_KIND_INVALID);
    }

    #[test]
    fn phi_incoming_count_mismatch_is_rejected() {
        let verifier = Verifier;
        let mut graph = SymbolGraph::new();
        let ns = graph.add_namespace("m");
        let cond = graph.add_imported_value_symbol(orchid_ir::ImportedValue::new(
            "std.env",
            "cond",
            Type::I64,
        ));
        graph.attach_symbol_to_namespace(ns, cond).expect("attach");
        let mut function = Function::new("f");

        let mut entry = Block::new(BlockId(0));
        let mut then_block = Block::new(BlockId(1));
        let mut merge = Block::new(BlockId(2));

        entry.append_instruction(Instruction::cond_br(
            Operand::Symbol(cond),
            BlockId(1),
            BlockId(2),
        ));
        then_block.append_instruction(Instruction::br(BlockId(2)));
        merge.append_instruction(Instruction::phi(
            Type::I64,
            vec![(Operand::Value(ValueId(1)), BlockId(1))],
        ));
        merge.append_instruction(Instruction::ret(Operand::Value(ValueId(2))));

        function.add_block(entry);
        function.add_block(then_block);
        function.add_block(merge);
        let sym = graph.add_function_symbol(function);
        graph.attach_symbol_to_namespace(ns, sym).expect("attach");

        let error = verifier.verify(&graph).expect_err("must fail");
        assert_eq!(error.code, code::PHI_INCOMING_COUNT_MISMATCH);
    }

    #[test]
    fn phi_with_non_predecessor_label_is_rejected() {
        let verifier = Verifier;
        let mut graph = SymbolGraph::new();
        let ns = graph.add_namespace("m");
        let cond = graph.add_imported_value_symbol(orchid_ir::ImportedValue::new(
            "std.env",
            "cond",
            Type::I64,
        ));
        let left_val = graph.add_imported_value_symbol(orchid_ir::ImportedValue::new(
            "std.env",
            "left",
            Type::I64,
        ));
        let right_val = graph.add_imported_value_symbol(orchid_ir::ImportedValue::new(
            "std.env",
            "right",
            Type::I64,
        ));
        graph.attach_symbol_to_namespace(ns, cond).expect("attach");
        graph
            .attach_symbol_to_namespace(ns, left_val)
            .expect("attach");
        graph
            .attach_symbol_to_namespace(ns, right_val)
            .expect("attach");
        let mut function = Function::new("f");

        let mut entry = Block::new(BlockId(0));
        let mut left = Block::new(BlockId(1));
        let mut merge = Block::new(BlockId(2));

        entry.append_instruction(Instruction::cond_br(
            Operand::Symbol(cond),
            BlockId(1),
            BlockId(2),
        ));
        left.append_instruction(Instruction::br(BlockId(2)));
        merge.append_instruction(Instruction::phi(
            Type::I64,
            vec![
                (Operand::Symbol(left_val), BlockId(9)),
                (Operand::Symbol(right_val), BlockId(1)),
            ],
        ));
        merge.append_instruction(Instruction::ret(Operand::Symbol(right_val)));

        function.add_block(entry);
        function.add_block(left);
        function.add_block(merge);
        let sym = graph.add_function_symbol(function);
        graph.attach_symbol_to_namespace(ns, sym).expect("attach");

        let error = verifier.verify(&graph).expect_err("must fail");
        assert_eq!(error.code, code::PHI_INCOMING_NOT_PREDECESSOR);
    }

    #[test]
    fn phi_must_be_at_block_start() {
        let verifier = Verifier;
        let mut graph = SymbolGraph::new();
        let ns = graph.add_namespace("m");
        let cond = graph.add_imported_value_symbol(orchid_ir::ImportedValue::new(
            "std.env",
            "cond",
            Type::I64,
        ));
        graph.attach_symbol_to_namespace(ns, cond).expect("attach");
        let mut function = Function::new("f");

        let mut entry = Block::new(BlockId(0));
        let mut left = Block::new(BlockId(1));
        let mut merge = Block::new(BlockId(2));

        entry.append_instruction(Instruction::cond_br(
            Operand::Symbol(cond),
            BlockId(1),
            BlockId(2),
        ));
        left.append_instruction(Instruction::br(BlockId(2)));
        merge.append_instruction(Instruction {
            opcode: Opcode::Add,
            ty: Type::I64,
            result: None,
            operands: vec![Operand::Value(ValueId(1)), Operand::Value(ValueId(2))],
            mem_flags: 0,
            mem_order: 0,
            mem_align: 0,
        });
        merge.append_instruction(Instruction::phi(
            Type::I64,
            vec![
                (Operand::Value(ValueId(3)), BlockId(0)),
                (Operand::Value(ValueId(4)), BlockId(1)),
            ],
        ));
        merge.append_instruction(Instruction::ret(Operand::Value(ValueId(5))));

        function.add_block(entry);
        function.add_block(left);
        function.add_block(merge);
        let sym = graph.add_function_symbol(function);
        graph.attach_symbol_to_namespace(ns, sym).expect("attach");

        let error = verifier.verify(&graph).expect_err("must fail");
        assert_eq!(error.code, code::PHI_POSITION_INVALID);
    }

    #[test]
    fn duplicate_value_definition_is_rejected() {
        let verifier = Verifier;
        let mut function = Function::new("f");
        let mut block = Block::new(BlockId(0));
        block.append_instruction(Instruction {
            opcode: Opcode::Add,
            ty: Type::I64,
            result: Some(ValueId(1)),
            operands: vec![Operand::Value(ValueId(0)), Operand::Value(ValueId(0))],
            mem_flags: 0,
            mem_order: 0,
            mem_align: 0,
        });
        block.append_instruction(Instruction {
            opcode: Opcode::Sub,
            ty: Type::I64,
            result: Some(ValueId(1)),
            operands: vec![Operand::Value(ValueId(0)), Operand::Value(ValueId(0))],
            mem_flags: 0,
            mem_order: 0,
            mem_align: 0,
        });
        block.append_instruction(Instruction::ret(Operand::Value(ValueId(1))));
        function.add_block(block);
        let graph = graph_with_function("m", function);

        let error = verifier.verify(&graph).expect_err("must fail");
        assert_eq!(error.code, code::VALUE_REDEFINED);
    }

    #[test]
    fn non_dominating_value_use_is_rejected() {
        let verifier = Verifier;
        let mut graph = SymbolGraph::new();
        let ns = graph.add_namespace("m");
        let arg0 = graph.add_imported_value_symbol(orchid_ir::ImportedValue::new(
            "std.env",
            "arg0",
            Type::I64,
        ));
        graph.attach_symbol_to_namespace(ns, arg0).expect("attach");
        let mut function = Function::new("f");

        let mut entry = Block::new(BlockId(0));
        let mut left = Block::new(BlockId(1));
        let mut right = Block::new(BlockId(2));
        let mut merge = Block::new(BlockId(3));

        entry.append_instruction(Instruction::cond_br(
            Operand::Symbol(arg0),
            BlockId(1),
            BlockId(2),
        ));
        left.append_instruction(Instruction {
            opcode: Opcode::Add,
            ty: Type::I64,
            result: Some(ValueId(10)),
            operands: vec![Operand::Symbol(arg0), Operand::Symbol(arg0)],
            mem_flags: 0,
            mem_order: 0,
            mem_align: 0,
        });
        left.append_instruction(Instruction::br(BlockId(3)));
        right.append_instruction(Instruction::br(BlockId(3)));
        merge.append_instruction(Instruction {
            opcode: Opcode::Add,
            ty: Type::I64,
            result: Some(ValueId(11)),
            operands: vec![Operand::Value(ValueId(10)), Operand::Symbol(arg0)],
            mem_flags: 0,
            mem_order: 0,
            mem_align: 0,
        });
        merge.append_instruction(Instruction::ret(Operand::Value(ValueId(11))));

        function.add_block(entry);
        function.add_block(left);
        function.add_block(right);
        function.add_block(merge);
        let sym = graph.add_function_symbol(function);
        graph.attach_symbol_to_namespace(ns, sym).expect("attach");

        let error = verifier.verify(&graph).expect_err("must fail");
        assert_eq!(error.code, code::VALUE_USE_NOT_DOMINATED);
    }

    #[test]
    fn undefined_value_use_is_rejected() {
        let verifier = Verifier;
        let mut function = Function::new("f");
        let mut block = Block::new(BlockId(0));
        block.append_instruction(Instruction::ret(Operand::Value(ValueId(99))));
        function.add_block(block);
        let graph = graph_with_function("m", function);

        let error = verifier.verify(&graph).expect_err("must fail");
        assert_eq!(error.code, code::UNDEFINED_VALUE_USE);
    }

    #[test]
    fn imported_value_use_is_accepted() {
        let verifier = Verifier;
        let mut graph = SymbolGraph::new();
        let ns = graph.add_namespace("m");
        let import = graph.add_imported_value_symbol(orchid_ir::ImportedValue::new(
            "std.net",
            "socket_fd",
            Type::I64,
        ));
        graph
            .attach_symbol_to_namespace(ns, import)
            .expect("attach");
        let mut function = Function::new("f");
        let mut block = Block::new(BlockId(0));
        block.append_instruction(Instruction::ret(Operand::Symbol(import)));
        function.add_block(block);
        let sym = graph.add_function_symbol(function);
        graph.attach_symbol_to_namespace(ns, sym).expect("attach");

        assert!(verifier.verify(&graph).is_ok());
    }

    #[test]
    fn load_with_non_atomic_memory_order_is_accepted() {
        let verifier = Verifier;
        let mut graph = SymbolGraph::new();
        let ns = graph.add_namespace("m");
        let ptr =
            graph.add_imported_value_symbol(orchid_ir::ImportedValue::new("m", "p", Type::RawPtr));
        graph.attach_symbol_to_namespace(ns, ptr).expect("attach");

        let mut function = Function::new("f");
        let mut block = Block::new(BlockId(0));
        block.append_instruction(Instruction {
            opcode: Opcode::Load,
            ty: Type::I64,
            result: Some(ValueId(0)),
            operands: vec![Operand::Symbol(ptr)],
            mem_flags: 0,
            mem_order: 1,
            mem_align: 0,
        });
        block.append_instruction(Instruction::ret(Operand::Value(ValueId(0))));
        function.add_block(block);
        let sym = graph.add_function_symbol(function);
        graph.attach_symbol_to_namespace(ns, sym).expect("attach");

        assert!(verifier.verify(&graph).is_ok());
    }

    #[test]
    fn store_with_extended_mem_metadata_is_accepted() {
        let verifier = Verifier;
        let mut graph = SymbolGraph::new();
        let ns = graph.add_namespace("m");
        let ptr =
            graph.add_imported_value_symbol(orchid_ir::ImportedValue::new("m", "p", Type::RawPtr));
        let value = graph.add_imported_value_symbol(orchid_ir::ImportedValue::new("m", "v", Type::I64));
        graph.attach_symbol_to_namespace(ns, ptr).expect("attach");
        graph.attach_symbol_to_namespace(ns, value).expect("attach");

        let mut function = Function::new("f");
        let mut block = Block::new(BlockId(0));
        block.append_instruction(Instruction {
            opcode: Opcode::Store,
            ty: Type::Void,
            result: None,
            operands: vec![Operand::Symbol(ptr), Operand::Symbol(value)],
            mem_flags: 0xF0,
            mem_order: 7,
            mem_align: 6,
        });
        block.append_instruction(Instruction::ret(Operand::Symbol(ptr)));
        function.add_block(block);
        let sym = graph.add_function_symbol(function);
        graph.attach_symbol_to_namespace(ns, sym).expect("attach");

        assert!(verifier.verify(&graph).is_ok());
    }

    #[test]
    fn atomic_add_without_atomic_flag_is_rejected() {
        let verifier = Verifier;
        let mut graph = SymbolGraph::new();
        let ns = graph.add_namespace("m");
        let ptr =
            graph.add_imported_value_symbol(orchid_ir::ImportedValue::new("m", "p", Type::RawPtr));
        let v = graph.add_imported_value_symbol(orchid_ir::ImportedValue::new("m", "v", Type::I64));
        graph.attach_symbol_to_namespace(ns, ptr).expect("attach");
        graph.attach_symbol_to_namespace(ns, v).expect("attach");

        let mut function = Function::new("f");
        let mut block = Block::new(BlockId(0));
        block.append_instruction(Instruction {
            opcode: Opcode::AtomicAdd,
            ty: Type::I64,
            result: Some(ValueId(0)),
            operands: vec![Operand::Symbol(ptr), Operand::Symbol(v)],
            mem_flags: 0,
            mem_order: 0,
            mem_align: 0,
        });
        block.append_instruction(Instruction::ret(Operand::Value(ValueId(0))));
        function.add_block(block);
        let sym = graph.add_function_symbol(function);
        graph.attach_symbol_to_namespace(ns, sym).expect("attach");

        let err = verifier.verify(&graph).expect_err("must fail");
        assert_eq!(err.code, code::OPERAND_KIND_INVALID);
    }

    #[test]
    fn atomic_add_with_atomic_metadata_is_accepted() {
        let verifier = Verifier;
        let mut graph = SymbolGraph::new();
        let ns = graph.add_namespace("m");
        let ptr =
            graph.add_imported_value_symbol(orchid_ir::ImportedValue::new("m", "p", Type::RawPtr));
        let v = graph.add_imported_value_symbol(orchid_ir::ImportedValue::new("m", "v", Type::I64));
        graph.attach_symbol_to_namespace(ns, ptr).expect("attach");
        graph.attach_symbol_to_namespace(ns, v).expect("attach");

        let mut function = Function::new("f");
        let mut block = Block::new(BlockId(0));
        block.append_instruction(Instruction {
            opcode: Opcode::AtomicAdd,
            ty: Type::I64,
            result: Some(ValueId(0)),
            operands: vec![Operand::Symbol(ptr), Operand::Symbol(v)],
            mem_flags: 0b10,
            mem_order: 0,
            mem_align: 0,
        });
        block.append_instruction(Instruction::ret(Operand::Value(ValueId(0))));
        function.add_block(block);
        let sym = graph.add_function_symbol(function);
        graph.attach_symbol_to_namespace(ns, sym).expect("attach");

        assert!(verifier.verify(&graph).is_ok());
    }

    #[test]
    fn cmpxchg_wrong_arity_is_rejected() {
        let verifier = Verifier;
        let mut graph = SymbolGraph::new();
        let ns = graph.add_namespace("m");
        let ptr =
            graph.add_imported_value_symbol(orchid_ir::ImportedValue::new("m", "p", Type::RawPtr));
        let a = graph.add_imported_value_symbol(orchid_ir::ImportedValue::new("m", "a", Type::I64));
        graph.attach_symbol_to_namespace(ns, ptr).expect("attach");
        graph.attach_symbol_to_namespace(ns, a).expect("attach");

        let mut function = Function::new("f");
        let mut block = Block::new(BlockId(0));
        block.append_instruction(Instruction {
            opcode: Opcode::CmpXchg,
            ty: Type::I64,
            result: Some(ValueId(0)),
            operands: vec![Operand::Symbol(ptr), Operand::Symbol(a)],
            mem_flags: 0b10,
            mem_order: 0,
            mem_align: 0,
        });
        block.append_instruction(Instruction::ret(Operand::Value(ValueId(0))));
        function.add_block(block);
        let sym = graph.add_function_symbol(function);
        graph.attach_symbol_to_namespace(ns, sym).expect("attach");

        let err = verifier.verify(&graph).expect_err("must fail");
        assert_eq!(err.code, code::OPCODE_OPERAND_ARITY);
    }

    #[test]
    fn vload_with_pointer_and_vector_ty_is_accepted() {
        let verifier = Verifier;
        let mut graph = SymbolGraph::new();
        let ns = graph.add_namespace("m");
        let ptr =
            graph.add_imported_value_symbol(orchid_ir::ImportedValue::new("m", "p", Type::RawPtr));
        graph.attach_symbol_to_namespace(ns, ptr).expect("attach");

        let vty = Type::Vector(VectorDesc::new(VectorElem::F32, 4).expect("f32x4"));

        let mut function = Function::new("f");
        let mut block = Block::new(BlockId(0));
        block.append_instruction(Instruction {
            opcode: Opcode::VLoad,
            ty: vty,
            result: Some(ValueId(0)),
            operands: vec![Operand::Symbol(ptr)],
            mem_flags: 0,
            mem_order: 0,
            mem_align: 4,
        });
        block.append_instruction(Instruction::ret(Operand::Value(ValueId(0))));
        function.add_block(block);
        let sym = graph.add_function_symbol(function);
        graph.attach_symbol_to_namespace(ns, sym).expect("attach");

        assert!(verifier.verify(&graph).is_ok());
    }

    #[test]
    fn vload_rejects_mem_align_zero() {
        let verifier = Verifier;
        let mut graph = SymbolGraph::new();
        let ns = graph.add_namespace("m");
        let ptr =
            graph.add_imported_value_symbol(orchid_ir::ImportedValue::new("m", "p", Type::RawPtr));
        graph.attach_symbol_to_namespace(ns, ptr).expect("attach");

        let vty = Type::Vector(VectorDesc::new(VectorElem::F32, 4).expect("f32x4"));

        let mut function = Function::new("f");
        let mut block = Block::new(BlockId(0));
        block.append_instruction(Instruction {
            opcode: Opcode::VLoad,
            ty: vty,
            result: Some(ValueId(0)),
            operands: vec![Operand::Symbol(ptr)],
            mem_flags: 0,
            mem_order: 0,
            mem_align: 0,
        });
        block.append_instruction(Instruction::ret(Operand::Value(ValueId(0))));
        function.add_block(block);
        let sym = graph.add_function_symbol(function);
        graph.attach_symbol_to_namespace(ns, sym).expect("attach");

        let err = verifier.verify(&graph).expect_err("must fail");
        assert_eq!(err.code, code::OPERAND_KIND_INVALID);
    }

    #[test]
    fn vload_rejects_mem_align_smaller_than_vector_size() {
        let verifier = Verifier;
        let mut graph = SymbolGraph::new();
        let ns = graph.add_namespace("m");
        let ptr =
            graph.add_imported_value_symbol(orchid_ir::ImportedValue::new("m", "p", Type::RawPtr));
        graph.attach_symbol_to_namespace(ns, ptr).expect("attach");

        let vty = Type::Vector(VectorDesc::new(VectorElem::F32, 4).expect("f32x4"));

        let mut function = Function::new("f");
        let mut block = Block::new(BlockId(0));
        block.append_instruction(Instruction {
            opcode: Opcode::VLoad,
            ty: vty,
            result: Some(ValueId(0)),
            operands: vec![Operand::Symbol(ptr)],
            mem_flags: 0,
            mem_order: 0,
            mem_align: 3,
        });
        block.append_instruction(Instruction::ret(Operand::Value(ValueId(0))));
        function.add_block(block);
        let sym = graph.add_function_symbol(function);
        graph.attach_symbol_to_namespace(ns, sym).expect("attach");

        let err = verifier.verify(&graph).expect_err("must fail");
        assert_eq!(err.code, code::OPERAND_KIND_INVALID);
    }

    #[test]
    fn vstore_with_matching_vector_ty_and_align_is_accepted() {
        let verifier = Verifier;
        let mut graph = SymbolGraph::new();
        let ns = graph.add_namespace("m");
        let ptr =
            graph.add_imported_value_symbol(orchid_ir::ImportedValue::new("m", "p", Type::RawPtr));
        let vty = Type::Vector(VectorDesc::new(VectorElem::F32, 4).expect("f32x4"));
        let vec_sym =
            graph.add_imported_value_symbol(orchid_ir::ImportedValue::new("m", "v", vty));
        graph.attach_symbol_to_namespace(ns, ptr).expect("attach");
        graph.attach_symbol_to_namespace(ns, vec_sym).expect("attach");

        let mut function = Function::new("f");
        let mut block = Block::new(BlockId(0));
        block.append_instruction(Instruction {
            opcode: Opcode::VStore,
            ty: vty,
            result: None,
            operands: vec![Operand::Symbol(ptr), Operand::Symbol(vec_sym)],
            mem_flags: 0,
            mem_order: 0,
            mem_align: 4,
        });
        block.append_instruction(Instruction::ret(Operand::Symbol(vec_sym)));
        function.add_block(block);
        let sym = graph.add_function_symbol(function);
        graph.attach_symbol_to_namespace(ns, sym).expect("attach");

        assert!(verifier.verify(&graph).is_ok());
    }

    #[test]
    fn vstore_rejects_value_ty_mismatch() {
        let verifier = Verifier;
        let mut graph = SymbolGraph::new();
        let ns = graph.add_namespace("m");
        let ptr =
            graph.add_imported_value_symbol(orchid_ir::ImportedValue::new("m", "p", Type::RawPtr));
        let store_ty = Type::Vector(VectorDesc::new(VectorElem::F32, 4).expect("f32x4"));
        let wrong_ty = Type::Vector(VectorDesc::new(VectorElem::I32, 4).expect("i32x4"));
        let vec_sym =
            graph.add_imported_value_symbol(orchid_ir::ImportedValue::new("m", "v", wrong_ty));
        graph.attach_symbol_to_namespace(ns, ptr).expect("attach");
        graph.attach_symbol_to_namespace(ns, vec_sym).expect("attach");

        let mut function = Function::new("f");
        let mut block = Block::new(BlockId(0));
        block.append_instruction(Instruction {
            opcode: Opcode::VStore,
            ty: store_ty,
            result: None,
            operands: vec![Operand::Symbol(ptr), Operand::Symbol(vec_sym)],
            mem_flags: 0,
            mem_order: 0,
            mem_align: 4,
        });
        block.append_instruction(Instruction::ret(Operand::Symbol(vec_sym)));
        function.add_block(block);
        let sym = graph.add_function_symbol(function);
        graph.attach_symbol_to_namespace(ns, sym).expect("attach");

        let err = verifier.verify(&graph).expect_err("must fail");
        assert_eq!(err.code, code::OPERAND_KIND_INVALID);
    }

    #[test]
    fn vbroadcast_rejects_scalar_lane_type_mismatch() {
        let verifier = Verifier;
        let mut graph = SymbolGraph::new();
        let ns = graph.add_namespace("m");
        let x = graph.add_imported_value_symbol(orchid_ir::ImportedValue::new("m", "x", Type::I64));
        graph.attach_symbol_to_namespace(ns, x).expect("attach");

        let vty = Type::Vector(VectorDesc::new(VectorElem::F32, 4).expect("f32x4"));

        let mut function = Function::new("f");
        let mut block = Block::new(BlockId(0));
        block.append_instruction(Instruction {
            opcode: Opcode::VBroadcast,
            ty: vty,
            result: Some(ValueId(0)),
            operands: vec![Operand::Symbol(x)],
            mem_flags: 0,
            mem_order: 0,
            mem_align: 0,
        });
        block.append_instruction(Instruction::ret(Operand::Value(ValueId(0))));
        function.add_block(block);
        let sym = graph.add_function_symbol(function);
        graph.attach_symbol_to_namespace(ns, sym).expect("attach");

        let err = verifier.verify(&graph).expect_err("must fail");
        assert_eq!(err.code, code::OPERAND_KIND_INVALID);
    }
}
