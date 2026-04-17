//! Effect-aware optimizer legality helpers.
//!
//! The optimization pipeline itself is currently scaffolded, but we provide
//! reusable, effect-model-based legality predicates that later passes can
//! call to remain consistent about side effects / reordering.

use orchid_ir::effects::compute_instruction_effect;
use orchid_ir::instruction::{Instruction, Opcode};
use orchid_ir::SymbolGraph;

/// Returns `true` if `instruction` has no observable side effects in the
/// current effect model.
pub fn instruction_is_pure(graph: &SymbolGraph, instruction: &Instruction) -> bool {
    let effect = compute_instruction_effect(graph, instruction);
    effect.flags.0 == 0
}

/// Checks if we can (speculatively) if-convert a CFG shape
/// `cond_br(cond, then, else)` + `then: ...; br(merge)` + `else: ...; br(merge)`
/// into a dataflow `select` without requiring side-effect legality.
///
/// Conservative rule (for now):
/// - all non-terminator instructions in both arms must be pure (no memory reads/writes,
///   no other side effects, no calls with memory effects).
pub fn arms_are_if_convertible_for_select(
    graph: &SymbolGraph,
    then_instructions: &[Instruction],
    else_instructions: &[Instruction],
) -> bool {
    then_instructions
        .iter()
        .chain(else_instructions.iter())
        .filter(|inst| !is_terminator_like(&inst.opcode))
        .all(|inst| instruction_is_pure(graph, inst))
}

fn is_terminator_like(opcode: &Opcode) -> bool {
    matches!(opcode, Opcode::Br | Opcode::CondBr | Opcode::Ret)
}

#[cfg(test)]
mod tests {
    use super::*;
    use orchid_ir::instruction::Operand;
    use orchid_ir::types::Type;
    use orchid_ir::value::ValueId;

    #[test]
    fn if_convertible_when_arms_are_pure_value_ops() {
        let graph = SymbolGraph::new();

        let then_insts = vec![Instruction {
            opcode: Opcode::Add,
            ty: Type::I64,
            result: Some(ValueId(0)),
            operands: vec![],
            mem_flags: 0,
            mem_order: 0,
            mem_align: 0,
        }];
        let else_insts = vec![Instruction {
            opcode: Opcode::Sub,
            ty: Type::I64,
            result: Some(ValueId(1)),
            operands: vec![],
            mem_flags: 0,
            mem_order: 0,
            mem_align: 0,
        }];

        assert!(arms_are_if_convertible_for_select(&graph, &then_insts, &else_insts));
    }

    #[test]
    fn not_if_convertible_when_arm_has_load() {
        let graph = SymbolGraph::new();

        let then_insts = vec![Instruction {
            opcode: Opcode::Load,
            ty: Type::I64,
            result: Some(ValueId(0)),
            operands: vec![Operand::Symbol(orchid_ir::SymbolId(123))],
            mem_flags: 0,
            mem_order: 0,
            mem_align: 0,
        }];
        let else_insts = vec![Instruction {
            opcode: Opcode::Add,
            ty: Type::I64,
            result: Some(ValueId(1)),
            operands: vec![],
            mem_flags: 0,
            mem_order: 0,
            mem_align: 0,
        }];

        assert!(!arms_are_if_convertible_for_select(&graph, &then_insts, &else_insts));
    }
}

