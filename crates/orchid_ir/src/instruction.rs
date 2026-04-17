//! Core instruction representation.

use crate::block::BlockId;
use crate::graph::SymbolId;
use crate::types::Type;
use crate::value::ValueId;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Opcode {
    Add,
    Sub,
    Mul,
    Div,
    DivU,
    Mod,
    ModU,
    Shl,
    Shr,
    ShrU,
    And,
    Or,
    Xor,
    CmpEq,
    CmpNe,
    CmpLt,
    CmpLe,
    CmpGt,
    CmpGe,
    CapFromRaw,
    RawFromCap,
    CapRestrict,
    PtrAdd,
    PtrSub,
    Load,
    Store,
    AtomicAdd,
    AtomicSub,
    CmpXchg,
    /// Vector load: `operands[0]` = pointer; `instruction.ty` = `Type::Vector(..)`; result = loaded vector.
    VLoad,
    /// Vector store: `operands[0]` = pointer, `operands[1]` = vector value; `instruction.ty` = same `Type::Vector(..)` as the stored value.
    VStore,
    VAdd,
    VSub,
    VMul,
    /// Broadcast scalar to all lanes: `operands[0]` scalar; `instruction.ty` = `Type::Vector(..)`.
    VBroadcast,
    Call,
    Cast,
    Select,
    Phi,
    Br,
    CondBr,
    Ret,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Instruction {
    pub opcode: Opcode,
    pub ty: Type,
    pub result: Option<ValueId>,
    pub operands: Vec<Operand>,
    pub mem_flags: u8,
    pub mem_order: u8,
    /// For `VLoad` / `VStore`: `log2` of the memory access alignment in bytes (`1 << mem_align`).
    /// Must be `0` for all other opcodes.
    pub mem_align: u8,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Operand {
    Value(ValueId),
    Symbol(SymbolId),
    Block(BlockId),
}

impl Instruction {
    pub fn phi(ty: Type, incoming: Vec<(Operand, BlockId)>) -> Self {
        let mut operands = Vec::with_capacity(incoming.len() * 2);
        for (value, block) in incoming {
            operands.push(value);
            operands.push(Operand::Block(block));
        }

        Self {
            opcode: Opcode::Phi,
            ty,
            result: None,
            operands,
            mem_flags: 0,
            mem_order: 0,
            mem_align: 0,
        }
    }

    pub fn br(target: BlockId) -> Self {
        Self {
            opcode: Opcode::Br,
            ty: Type::Never,
            result: None,
            operands: vec![Operand::Block(target)],
            mem_flags: 0,
            mem_order: 0,
            mem_align: 0,
        }
    }

    pub fn cond_br_value(condition: ValueId, then_target: BlockId, else_target: BlockId) -> Self {
        Self {
            opcode: Opcode::CondBr,
            ty: Type::Never,
            result: None,
            operands: vec![
                Operand::Value(condition),
                Operand::Block(then_target),
                Operand::Block(else_target),
            ],
            mem_flags: 0,
            mem_order: 0,
            mem_align: 0,
        }
    }

    pub fn ret(operand: Operand) -> Self {
        Self {
            opcode: Opcode::Ret,
            ty: Type::Void,
            result: None,
            operands: vec![operand],
            mem_flags: 0,
            mem_order: 0,
            mem_align: 0,
        }
    }

    pub fn cond_br_operand(condition: Operand, then_target: BlockId, else_target: BlockId) -> Self {
        Self {
            opcode: Opcode::CondBr,
            ty: Type::Never,
            result: None,
            operands: vec![
                condition,
                Operand::Block(then_target),
                Operand::Block(else_target),
            ],
            mem_flags: 0,
            mem_order: 0,
            mem_align: 0,
        }
    }

    pub fn cond_br(condition: Operand, then_target: BlockId, else_target: BlockId) -> Self {
        Self::cond_br_operand(condition, then_target, else_target)
    }

    pub fn is_terminator(&self) -> bool {
        matches!(self.opcode, Opcode::Br | Opcode::CondBr | Opcode::Ret)
    }
}

#[cfg(test)]
mod tests {
    use super::{Instruction, Opcode, Operand};
    use crate::block::BlockId;
    use crate::graph::SymbolId;
    use crate::types::Type;
    use crate::value::ValueId;

    #[test]
    fn ret_instruction_has_ret_opcode() {
        let inst = Instruction::ret(Operand::Value(ValueId(0)));
        assert!(matches!(inst.opcode, Opcode::Ret));
        assert!(inst.result.is_none());
        assert!(matches!(inst.operands[0], Operand::Value(ValueId(0))));
    }

    #[test]
    fn ret_is_terminator() {
        let inst = Instruction::ret(Operand::Value(ValueId(0)));
        assert!(inst.is_terminator());
    }

    #[test]
    fn branch_is_terminator() {
        let inst = Instruction::br(BlockId(3));
        assert!(inst.is_terminator());
        assert!(matches!(inst.operands[0], Operand::Block(BlockId(3))));
    }

    #[test]
    fn phi_flattens_incoming_pairs() {
        let inst = Instruction::phi(
            Type::I64,
            vec![
                (Operand::Value(ValueId(0)), BlockId(1)),
                (Operand::Symbol(SymbolId(0)), BlockId(2)),
            ],
        );
        assert!(matches!(inst.opcode, Opcode::Phi));
        assert!(inst.result.is_none());
        assert_eq!(inst.operands.len(), 4);
        assert!(matches!(inst.operands[1], Operand::Block(BlockId(1))));
        assert!(matches!(inst.operands[3], Operand::Block(BlockId(2))));
    }
}
