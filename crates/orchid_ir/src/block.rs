//! Basic block representation.

use crate::instruction::Instruction;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct BlockId(pub usize);

#[derive(Debug, Clone)]
pub struct Block {
    id: BlockId,
    instructions: Vec<Instruction>,
}

impl Block {
    pub fn new(id: BlockId) -> Self {
        Self {
            id,
            instructions: Vec::new(),
        }
    }

    pub fn id(&self) -> BlockId {
        self.id
    }

    pub fn instructions(&self) -> &[Instruction] {
        &self.instructions
    }

    pub fn append_instruction(&mut self, instruction: Instruction) {
        self.instructions.push(instruction);
    }

    pub fn is_terminated(&self) -> bool {
        self.instructions
            .last()
            .map(Instruction::is_terminator)
            .unwrap_or(false)
    }
}

#[cfg(test)]
mod tests {
    use super::{Block, BlockId};

    #[test]
    fn block_starts_with_no_instructions() {
        let block = Block::new(BlockId(0));
        assert!(block.instructions().is_empty());
    }

    #[test]
    fn block_id_round_trip() {
        let block = Block::new(BlockId(2));
        assert_eq!(block.id(), BlockId(2));
    }
}
