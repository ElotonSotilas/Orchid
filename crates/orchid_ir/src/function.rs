//! Function-level IR objects.

use crate::block::{Block, BlockId};

#[derive(Debug, Clone)]
pub struct Function {
    name: String,
    blocks: Vec<Block>,
}

impl Function {
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            blocks: Vec::new(),
        }
    }

    pub fn name(&self) -> &str {
        &self.name
    }

    pub fn blocks(&self) -> &[Block] {
        &self.blocks
    }

    pub fn add_block(&mut self, block: Block) {
        self.blocks.push(block);
    }

    pub fn block_count(&self) -> usize {
        self.blocks.len()
    }

    pub fn block(&self, id: BlockId) -> Option<&Block> {
        self.blocks.iter().find(|block| block.id() == id)
    }

    pub fn block_mut(&mut self, id: BlockId) -> Option<&mut Block> {
        self.blocks.iter_mut().find(|block| block.id() == id)
    }
}

#[cfg(test)]
mod tests {
    use super::Function;

    #[test]
    fn function_starts_without_blocks() {
        let function = Function::new("main");
        assert!(function.blocks().is_empty());
    }

    #[test]
    fn function_name_round_trip() {
        let function = Function::new("entry");
        assert_eq!(function.name(), "entry");
    }
}
