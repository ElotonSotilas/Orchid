//! Ergonomic API for constructing IR object graphs.

use crate::block::{Block, BlockId};
use crate::constant::Constant;
use crate::function::Function;
use crate::external::ExternalFunction;
use crate::graph::SymbolGraph;
use crate::graph::SymbolId;
use crate::import::ImportedValue;
use crate::instruction::Instruction;
use crate::types::Type;
use std::collections::HashMap;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BuildError {
    UnknownFunction(SymbolId),
    UnknownBlock { function: SymbolId, block: BlockId },
    BlockAlreadyTerminated { function: SymbolId, block: BlockId },
}

#[derive(Debug, Clone)]
pub struct IrBuilder {
    namespace_name: String,
    next_symbol_id: u64,
    imports: Vec<(SymbolId, ImportedValue)>,
    constants: Vec<(SymbolId, Constant)>,
    extern_functions: Vec<(SymbolId, ExternalFunction)>,
    functions: HashMap<SymbolId, Function>,
    next_block_id: usize,
}

impl IrBuilder {
    pub fn new(namespace_name: impl Into<String>) -> Self {
        Self {
            namespace_name: namespace_name.into(),
            next_symbol_id: 0,
            imports: Vec::new(),
            constants: Vec::new(),
            extern_functions: Vec::new(),
            functions: HashMap::new(),
            next_block_id: 0,
        }
    }

    pub fn add_i64_constant(&mut self, value: i64) -> SymbolId {
        let id = SymbolId(self.next_symbol_id as u64);
        self.next_symbol_id += 1;
        self.constants.push((id, Constant::i64(value)));
        id
    }

    pub fn add_function(&mut self, name: impl Into<String>) -> SymbolId {
        let id = SymbolId(self.next_symbol_id as u64);
        self.next_symbol_id += 1;
        self.functions.insert(id, Function::new(name));
        id
    }

    pub fn add_imported_value(
        &mut self,
        source_module: impl Into<String>,
        symbol: impl Into<String>,
        ty: Type,
    ) -> SymbolId {
        let id = SymbolId(self.next_symbol_id as u64);
        self.next_symbol_id += 1;
        self.imports
            .push((id, ImportedValue::new(source_module, symbol, ty)));
        id
    }

    /// Declares a callee resolved at link time (libc, other objects). See [`ExternalFunction`].
    pub fn add_extern_function(&mut self, link_name: impl Into<String>) -> SymbolId {
        let id = SymbolId(self.next_symbol_id as u64);
        self.next_symbol_id += 1;
        self
            .extern_functions
            .push((id, ExternalFunction::new(link_name)));
        id
    }

    pub fn append_block(&mut self, function_symbol: SymbolId) -> Result<BlockId, BuildError> {
        let block_id = BlockId(self.next_block_id);
        self.next_block_id += 1;

        let function = self
            .functions
            .get_mut(&function_symbol)
            .ok_or(BuildError::UnknownFunction(function_symbol))?;

        function.add_block(Block::new(block_id));
        Ok(block_id)
    }

    pub fn append_instruction(
        &mut self,
        function_symbol: SymbolId,
        block_id: BlockId,
        instruction: Instruction,
    ) -> Result<(), BuildError> {
        let function = self
            .functions
            .get_mut(&function_symbol)
            .ok_or(BuildError::UnknownFunction(function_symbol))?;

        let block = function
            .block_mut(block_id)
            .ok_or(BuildError::UnknownBlock {
                function: function_symbol,
                block: block_id,
            })?;

        if block.is_terminated() {
            return Err(BuildError::BlockAlreadyTerminated {
                function: function_symbol,
                block: block_id,
            });
        }

        block.append_instruction(instruction);
        Ok(())
    }

    pub fn finish_graph(self) -> SymbolGraph {
        let mut graph = SymbolGraph::new();
        let ns = graph.add_namespace(self.namespace_name);
        // Namespaces are defined by a selector over symbol tags.
        // For now, the default selector is `namespace=<namespace_name>`, so we ensure every
        // inserted symbol carries those required tags before attaching it.
        let required_namespace_tags: Vec<crate::graph::SymbolTag> =
            graph.namespace_selector(ns).required_tags.clone();

        // Insert symbols in `SymbolId` order so the allocated ids match.
        let mut entries: Vec<(SymbolId, crate::graph::SymbolData)> = Vec::new();
        for (id, import) in self.imports {
            entries.push((id, crate::graph::SymbolData::ImportedValue(import)));
        }
        for (id, constant) in self.constants {
            entries.push((id, crate::graph::SymbolData::Constant(constant)));
        }
        for (id, ext) in self.extern_functions {
            entries.push((id, crate::graph::SymbolData::ExternalFunction(ext)));
        }
        for (id, function) in self.functions {
            entries.push((id, crate::graph::SymbolData::Function(function)));
        }

        entries.sort_by_key(|(id, _)| id.0);

        for (expected_id, data) in entries {
            let inserted_id = match data {
                crate::graph::SymbolData::ImportedValue(import) => {
                    graph.add_imported_value_symbol(import)
                }
                crate::graph::SymbolData::Constant(constant) => graph.add_constant_symbol(constant),
                crate::graph::SymbolData::ExternalFunction(ext) => {
                    graph.add_external_function_symbol(ext)
                }
                crate::graph::SymbolData::Function(function) => graph.add_function_symbol(function),
                crate::graph::SymbolData::InlineAsm(_) => unreachable!(
                    "IrBuilder does not produce SymbolData::InlineAsm entries; use \
                     SymbolGraph::add_inline_asm_symbol directly"
                ),
            };
            assert_eq!(inserted_id, expected_id, "SymbolId allocation mismatch");
            graph
                .attach_symbol_to_namespace(ns, inserted_id)
                .expect("namespace attach");
            for tag in &required_namespace_tags {
                graph
                    .add_symbol_tag(inserted_id, tag.clone())
                    .expect("symbol tag insert");
            }
        }

        graph
    }
}

#[cfg(test)]
mod tests {
    use super::{BuildError, IrBuilder};
    use crate::instruction::Instruction;
    use crate::instruction::Operand;
    use crate::types::Type;

    #[test]
    fn builder_adds_functions() {
        let mut builder = IrBuilder::new("m");
        builder.add_function("f");
        let graph = builder.finish_graph();
        assert_eq!(graph.namespaces().len(), 1);
        let functions: Vec<_> = graph
            .symbols()
            .iter()
            .filter_map(|symbol| match symbol.data() {
                crate::SymbolData::Function(function) => Some(function),
                _ => None,
            })
            .collect();
        assert_eq!(functions.len(), 1);
    }

    #[test]
    fn builder_rejects_instructions_after_terminator() {
        let mut builder = IrBuilder::new("m");
        let function_id = builder.add_function("f");
        let block_id = builder.append_block(function_id).expect("block creation");

        builder
            .append_instruction(
                function_id,
                block_id,
                Instruction::ret(Operand::Value(crate::value::ValueId(0))),
            )
            .expect("ret insertion");

        let result = builder.append_instruction(
            function_id,
            block_id,
            Instruction::ret(Operand::Value(crate::value::ValueId(1))),
        );
        assert!(matches!(
            result,
            Err(BuildError::BlockAlreadyTerminated { .. })
        ));
    }

    #[test]
    fn builder_adds_constants() {
        let mut builder = IrBuilder::new("m");
        let const_id = builder.add_i64_constant(7);
        let graph = builder.finish_graph();
        assert_eq!(const_id.0, 0);
        let constants: Vec<_> = graph
            .symbols()
            .iter()
            .filter_map(|symbol| match symbol.data() {
                crate::SymbolData::Constant(constant) => Some(constant),
                _ => None,
            })
            .collect();
        assert_eq!(constants.len(), 1);
    }

    #[test]
    fn builder_adds_imported_values() {
        let mut builder = IrBuilder::new("m");
        let _import = builder.add_imported_value("std.mem", "heap_base", Type::RawPtr);
        let graph = builder.finish_graph();
        let imports: Vec<_> = graph
            .symbols()
            .iter()
            .filter_map(|symbol| match symbol.data() {
                crate::SymbolData::ImportedValue(import) => Some(import),
                _ => None,
            })
            .collect();
        assert_eq!(imports.len(), 1);
    }

    #[test]
    fn builder_adds_extern_function() {
        let mut builder = IrBuilder::new("m");
        builder.add_extern_function("puts");
        let graph = builder.finish_graph();
        let externs: Vec<_> = graph
            .symbols()
            .iter()
            .filter_map(|symbol| match symbol.data() {
                crate::SymbolData::ExternalFunction(e) => Some(e.link_name().to_string()),
                _ => None,
            })
            .collect();
        assert_eq!(externs, vec!["puts".to_string()]);
    }

    #[test]
    fn builder_can_finish_graph() {
        let mut builder = IrBuilder::new("m");
        builder.add_imported_value("std.mem", "heap_base", Type::RawPtr);
        builder.add_function("entry");
        let graph = builder.finish_graph();
        assert_eq!(graph.namespaces().len(), 1);
        assert_eq!(graph.symbols().len(), 2);
    }
}
