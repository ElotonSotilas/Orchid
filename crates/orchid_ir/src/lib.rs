//! Core in-memory IR object model.

pub mod alias;
pub mod block;
pub mod builder;
pub mod constant;
pub mod external;
pub mod function;
pub mod graph;
pub use alias::{AliasClassId, PointerAliasAnalysis, analyze_pointer_aliases};
pub mod effects;
pub mod import;
pub mod inline_asm;
pub mod instruction;
pub mod types;
pub mod value;

pub use block::BlockId;
pub use builder::{BuildError, IrBuilder};
pub use constant::{Constant, ConstantValue};
pub use effects::{
    BarrierClass, CallEffectKind, CallEffectTagError, EffectFlags, InstructionEffect,
    TAG_CALL_BARRIER_KEY, TAG_CALL_EFFECT_KIND_KEY, call_barrier_from_symbol_tags,
    call_effect_from_symbol_tags, call_effect_kind_from_symbol_tags, compute_instruction_effect,
};
pub use external::ExternalFunction;
pub use graph::{
    Dependency, DependencyFlags, DependencyKind, GraphError, Namespace, NamespaceSelector,
    SymbolData, SymbolGraph, SymbolId, SymbolNode, SymbolTag,
};
pub use import::ImportedValue;
pub use inline_asm::{InlineAsm, InlineAsmCallConv, InlineAsmError};
pub use types::Type;
pub use value::ValueId;

#[cfg(test)]
mod tests {
    use super::SymbolGraph;

    #[test]
    fn graph_starts_empty() {
        let graph = SymbolGraph::new();
        assert!(graph.symbols().is_empty());
        assert!(graph.namespaces().is_empty());
    }
}
