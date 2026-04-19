//! Global symbol graph where modules are namespace views.

use crate::constant::Constant;
use crate::external::ExternalFunction;
use crate::function::Function;
use crate::import::ImportedValue;
use crate::inline_asm::InlineAsm;
use std::collections::{HashMap, HashSet};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SymbolId(pub u64);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DependencyKind {
    Call,
    Type,
    Value,
    Control,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct DependencyFlags(pub u32);

impl DependencyFlags {
    // Edge strength / semantics (orthogonal to `DependencyKind`)
    pub const WEAK: Self = Self(1 << 6);
    pub const STRONG: Self = Self(1 << 7);

    // Optimization hints
    pub const INLINE_CANDIDATE: Self = Self(1 << 0);
    pub const DYNAMIC_CALL: Self = Self(1 << 1);

    // Mutability / access mode
    pub const READ_ONLY: Self = Self(1 << 2);
    pub const MUTABLE_ACCESS: Self = Self(1 << 3);

    // Evaluation time / runtime-ness
    pub const COMPILE_TIME: Self = Self(1 << 4);
    pub const RUNTIME: Self = Self(1 << 5);

    pub fn empty() -> Self {
        Self(0)
    }
}

impl std::ops::BitOr for DependencyFlags {
    type Output = Self;
    fn bitor(self, rhs: Self) -> Self::Output {
        Self(self.0 | rhs.0)
    }
}

impl std::ops::BitOrAssign for DependencyFlags {
    fn bitor_assign(&mut self, rhs: Self) {
        self.0 |= rhs.0;
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Dependency {
    pub target: SymbolId,
    pub kind: DependencyKind,
    pub flags: DependencyFlags,
}

#[derive(Debug, Clone)]
pub enum SymbolData {
    Function(Function),
    Constant(Constant),
    ImportedValue(ImportedValue),
    /// Function body is provided by another object at link time.
    ExternalFunction(ExternalFunction),
    /// Function-shaped inline-assembly escape hatch. The body is a typed iced-x86 instruction
    /// list that codegen assembles to bytes and emits into `.text` under the declared link
    /// name. Call sites invoke it through the ordinary [`crate::instruction::Opcode::Call`]
    /// using the advertised [`crate::InlineAsmCallConv`].
    InlineAsm(InlineAsm),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SymbolTag {
    pub key: String,
    pub value: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NamespaceSelector {
    pub match_all: bool,
    pub required_tags: Vec<SymbolTag>,
}

impl NamespaceSelector {
    pub fn match_all_namespace_tag(namespace_name: &str) -> Self {
        Self {
            match_all: true,
            required_tags: vec![SymbolTag {
                key: "namespace".to_string(),
                value: namespace_name.to_string(),
            }],
        }
    }
}

#[derive(Debug, Clone)]
pub struct SymbolNode {
    id: SymbolId,
    data: SymbolData,
    tags: Vec<SymbolTag>,
    dependencies: Vec<Dependency>,
    dependents: Vec<Dependency>,
}

impl SymbolNode {
    pub fn id(&self) -> SymbolId {
        self.id
    }

    pub fn data(&self) -> &SymbolData {
        &self.data
    }

    pub fn tags(&self) -> &[SymbolTag] {
        &self.tags
    }

    pub fn dependencies(&self) -> &[Dependency] {
        &self.dependencies
    }

    pub fn dependents(&self) -> &[Dependency] {
        &self.dependents
    }
}

#[derive(Debug, Clone)]
pub struct Namespace {
    name: String,
    selector: NamespaceSelector,
}

impl Namespace {
    pub fn new(name: impl Into<String>) -> Self {
        let name = name.into();
        Self {
            selector: NamespaceSelector::match_all_namespace_tag(&name),
            name,
        }
    }

    pub fn with_selector(name: impl Into<String>, selector: NamespaceSelector) -> Self {
        let name = name.into();
        Self { name, selector }
    }

    pub fn name(&self) -> &str {
        &self.name
    }

    pub fn selector(&self) -> &NamespaceSelector {
        &self.selector
    }
}

#[derive(Debug, Clone)]
pub struct SymbolGraph {
    symbols: Vec<SymbolNode>,
    namespaces: Vec<Namespace>,
    namespace_symbols: Vec<Vec<SymbolId>>,
    index_by_id: HashMap<SymbolId, usize>,
    next_symbol_id: u64,
}

impl SymbolGraph {
    pub fn new() -> Self {
        Self {
            symbols: Vec::new(),
            namespaces: Vec::new(),
            namespace_symbols: Vec::new(),
            index_by_id: HashMap::new(),
            next_symbol_id: 0,
        }
    }

    pub fn symbols(&self) -> &[SymbolNode] {
        &self.symbols
    }

    pub fn namespaces(&self) -> &[Namespace] {
        &self.namespaces
    }

    pub fn add_namespace(&mut self, name: impl Into<String>) -> usize {
        self.namespaces.push(Namespace::new(name));
        self.namespace_symbols.push(Vec::new());
        self.namespaces.len() - 1
    }

    pub fn add_namespace_with_selector(
        &mut self,
        name: impl Into<String>,
        selector: NamespaceSelector,
    ) -> usize {
        self.namespaces.push(Namespace::with_selector(name, selector));
        self.namespace_symbols.push(Vec::new());
        self.namespaces.len() - 1
    }

    pub fn add_function_symbol(&mut self, function: Function) -> SymbolId {
        self.push_symbol(SymbolData::Function(function))
    }

    pub fn add_constant_symbol(&mut self, constant: Constant) -> SymbolId {
        self.push_symbol(SymbolData::Constant(constant))
    }

    pub fn add_imported_value_symbol(&mut self, import: ImportedValue) -> SymbolId {
        self.push_symbol(SymbolData::ImportedValue(import))
    }

    pub fn add_external_function_symbol(&mut self, external: ExternalFunction) -> SymbolId {
        self.push_symbol(SymbolData::ExternalFunction(external))
    }

    /// Shorthand for [`Self::add_external_function_symbol`] with a linker-visible name.
    pub fn add_extern_function(&mut self, link_name: impl Into<String>) -> SymbolId {
        self.add_external_function_symbol(ExternalFunction::new(link_name))
    }

    /// Insert an inline-assembly symbol. See [`InlineAsm`] for the ABI contract the caller is
    /// expected to honor in the instruction body.
    pub fn add_inline_asm_symbol(&mut self, asm: InlineAsm) -> SymbolId {
        self.push_symbol(SymbolData::InlineAsm(asm))
    }

    pub fn add_dependency(
        &mut self,
        from: SymbolId,
        to: SymbolId,
        kind: DependencyKind,
    ) -> Result<(), GraphError> {
        self.add_dependency_with_flags(from, to, kind, DependencyFlags::empty())
    }

    pub fn add_dependency_with_flags(
        &mut self,
        from: SymbolId,
        to: SymbolId,
        kind: DependencyKind,
        flags: DependencyFlags,
    ) -> Result<(), GraphError> {
        let Some(&from_index) = self.index_by_id.get(&from) else {
            return Err(GraphError::UnknownSymbol(from));
        };
        let Some(&to_index) = self.index_by_id.get(&to) else {
            return Err(GraphError::UnknownSymbol(to));
        };

        let from_node = &mut self.symbols[from_index];
        if !from_node
            .dependencies
            .iter()
            .any(|d| d.target == to && d.kind == kind && d.flags == flags)
        {
            from_node
                .dependencies
                .push(Dependency { target: to, kind, flags });
        }

        let to_node = &mut self.symbols[to_index];
        if !to_node
            .dependents
            .iter()
            .any(|d| d.target == from && d.kind == kind && d.flags == flags)
        {
            to_node
                .dependents
                .push(Dependency { target: from, kind, flags });
        }

        Ok(())
    }

    pub fn attach_symbol_to_namespace(
        &mut self,
        namespace_id: usize,
        symbol_id: SymbolId,
    ) -> Result<(), GraphError> {
        if namespace_id >= self.namespace_symbols.len() {
            return Err(GraphError::UnknownNamespace(namespace_id));
        };
        if !self.index_by_id.contains_key(&symbol_id) {
            return Err(GraphError::UnknownSymbol(symbol_id));
        }
        let symbols = &mut self.namespace_symbols[namespace_id];
        if !symbols.contains(&symbol_id) {
            symbols.push(symbol_id);
        }
        Ok(())
    }

    pub fn namespace_symbols(&self, namespace_id: usize) -> &[SymbolId] {
        self.namespace_symbols[namespace_id].as_slice()
    }

    pub fn namespace_selector(&self, namespace_id: usize) -> &NamespaceSelector {
        &self.namespaces[namespace_id].selector
    }

    pub fn add_symbol_tag(&mut self, symbol_id: SymbolId, tag: SymbolTag) -> Result<(), GraphError> {
        let Some(&index) = self.index_by_id.get(&symbol_id) else {
            return Err(GraphError::UnknownSymbol(symbol_id));
        };
        let node = &mut self.symbols[index];
        if !node.tags.contains(&tag) {
            node.tags.push(tag);
        }
        Ok(())
    }

    pub fn add_symbol_tags(
        &mut self,
        symbol_id: SymbolId,
        tags: impl IntoIterator<Item = SymbolTag>,
    ) -> Result<(), GraphError> {
        for tag in tags {
            self.add_symbol_tag(symbol_id, tag)?;
        }
        Ok(())
    }

    pub fn validate(&self) -> Result<(), GraphError> {
        for namespace_id in 0..self.namespaces.len() {
            let mut seen = HashSet::new();
            for symbol in &self.namespace_symbols[namespace_id] {
                if !self.index_by_id.contains_key(symbol) {
                    return Err(GraphError::UnknownSymbol(*symbol));
                }
                if !seen.insert(*symbol) {
                    return Err(GraphError::DuplicateNamespaceSymbol {
                        namespace: namespace_id,
                        symbol: *symbol,
                    });
                }
            }
        }
        Ok(())
    }

    fn push_symbol(&mut self, data: SymbolData) -> SymbolId {
        let id = SymbolId(self.next_symbol_id);
        self.next_symbol_id += 1;
        self.push_symbol_with_id(data, id)
    }

    pub fn add_function_symbol_with_id(&mut self, id: SymbolId, function: Function) -> SymbolId {
        self.push_symbol_with_id(SymbolData::Function(function), id)
    }

    pub fn add_constant_symbol_with_id(
        &mut self,
        id: SymbolId,
        constant: Constant,
    ) -> SymbolId {
        self.push_symbol_with_id(SymbolData::Constant(constant), id)
    }

    pub fn add_imported_value_symbol_with_id(
        &mut self,
        id: SymbolId,
        import: ImportedValue,
    ) -> SymbolId {
        self.push_symbol_with_id(SymbolData::ImportedValue(import), id)
    }

    pub fn add_external_function_symbol_with_id(
        &mut self,
        id: SymbolId,
        external: ExternalFunction,
    ) -> SymbolId {
        self.push_symbol_with_id(SymbolData::ExternalFunction(external), id)
    }

    pub fn add_inline_asm_symbol_with_id(
        &mut self,
        id: SymbolId,
        asm: InlineAsm,
    ) -> SymbolId {
        self.push_symbol_with_id(SymbolData::InlineAsm(asm), id)
    }

    fn push_symbol_with_id(&mut self, data: SymbolData, id: SymbolId) -> SymbolId {
        if self.index_by_id.contains_key(&id) {
            // Avoid corrupting identity mapping. Caller should not duplicate IDs.
            return id;
        }

        let index = self.symbols.len();
        self.index_by_id.insert(id, index);
        self.symbols.push(SymbolNode {
            id,
            data,
            tags: Vec::new(),
            dependencies: Vec::new(),
            dependents: Vec::new(),
        });
        if id.0 >= self.next_symbol_id {
            self.next_symbol_id = id.0 + 1;
        }
        id
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GraphError {
    UnknownNamespace(usize),
    UnknownSymbol(SymbolId),
    DuplicateNamespaceSymbol { namespace: usize, symbol: SymbolId },
}

#[cfg(test)]
mod tests {
    use super::{GraphError, SymbolData, SymbolGraph};
    use crate::builder::IrBuilder;
    use crate::types::Type;
    use super::DependencyKind;

    #[test]
    fn builder_creates_namespace_view() {
        let mut builder = IrBuilder::new("app.main");
        builder.add_imported_value("std.env", "arg0", Type::I64);
        builder.add_i64_constant(9);
        builder.add_function("entry");
        let graph = builder.finish_graph();
        assert_eq!(graph.namespaces().len(), 1);
        assert_eq!(graph.namespaces()[0].name(), "app.main");
        assert_eq!(graph.symbols().len(), 3);
        assert_eq!(graph.namespace_symbols(0).len(), 3);
    }

    #[test]
    fn graph_dependencies_link_symbols() {
        let mut graph = SymbolGraph::new();
        let from = graph.add_imported_value_symbol(crate::ImportedValue::new(
            "std.io",
            "stdin",
            Type::RawPtr,
        ));
        let to = graph.add_imported_value_symbol(crate::ImportedValue::new(
            "std.io",
            "stdout",
            Type::RawPtr,
        ));
        graph
            .add_dependency(from, to, DependencyKind::Value)
            .expect("valid dependency");

        let from_node = graph.symbols().iter().find(|n| n.id() == from).unwrap();
        let to_node = graph.symbols().iter().find(|n| n.id() == to).unwrap();

        assert!(from_node
            .dependencies()
            .iter()
            .any(|d| d.target == to && d.kind == DependencyKind::Value && d.flags == super::DependencyFlags::empty()));
        assert!(to_node
            .dependents()
            .iter()
            .any(|d| d.target == from && d.kind == DependencyKind::Value && d.flags == super::DependencyFlags::empty()));
    }

    #[test]
    fn validate_rejects_duplicate_namespace_symbols() {
        let mut graph = SymbolGraph::new();
        let ns = graph.add_namespace("m");
        let sym = graph.add_constant_symbol(crate::Constant::i64(1));
        graph
            .attach_symbol_to_namespace(ns, sym)
            .expect("first attach");
        graph.namespace_symbols[ns].push(sym);

        let error = graph.validate().expect_err("must fail");
        assert!(matches!(
            error,
            GraphError::DuplicateNamespaceSymbol { namespace: 0, symbol }
            if symbol == sym
        ));
    }

    #[test]
    fn symbol_kind_round_trips() {
        let mut graph = SymbolGraph::new();
        let sym = graph.add_function_symbol(crate::function::Function::new("entry"));
        assert!(matches!(
            graph.symbols().iter().find(|n| n.id() == sym).unwrap().data(),
            SymbolData::Function(_)
        ));
    }

    #[test]
    fn extern_function_symbol_round_trips() {
        let mut graph = SymbolGraph::new();
        let sym = graph.add_extern_function("printf");
        match graph.symbols().iter().find(|n| n.id() == sym).unwrap().data() {
            SymbolData::ExternalFunction(e) => assert_eq!(e.link_name(), "printf"),
            _ => panic!("expected extern"),
        }
    }

    #[test]
    fn inline_asm_symbol_round_trips() {
        use crate::inline_asm::{InlineAsm, InlineAsmCallConv};
        use iced_x86::code_asm::{CodeAssembler, rax};

        let mut a = CodeAssembler::new(64).expect("assembler");
        a.mov(rax, 42u64).expect("mov");
        a.ret().expect("ret");
        let program = a.take_instructions();

        let mut graph = SymbolGraph::new();
        let sym = graph.add_inline_asm_symbol(InlineAsm::new(
            "answer",
            InlineAsmCallConv::SysVAmd64,
            program.clone(),
        ));
        match graph.symbols().iter().find(|n| n.id() == sym).unwrap().data() {
            SymbolData::InlineAsm(a) => {
                assert_eq!(a.link_name(), "answer");
                assert_eq!(a.call_conv(), InlineAsmCallConv::SysVAmd64);
                assert_eq!(a.program(), program.as_slice());
            }
            _ => panic!("expected inline-asm"),
        }
    }
}
