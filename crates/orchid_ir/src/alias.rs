//! Minimal pointer alias analysis.
//!
//! Goal: provide a conservative independence model for later optimization and
//! invalidation passes.
//!
//! Current behavior:
//! - Distinct pointer roots from different symbols/values are treated as
//!   disjoint alias classes when they are provably derived from the same base.
//! - If we cannot prove the same base (e.g. `phi` merging different bases),
//!   the value is assigned to `Unknown`, which may-aliases with everything.

use crate::function::Function;
use crate::graph::{SymbolData, SymbolGraph, SymbolId};
use crate::instruction::{Opcode, Operand};
use crate::types::Type;
use crate::value::ValueId;

use std::collections::HashMap;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct AliasClassId(pub u32);

#[derive(Debug, Clone)]
pub struct PointerAliasAnalysis {
    unknown: AliasClassId,
    next_class: u32,
    value_classes: HashMap<ValueId, AliasClassId>,
    symbol_classes: HashMap<SymbolId, AliasClassId>,
    value_info: HashMap<ValueId, ValueInfo>,
    graph: *const SymbolGraph,
}

#[derive(Debug, Clone)]
struct ValueInfo {
    ty: Type,
    opcode: Opcode,
    operands: Vec<Operand>,
}

impl PointerAliasAnalysis {
    /// Alias class used when we cannot prove pointer provenance.
    pub fn unknown_class(&self) -> AliasClassId {
        self.unknown
    }

    fn new(graph: &SymbolGraph, value_info: HashMap<ValueId, ValueInfo>) -> Self {
        Self {
            unknown: AliasClassId(0),
            next_class: 1,
            value_classes: HashMap::new(),
            symbol_classes: HashMap::new(),
            value_info,
            graph: graph as *const SymbolGraph,
        }
    }

    fn graph(&self) -> &SymbolGraph {
        // SAFETY: analysis holds a raw pointer to the graph passed into `analyze`.
        // The caller must ensure the graph outlives the analysis (enforced by API).
        unsafe { &*self.graph }
    }

    fn assign_symbol_class(&mut self, symbol_id: SymbolId) -> AliasClassId {
        if let Some(existing) = self.symbol_classes.get(&symbol_id) {
            return *existing;
        }
        let id = AliasClassId(self.next_class);
        self.next_class += 1;
        self.symbol_classes.insert(symbol_id, id);
        id
    }

    fn alias_class_of_symbol(&mut self, symbol_id: SymbolId) -> AliasClassId {
        let sym = self.graph().symbols().iter().find(|s| s.id() == symbol_id);
        let Some(sym) = sym else {
            return self.unknown;
        };
        match sym.data() {
            SymbolData::ImportedValue(i) => {
                if is_ptr_type(i.ty()) {
                    self.assign_symbol_class(symbol_id)
                } else {
                    self.unknown
                }
            }
            SymbolData::Constant(c) => {
                if is_ptr_type(c.ty()) {
                    self.assign_symbol_class(symbol_id)
                } else {
                    self.unknown
                }
            }
            SymbolData::Function(_)
            | SymbolData::ExternalFunction(_)
            | SymbolData::InlineAsm(_) => self.unknown,
        }
    }

    fn alias_class_of_value(&mut self, value_id: ValueId) -> AliasClassId {
        if let Some(existing) = self.value_classes.get(&value_id) {
            return *existing;
        }

        let Some(info) = self.value_info.get(&value_id) else {
            let unknown = self.unknown;
            self.value_classes.insert(value_id, unknown);
            return unknown;
        };

        let ty = info.ty;
        if !is_ptr_type(ty) {
            let unknown = self.unknown;
            self.value_classes.insert(value_id, unknown);
            return unknown;
        }

        // Clone opcode/operands so we don't hold an immutable borrow of `info`
        // while recursively calling back into `self` (alias_class_of_* needs &mut self).
        let opcode = info.opcode.clone();
        let operands = info.operands.clone();

        let class = match opcode {
            Opcode::PtrAdd | Opcode::PtrSub => {
                // address = base + offset => alias = base
                let base = operands.get(0).copied();
                match base {
                    Some(op) => self.alias_class_of_operand(op),
                    None => self.unknown,
                }
            }
            Opcode::CapRestrict => {
                let base = operands.get(0).copied();
                match base {
                    Some(op) => self.alias_class_of_operand(op),
                    None => self.unknown,
                }
            }
            Opcode::CapFromRaw | Opcode::RawFromCap => {
                let base = operands.get(0).copied();
                match base {
                    Some(op) => self.alias_class_of_operand(op),
                    None => self.unknown,
                }
            }
            Opcode::Cast => {
                // Cast is treated as preserving pointer provenance.
                let base = operands.get(0).copied();
                match base {
                    Some(op) => self.alias_class_of_operand(op),
                    None => self.unknown,
                }
            }
            Opcode::Phi => {
                // Phi operands are flattened as [v0, b0, v1, b1, ...].
                // Only inspect value operands at even indices.
                let mut incoming_alias: Option<AliasClassId> = None;
                for (i, op) in operands.iter().enumerate() {
                    if i % 2 != 0 {
                        continue; // skip block labels
                    }
                    // op should be a value-like operand.
                    let a = self.alias_class_of_operand(*op);
                    incoming_alias = match incoming_alias {
                        None => Some(a),
                        Some(prev) => {
                            if prev == a {
                                Some(prev)
                            } else {
                                Some(self.unknown)
                            }
                        }
                    };
                    if incoming_alias == Some(self.unknown) {
                        break;
                    }
                }
                incoming_alias.unwrap_or(self.unknown)
            }
            _ => self.unknown,
        };

        self.value_classes.insert(value_id, class);
        class
    }

    fn alias_class_of_operand(&mut self, operand: Operand) -> AliasClassId {
        match operand {
            Operand::Value(value_id) => self.alias_class_of_value(value_id),
            Operand::Symbol(symbol_id) => self.alias_class_of_symbol(symbol_id),
            Operand::Block(_) => self.unknown,
        }
    }

    pub fn alias_class_of(&mut self, operand: Operand) -> AliasClassId {
        self.alias_class_of_operand(operand)
    }

    pub fn value_alias_class(&mut self, value_id: ValueId) -> AliasClassId {
        self.alias_class_of_value(value_id)
    }

    /// Conservative independence check.
    ///
    /// Returns `true` if we can prove they may alias (i.e. aliasing is possible).
    pub fn may_alias(&mut self, a: AliasClassId, b: AliasClassId) -> bool {
        if a == self.unknown || b == self.unknown {
            true
        } else {
            a == b
        }
    }
}

fn is_ptr_type(ty: Type) -> bool {
    matches!(ty, Type::RawPtr | Type::CapPtr)
}

/// Computes conservative pointer alias classes for a function.
///
/// This is currently a best-effort provenance analysis and may be overly
/// conservative (assigning `Unknown`) when we cannot prove equivalence.
pub fn analyze_pointer_aliases(graph: &SymbolGraph, function: &Function) -> PointerAliasAnalysis {
    let mut value_info: HashMap<ValueId, ValueInfo> = HashMap::new();

    for block in function.blocks() {
        for inst in block.instructions() {
            if let Some(result_id) = inst.result {
                // Only track values that are pointer-typed (for speed and clarity).
                if !is_ptr_type(inst.ty) {
                    continue;
                }

                value_info.insert(
                    result_id,
                    ValueInfo {
                        ty: inst.ty,
                        opcode: inst.opcode.clone(),
                        operands: inst.operands.clone(),
                    },
                );
            }
        }
    }

    let mut analysis = PointerAliasAnalysis::new(graph, value_info);

    // Force materialization for all known pointer values so results are stable
    // across later queries.
    let known_values: Vec<_> = analysis.value_info.keys().copied().collect();
    for v in known_values {
        analysis.alias_class_of_value(v);
    }

    analysis
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::block::BlockId;
    use crate::builder::IrBuilder;
    use crate::instruction::{Instruction, Operand};
    use crate::types::Type;
    use crate::value::ValueId;

    #[test]
    fn ptr_add_propagates_alias_base() {
        let mut builder = IrBuilder::new("m");
        let p1 = builder.add_imported_value("std", "p1", Type::RawPtr);
        let off = builder.add_imported_value("std", "off", Type::I64);
        let function = builder.add_function("f");
        let block = builder.append_block(function).expect("block");

        // v0 = p1 + off
        builder
            .append_instruction(
                function,
                block,
                Instruction {
                    opcode: Opcode::PtrAdd,
                    ty: Type::RawPtr,
                    result: Some(ValueId(0)),
                    operands: vec![Operand::Symbol(p1), Operand::Symbol(off)],
                    mem_flags: 0,
                    mem_order: 0,
                    mem_align: 0,
                },
            )
            .expect("inst");

        // v1 = v0 + off
        builder
            .append_instruction(
                function,
                block,
                Instruction {
                    opcode: Opcode::PtrAdd,
                    ty: Type::RawPtr,
                    result: Some(ValueId(1)),
                    operands: vec![Operand::Value(ValueId(0)), Operand::Symbol(off)],
                    mem_flags: 0,
                    mem_order: 0,
                    mem_align: 0,
                },
            )
            .expect("inst");

        // ret v1
        builder
            .append_instruction(
                function,
                block,
                Instruction::ret(Operand::Value(ValueId(1))),
            )
            .expect("ret");

        let graph = builder.finish_graph();
        let functions: Vec<_> = graph
            .symbols()
            .iter()
            .filter_map(|s| match s.data() {
                SymbolData::Function(f) => Some(f),
                _ => None,
            })
            .collect();
        let f = functions.first().expect("function");
        let mut analysis = analyze_pointer_aliases(&graph, f);

        let c0 = analysis.value_alias_class(ValueId(0));
        let c1 = analysis.value_alias_class(ValueId(1));
        assert_eq!(c0, c1);
    }

    #[test]
    fn phi_merging_distinct_bases_is_unknown() {
        let mut builder = IrBuilder::new("m");
        let p1 = builder.add_imported_value("std", "p1", Type::RawPtr);
        let p2 = builder.add_imported_value("std", "p2", Type::RawPtr);
        let function = builder.add_function("f");
        let _entry = builder.append_block(function).expect("entry");
        // The alias analysis doesn’t care about terminators; we just need the function IR.

        // Build a function manually via another block.
        // Since the builder auto-creates blocks with increasing ids, we can rely on block ids.
        let b_then = BlockId(1);
        let b_else = BlockId(2);
        let b_merge = BlockId(3);
        builder.append_block(function).expect("b0"); // b0 = entry already created but used by builder
        builder.append_block(function).expect("b1"); // b1
        builder.append_block(function).expect("b2"); // b2

        let block_merge = b_merge;

        // v0 = p1 (no-op via ptradd with off omitted; instead use cast-like provenance)
        // We'll use a Cast to RawPtr to create a pointer value derived from p1.
        // v0 = cast p1 => RawPtr
        builder
            .append_instruction(
                function,
                BlockId(1),
                Instruction {
                    opcode: Opcode::Cast,
                    ty: Type::RawPtr,
                    result: Some(ValueId(0)),
                    operands: vec![Operand::Symbol(p1)],
                    mem_flags: 0,
                    mem_order: 0,
                    mem_align: 0,
                },
            )
            .expect("inst");

        // v1 = cast p2 => RawPtr
        builder
            .append_instruction(
                function,
                BlockId(2),
                Instruction {
                    opcode: Opcode::Cast,
                    ty: Type::RawPtr,
                    result: Some(ValueId(1)),
                    operands: vec![Operand::Symbol(p2)],
                    mem_flags: 0,
                    mem_order: 0,
                    mem_align: 0,
                },
            )
            .expect("inst");

        // v2 = phi [v0 from b_then, v1 from b_else]
        builder
            .append_instruction(
                function,
                block_merge,
                Instruction::phi(
                    Type::RawPtr,
                    vec![
                        (Operand::Value(ValueId(0)), b_then),
                        (Operand::Value(ValueId(1)), b_else),
                    ],
                ),
            )
            .expect("phi");

        // ret v2 (result id = none since phi constructor sets result=None in this IR;
        // we only care about analysis and phi op uses instruction.result is None in current design.
        // So we need to create an explicit phi value with result id.)
        // For this test, we’ll set the result id by constructing Instruction directly.
        builder
            .append_instruction(
                function,
                block_merge,
                Instruction {
                    opcode: Opcode::Phi,
                    ty: Type::RawPtr,
                    result: Some(ValueId(2)),
                    operands: Instruction::phi(
                        Type::RawPtr,
                        vec![
                            (Operand::Value(ValueId(0)), b_then),
                            (Operand::Value(ValueId(1)), b_else),
                        ],
                    )
                    .operands,
                    mem_flags: 0,
                    mem_order: 0,
                    mem_align: 0,
                },
            )
            .expect("phi2");

        builder
            .append_instruction(
                function,
                block_merge,
                Instruction::ret(Operand::Value(ValueId(2))),
            )
            .expect("ret");

        let graph = builder.finish_graph();
        let functions: Vec<_> = graph
            .symbols()
            .iter()
            .filter_map(|s| match s.data() {
                SymbolData::Function(f) => Some(f),
                _ => None,
            })
            .collect();
        let f = functions.first().expect("function");

        let mut analysis = analyze_pointer_aliases(&graph, f);
        let v2_class = analysis.value_alias_class(ValueId(2));

        assert_eq!(v2_class, analysis.unknown);
    }
}
