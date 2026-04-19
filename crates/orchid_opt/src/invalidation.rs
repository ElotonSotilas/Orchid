//! Alias- and side-effect-aware invalidation foundations.
//!
//! This crate currently provides only a conservative "dirty function"
//! computation that can power a future incremental compilation engine.

use orchid_ir::alias::{AliasClassId, PointerAliasAnalysis, analyze_pointer_aliases};
use orchid_ir::effects::{EffectFlags, call_effect_from_symbol_tags};
use orchid_ir::graph::{SymbolData, SymbolGraph, SymbolId};
use orchid_ir::instruction::{Opcode, Operand};
use orchid_ir::types::Type;
use std::collections::{HashMap, HashSet};

pub struct InvalidationEngine;

impl InvalidationEngine {
    /// Computes a conservative set of functions that must be recompiled when
    /// `changed_symbols` are updated.
    ///
    /// Current model:
    /// - If a function contains a `Call` to a changed symbol => dirty.
    /// - If a function contains `Load`/`VLoad`/`Store`/`VStore`/atomic RMW ops that may alias with a changed
    ///   pointer symbol => dirty (using pointer alias analysis).
    /// - If a function calls another function whose call-effect tags indicate
    ///   it may read/write memory, and a changed pointer symbol is updated
    ///   => dirty (region-agnostic for now).
    pub fn compute_dirty_functions(
        graph: &SymbolGraph,
        changed_symbols: &[SymbolId],
    ) -> HashSet<SymbolId> {
        let changed_set: HashSet<SymbolId> = changed_symbols.iter().copied().collect();
        let pointer_changed: HashSet<SymbolId> = changed_symbols
            .iter()
            .copied()
            .filter(|sid| is_pointer_symbol(graph, *sid))
            .collect();

        // Gather function symbols.
        let functions: Vec<(SymbolId, &orchid_ir::function::Function)> = graph
            .symbols()
            .iter()
            .filter_map(|s| match s.data() {
                SymbolData::Function(f) => Some((s.id(), f)),
                _ => None,
            })
            .collect();

        let mut dirty: HashSet<SymbolId> = HashSet::new();

        // Per-function analysis for aliasing.
        for (func_id, function) in functions {
            let mut analysis = analyze_pointer_aliases(graph, function);

            // Pre-compute alias class for each changed pointer symbol in this function analysis.
            let mut changed_classes: HashMap<SymbolId, AliasClassId> = HashMap::new();
            for &cs in &pointer_changed {
                let cls = analysis.alias_class_of(Operand::Symbol(cs));
                changed_classes.insert(cs, cls);
            }

            // Traverse the function's instruction stream.
            for block in function.blocks() {
                for inst in block.instructions() {
                    match inst.opcode {
                        Opcode::Call => {
                            // callee = operands[0]
                            let callee = match inst.operands.get(0) {
                                Some(Operand::Symbol(sid)) => *sid,
                                _ => continue, // verifier should have rejected, but be robust
                            };

                            if changed_set.contains(&callee) {
                                dirty.insert(func_id);
                                continue;
                            }

                            // Side-effect-driven invalidation: if a call may read/write memory
                            // and memory changed, dirty conservatively.
                            if !pointer_changed.is_empty() {
                                if let Some(callee_symbol) =
                                    graph.symbols().iter().find(|s| s.id() == callee)
                                {
                                    if let Ok(effect) =
                                        call_effect_from_symbol_tags(callee_symbol.tags())
                                    {
                                        let flags = effect.flags;
                                        let touches_memory = flags
                                            .contains(EffectFlags::MAY_READ_MEM)
                                            || flags.contains(EffectFlags::MAY_WRITE_MEM);
                                        if touches_memory {
                                            // We don't yet map call regions precisely => any memory change is enough.
                                            dirty.insert(func_id);
                                            continue;
                                        }
                                    }
                                }
                            }
                        }
                        Opcode::Load | Opcode::VLoad => {
                            if pointer_changed.is_empty() {
                                continue;
                            }
                            let ptr_op = match inst.operands.get(0) {
                                Some(op) => *op,
                                None => continue,
                            };
                            let load_cls = analysis.alias_class_of(ptr_op);

                            for &cs in &pointer_changed {
                                let changed_cls = changed_classes
                                    .get(&cs)
                                    .copied()
                                    .unwrap_or(analysis.unknown_class());
                                if may_alias_in_analysis(&mut analysis, changed_cls, load_cls) {
                                    dirty.insert(func_id);
                                    break;
                                }
                            }
                        }
                        Opcode::Store
                        | Opcode::VStore
                        | Opcode::AtomicAdd
                        | Opcode::AtomicSub
                        | Opcode::CmpXchg => {
                            if pointer_changed.is_empty() {
                                continue;
                            }
                            // Memory ops: operands[0] is the pointer; remaining operands are integer data.
                            let ptr_op = match inst.operands.get(0) {
                                Some(op) => *op,
                                None => continue,
                            };
                            let mem_cls = analysis.alias_class_of(ptr_op);

                            for &cs in &pointer_changed {
                                let changed_cls = changed_classes
                                    .get(&cs)
                                    .copied()
                                    .unwrap_or(analysis.unknown_class());
                                if may_alias_in_analysis(&mut analysis, changed_cls, mem_cls) {
                                    dirty.insert(func_id);
                                    break;
                                }
                            }
                        }
                        _ => {}
                    }
                }
            }
        }

        dirty
    }
}

fn may_alias_in_analysis(
    analysis: &mut PointerAliasAnalysis,
    a: AliasClassId,
    b: AliasClassId,
) -> bool {
    analysis.may_alias(a, b)
}

fn is_pointer_symbol(graph: &SymbolGraph, sid: SymbolId) -> bool {
    graph
        .symbols()
        .iter()
        .find(|s| s.id() == sid)
        .and_then(|s| match s.data() {
            SymbolData::ImportedValue(i) => Some(i.ty()),
            SymbolData::Constant(c) => Some(c.ty()),
            SymbolData::Function(_)
            | SymbolData::ExternalFunction(_)
            | SymbolData::InlineAsm(_) => None,
        })
        .is_some_and(|ty| matches!(ty, Type::RawPtr | Type::CapPtr))
}

#[cfg(test)]
mod tests {
    use super::*;
    use orchid_ir::builder::IrBuilder;
    use orchid_ir::instruction::Instruction;

    #[test]
    fn invalidates_load_on_pointer_alias_root_change() {
        let mut builder = IrBuilder::new("m");
        let p1 = builder.add_imported_value("std", "p1", Type::RawPtr);
        let p2 = builder.add_imported_value("std", "p2", Type::RawPtr);
        let function = builder.add_function("f");
        let block = builder.append_block(function).expect("block");

        // v0 = load [p1]
        builder
            .append_instruction(
                function,
                block,
                Instruction {
                    opcode: Opcode::Load,
                    ty: Type::I64,
                    result: Some(orchid_ir::ValueId(0)),
                    operands: vec![Operand::Symbol(p1)],
                    mem_flags: 0,
                    mem_order: 0,
                    mem_align: 0,
                },
            )
            .expect("load");
        builder
            .append_instruction(
                function,
                block,
                Instruction::ret(Operand::Value(orchid_ir::ValueId(0))),
            )
            .expect("ret");

        let graph = builder.finish_graph();
        let dirty_p1 = InvalidationEngine::compute_dirty_functions(&graph, &[p1]);
        assert!(dirty_p1.contains(&function));

        let dirty_p2 = InvalidationEngine::compute_dirty_functions(&graph, &[p2]);
        assert!(!dirty_p2.contains(&function));
    }

    #[test]
    fn invalidates_atomic_add_on_pointer_alias_root_change() {
        let mut builder = IrBuilder::new("m");
        let p1 = builder.add_imported_value("std", "p1", Type::RawPtr);
        let p2 = builder.add_imported_value("std", "p2", Type::RawPtr);
        let v = builder.add_imported_value("std", "v", Type::I64);
        let function = builder.add_function("f");
        let block = builder.append_block(function).expect("block");

        builder
            .append_instruction(
                function,
                block,
                Instruction {
                    opcode: Opcode::AtomicAdd,
                    ty: Type::I64,
                    result: Some(orchid_ir::ValueId(0)),
                    operands: vec![Operand::Symbol(p1), Operand::Symbol(v)],
                    mem_flags: 0b10,
                    mem_order: 0,
                    mem_align: 0,
                },
            )
            .expect("atomic_add");
        builder
            .append_instruction(
                function,
                block,
                Instruction::ret(Operand::Value(orchid_ir::ValueId(0))),
            )
            .expect("ret");

        let graph = builder.finish_graph();
        let dirty_p1 = InvalidationEngine::compute_dirty_functions(&graph, &[p1]);
        assert!(dirty_p1.contains(&function));

        let dirty_p2 = InvalidationEngine::compute_dirty_functions(&graph, &[p2]);
        assert!(!dirty_p2.contains(&function));
    }

    #[test]
    fn invalidates_vload_on_pointer_alias_root_change() {
        let mut builder = IrBuilder::new("m");
        let p1 = builder.add_imported_value("std", "p1", Type::RawPtr);
        let p2 = builder.add_imported_value("std", "p2", Type::RawPtr);
        let function = builder.add_function("f");
        let block = builder.append_block(function).expect("block");

        let vty = Type::Vector(
            orchid_ir::types::VectorDesc::new(orchid_ir::types::VectorElem::F32, 4).expect("f32x4"),
        );

        builder
            .append_instruction(
                function,
                block,
                Instruction {
                    opcode: Opcode::VLoad,
                    ty: vty,
                    result: Some(orchid_ir::ValueId(0)),
                    operands: vec![Operand::Symbol(p1)],
                    mem_flags: 0,
                    mem_order: 0,
                    mem_align: 4,
                },
            )
            .expect("vload");
        builder
            .append_instruction(
                function,
                block,
                Instruction::ret(Operand::Value(orchid_ir::ValueId(0))),
            )
            .expect("ret");

        let graph = builder.finish_graph();
        let dirty_p1 = InvalidationEngine::compute_dirty_functions(&graph, &[p1]);
        assert!(dirty_p1.contains(&function));

        let dirty_p2 = InvalidationEngine::compute_dirty_functions(&graph, &[p2]);
        assert!(!dirty_p2.contains(&function));
    }

    #[test]
    fn invalidates_callers_when_callee_may_read_memory() {
        let mut builder = IrBuilder::new("m");
        let p = builder.add_imported_value("std", "p", Type::RawPtr);
        let callee = builder.add_function("callee");
        let caller = builder.add_function("caller");

        // Callee: empty body with a ret.
        let callee_block = builder.append_block(callee).expect("callee block");
        builder
            .append_instruction(callee, callee_block, Instruction::ret(Operand::Symbol(p)))
            .expect("callee ret");

        // Caller: call callee then ret.
        let caller_block = builder.append_block(caller).expect("caller block");
        builder
            .append_instruction(
                caller,
                caller_block,
                Instruction {
                    opcode: Opcode::Call,
                    ty: Type::Void,
                    result: None,
                    operands: vec![Operand::Symbol(callee)],
                    mem_flags: 0,
                    mem_order: 0,
                    mem_align: 0,
                },
            )
            .expect("call");
        builder
            .append_instruction(caller, caller_block, Instruction::ret(Operand::Symbol(p)))
            .expect("ret");

        let mut graph = builder.finish_graph();

        // Tag the callee as reading memory.
        graph
            .add_symbol_tag(
                callee,
                orchid_ir::SymbolTag {
                    key: orchid_ir::TAG_CALL_EFFECT_KIND_KEY.to_string(),
                    value: "read".to_string(),
                },
            )
            .expect("tag");

        let dirty = InvalidationEngine::compute_dirty_functions(&graph, &[p]);
        assert!(dirty.contains(&caller));
    }
}
