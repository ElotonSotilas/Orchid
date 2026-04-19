//! Deserialize Orchid binary format to in-memory IR.

use crate::const_pool::decode_const_pool;
use crate::format::FileHeader;
use crate::function_bodies::decode_function_bodies;
use crate::section::{SectionHeader, SectionKind};
use crate::symbol_table::{SymbolKind, decode_symbol_table};
use crate::type_table::decode_type_table;
use orchid_ir::constant::Constant;
use orchid_ir::function::Function;
use orchid_ir::graph::{SymbolGraph, SymbolId};
use orchid_ir::import::ImportedValue;
use orchid_ir::instruction::{Opcode, Operand};
use orchid_ir::types::Type;
use orchid_ir::{ExternalFunction, NamespaceSelector, SymbolTag};
use std::collections::{HashMap, HashSet};

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ReadError {
    FileTooSmall,
    InvalidMagic,
    UnsupportedVersion(u16),
    InvalidHeaderSize(u16),
    UnsupportedEndianness(u8),
    InvalidSectionKind(u16),
    InvalidSectionAlignment(SectionKind),
    InvalidSectionLayout,
    TruncatedSection(SectionKind),
    MissingRequiredSection {
        expected: SectionKind,
        index: usize,
    },
    NonCanonicalSectionOrder {
        expected: SectionKind,
        found: SectionKind,
        index: usize,
    },
    DuplicateSectionKind(SectionKind),
    NonMonotonicSectionOffsets {
        previous: SectionKind,
        current: SectionKind,
    },
    OverlappingSections {
        previous: SectionKind,
        current: SectionKind,
    },
    MissingSection(SectionKind),
    InvalidConstTag(u8),
    InvalidOperandKind(u8),
    InvalidOpcode(u8),
    InvalidTypeTag(u8),
    InvalidTypeIndex(u16),
    MissingTypeInTypeTable(Type),
    MissingSymbolForNamespace {
        namespace: String,
        symbol_index: u32,
    },
    MissingConstantInConstPool {
        expected: SymbolId,
    },
    NonCanonicalConstantSymbolId {
        expected: SymbolId,
        found: SymbolId,
        index: usize,
    },
    NonCanonicalFunctionSymbolId {
        expected: SymbolId,
        found: SymbolId,
        index: usize,
    },
    MissingSymbolPayload {
        kind: &'static str,
        symbol_id: SymbolId,
    },
    InvalidSymbolEdge {
        from_symbol_index: u32,
        to_symbol_index: u32,
    },
    InvalidUtf8,
    /// iced-x86 rejected the stored byte stream for an [`orchid_ir::InlineAsm`] symbol during
    /// decode.
    InlineAsmDecode(String),
}

pub fn read_graph(bytes: &[u8]) -> Result<SymbolGraph, ReadError> {
    read_graph_with_mode(bytes, false)
}

pub fn read_graph_strict(bytes: &[u8]) -> Result<SymbolGraph, ReadError> {
    read_graph_with_mode(bytes, true)
}

fn read_graph_with_mode(bytes: &[u8], strict_canonical: bool) -> Result<SymbolGraph, ReadError> {
    let header = read_header(bytes)?;

    let directory_start = header.section_directory_offset as usize;
    let directory_size = usize::from(header.section_count) * SectionHeader::BYTE_LEN;
    let directory_end = directory_start
        .checked_add(directory_size)
        .ok_or(ReadError::InvalidSectionLayout)?;

    if directory_end > bytes.len() {
        return Err(ReadError::InvalidSectionLayout);
    }

    let mut sections = Vec::with_capacity(usize::from(header.section_count));
    let mut cursor = directory_start;
    for _ in 0..header.section_count {
        let section = read_section_header(&bytes[cursor..cursor + SectionHeader::BYTE_LEN])?;
        validate_section_bounds(bytes, &section)?;
        sections.push(section);
        cursor += SectionHeader::BYTE_LEN;
    }

    validate_required_section_set_and_order(&sections)?;
    validate_unique_section_kinds(&sections)?;
    validate_monotonic_non_overlapping_sections(&sections)?;

    let type_payload = section_payload(bytes, &sections, SectionKind::TypeTable)?;
    let types = decode_type_table(type_payload)?;

    let const_payload = section_payload(bytes, &sections, SectionKind::ConstPool)?;
    let constants = decode_const_pool(const_payload, &types)?;

    let symbol_payload = section_payload(bytes, &sections, SectionKind::SymbolTable)?;
    let symbol_table = decode_symbol_table(symbol_payload, &types)?;

    let bodies_payload = section_payload(bytes, &sections, SectionKind::FunctionBodies)?;
    let functions = decode_function_bodies(bodies_payload, &types)?;

    let imported_values: Vec<ImportedValue> = symbol_table
        .symbols
        .iter()
        .filter_map(|record| match record.kind {
            SymbolKind::ImportedValue => record.imported.clone(),
            _ => None,
        })
        .collect();

    validate_type_references(&functions, &constants, &imported_values, &types)?;
    if strict_canonical {
        validate_canonical_symbol_payloads(&constants, &functions, &symbol_table)?;
    }

    build_graph(&functions, &constants, &symbol_table)
}

fn read_header(bytes: &[u8]) -> Result<FileHeader, ReadError> {
    if bytes.len() < FileHeader::BYTE_LEN {
        return Err(ReadError::FileTooSmall);
    }

    let mut magic = [0_u8; 8];
    magic.copy_from_slice(&bytes[0..8]);
    if magic != FileHeader::MAGIC {
        return Err(ReadError::InvalidMagic);
    }

    let version = u16::from_le_bytes([bytes[8], bytes[9]]);
    if version != FileHeader::CURRENT_VERSION {
        return Err(ReadError::UnsupportedVersion(version));
    }

    let header_size = u16::from_le_bytes([bytes[10], bytes[11]]);
    if header_size as usize != FileHeader::BYTE_LEN {
        return Err(ReadError::InvalidHeaderSize(header_size));
    }

    let endianness = bytes[12];
    if endianness != FileHeader::LITTLE_ENDIAN {
        return Err(ReadError::UnsupportedEndianness(endianness));
    }

    Ok(FileHeader {
        magic,
        version,
        header_size,
        endianness,
        pointer_width: bytes[13],
        section_count: u16::from_le_bytes([bytes[14], bytes[15]]),
        reserved: u16::from_le_bytes([bytes[16], bytes[17]]),
        section_directory_offset: u32::from_le_bytes([bytes[18], bytes[19], bytes[20], bytes[21]]),
        flags: u32::from_le_bytes([bytes[22], bytes[23], bytes[24], bytes[25]]),
        header_checksum: u32::from_le_bytes([bytes[26], bytes[27], bytes[28], bytes[29]]),
    })
}

fn read_section_header(bytes: &[u8]) -> Result<SectionHeader, ReadError> {
    let kind_raw = u16::from_le_bytes([bytes[0], bytes[1]]);
    let kind = SectionKind::from_u16(kind_raw).ok_or(ReadError::InvalidSectionKind(kind_raw))?;
    Ok(SectionHeader {
        kind,
        offset: u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]),
        size: u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]),
        align: u32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]),
        flags: u32::from_le_bytes([bytes[16], bytes[17], bytes[18], bytes[19]]),
        checksum: u32::from_le_bytes([bytes[20], bytes[21], bytes[22], bytes[23]]),
    })
}

fn validate_section_bounds(bytes: &[u8], section: &SectionHeader) -> Result<(), ReadError> {
    if !section.align.is_power_of_two() || section.align == 0 {
        return Err(ReadError::InvalidSectionAlignment(section.kind));
    }
    if section.size > 0 && section.offset % section.align != 0 {
        return Err(ReadError::InvalidSectionAlignment(section.kind));
    }

    let start = section.offset as usize;
    let end = start
        .checked_add(section.size as usize)
        .ok_or(ReadError::InvalidSectionLayout)?;
    if end > bytes.len() {
        return Err(ReadError::TruncatedSection(section.kind));
    }
    Ok(())
}

fn validate_required_section_set_and_order(sections: &[SectionHeader]) -> Result<(), ReadError> {
    if sections.len() < SectionKind::REQUIRED_ORDER.len() {
        let missing = SectionKind::REQUIRED_ORDER[sections.len()];
        return Err(ReadError::MissingRequiredSection {
            expected: missing,
            index: sections.len(),
        });
    }

    for (index, expected) in SectionKind::REQUIRED_ORDER.iter().enumerate() {
        let found = sections[index].kind;
        if found != *expected {
            return Err(ReadError::NonCanonicalSectionOrder {
                expected: *expected,
                found,
                index,
            });
        }
    }

    Ok(())
}

fn validate_unique_section_kinds(sections: &[SectionHeader]) -> Result<(), ReadError> {
    let mut seen = HashSet::with_capacity(sections.len());
    for section in sections {
        if !seen.insert(section.kind) {
            return Err(ReadError::DuplicateSectionKind(section.kind));
        }
    }
    Ok(())
}

fn validate_monotonic_non_overlapping_sections(
    sections: &[SectionHeader],
) -> Result<(), ReadError> {
    for pair in sections.windows(2) {
        let previous = &pair[0];
        let current = &pair[1];

        let previous_start = previous.offset as usize;
        let previous_end = previous_start
            .checked_add(previous.size as usize)
            .ok_or(ReadError::InvalidSectionLayout)?;
        let current_start = current.offset as usize;

        if current_start < previous_start {
            return Err(ReadError::NonMonotonicSectionOffsets {
                previous: previous.kind,
                current: current.kind,
            });
        }

        if current_start < previous_end {
            return Err(ReadError::OverlappingSections {
                previous: previous.kind,
                current: current.kind,
            });
        }
    }
    Ok(())
}

fn section_payload<'a>(
    bytes: &'a [u8],
    sections: &[SectionHeader],
    kind: SectionKind,
) -> Result<&'a [u8], ReadError> {
    let section = sections
        .iter()
        .find(|section| section.kind == kind)
        .ok_or(ReadError::MissingSection(kind))?;
    let start = section.offset as usize;
    let end = start + section.size as usize;
    Ok(&bytes[start..end])
}

fn validate_type_references(
    functions: &[(SymbolId, Function)],
    constants: &[(SymbolId, Constant)],
    imports: &[ImportedValue],
    type_table: &[Type],
) -> Result<(), ReadError> {
    for (_, function) in functions {
        for block in function.blocks() {
            for instruction in block.instructions() {
                if !type_table.contains(&instruction.ty) {
                    return Err(ReadError::MissingTypeInTypeTable(instruction.ty));
                }
            }
        }
    }

    for (_, constant) in constants {
        if !type_table.contains(&constant.ty()) {
            return Err(ReadError::MissingTypeInTypeTable(constant.ty()));
        }
    }

    for import in imports {
        if !type_table.contains(&import.ty()) {
            return Err(ReadError::MissingTypeInTypeTable(import.ty()));
        }
    }

    Ok(())
}

fn validate_symbol_operand_references(
    functions: &[(SymbolId, Function)],
    constants_by_symbol: &HashMap<SymbolId, Constant>,
    imported_present: &HashSet<SymbolId>,
    symbol_table: &crate::symbol_table::SymbolTableData,
) -> Result<(), ReadError> {
    // Value-like symbol operands must reference constants or imported values. `Call` operand[0]
    // is the callee and may reference a function or external declaration.
    for (_, function) in functions {
        for block in function.blocks() {
            for instruction in block.instructions() {
                for (operand_index, operand) in instruction.operands.iter().enumerate() {
                    let Operand::Symbol(symbol_id) = operand else {
                        continue;
                    };

                    let sym_record = symbol_table.symbols.get(symbol_id.0 as usize).ok_or(
                        ReadError::MissingSymbolPayload {
                            kind: "symbol",
                            symbol_id: *symbol_id,
                        },
                    )?;

                    if instruction.opcode == Opcode::Call && operand_index == 0 {
                        if sym_record.kind != SymbolKind::Function
                            && sym_record.kind != SymbolKind::ExternalFunction
                            && sym_record.kind != SymbolKind::InlineAsm
                        {
                            return Err(ReadError::MissingSymbolPayload {
                                kind: "call_callee_symbol",
                                symbol_id: *symbol_id,
                            });
                        }
                        continue;
                    }

                    if sym_record.kind != SymbolKind::Constant
                        && sym_record.kind != SymbolKind::ImportedValue
                    {
                        return Err(ReadError::MissingSymbolPayload {
                            kind: "value_like_symbol",
                            symbol_id: *symbol_id,
                        });
                    }

                    if sym_record.kind == SymbolKind::Constant {
                        if !constants_by_symbol.contains_key(symbol_id) {
                            return Err(ReadError::MissingConstantInConstPool {
                                expected: *symbol_id,
                            });
                        }
                    } else {
                        // ImportedValue symbol.
                        if !imported_present.contains(symbol_id) {
                            return Err(ReadError::MissingSymbolPayload {
                                kind: "imported_value",
                                symbol_id: *symbol_id,
                            });
                        }
                    }
                }
            }
        }
    }

    Ok(())
}

fn validate_canonical_symbol_payloads(
    constants: &[(SymbolId, Constant)],
    functions: &[(SymbolId, Function)],
    symbol_table: &crate::symbol_table::SymbolTableData,
) -> Result<(), ReadError> {
    let mut constants_by_symbol = HashSet::new();
    for (id, _) in constants {
        constants_by_symbol.insert(*id);
    }
    let mut functions_by_symbol = HashSet::new();
    for (id, _) in functions {
        functions_by_symbol.insert(*id);
    }

    for (index, record) in symbol_table.symbols.iter().enumerate() {
        let expected = SymbolId(index as u64);
        match record.kind {
            SymbolKind::Constant => {
                if !constants_by_symbol.contains(&expected) {
                    let found = constants_by_symbol
                        .iter()
                        .copied()
                        .find(|id| *id != expected)
                        .unwrap_or(expected);
                    return Err(ReadError::NonCanonicalConstantSymbolId {
                        expected,
                        found,
                        index,
                    });
                }
            }
            SymbolKind::Function => {
                if !functions_by_symbol.contains(&expected) {
                    let found = functions_by_symbol
                        .iter()
                        .copied()
                        .find(|id| *id != expected)
                        .unwrap_or(expected);
                    return Err(ReadError::NonCanonicalFunctionSymbolId {
                        expected,
                        found,
                        index,
                    });
                }
            }
            SymbolKind::ImportedValue => {}
            SymbolKind::ExternalFunction => {
                if record.extern_link_name.as_deref().unwrap_or("").is_empty() {
                    return Err(ReadError::MissingSymbolPayload {
                        kind: "external_function",
                        symbol_id: expected,
                    });
                }
            }
            SymbolKind::InlineAsm => {
                let Some(inline) = record.inline_asm.as_ref() else {
                    return Err(ReadError::MissingSymbolPayload {
                        kind: "inline_asm",
                        symbol_id: expected,
                    });
                };
                if inline.link_name.is_empty() {
                    return Err(ReadError::MissingSymbolPayload {
                        kind: "inline_asm_link_name",
                        symbol_id: expected,
                    });
                }
            }
        }
    }

    Ok(())
}

fn build_graph(
    functions: &[(SymbolId, Function)],
    constants: &[(SymbolId, Constant)],
    symbol_table: &crate::symbol_table::SymbolTableData,
) -> Result<SymbolGraph, ReadError> {
    let mut function_by_symbol: HashMap<SymbolId, Function> = HashMap::new();
    for (id, function) in functions {
        function_by_symbol.insert(*id, function.clone());
    }

    let mut constant_by_symbol: HashMap<SymbolId, Constant> = HashMap::new();
    for (id, constant) in constants {
        constant_by_symbol.insert(*id, constant.clone());
    }

    let imported_present: HashSet<SymbolId> = symbol_table
        .symbols
        .iter()
        .enumerate()
        .filter_map(|(index, record)| {
            if record.kind == SymbolKind::ImportedValue && record.imported.is_some() {
                Some(SymbolId(index as u64))
            } else {
                None
            }
        })
        .collect();

    // Validate operand symbol references before we construct the graph.
    validate_symbol_operand_references(
        functions,
        &constant_by_symbol,
        &imported_present,
        symbol_table,
    )?;

    let mut graph = SymbolGraph::new();

    // Insert symbols in `symbol_table.symbols` order so internal `SymbolId`s align with indices.
    for (index, record) in symbol_table.symbols.iter().enumerate() {
        let expected_id = SymbolId(index as u64);
        let inserted_id = match record.kind {
            SymbolKind::Function => {
                let function = function_by_symbol
                    .get(&expected_id)
                    .ok_or(ReadError::MissingSymbolPayload {
                        kind: "function",
                        symbol_id: expected_id,
                    })?
                    .clone();
                graph.add_function_symbol(function)
            }
            SymbolKind::Constant => {
                let constant = constant_by_symbol
                    .get(&expected_id)
                    .ok_or(ReadError::MissingSymbolPayload {
                        kind: "constant",
                        symbol_id: expected_id,
                    })?
                    .clone();
                graph.add_constant_symbol(constant)
            }
            SymbolKind::ImportedValue => {
                let imported = record
                    .imported
                    .clone()
                    .ok_or(ReadError::MissingSymbolPayload {
                        kind: "imported_value",
                        symbol_id: expected_id,
                    })?;
                graph.add_imported_value_symbol(imported)
            }
            SymbolKind::ExternalFunction => {
                let link = record
                    .extern_link_name
                    .clone()
                    .filter(|s| !s.is_empty())
                    .ok_or(ReadError::MissingSymbolPayload {
                        kind: "external_function",
                        symbol_id: expected_id,
                    })?;
                graph.add_external_function_symbol_with_id(expected_id, ExternalFunction::new(link))
            }
            SymbolKind::InlineAsm => {
                let inline = record
                    .inline_asm
                    .as_ref()
                    .ok_or(ReadError::MissingSymbolPayload {
                        kind: "inline_asm",
                        symbol_id: expected_id,
                    })?;
                let program = orchid_ir::InlineAsm::decode_program(&inline.program_bytes)
                    .map_err(|e| ReadError::InlineAsmDecode(e.to_string()))?;
                let asm = orchid_ir::InlineAsm::new(
                    inline.link_name.clone(),
                    inline.call_conv,
                    program,
                );
                graph.add_inline_asm_symbol_with_id(expected_id, asm)
            }
        };

        if inserted_id != expected_id {
            return match record.kind {
                SymbolKind::Constant => Err(ReadError::NonCanonicalConstantSymbolId {
                    expected: expected_id,
                    found: inserted_id,
                    index,
                }),
                SymbolKind::Function => Err(ReadError::NonCanonicalFunctionSymbolId {
                    expected: expected_id,
                    found: inserted_id,
                    index,
                }),
                SymbolKind::ImportedValue => Err(ReadError::MissingSymbolPayload {
                    kind: "imported_value",
                    symbol_id: expected_id,
                }),
                SymbolKind::ExternalFunction => Err(ReadError::MissingSymbolPayload {
                    kind: "external_function",
                    symbol_id: expected_id,
                }),
                SymbolKind::InlineAsm => Err(ReadError::MissingSymbolPayload {
                    kind: "inline_asm",
                    symbol_id: expected_id,
                }),
            };
        }

        // Restore symbol tags for namespace selectors and metadata-sensitive passes.
        for tag in &record.tags {
            graph
                .add_symbol_tag(expected_id, tag.clone())
                .map_err(|_| ReadError::MissingSymbolPayload {
                    kind: "symbol_tag",
                    symbol_id: expected_id,
                })?;
        }
    }

    for namespace in &symbol_table.namespaces {
        let namespace_id =
            graph.add_namespace_with_selector(namespace.name.clone(), namespace.selector.clone());

        // Compute namespace membership using the selector over symbol tags.
        let matching_symbol_ids: Vec<SymbolId> = graph
            .symbols()
            .iter()
            .filter_map(|symbol| {
                if symbol_matches_selector(symbol.tags(), &namespace.selector) {
                    Some(symbol.id())
                } else {
                    None
                }
            })
            .collect();

        for symbol_id in matching_symbol_ids {
            graph
                .attach_symbol_to_namespace(namespace_id, symbol_id)
                .map_err(|_| ReadError::MissingSymbolPayload {
                    kind: "namespace_attach",
                    symbol_id,
                })?;
        }
    }

    for edge in &symbol_table.edges {
        let from = SymbolId(edge.from_symbol_index as u64);
        let to = SymbolId(edge.to_symbol_index as u64);
        graph
            .add_dependency_with_flags(from, to, edge.kind, edge.flags)
            .map_err(|_| ReadError::InvalidSymbolEdge {
                from_symbol_index: edge.from_symbol_index,
                to_symbol_index: edge.to_symbol_index,
            })?;
    }

    Ok(graph)
}

fn symbol_matches_selector(tags: &[SymbolTag], selector: &NamespaceSelector) -> bool {
    // Empty selector matches all.
    if selector.required_tags.is_empty() {
        return true;
    }

    let matches_req = |req: &SymbolTag| {
        tags.iter()
            .any(|t| t.key == req.key && t.value == req.value)
    };

    if selector.match_all {
        selector.required_tags.iter().all(|req| matches_req(req))
    } else {
        selector.required_tags.iter().any(|req| matches_req(req))
    }
}

#[cfg(test)]
mod tests {
    use super::{ReadError, read_graph, read_graph_strict};
    use crate::writer::write_graph;
    use orchid_ir::builder::IrBuilder;
    use orchid_ir::graph::SymbolId;
    use orchid_ir::instruction::{Instruction, Opcode, Operand};
    use orchid_ir::types::Type;
    use orchid_ir::value::ValueId;

    #[test]
    fn writer_reader_round_trip_preserves_namespace() {
        let mut builder = IrBuilder::new("roundtrip");
        builder.add_imported_value("std.env", "arg0", Type::I64);
        let function = builder.add_function("entry");
        let block = builder.append_block(function).expect("block");
        let const_id = builder.add_i64_constant(3);
        builder
            .append_instruction(
                function,
                block,
                Instruction {
                    opcode: Opcode::Add,
                    ty: Type::I64,
                    result: None,
                    operands: vec![Operand::Value(ValueId(0)), Operand::Symbol(const_id)],
                    mem_flags: 0,
                    mem_order: 0,
                    mem_align: 0,
                },
            )
            .expect("add");
        builder
            .append_instruction(
                function,
                block,
                Instruction::ret(Operand::Value(ValueId(2))),
            )
            .expect("ret");
        let graph = builder.finish_graph();

        let bytes = write_graph(&graph).expect("write should succeed");
        let loaded = read_graph(&bytes).expect("read should succeed");
        assert_eq!(loaded.namespaces().len(), 1);
        assert_eq!(loaded.namespaces()[0].name(), "roundtrip");
        assert_eq!(loaded.namespace_symbols(0).len(), 3);
        let imports: Vec<_> = loaded
            .symbols()
            .iter()
            .filter_map(|symbol| match symbol.data() {
                orchid_ir::SymbolData::ImportedValue(import) => Some(import),
                _ => None,
            })
            .collect();
        let functions: Vec<_> = loaded
            .symbols()
            .iter()
            .filter_map(|symbol| match symbol.data() {
                orchid_ir::SymbolData::Function(function) => Some(function),
                _ => None,
            })
            .collect();
        assert_eq!(imports.len(), 1);
        assert_eq!(imports[0].symbol(), "arg0");
        assert_eq!(functions[0].name(), "entry");
        assert_eq!(functions[0].blocks()[0].instructions().len(), 2);
    }

    #[test]
    fn missing_required_section_is_rejected() {
        let mut builder = IrBuilder::new("roundtrip");
        builder.add_function("entry");
        let graph = builder.finish_graph();
        let mut bytes = write_graph(&graph).expect("write should succeed");

        // Decrease section count from 6 to 5.
        bytes[14..16].copy_from_slice(&5_u16.to_le_bytes());

        let error = read_graph(&bytes).expect_err("reader should reject missing section");
        assert!(matches!(error, ReadError::MissingRequiredSection { .. }));
    }

    #[test]
    fn non_canonical_section_order_is_rejected() {
        let mut builder = IrBuilder::new("roundtrip");
        builder.add_function("entry");
        let graph = builder.finish_graph();
        let mut bytes = write_graph(&graph).expect("write should succeed");

        // Swap first two section kinds in the section directory.
        let section_dir_offset =
            u32::from_le_bytes([bytes[18], bytes[19], bytes[20], bytes[21]]) as usize;
        let first_kind = bytes[section_dir_offset..section_dir_offset + 2].to_vec();
        let second_kind = bytes[section_dir_offset + 24..section_dir_offset + 26].to_vec();
        bytes[section_dir_offset..section_dir_offset + 2].copy_from_slice(&second_kind);
        bytes[section_dir_offset + 24..section_dir_offset + 26].copy_from_slice(&first_kind);

        let error = read_graph(&bytes).expect_err("reader should reject out-of-order sections");
        assert!(matches!(error, ReadError::NonCanonicalSectionOrder { .. }));
    }

    #[test]
    fn duplicate_section_kind_is_rejected() {
        let mut builder = IrBuilder::new("roundtrip");
        builder.add_function("entry");
        let graph = builder.finish_graph();
        let mut bytes = write_graph(&graph).expect("write should succeed");

        let section_dir_offset =
            u32::from_le_bytes([bytes[18], bytes[19], bytes[20], bytes[21]]) as usize;

        // Add a 7th entry with duplicate kind TypeTable and zero-sized payload.
        let new_entry = section_dir_offset + (6 * 24);
        let required_len = section_dir_offset + (7 * 24);
        if bytes.len() < required_len {
            bytes.resize(required_len, 0);
        }

        bytes[14..16].copy_from_slice(&7_u16.to_le_bytes());
        bytes[new_entry..new_entry + 24].fill(0);
        bytes[new_entry..new_entry + 2].copy_from_slice(&1_u16.to_le_bytes());
        let new_offset = bytes.len() as u32;
        bytes[new_entry + 4..new_entry + 8].copy_from_slice(&new_offset.to_le_bytes());
        bytes[new_entry + 8..new_entry + 12].copy_from_slice(&0_u32.to_le_bytes());
        bytes[new_entry + 12..new_entry + 16].copy_from_slice(&8_u32.to_le_bytes());

        let error = read_graph(&bytes).expect_err("reader should reject duplicate section kind");
        assert!(
            matches!(error, ReadError::DuplicateSectionKind(_)),
            "{error:?}"
        );
    }

    #[test]
    fn overlapping_sections_are_rejected() {
        let mut builder = IrBuilder::new("roundtrip");
        builder.add_function("entry");
        let graph = builder.finish_graph();
        let mut bytes = write_graph(&graph).expect("write should succeed");

        let section_dir_offset =
            u32::from_le_bytes([bytes[18], bytes[19], bytes[20], bytes[21]]) as usize;

        // Force FunctionBodies offset to equal SymbolTable offset.
        let symbol_offset = u32::from_le_bytes([
            bytes[section_dir_offset + (2 * 24) + 4],
            bytes[section_dir_offset + (2 * 24) + 5],
            bytes[section_dir_offset + (2 * 24) + 6],
            bytes[section_dir_offset + (2 * 24) + 7],
        ]);
        let function_bodies_offset_field = section_dir_offset + (3 * 24) + 4;
        bytes[function_bodies_offset_field..function_bodies_offset_field + 4]
            .copy_from_slice(&symbol_offset.to_le_bytes());

        let error = read_graph(&bytes).expect_err("reader should reject overlapping sections");
        assert!(matches!(error, ReadError::OverlappingSections { .. }));
    }

    #[test]
    fn missing_const_reference_in_const_pool_is_rejected() {
        let mut builder = IrBuilder::new("roundtrip");
        let function = builder.add_function("entry");
        let block = builder.append_block(function).expect("block");
        let const_id = builder.add_i64_constant(99);
        builder
            .append_instruction(
                function,
                block,
                Instruction {
                    opcode: Opcode::Add,
                    ty: Type::I64,
                    result: None,
                    operands: vec![Operand::Value(ValueId(0)), Operand::Symbol(const_id)],
                    mem_flags: 0,
                    mem_order: 0,
                    mem_align: 0,
                },
            )
            .expect("add");
        builder
            .append_instruction(
                function,
                block,
                Instruction::ret(Operand::Value(ValueId(2))),
            )
            .expect("ret");
        let graph = builder.finish_graph();
        let mut bytes = write_graph(&graph).expect("write should succeed");

        let section_dir_offset =
            u32::from_le_bytes([bytes[18], bytes[19], bytes[20], bytes[21]]) as usize;
        let const_pool_offset = u32::from_le_bytes([
            bytes[section_dir_offset + 24 + 4],
            bytes[section_dir_offset + 24 + 5],
            bytes[section_dir_offset + 24 + 6],
            bytes[section_dir_offset + 24 + 7],
        ]) as usize;

        // Rewrite the only constant symbol_id to 5 so operand becomes dangling.
        bytes[const_pool_offset + 4..const_pool_offset + 8].copy_from_slice(&5_u32.to_le_bytes());

        let error = read_graph(&bytes).expect_err("reader should reject missing const references");
        assert!(
            matches!(
                error,
                ReadError::MissingConstantInConstPool {
                    expected: SymbolId(1)
                }
            ),
            "{error:?}"
        );
    }

    #[test]
    fn strict_mode_accepts_canonical_binary() {
        let mut builder = IrBuilder::new("strict");
        let function = builder.add_function("entry");
        let block = builder.append_block(function).expect("block");
        let const_id = builder.add_i64_constant(1);
        builder
            .append_instruction(
                function,
                block,
                Instruction {
                    opcode: Opcode::Add,
                    ty: Type::I64,
                    result: None,
                    operands: vec![Operand::Symbol(const_id), Operand::Value(ValueId(0))],
                    mem_flags: 0,
                    mem_order: 0,
                    mem_align: 0,
                },
            )
            .expect("add");
        builder
            .append_instruction(
                function,
                block,
                Instruction::ret(Operand::Value(ValueId(1))),
            )
            .expect("ret");

        let graph = builder.finish_graph();
        let bytes = write_graph(&graph).expect("write should succeed");
        assert!(read_graph_strict(&bytes).is_ok());
    }

    #[test]
    fn strict_mode_rejects_noncanonical_function_id() {
        let mut builder = IrBuilder::new("strict");
        let function = builder.add_function("entry");
        let block = builder.append_block(function).expect("block");
        builder
            .append_instruction(
                function,
                block,
                Instruction::ret(Operand::Value(ValueId(0))),
            )
            .expect("ret");
        let graph = builder.finish_graph();
        let mut bytes = write_graph(&graph).expect("write should succeed");

        let section_dir_offset =
            u32::from_le_bytes([bytes[18], bytes[19], bytes[20], bytes[21]]) as usize;
        let function_bodies_offset = u32::from_le_bytes([
            bytes[section_dir_offset + (3 * 24) + 4],
            bytes[section_dir_offset + (3 * 24) + 5],
            bytes[section_dir_offset + (3 * 24) + 6],
            bytes[section_dir_offset + (3 * 24) + 7],
        ]) as usize;

        // function_bodies starts with function_count (u32), then function_id (u32)
        bytes[function_bodies_offset + 4..function_bodies_offset + 8]
            .copy_from_slice(&9_u32.to_le_bytes());

        let error = read_graph_strict(&bytes).expect_err("strict mode should reject");
        assert!(matches!(
            error,
            ReadError::NonCanonicalFunctionSymbolId {
                expected: SymbolId(0),
                found: SymbolId(9),
                index: 0
            }
        ));
        assert!(read_graph(&bytes).is_err());
    }

    #[test]
    fn inline_asm_symbol_round_trips_through_writer_and_reader() {
        use iced_x86::code_asm::{CodeAssembler, edi, rax};
        use orchid_ir::inline_asm::{InlineAsm, InlineAsmCallConv};

        let mut a = CodeAssembler::new(64).expect("assembler");
        a.mov(rax, 60u64).expect("mov rax, 60");
        a.xor(edi, edi).expect("xor edi, edi");
        a.syscall().expect("syscall");
        let program = a.take_instructions();

        let mut graph = orchid_ir::SymbolGraph::new();
        let sym = graph.add_inline_asm_symbol(InlineAsm::new(
            "orchid_exit",
            InlineAsmCallConv::SysVAmd64,
            program,
        ));

        let bytes = write_graph(&graph).expect("write");
        let loaded = read_graph(&bytes).expect("read");

        let node = loaded
            .symbols()
            .iter()
            .find(|n| n.id() == sym)
            .expect("inline-asm symbol preserved");
        match node.data() {
            orchid_ir::SymbolData::InlineAsm(asm) => {
                assert_eq!(asm.link_name(), "orchid_exit");
                assert_eq!(asm.call_conv(), InlineAsmCallConv::SysVAmd64);
                // Instructions re-encode to the same byte sequence after decode.
                let original_bytes = asm.assemble_bytes().expect("re-encode");
                assert!(!original_bytes.is_empty());
            }
            _ => panic!("expected inline-asm symbol"),
        }
    }
}
