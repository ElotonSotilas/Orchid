//! Serialize in-memory IR to Orchid binary format.

use crate::const_pool::encode_const_pool;
use crate::format::FileHeader;
use crate::function_bodies::encode_function_bodies;
use crate::section::{SectionHeader, SectionKind};
use crate::symbol_table::{
    EdgeRecord, InlineAsmRecord, NamespaceRecord, SymbolKind, SymbolRecord, SymbolTableData,
    encode_symbol_table,
};
use crate::type_table::encode_type_table;
use orchid_ir::constant::Constant;
use orchid_ir::function::Function;
use orchid_ir::graph::{SymbolData, SymbolGraph, SymbolId};
use orchid_ir::types::Type;

const SECTION_ALIGN: usize = 8;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WriteError {
    ValueOutOfRange(&'static str),
    UnknownSymbolId(usize),
    /// iced-x86 rejected an [`orchid_ir::InlineAsm`] body during encoding.
    InlineAsmEncode(String),
}

pub fn write_graph(graph: &SymbolGraph) -> Result<Vec<u8>, WriteError> {
    let sections = build_sections(graph)?;

    let section_count =
        u16::try_from(sections.len()).map_err(|_| WriteError::ValueOutOfRange("section_count"))?;
    let section_directory_offset = FileHeader::BYTE_LEN as u32;
    let header = FileHeader::new(section_count, section_directory_offset);

    let directory_size = sections.len() * SectionHeader::BYTE_LEN;
    let payload_start = align_up(FileHeader::BYTE_LEN + directory_size, SECTION_ALIGN);
    let mut cursor = payload_start;
    let mut section_headers = Vec::with_capacity(sections.len());

    for (kind, payload) in &sections {
        let aligned_cursor = align_up(cursor, SECTION_ALIGN);
        let offset =
            u32::try_from(aligned_cursor).map_err(|_| WriteError::ValueOutOfRange("offset"))?;
        let size = u32::try_from(payload.len()).map_err(|_| WriteError::ValueOutOfRange("size"))?;

        section_headers.push(SectionHeader {
            kind: *kind,
            offset,
            size,
            align: SECTION_ALIGN as u32,
            flags: 0,
            checksum: checksum(payload),
        });

        cursor = aligned_cursor + payload.len();
    }

    let total_size = cursor;
    let mut bytes = vec![0_u8; total_size];

    write_header(&mut bytes, &header);

    let mut directory_cursor = FileHeader::BYTE_LEN;
    for section in &section_headers {
        write_section_header(&mut bytes[directory_cursor..], section);
        directory_cursor += SectionHeader::BYTE_LEN;
    }

    for ((_, payload), section) in sections.iter().zip(section_headers.iter()) {
        let start = section.offset as usize;
        let end = start + payload.len();
        bytes[start..end].copy_from_slice(payload);
    }

    Ok(bytes)
}

fn build_sections(graph: &SymbolGraph) -> Result<Vec<(SectionKind, Vec<u8>)>, WriteError> {
    let extracted = extract_graph_entities(graph);

    // Types are still encoded via the type table section.
    let types = collect_types(graph);
    let type_table = encode_type_table(&types);
    let const_pool = encode_const_pool(&extracted.constants, &types);
    let symbol_table = encode_symbol_table(&build_symbol_table_data(graph, &extracted)?, &types);
    let function_bodies = encode_function_bodies(&extracted.functions, &types);

    Ok(vec![
        (SectionKind::TypeTable, type_table),
        (SectionKind::ConstPool, const_pool),
        (SectionKind::SymbolTable, symbol_table),
        (SectionKind::FunctionBodies, function_bodies),
        (SectionKind::RelocInfo, Vec::new()),
        (SectionKind::DebugMap, Vec::new()),
    ])
}

fn collect_types(graph: &SymbolGraph) -> Vec<Type> {
    let mut unique = Vec::new();

    for symbol in graph.symbols() {
        match symbol.data() {
            SymbolData::Function(function) => {
                for block in function.blocks() {
                    for instruction in block.instructions() {
                        if !unique.contains(&instruction.ty) {
                            unique.push(instruction.ty);
                        }
                    }
                }
            }
            SymbolData::Constant(constant) => {
                if !unique.contains(&constant.ty()) {
                    unique.push(constant.ty());
                }
            }
            SymbolData::ImportedValue(import) => {
                if !unique.contains(&import.ty()) {
                    unique.push(import.ty());
                }
            }
            SymbolData::ExternalFunction(_) => {}
            SymbolData::InlineAsm(_) => {}
        }
    }
    if !unique.contains(&Type::Void) {
        unique.push(Type::Void);
    }
    unique
}

#[derive(Debug, Clone)]
struct ExtractedGraphEntities {
    functions: Vec<(SymbolId, Function)>,
    constants: Vec<(SymbolId, Constant)>,
}

fn extract_graph_entities(graph: &SymbolGraph) -> ExtractedGraphEntities {
    let mut functions = Vec::new();
    let mut constants = Vec::new();

    for symbol in graph.symbols() {
        match symbol.data() {
            orchid_ir::SymbolData::Function(function) => {
                functions.push((symbol.id(), function.clone()));
            }
            orchid_ir::SymbolData::Constant(constant) => {
                constants.push((symbol.id(), constant.clone()));
            }
            orchid_ir::SymbolData::ImportedValue(_) => {}
            orchid_ir::SymbolData::ExternalFunction(_) => {}
            orchid_ir::SymbolData::InlineAsm(_) => {}
        }
    }

    ExtractedGraphEntities {
        functions,
        constants,
    }
}

fn build_symbol_table_data(
    graph: &SymbolGraph,
    _extracted: &ExtractedGraphEntities,
) -> Result<SymbolTableData, WriteError> {
    let mut symbols = Vec::with_capacity(graph.symbols().len());
    for symbol in graph.symbols() {
        let mut tags = symbol.tags().to_vec();
        tags.sort_by(|a, b| a.key.cmp(&b.key).then_with(|| a.value.cmp(&b.value)));
        let record = match symbol.data() {
            orchid_ir::SymbolData::Function(_) => SymbolRecord {
                kind: SymbolKind::Function,
                imported: None,
                extern_link_name: None,
                inline_asm: None,
                tags,
            },
            orchid_ir::SymbolData::Constant(_) => SymbolRecord {
                kind: SymbolKind::Constant,
                imported: None,
                extern_link_name: None,
                inline_asm: None,
                tags,
            },
            orchid_ir::SymbolData::ImportedValue(import) => SymbolRecord {
                kind: SymbolKind::ImportedValue,
                imported: Some(import.clone()),
                extern_link_name: None,
                inline_asm: None,
                tags,
            },
            orchid_ir::SymbolData::ExternalFunction(ext) => SymbolRecord {
                kind: SymbolKind::ExternalFunction,
                imported: None,
                extern_link_name: Some(ext.link_name().to_string()),
                inline_asm: None,
                tags,
            },
            orchid_ir::SymbolData::InlineAsm(asm) => {
                let program_bytes = asm
                    .assemble_bytes()
                    .map_err(|e| WriteError::InlineAsmEncode(e.to_string()))?;
                SymbolRecord {
                    kind: SymbolKind::InlineAsm,
                    imported: None,
                    extern_link_name: None,
                    inline_asm: Some(InlineAsmRecord {
                        link_name: asm.link_name().to_string(),
                        call_conv: asm.call_conv(),
                        program_bytes,
                    }),
                    tags,
                }
            }
        };
        symbols.push(record);
    }

    let mut namespaces = Vec::with_capacity(graph.namespaces().len());
    for namespace in graph.namespaces() {
        let mut selector = namespace.selector().clone();
        selector
            .required_tags
            .sort_by(|a, b| a.key.cmp(&b.key).then_with(|| a.value.cmp(&b.value)));
        namespaces.push(NamespaceRecord {
            name: namespace.name().to_string(),
            selector,
        });
    }

    let mut edges = Vec::new();
    for symbol in graph.symbols() {
        for dependency in symbol.dependencies() {
            edges.push(EdgeRecord {
                from_symbol_index: symbol.id().0 as u32,
                to_symbol_index: dependency.target.0 as u32,
                kind: dependency.kind,
                flags: dependency.flags,
            });
        }
    }

    Ok(SymbolTableData {
        symbols,
        namespaces,
        edges,
    })
}

fn write_header(bytes: &mut [u8], header: &FileHeader) {
    bytes[0..8].copy_from_slice(&header.magic);
    bytes[8..10].copy_from_slice(&header.version.to_le_bytes());
    bytes[10..12].copy_from_slice(&header.header_size.to_le_bytes());
    bytes[12] = header.endianness;
    bytes[13] = header.pointer_width;
    bytes[14..16].copy_from_slice(&header.section_count.to_le_bytes());
    bytes[16..18].copy_from_slice(&header.reserved.to_le_bytes());
    bytes[18..22].copy_from_slice(&header.section_directory_offset.to_le_bytes());
    bytes[22..26].copy_from_slice(&header.flags.to_le_bytes());
    bytes[26..30].copy_from_slice(&header.header_checksum.to_le_bytes());
}

fn write_section_header(bytes: &mut [u8], section: &SectionHeader) {
    bytes[0..2].copy_from_slice(&(section.kind as u16).to_le_bytes());
    bytes[2..4].copy_from_slice(&0_u16.to_le_bytes());
    bytes[4..8].copy_from_slice(&section.offset.to_le_bytes());
    bytes[8..12].copy_from_slice(&section.size.to_le_bytes());
    bytes[12..16].copy_from_slice(&section.align.to_le_bytes());
    bytes[16..20].copy_from_slice(&section.flags.to_le_bytes());
    bytes[20..24].copy_from_slice(&section.checksum.to_le_bytes());
}

fn align_up(value: usize, align: usize) -> usize {
    if align <= 1 {
        return value;
    }
    let rem = value % align;
    if rem == 0 {
        value
    } else {
        value + (align - rem)
    }
}

fn checksum(bytes: &[u8]) -> u32 {
    bytes
        .iter()
        .fold(0_u32, |sum, byte| sum.wrapping_add(*byte as u32))
}

#[cfg(test)]
mod tests {
    use super::write_graph;
    use crate::format::FileHeader;
    use crate::reader::read_graph;
    use orchid_ir::builder::IrBuilder;
    use orchid_ir::instruction::{Instruction, Opcode, Operand};
    use orchid_ir::types::Type;
    use orchid_ir::value::ValueId;

    #[test]
    fn writer_returns_buffer_with_header() {
        let mut builder = IrBuilder::new("m");
        let const_symbol = builder.add_i64_constant(21);
        let function = builder.add_function("entry");
        let block = builder.append_block(function).expect("block");

        builder
            .append_instruction(
                function,
                block,
                Instruction {
                    opcode: Opcode::Add,
                    ty: Type::I64,
                    result: None,
                    operands: vec![Operand::Value(ValueId(0)), Operand::Symbol(const_symbol)],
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
        let bytes = write_graph(&graph).expect("writer should succeed");
        assert!(bytes.len() >= FileHeader::BYTE_LEN);
        assert_eq!(&bytes[0..8], &FileHeader::MAGIC);
    }

    #[test]
    fn writer_reader_preserves_constant_symbol_references() {
        let mut builder = IrBuilder::new("m");
        let const_symbol = builder.add_i64_constant(21); // should be SymbolId(0)
        let function = builder.add_function("entry"); // should be SymbolId(1)
        let block = builder.append_block(function).expect("block");

        builder
            .append_instruction(
                function,
                block,
                Instruction {
                    opcode: Opcode::Add,
                    ty: Type::I64,
                    result: None,
                    operands: vec![Operand::Value(ValueId(0)), Operand::Symbol(const_symbol)],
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
        let bytes = write_graph(&graph).expect("writer should succeed");
        let loaded = read_graph(&bytes).expect("reader should succeed");

        // Find the first function and check the first instruction's second operand.
        let functions: Vec<_> = loaded
            .symbols()
            .iter()
            .filter_map(|symbol| match symbol.data() {
                orchid_ir::SymbolData::Function(f) => Some(f),
                _ => None,
            })
            .collect();
        assert_eq!(functions.len(), 1);
        let operand = functions[0].blocks()[0].instructions()[0].operands[1];
        assert!(matches!(operand, Operand::Symbol(id) if id == const_symbol));
    }
}
