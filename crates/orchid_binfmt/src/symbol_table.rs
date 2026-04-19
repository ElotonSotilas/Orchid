//! Symbol table section codec.

use crate::reader::ReadError;
use crate::type_table::{resolve_type_index, type_index};
use orchid_ir::import::ImportedValue;
use orchid_ir::inline_asm::InlineAsmCallConv;
use orchid_ir::types::Type;
use orchid_ir::{DependencyFlags, DependencyKind, NamespaceSelector, SymbolTag};

/// Persisted form of [`orchid_ir::InlineAsm`].
///
/// The instruction list is stored as its iced-x86 encoding (at RIP 0); the reader runs iced's
/// 64-bit decoder to recover a [`Vec<iced_x86::Instruction>`] on load.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InlineAsmRecord {
    pub link_name: String,
    pub call_conv: InlineAsmCallConv,
    pub program_bytes: Vec<u8>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SymbolRecord {
    pub kind: SymbolKind,
    pub imported: Option<ImportedValue>,
    /// When [`SymbolKind::ExternalFunction`], the undefined symbol name for the linker.
    pub extern_link_name: Option<String>,
    /// When [`SymbolKind::InlineAsm`], the link name + calling convention + assembled bytes.
    pub inline_asm: Option<InlineAsmRecord>,
    pub tags: Vec<SymbolTag>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SymbolKind {
    Function,
    Constant,
    ImportedValue,
    ExternalFunction,
    /// Function-shaped inline-assembly body, emitted verbatim into `.text` under a
    /// caller-supplied link name. Call sites invoke it through the declared ABI just like
    /// any other function.
    InlineAsm,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NamespaceRecord {
    pub name: String,
    pub selector: NamespaceSelector,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EdgeRecord {
    pub from_symbol_index: u32,
    pub to_symbol_index: u32,
    pub kind: DependencyKind,
    pub flags: DependencyFlags,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SymbolTableData {
    pub symbols: Vec<SymbolRecord>,
    pub namespaces: Vec<NamespaceRecord>,
    pub edges: Vec<EdgeRecord>,
}

pub fn encode_symbol_table(data: &SymbolTableData, canonical_types: &[Type]) -> Vec<u8> {
    let mut bytes = Vec::new();
    bytes.extend_from_slice(&(data.symbols.len() as u32).to_le_bytes());
    for symbol in &data.symbols {
        bytes.push(symbol_kind_to_tag(symbol.kind));
        match symbol.kind {
            SymbolKind::ImportedValue => {
                let imported = symbol
                    .imported
                    .as_ref()
                    .expect("ImportedValue symbol must have imported payload");
                let ty_idx = type_index(canonical_types, imported.ty())
                    .expect("imported value type must appear in canonical type table");
                bytes.extend_from_slice(&ty_idx.to_le_bytes());

                let source_module = imported.source_module().as_bytes();
                bytes.extend_from_slice(&(source_module.len() as u32).to_le_bytes());
                bytes.extend_from_slice(source_module);

                let symbol_name = imported.symbol().as_bytes();
                bytes.extend_from_slice(&(symbol_name.len() as u32).to_le_bytes());
                bytes.extend_from_slice(symbol_name);
            }
            SymbolKind::ExternalFunction => {
                let name = symbol
                    .extern_link_name
                    .as_deref()
                    .expect("ExternalFunction symbol must set extern_link_name");
                let b = name.as_bytes();
                bytes.extend_from_slice(&(b.len() as u32).to_le_bytes());
                bytes.extend_from_slice(b);
            }
            SymbolKind::InlineAsm => {
                let record = symbol
                    .inline_asm
                    .as_ref()
                    .expect("InlineAsm symbol must set inline_asm payload");
                bytes.push(record.call_conv.as_tag());

                let name = record.link_name.as_bytes();
                bytes.extend_from_slice(&(name.len() as u32).to_le_bytes());
                bytes.extend_from_slice(name);

                bytes.extend_from_slice(&(record.program_bytes.len() as u32).to_le_bytes());
                bytes.extend_from_slice(&record.program_bytes);
            }
            SymbolKind::Function | SymbolKind::Constant => {}
        }

        // Symbol tags (key/value metadata)
        bytes.extend_from_slice(&(symbol.tags.len() as u32).to_le_bytes());
        for tag in &symbol.tags {
            let key = tag.key.as_bytes();
            bytes.extend_from_slice(&(key.len() as u32).to_le_bytes());
            bytes.extend_from_slice(key);

            let value = tag.value.as_bytes();
            bytes.extend_from_slice(&(value.len() as u32).to_le_bytes());
            bytes.extend_from_slice(value);
        }
    }

    bytes.extend_from_slice(&(data.namespaces.len() as u32).to_le_bytes());
    for namespace in &data.namespaces {
        let name = namespace.name.as_bytes();
        bytes.extend_from_slice(&(name.len() as u32).to_le_bytes());
        bytes.extend_from_slice(name);
        bytes.push(if namespace.selector.match_all { 1_u8 } else { 0_u8 });

        bytes.extend_from_slice(&(namespace.selector.required_tags.len() as u32).to_le_bytes());
        for tag in &namespace.selector.required_tags {
            let key = tag.key.as_bytes();
            bytes.extend_from_slice(&(key.len() as u32).to_le_bytes());
            bytes.extend_from_slice(key);

            let value = tag.value.as_bytes();
            bytes.extend_from_slice(&(value.len() as u32).to_le_bytes());
            bytes.extend_from_slice(value);
        }
    }

    bytes.extend_from_slice(&(data.edges.len() as u32).to_le_bytes());
    for edge in &data.edges {
        bytes.extend_from_slice(&edge.from_symbol_index.to_le_bytes());
        bytes.extend_from_slice(&edge.to_symbol_index.to_le_bytes());
        bytes.push(dependency_kind_to_tag(edge.kind));
        bytes.extend_from_slice(&edge.flags.0.to_le_bytes());
    }

    bytes
}

pub fn decode_symbol_table(
    bytes: &[u8],
    canonical_types: &[Type],
) -> Result<SymbolTableData, ReadError> {
    if bytes.len() < 4 {
        return Err(ReadError::InvalidSectionLayout);
    }

    let mut cursor = 0;
    let symbol_count = read_u32(bytes, &mut cursor)? as usize;
    let mut symbols = Vec::with_capacity(symbol_count);
    for _ in 0..symbol_count {
        let kind = tag_to_symbol_kind(read_u8(bytes, &mut cursor)?)?;
        let mut imported = None;
        let mut extern_link_name = None;
        let mut inline_asm = None;
        match kind {
            SymbolKind::ImportedValue => {
                let ty_idx = read_u16(bytes, &mut cursor)?;
                let ty = resolve_type_index(canonical_types, ty_idx)?;
                let source_module_len = read_u32(bytes, &mut cursor)? as usize;
                let source_module_bytes = read_exact(bytes, &mut cursor, source_module_len)?;
                let source_module = std::str::from_utf8(source_module_bytes)
                    .map_err(|_| ReadError::InvalidUtf8)?;
                let symbol_len = read_u32(bytes, &mut cursor)? as usize;
                let symbol_bytes = read_exact(bytes, &mut cursor, symbol_len)?;
                let symbol =
                    std::str::from_utf8(symbol_bytes).map_err(|_| ReadError::InvalidUtf8)?;

                imported = Some(ImportedValue::new(source_module, symbol, ty));
            }
            SymbolKind::ExternalFunction => {
                let name_len = read_u32(bytes, &mut cursor)? as usize;
                let name_bytes = read_exact(bytes, &mut cursor, name_len)?;
                let name =
                    std::str::from_utf8(name_bytes).map_err(|_| ReadError::InvalidUtf8)?;
                if name.is_empty() {
                    return Err(ReadError::InvalidSectionLayout);
                }
                extern_link_name = Some(name.to_string());
            }
            SymbolKind::InlineAsm => {
                let cc_tag = read_u8(bytes, &mut cursor)?;
                let call_conv = InlineAsmCallConv::from_tag(cc_tag)
                    .ok_or(ReadError::InvalidSectionLayout)?;

                let name_len = read_u32(bytes, &mut cursor)? as usize;
                let name_bytes = read_exact(bytes, &mut cursor, name_len)?;
                let link_name = std::str::from_utf8(name_bytes)
                    .map_err(|_| ReadError::InvalidUtf8)?;
                if link_name.is_empty() {
                    return Err(ReadError::InvalidSectionLayout);
                }

                let program_len = read_u32(bytes, &mut cursor)? as usize;
                let program_bytes = read_exact(bytes, &mut cursor, program_len)?.to_vec();

                inline_asm = Some(InlineAsmRecord {
                    link_name: link_name.to_string(),
                    call_conv,
                    program_bytes,
                });
            }
            SymbolKind::Function | SymbolKind::Constant => {}
        }

        let tag_count = read_u32(bytes, &mut cursor)? as usize;
        let mut tags = Vec::with_capacity(tag_count);
        for _ in 0..tag_count {
            let key_len = read_u32(bytes, &mut cursor)? as usize;
            let key_bytes = read_exact(bytes, &mut cursor, key_len)?;
            let key = std::str::from_utf8(key_bytes).map_err(|_| ReadError::InvalidUtf8)?;

            let value_len = read_u32(bytes, &mut cursor)? as usize;
            let value_bytes = read_exact(bytes, &mut cursor, value_len)?;
            let value = std::str::from_utf8(value_bytes).map_err(|_| ReadError::InvalidUtf8)?;

            tags.push(SymbolTag {
                key: key.to_string(),
                value: value.to_string(),
            });
        }

        symbols.push(SymbolRecord {
            kind,
            imported,
            extern_link_name,
            inline_asm,
            tags,
        });
    }

    let namespace_count = read_u32(bytes, &mut cursor)? as usize;
    let mut namespaces = Vec::with_capacity(namespace_count);
    for _ in 0..namespace_count {
        let name_len = read_u32(bytes, &mut cursor)? as usize;
        let name_bytes = read_exact(bytes, &mut cursor, name_len)?;
        let name = std::str::from_utf8(name_bytes).map_err(|_| ReadError::InvalidUtf8)?;

        let match_all = read_u8(bytes, &mut cursor)? != 0;
        let required_tag_count = read_u32(bytes, &mut cursor)? as usize;
        let mut required_tags = Vec::with_capacity(required_tag_count);
        for _ in 0..required_tag_count {
            let key_len = read_u32(bytes, &mut cursor)? as usize;
            let key_bytes = read_exact(bytes, &mut cursor, key_len)?;
            let key = std::str::from_utf8(key_bytes).map_err(|_| ReadError::InvalidUtf8)?;

            let value_len = read_u32(bytes, &mut cursor)? as usize;
            let value_bytes = read_exact(bytes, &mut cursor, value_len)?;
            let value = std::str::from_utf8(value_bytes).map_err(|_| ReadError::InvalidUtf8)?;

            required_tags.push(SymbolTag {
                key: key.to_string(),
                value: value.to_string(),
            });
        }

        namespaces.push(NamespaceRecord {
            name: name.to_string(),
            selector: NamespaceSelector {
                match_all,
                required_tags,
            },
        });
    }

    let edge_count = read_u32(bytes, &mut cursor)? as usize;
    let mut edges = Vec::with_capacity(edge_count);
    for _ in 0..edge_count {
        edges.push(EdgeRecord {
            from_symbol_index: read_u32(bytes, &mut cursor)?,
            to_symbol_index: read_u32(bytes, &mut cursor)?,
            kind: tag_to_dependency_kind(read_u8(bytes, &mut cursor)?)?,
            flags: DependencyFlags(read_u32(bytes, &mut cursor)?),
        });
    }

    if cursor != bytes.len() {
        return Err(ReadError::InvalidSectionLayout);
    }

    Ok(SymbolTableData {
        symbols,
        namespaces,
        edges,
    })
}

fn read_exact<'a>(bytes: &'a [u8], cursor: &mut usize, len: usize) -> Result<&'a [u8], ReadError> {
    let end = cursor
        .checked_add(len)
        .ok_or(ReadError::InvalidSectionLayout)?;
    if end > bytes.len() {
        return Err(ReadError::InvalidSectionLayout);
    }
    let out = &bytes[*cursor..end];
    *cursor = end;
    Ok(out)
}

fn read_u32(bytes: &[u8], cursor: &mut usize) -> Result<u32, ReadError> {
    let raw = read_exact(bytes, cursor, 4)?;
    Ok(u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]))
}

fn read_u8(bytes: &[u8], cursor: &mut usize) -> Result<u8, ReadError> {
    let raw = read_exact(bytes, cursor, 1)?;
    Ok(raw[0])
}

fn read_u16(bytes: &[u8], cursor: &mut usize) -> Result<u16, ReadError> {
    let raw = read_exact(bytes, cursor, 2)?;
    Ok(u16::from_le_bytes([raw[0], raw[1]]))
}

fn symbol_kind_to_tag(kind: SymbolKind) -> u8 {
    match kind {
        SymbolKind::Function => 0,
        SymbolKind::Constant => 1,
        SymbolKind::ImportedValue => 2,
        SymbolKind::ExternalFunction => 3,
        SymbolKind::InlineAsm => 4,
    }
}

fn tag_to_symbol_kind(tag: u8) -> Result<SymbolKind, ReadError> {
    match tag {
        0 => Ok(SymbolKind::Function),
        1 => Ok(SymbolKind::Constant),
        2 => Ok(SymbolKind::ImportedValue),
        3 => Ok(SymbolKind::ExternalFunction),
        4 => Ok(SymbolKind::InlineAsm),
        _ => Err(ReadError::InvalidSectionLayout),
    }
}

fn dependency_kind_to_tag(kind: DependencyKind) -> u8 {
    match kind {
        DependencyKind::Call => 0,
        DependencyKind::Type => 1,
        DependencyKind::Value => 2,
        DependencyKind::Control => 3,
    }
}

fn tag_to_dependency_kind(tag: u8) -> Result<DependencyKind, ReadError> {
    match tag {
        0 => Ok(DependencyKind::Call),
        1 => Ok(DependencyKind::Type),
        2 => Ok(DependencyKind::Value),
        3 => Ok(DependencyKind::Control),
        _ => Err(ReadError::InvalidSectionLayout),
    }
}

#[cfg(test)]
mod tests {
    use super::{
        EdgeRecord, NamespaceRecord, SymbolKind, SymbolRecord, SymbolTableData,
        decode_symbol_table, encode_symbol_table,
    };
    use orchid_ir::import::ImportedValue;
    use orchid_ir::types::Type;
    use orchid_ir::SymbolTag;
    use orchid_ir::NamespaceSelector;

    #[test]
    fn symbol_table_round_trip() {
        let types = vec![Type::I64, Type::RawPtr];
        let encoded = encode_symbol_table(
            &SymbolTableData {
            symbols: vec![
                SymbolRecord {
                    kind: SymbolKind::ImportedValue,
                    imported: Some(ImportedValue::new("std.env", "argc", Type::I64)),
                    extern_link_name: None,
                    inline_asm: None,
                    tags: vec![SymbolTag {
                        key: "namespace".to_string(),
                        value: "orchid.core".to_string(),
                    }],
                },
                SymbolRecord {
                    kind: SymbolKind::ImportedValue,
                    imported: Some(ImportedValue::new("std.env", "argv", Type::RawPtr)),
                    extern_link_name: None,
                    inline_asm: None,
                    tags: vec![SymbolTag {
                        key: "namespace".to_string(),
                        value: "orchid.core".to_string(),
                    }],
                },
            ],
            namespaces: vec![NamespaceRecord {
                name: "orchid.core".to_string(),
                selector: NamespaceSelector {
                    match_all: true,
                    required_tags: vec![SymbolTag {
                        key: "namespace".to_string(),
                        value: "orchid.core".to_string(),
                    }],
                },
            }],
            edges: vec![EdgeRecord {
                from_symbol_index: 0,
                to_symbol_index: 1,
                kind: orchid_ir::DependencyKind::Value,
                flags: orchid_ir::DependencyFlags::empty(),
            }],
            },
            &types,
        );
        let decoded = decode_symbol_table(&encoded, &types).expect("symbol table should decode");
        assert_eq!(decoded.symbols.len(), 2);
        assert!(matches!(decoded.symbols[0].kind, SymbolKind::ImportedValue));
        assert_eq!(
            decoded.symbols[0].imported.as_ref().unwrap().symbol(),
            "argc"
        );
        assert_eq!(
            decoded.symbols[1].imported.as_ref().unwrap().symbol(),
            "argv"
        );
        assert_eq!(decoded.namespaces[0].name, "orchid.core");
        assert_eq!(decoded.edges.len(), 1);
    }

    #[test]
    fn external_function_symbol_round_trips() {
        let types = vec![Type::I64];
        let data = SymbolTableData {
            symbols: vec![SymbolRecord {
                kind: SymbolKind::ExternalFunction,
                imported: None,
                extern_link_name: Some("printf".to_string()),
                inline_asm: None,
                tags: vec![],
            }],
            namespaces: vec![],
            edges: vec![],
        };
        let encoded = encode_symbol_table(&data, &types);
        let decoded = decode_symbol_table(&encoded, &types).expect("decode");
        assert_eq!(decoded.symbols.len(), 1);
        assert_eq!(
            decoded.symbols[0].extern_link_name.as_deref(),
            Some("printf")
        );
    }

    #[test]
    fn inline_asm_symbol_round_trips() {
        use super::InlineAsmRecord;
        use orchid_ir::inline_asm::InlineAsmCallConv;

        let types = vec![Type::I64];
        let data = SymbolTableData {
            symbols: vec![SymbolRecord {
                kind: SymbolKind::InlineAsm,
                imported: None,
                extern_link_name: None,
                inline_asm: Some(InlineAsmRecord {
                    link_name: "orchid_exit".to_string(),
                    call_conv: InlineAsmCallConv::SysVAmd64,
                    // A couple of bytes; opaque to the symbol table codec (the reader will
                    // later run iced to decode them; here we just check round-trip).
                    program_bytes: vec![0x48, 0xc7, 0xc0, 0x3c, 0x00, 0x00, 0x00, 0x0f, 0x05],
                }),
                tags: vec![],
            }],
            namespaces: vec![],
            edges: vec![],
        };
        let encoded = encode_symbol_table(&data, &types);
        let decoded = decode_symbol_table(&encoded, &types).expect("decode");
        assert_eq!(decoded.symbols.len(), 1);
        let record = decoded.symbols[0]
            .inline_asm
            .as_ref()
            .expect("InlineAsm record present");
        assert_eq!(record.link_name, "orchid_exit");
        assert_eq!(record.call_conv, InlineAsmCallConv::SysVAmd64);
        assert_eq!(
            record.program_bytes,
            vec![0x48, 0xc7, 0xc0, 0x3c, 0x00, 0x00, 0x00, 0x0f, 0x05]
        );
    }
}
