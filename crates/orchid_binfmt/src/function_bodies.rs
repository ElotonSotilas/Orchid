//! Function body section codec.

use crate::reader::ReadError;
use crate::type_table::{resolve_type_index, type_index};
use orchid_ir::block::{Block, BlockId};
use orchid_ir::function::Function;
use orchid_ir::graph::SymbolId;
use orchid_ir::instruction::{Instruction, Opcode, Operand};
use orchid_ir::types::Type;
use orchid_ir::value::ValueId;

pub fn encode_function_bodies(
    functions: &[(SymbolId, Function)],
    canonical_types: &[Type],
) -> Vec<u8> {
    let mut bytes = Vec::new();
    bytes.extend_from_slice(&(functions.len() as u32).to_le_bytes());

    for (function_symbol_id, function) in functions {
        bytes.extend_from_slice(&(function_symbol_id.0 as u32).to_le_bytes());
        let name = function.name().as_bytes();
        bytes.extend_from_slice(&(name.len() as u32).to_le_bytes());
        bytes.extend_from_slice(name);
        bytes.extend_from_slice(&(function.block_count() as u32).to_le_bytes());

        let mut blocks: Vec<_> = function.blocks().iter().collect();
        blocks.sort_by_key(|b| b.id().0);
        for block in blocks {
            bytes.extend_from_slice(&(block.id().0 as u32).to_le_bytes());
            bytes.extend_from_slice(&(block.instructions().len() as u32).to_le_bytes());

            for instruction in block.instructions() {
                bytes.push(opcode_to_tag(&instruction.opcode));
                let ty_idx = type_index(canonical_types, instruction.ty)
                    .expect("instruction type must appear in canonical type table");
                bytes.extend_from_slice(&ty_idx.to_le_bytes());
                let (has_result, result_id) = match instruction.result {
                    Some(value_id) => (1_u8, value_id.0 as u32),
                    None => (0_u8, 0_u32),
                };
                bytes.push(has_result);
                bytes.extend_from_slice(&result_id.to_le_bytes());
                bytes.push(instruction.mem_flags);
                bytes.push(instruction.mem_order);
                bytes.push(instruction.mem_align);
                bytes.extend_from_slice(&(instruction.operands.len() as u16).to_le_bytes());

                for operand in &instruction.operands {
                    let (kind, id) = match operand {
                        Operand::Value(value_id) => (0_u8, value_id.0 as u32),
                        Operand::Symbol(symbol_id) => (1_u8, symbol_id.0 as u32),
                        Operand::Block(block_id) => (2_u8, block_id.0 as u32),
                    };
                    bytes.push(kind);
                    bytes.extend_from_slice(&id.to_le_bytes());
                }
            }
        }
    }

    bytes
}

pub fn decode_function_bodies(
    bytes: &[u8],
    canonical_types: &[Type],
) -> Result<Vec<(SymbolId, Function)>, ReadError> {
    let mut cursor = 0;
    let function_count = read_u32(bytes, &mut cursor)? as usize;
    let mut functions = Vec::with_capacity(function_count);

    for _ in 0..function_count {
        let function_symbol_id = SymbolId(read_u32(bytes, &mut cursor)? as u64);
        let name = read_string(bytes, &mut cursor)?;
        let block_count = read_u32(bytes, &mut cursor)? as usize;

        let mut function = Function::new(name);
        for _ in 0..block_count {
            let block_id = BlockId(read_u32(bytes, &mut cursor)? as usize);
            let instruction_count = read_u32(bytes, &mut cursor)? as usize;
            let mut block = Block::new(block_id);

            for _ in 0..instruction_count {
                let opcode_tag = read_u8(bytes, &mut cursor)?;
                let opcode =
                    tag_to_opcode(opcode_tag).ok_or(ReadError::InvalidOpcode(opcode_tag))?;
                let ty_idx = read_u16(bytes, &mut cursor)?;
                let ty = resolve_type_index(canonical_types, ty_idx)?;
                let has_result = read_u8(bytes, &mut cursor)?;
                let result_id = read_u32(bytes, &mut cursor)? as usize;
                let result = match has_result {
                    0 => None,
                    1 => Some(ValueId(result_id)),
                    _ => return Err(ReadError::InvalidSectionLayout),
                };
                let mem_flags = read_u8(bytes, &mut cursor)?;
                let mem_order = read_u8(bytes, &mut cursor)?;
                let mem_align = read_u8(bytes, &mut cursor)?;
                let operand_count = read_u16(bytes, &mut cursor)? as usize;
                let mut operands = Vec::with_capacity(operand_count);
                for _ in 0..operand_count {
                    let kind = read_u8(bytes, &mut cursor)?;
                    let id = read_u32(bytes, &mut cursor)? as usize;
                    let operand = match kind {
                        0 => Operand::Value(ValueId(id)),
                        1 => Operand::Symbol(SymbolId(id as u64)),
                        2 => Operand::Block(BlockId(id)),
                        _ => return Err(ReadError::InvalidOperandKind(kind)),
                    };
                    operands.push(operand);
                }

                block.append_instruction(Instruction {
                    opcode,
                    ty,
                    result,
                    operands,
                    mem_flags,
                    mem_order,
                    mem_align,
                });
            }

            function.add_block(block);
        }
        functions.push((function_symbol_id, function));
    }

    if cursor != bytes.len() {
        return Err(ReadError::InvalidSectionLayout);
    }

    Ok(functions)
}

fn opcode_to_tag(opcode: &Opcode) -> u8 {
    match opcode {
        Opcode::Add => 1,
        Opcode::Sub => 2,
        Opcode::Mul => 3,
        Opcode::Div => 4,
        Opcode::DivU => 5,
        Opcode::Mod => 6,
        Opcode::ModU => 7,
        Opcode::Shl => 8,
        Opcode::Shr => 9,
        Opcode::ShrU => 10,
        Opcode::And => 11,
        Opcode::Or => 12,
        Opcode::Xor => 13,
        Opcode::CmpEq => 14,
        Opcode::CmpNe => 15,
        Opcode::CmpLt => 16,
        Opcode::CmpLe => 17,
        Opcode::CmpGt => 18,
        Opcode::CmpGe => 19,
        Opcode::CapFromRaw => 20,
        Opcode::RawFromCap => 21,
        Opcode::CapRestrict => 22,
        Opcode::PtrAdd => 23,
        Opcode::PtrSub => 24,
        Opcode::Load => 25,
        Opcode::Store => 26,
        Opcode::Phi => 27,
        Opcode::Br => 28,
        Opcode::CondBr => 29,
        Opcode::Ret => 30,
        Opcode::Call => 31,
        Opcode::Cast => 32,
        Opcode::Select => 33,
        Opcode::AtomicAdd => 34,
        Opcode::AtomicSub => 35,
        Opcode::CmpXchg => 36,
        Opcode::VLoad => 37,
        Opcode::VStore => 38,
        Opcode::VAdd => 39,
        Opcode::VSub => 40,
        Opcode::VMul => 41,
        Opcode::VBroadcast => 42,
    }
}

fn tag_to_opcode(tag: u8) -> Option<Opcode> {
    match tag {
        1 => Some(Opcode::Add),
        2 => Some(Opcode::Sub),
        3 => Some(Opcode::Mul),
        4 => Some(Opcode::Div),
        5 => Some(Opcode::DivU),
        6 => Some(Opcode::Mod),
        7 => Some(Opcode::ModU),
        8 => Some(Opcode::Shl),
        9 => Some(Opcode::Shr),
        10 => Some(Opcode::ShrU),
        11 => Some(Opcode::And),
        12 => Some(Opcode::Or),
        13 => Some(Opcode::Xor),
        14 => Some(Opcode::CmpEq),
        15 => Some(Opcode::CmpNe),
        16 => Some(Opcode::CmpLt),
        17 => Some(Opcode::CmpLe),
        18 => Some(Opcode::CmpGt),
        19 => Some(Opcode::CmpGe),
        20 => Some(Opcode::CapFromRaw),
        21 => Some(Opcode::RawFromCap),
        22 => Some(Opcode::CapRestrict),
        23 => Some(Opcode::PtrAdd),
        24 => Some(Opcode::PtrSub),
        25 => Some(Opcode::Load),
        26 => Some(Opcode::Store),
        27 => Some(Opcode::Phi),
        28 => Some(Opcode::Br),
        29 => Some(Opcode::CondBr),
        30 => Some(Opcode::Ret),
        31 => Some(Opcode::Call),
        32 => Some(Opcode::Cast),
        33 => Some(Opcode::Select),
        34 => Some(Opcode::AtomicAdd),
        35 => Some(Opcode::AtomicSub),
        36 => Some(Opcode::CmpXchg),
        37 => Some(Opcode::VLoad),
        38 => Some(Opcode::VStore),
        39 => Some(Opcode::VAdd),
        40 => Some(Opcode::VSub),
        41 => Some(Opcode::VMul),
        42 => Some(Opcode::VBroadcast),
        _ => None,
    }
}

fn read_u8(bytes: &[u8], cursor: &mut usize) -> Result<u8, ReadError> {
    if *cursor >= bytes.len() {
        return Err(ReadError::InvalidSectionLayout);
    }
    let value = bytes[*cursor];
    *cursor += 1;
    Ok(value)
}

fn read_u16(bytes: &[u8], cursor: &mut usize) -> Result<u16, ReadError> {
    if *cursor + 2 > bytes.len() {
        return Err(ReadError::InvalidSectionLayout);
    }
    let value = u16::from_le_bytes([bytes[*cursor], bytes[*cursor + 1]]);
    *cursor += 2;
    Ok(value)
}

fn read_u32(bytes: &[u8], cursor: &mut usize) -> Result<u32, ReadError> {
    if *cursor + 4 > bytes.len() {
        return Err(ReadError::InvalidSectionLayout);
    }
    let value = u32::from_le_bytes([
        bytes[*cursor],
        bytes[*cursor + 1],
        bytes[*cursor + 2],
        bytes[*cursor + 3],
    ]);
    *cursor += 4;
    Ok(value)
}

fn read_string(bytes: &[u8], cursor: &mut usize) -> Result<String, ReadError> {
    let len = read_u32(bytes, cursor)? as usize;
    if *cursor + len > bytes.len() {
        return Err(ReadError::InvalidSectionLayout);
    }
    let value =
        std::str::from_utf8(&bytes[*cursor..*cursor + len]).map_err(|_| ReadError::InvalidUtf8)?;
    *cursor += len;
    Ok(value.to_string())
}

#[cfg(test)]
mod tests {
    use super::{decode_function_bodies, encode_function_bodies};
    use crate::reader::ReadError;
    use orchid_ir::builder::IrBuilder;
    use orchid_ir::instruction::{Instruction, Opcode, Operand};
    use orchid_ir::types::Type;
    use orchid_ir::value::ValueId;

    #[test]
    fn function_bodies_round_trip() {
        let mut builder = IrBuilder::new("m");
        let function = builder.add_function("entry");
        let block = builder.append_block(function).expect("block");
        let const_id = builder.add_i64_constant(11);
        builder
            .append_instruction(
                function,
                block,
                Instruction {
                    opcode: Opcode::Add,
                    ty: Type::I64,
                    result: Some(ValueId(2)),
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
        let functions: Vec<_> = graph
            .symbols()
            .iter()
            .filter_map(|symbol| match symbol.data() {
                orchid_ir::SymbolData::Function(function) => Some((symbol.id(), function.clone())),
                _ => None,
            })
            .collect();
        let types = vec![Type::I64, Type::Void];
        let encoded = encode_function_bodies(&functions, &types);
        let decoded =
            decode_function_bodies(&encoded, &types).expect("function bodies should decode");
        assert_eq!(decoded.len(), 1);
        assert_eq!(decoded[0].1.name(), "entry");
        assert_eq!(decoded[0].1.blocks().len(), 1);
        assert_eq!(decoded[0].1.blocks()[0].instructions().len(), 2);
    }

    #[test]
    fn decode_rejects_type_index_out_of_range() {
        let mut builder = IrBuilder::new("m");
        let function = builder.add_function("entry");
        let block = builder.append_block(function).expect("block");
        let const_id = builder.add_i64_constant(11);
        builder
            .append_instruction(
                function,
                block,
                Instruction {
                    opcode: Opcode::Add,
                    ty: Type::I64,
                    result: Some(ValueId(2)),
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
        let functions: Vec<_> = graph
            .symbols()
            .iter()
            .filter_map(|symbol| match symbol.data() {
                orchid_ir::SymbolData::Function(function) => Some((symbol.id(), function.clone())),
                _ => None,
            })
            .collect();
        let types = vec![Type::I64, Type::Void];
        let encoded = encode_function_bodies(&functions, &types);
        let err = decode_function_bodies(&encoded, &[Type::I64]).expect_err("missing void entry");
        assert!(matches!(err, ReadError::InvalidTypeIndex(1)));
    }
}
