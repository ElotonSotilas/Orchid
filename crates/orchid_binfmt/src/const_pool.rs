//! Constant pool section codec.

use crate::reader::ReadError;
use crate::type_table::{resolve_type_index, type_index};
use orchid_ir::constant::{Constant, ConstantValue};
use orchid_ir::graph::SymbolId;
use orchid_ir::types::Type;

/// Encode constants as (symbol_id -> payload) records.
/// `canonical_types` must be the same table used for `encode_type_table`.
pub fn encode_const_pool(constants: &[(SymbolId, Constant)], canonical_types: &[Type]) -> Vec<u8> {
    let mut bytes = Vec::new();
    bytes.extend_from_slice(&(constants.len() as u32).to_le_bytes());

    for (symbol_id, constant) in constants {
        bytes.extend_from_slice(&(symbol_id.0 as u32).to_le_bytes());
        let ty_idx = type_index(canonical_types, constant.ty())
            .expect("constant type must appear in canonical type table");
        match constant.value() {
            ConstantValue::I32(value) => {
                bytes.push(2); // const_tag
                bytes.extend_from_slice(&ty_idx.to_le_bytes());
                bytes.extend_from_slice(&0_u16.to_le_bytes()); // reserved
                bytes.extend_from_slice(&4_u32.to_le_bytes());
                bytes.extend_from_slice(&value.to_le_bytes());
            }
            ConstantValue::I64(value) => {
                bytes.push(1); // const_tag
                bytes.extend_from_slice(&ty_idx.to_le_bytes());
                bytes.extend_from_slice(&0_u16.to_le_bytes()); // reserved
                bytes.extend_from_slice(&8_u32.to_le_bytes());
                bytes.extend_from_slice(&value.to_le_bytes());
            }
            ConstantValue::F32(bits) => {
                bytes.push(3); // const_tag
                bytes.extend_from_slice(&ty_idx.to_le_bytes());
                bytes.extend_from_slice(&0_u16.to_le_bytes()); // reserved
                bytes.extend_from_slice(&4_u32.to_le_bytes());
                bytes.extend_from_slice(&bits.to_le_bytes());
            }
            ConstantValue::F64(bits) => {
                bytes.push(4); // const_tag
                bytes.extend_from_slice(&ty_idx.to_le_bytes());
                bytes.extend_from_slice(&0_u16.to_le_bytes()); // reserved
                bytes.extend_from_slice(&8_u32.to_le_bytes());
                bytes.extend_from_slice(&bits.to_le_bytes());
            }
            ConstantValue::Bytes(payload) => {
                bytes.push(5); // const_tag: raw_ptr / cap_ptr blob
                bytes.extend_from_slice(&ty_idx.to_le_bytes());
                bytes.extend_from_slice(&0_u16.to_le_bytes()); // reserved
                let len = payload.len() as u32;
                bytes.extend_from_slice(&len.to_le_bytes());
                bytes.extend_from_slice(payload);
            }
        }
    }

    bytes
}

pub fn decode_const_pool(
    bytes: &[u8],
    canonical_types: &[Type],
) -> Result<Vec<(SymbolId, Constant)>, ReadError> {
    if bytes.len() < 4 {
        return Err(ReadError::InvalidSectionLayout);
    }

    let count = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) as usize;
    let mut cursor = 4;
    let mut constants = Vec::with_capacity(count);
    for _ in 0..count {
        if cursor + 13 > bytes.len() {
            return Err(ReadError::InvalidSectionLayout);
        }
        let symbol_id = SymbolId(u32::from_le_bytes([
            bytes[cursor],
            bytes[cursor + 1],
            bytes[cursor + 2],
            bytes[cursor + 3],
        ]) as u64);
        let const_tag = bytes[cursor + 4];
        let type_idx = u16::from_le_bytes([bytes[cursor + 5], bytes[cursor + 6]]);
        let payload_len = u32::from_le_bytes([
            bytes[cursor + 9],
            bytes[cursor + 10],
            bytes[cursor + 11],
            bytes[cursor + 12],
        ]) as usize;
        cursor += 13;
        if cursor + payload_len > bytes.len() {
            return Err(ReadError::InvalidSectionLayout);
        }

        let ty = resolve_type_index(canonical_types, type_idx)?;
        let payload = &bytes[cursor..cursor + payload_len];
        let constant = decode_constant(symbol_id, const_tag, ty, payload)?;
        constants.push(constant);
        cursor += payload_len;
    }

    if cursor != bytes.len() {
        return Err(ReadError::InvalidSectionLayout);
    }

    Ok(constants)
}

fn decode_constant(
    symbol_id: SymbolId,
    const_tag: u8,
    ty: Type,
    payload: &[u8],
) -> Result<(SymbolId, Constant), ReadError> {
    match const_tag {
        2 => {
            if payload.len() != 4 || ty != Type::I32 {
                return Err(ReadError::InvalidSectionLayout);
            }
            let value = i32::from_le_bytes([payload[0], payload[1], payload[2], payload[3]]);
            Ok((symbol_id, Constant::i32(value)))
        }
        1 => {
            if payload.len() != 8 {
                return Err(ReadError::InvalidSectionLayout);
            }
            if ty != Type::I64 {
                return Err(ReadError::InvalidSectionLayout);
            }
            let value = i64::from_le_bytes([
                payload[0], payload[1], payload[2], payload[3], payload[4], payload[5], payload[6],
                payload[7],
            ]);
            Ok((symbol_id, Constant::i64(value)))
        }
        3 => {
            if payload.len() != 4 || ty != Type::F32 {
                return Err(ReadError::InvalidSectionLayout);
            }
            let bits = u32::from_le_bytes([payload[0], payload[1], payload[2], payload[3]]);
            Ok((symbol_id, Constant::f32(f32::from_bits(bits))))
        }
        4 => {
            if payload.len() != 8 || ty != Type::F64 {
                return Err(ReadError::InvalidSectionLayout);
            }
            let bits = u64::from_le_bytes([
                payload[0], payload[1], payload[2], payload[3], payload[4], payload[5], payload[6],
                payload[7],
            ]);
            Ok((symbol_id, Constant::f64(f64::from_bits(bits))))
        }
        5 => {
            if !matches!(ty, Type::RawPtr | Type::CapPtr) {
                return Err(ReadError::InvalidSectionLayout);
            }
            let c = Constant::ptr_bytes(ty, payload.to_vec()).map_err(|_| ReadError::InvalidSectionLayout)?;
            Ok((symbol_id, c))
        }
        _ => Err(ReadError::InvalidConstTag(const_tag)),
    }
}

#[cfg(test)]
mod tests {
    use super::{decode_const_pool, encode_const_pool};
    use orchid_ir::constant::Constant;
    use orchid_ir::graph::SymbolId;
    use orchid_ir::types::Type;

    #[test]
    fn const_pool_round_trip() {
        let types = vec![Type::I32, Type::I64, Type::F32, Type::F64];
        let bytes = encode_const_pool(
            &[
                (SymbolId(0), Constant::i32(11)),
                (SymbolId(1), Constant::i64(99)),
                (SymbolId(2), Constant::f32(1.5)),
                (SymbolId(3), Constant::f64(-2.25)),
            ],
            &types,
        );
        let constants = decode_const_pool(&bytes, &types).expect("const pool should decode");
        assert_eq!(constants.len(), 4);
        assert_eq!(constants[0].0.0, 0);
    }
}
