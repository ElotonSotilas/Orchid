//! Type table section codec (format v2+).
//!
//! Each entry is a small record so we can encode structured types (e.g. vectors)
//! without exploding the scalar tag space. Instruction / const / import payloads
//! refer to types by **index** into this table (`u16`), not by embedding a 1-byte tag.

use crate::reader::ReadError;
use orchid_ir::types::{Type, VectorDesc, VectorElem};

const TAG_I32: u8 = 1;
const TAG_I64: u8 = 2;
const TAG_F32: u8 = 3;
const TAG_F64: u8 = 4;
const TAG_RAW_PTR: u8 = 5;
const TAG_CAP_PTR: u8 = 6;
const TAG_VOID: u8 = 7;
const TAG_NEVER: u8 = 8;
/// `vector { elem: scalar, lanes: u8 }` — followed by elem tag (1..=4) and lane count.
const TAG_VECTOR: u8 = 9;

pub fn encode_type_table(types: &[Type]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(4 + 3 * types.len());
    bytes.extend_from_slice(&(types.len() as u32).to_le_bytes());
    for ty in types {
        encode_one_type(&mut bytes, *ty);
    }
    bytes
}

fn encode_one_type(bytes: &mut Vec<u8>, ty: Type) {
    match ty {
        Type::I32 => bytes.push(TAG_I32),
        Type::I64 => bytes.push(TAG_I64),
        Type::F32 => bytes.push(TAG_F32),
        Type::F64 => bytes.push(TAG_F64),
        Type::RawPtr => bytes.push(TAG_RAW_PTR),
        Type::CapPtr => bytes.push(TAG_CAP_PTR),
        Type::Void => bytes.push(TAG_VOID),
        Type::Never => bytes.push(TAG_NEVER),
        Type::Vector(desc) => {
            bytes.push(TAG_VECTOR);
            bytes.push(vector_elem_tag(desc.elem));
            bytes.push(desc.lanes);
        }
    }
}

fn vector_elem_tag(elem: VectorElem) -> u8 {
    match elem {
        VectorElem::I32 => TAG_I32,
        VectorElem::I64 => TAG_I64,
        VectorElem::F32 => TAG_F32,
        VectorElem::F64 => TAG_F64,
    }
}

fn decode_one_type(bytes: &[u8], cursor: &mut usize) -> Result<Type, ReadError> {
    let tag = read_u8(bytes, cursor)?;
    match tag {
        TAG_I32 => Ok(Type::I32),
        TAG_I64 => Ok(Type::I64),
        TAG_F32 => Ok(Type::F32),
        TAG_F64 => Ok(Type::F64),
        TAG_RAW_PTR => Ok(Type::RawPtr),
        TAG_CAP_PTR => Ok(Type::CapPtr),
        TAG_VOID => Ok(Type::Void),
        TAG_NEVER => Ok(Type::Never),
        TAG_VECTOR => {
            let elem_tag = read_u8(bytes, cursor)?;
            let lanes = read_u8(bytes, cursor)?;
            let elem = match elem_tag {
                TAG_I32 => VectorElem::I32,
                TAG_I64 => VectorElem::I64,
                TAG_F32 => VectorElem::F32,
                TAG_F64 => VectorElem::F64,
                _ => return Err(ReadError::InvalidTypeTag(elem_tag)),
            };
            let Some(desc) = VectorDesc::new(elem, lanes) else {
                return Err(ReadError::InvalidTypeTag(tag));
            };
            Ok(Type::Vector(desc))
        }
        _ => Err(ReadError::InvalidTypeTag(tag)),
    }
}

pub fn decode_type_table(bytes: &[u8]) -> Result<Vec<Type>, ReadError> {
    if bytes.len() < 4 {
        return Err(ReadError::InvalidSectionLayout);
    }

    let count = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) as usize;
    let mut cursor = 4;
    let mut types = Vec::with_capacity(count);
    for _ in 0..count {
        types.push(decode_one_type(bytes, &mut cursor)?);
    }

    if cursor != bytes.len() {
        return Err(ReadError::InvalidSectionLayout);
    }

    Ok(types)
}

/// Index of `ty` in a canonical type table (first match).
pub fn type_index(canonical: &[Type], ty: Type) -> Option<u16> {
    canonical
        .iter()
        .position(|t| *t == ty)
        .and_then(|i| u16::try_from(i).ok())
}

pub fn resolve_type_index(canonical: &[Type], index: u16) -> Result<Type, ReadError> {
    canonical
        .get(usize::from(index))
        .copied()
        .ok_or(ReadError::InvalidTypeIndex(index))
}

fn read_u8(bytes: &[u8], cursor: &mut usize) -> Result<u8, ReadError> {
    if *cursor >= bytes.len() {
        return Err(ReadError::InvalidSectionLayout);
    }
    let b = bytes[*cursor];
    *cursor += 1;
    Ok(b)
}

#[cfg(test)]
mod tests {
    use super::{decode_type_table, encode_type_table, type_index};
    use orchid_ir::types::{Type, VectorDesc, VectorElem};

    #[test]
    fn type_table_round_trip_scalars() {
        let encoded = encode_type_table(&[Type::I64, Type::Void, Type::Never, Type::RawPtr]);
        let decoded = decode_type_table(&encoded).expect("type table should decode");
        assert_eq!(
            decoded,
            vec![Type::I64, Type::Void, Type::Never, Type::RawPtr]
        );
    }

    #[test]
    fn type_table_round_trip_vector() {
        let v = Type::Vector(
            VectorDesc::new(VectorElem::F32, 4).expect("f32x4"),
        );
        let encoded = encode_type_table(&[Type::I64, v]);
        let decoded = decode_type_table(&encoded).expect("decode");
        assert_eq!(decoded, vec![Type::I64, v]);
        assert_eq!(type_index(&decoded, v), Some(1));
    }
}
