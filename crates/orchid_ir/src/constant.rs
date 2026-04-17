//! Constant pool objects for IR modules.

use crate::types::Type;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ConstantValue {
    I32(i32),
    I64(i64),
    /// Raw IEEE-754 bit pattern for `f32`.
    F32(u32),
    /// Raw IEEE-754 bit pattern for `f64`.
    F64(u64),
    /// Immutable bytes in the link image; legal only when [`Constant::ty`] is [`Type::RawPtr`]
    /// or [`Type::CapPtr`]. The object emitter places these in `.rodata` and defines a stable
    /// linker symbol per constant [`SymbolId`](crate::graph::SymbolId).
    Bytes(Vec<u8>),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Constant {
    ty: Type,
    value: ConstantValue,
}

impl Constant {
    pub fn i32(value: i32) -> Self {
        Self {
            ty: Type::I32,
            value: ConstantValue::I32(value),
        }
    }

    pub fn i64(value: i64) -> Self {
        Self {
            ty: Type::I64,
            value: ConstantValue::I64(value),
        }
    }

    pub fn f32(value: f32) -> Self {
        Self {
            ty: Type::F32,
            value: ConstantValue::F32(value.to_bits()),
        }
    }

    pub fn f64(value: f64) -> Self {
        Self {
            ty: Type::F64,
            value: ConstantValue::F64(value.to_bits()),
        }
    }

    /// UTF-8 text stored as bytes with a trailing NUL; [`Type::RawPtr`] (C string / `puts`).
    pub fn c_string_utf8(s: &str) -> Self {
        let mut v = s.as_bytes().to_vec();
        v.push(0);
        Self {
            ty: Type::RawPtr,
            value: ConstantValue::Bytes(v),
        }
    }

    /// Raw byte payload for a pointer-typed constant (no implicit NUL).
    pub fn ptr_bytes(ty: Type, bytes: Vec<u8>) -> Result<Self, &'static str> {
        if !matches!(ty, Type::RawPtr | Type::CapPtr) {
            return Err("ptr_bytes requires RawPtr or CapPtr type");
        }
        Ok(Self {
            ty,
            value: ConstantValue::Bytes(bytes),
        })
    }

    pub fn ty(&self) -> Type {
        self.ty
    }

    pub fn value(&self) -> &ConstantValue {
        &self.value
    }
}

#[cfg(test)]
mod tests {
    use super::{Constant, ConstantValue};
    use crate::types::Type;

    #[test]
    fn i32_constant_has_i32_type() {
        let constant = Constant::i32(7);
        assert_eq!(constant.ty(), Type::I32);
        assert!(matches!(constant.value(), ConstantValue::I32(7)));
    }

    #[test]
    fn i64_constant_has_i64_type() {
        let constant = Constant::i64(42);
        assert_eq!(constant.ty(), Type::I64);
        assert!(matches!(constant.value(), ConstantValue::I64(42)));
    }

    #[test]
    fn f32_constant_stores_ieee_bits() {
        let constant = Constant::f32(1.5);
        assert_eq!(constant.ty(), Type::F32);
        assert!(matches!(
            constant.value(),
            ConstantValue::F32(bits) if *bits == 1.5f32.to_bits()
        ));
    }

    #[test]
    fn f64_constant_stores_ieee_bits() {
        let constant = Constant::f64(2.5);
        assert_eq!(constant.ty(), Type::F64);
        assert!(matches!(
            constant.value(),
            ConstantValue::F64(bits) if *bits == 2.5f64.to_bits()
        ));
    }
}
