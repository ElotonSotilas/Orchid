//! Canonical IR type definitions.

/// Scalar element kind for SIMD / packed vector types (Track B).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum VectorElem {
    I32,
    I64,
    F32,
    F64,
}

/// `lanes`-wide vector of scalars `elem` (power-of-two lane count, 2..=128).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct VectorDesc {
    pub elem: VectorElem,
    pub lanes: u8,
}

impl VectorDesc {
    /// Returns `None` if `lanes` is not a supported vector width.
    pub fn new(elem: VectorElem, lanes: u8) -> Option<Self> {
        if lanes < 2 || lanes > 128 || !lanes.is_power_of_two() {
            return None;
        }
        Some(Self { elem, lanes })
    }

    /// Scalar `Type` of each lane (`i32`, `i64`, `f32`, `f64`).
    pub fn lane_type(self) -> Type {
        match self.elem {
            VectorElem::I32 => Type::I32,
            VectorElem::I64 => Type::I64,
            VectorElem::F32 => Type::F32,
            VectorElem::F64 => Type::F64,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Type {
    I32,
    I64,
    F32,
    F64,
    RawPtr,
    CapPtr,
    Void,
    Never,
    /// SIMD / packed vector: `elem` repeated `lanes` times in one value.
    Vector(VectorDesc),
}

#[cfg(test)]
mod tests {
    use super::{Type, VectorDesc, VectorElem};

    #[test]
    fn type_is_copy() {
        let ty = Type::I64;
        let copy = ty;
        assert_eq!(ty, copy);
    }

    #[test]
    fn never_type_is_available() {
        assert!(matches!(Type::Never, Type::Never));
    }

    #[test]
    fn vector_desc_rejects_invalid_lane_count() {
        assert!(VectorDesc::new(VectorElem::F32, 0).is_none());
        assert!(VectorDesc::new(VectorElem::F32, 3).is_none());
        let v = VectorDesc::new(VectorElem::F32, 4).expect("f32x4");
        assert_eq!(v.lane_type(), Type::F32);
    }
}
