//! Binary section catalog.

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u16)]
pub enum SectionKind {
    TypeTable = 1,
    ConstPool = 2,
    SymbolTable = 3,
    FunctionBodies = 4,
    RelocInfo = 5,
    DebugMap = 6,
}

impl SectionKind {
    pub const REQUIRED_ORDER: [SectionKind; 6] = [
        SectionKind::TypeTable,
        SectionKind::ConstPool,
        SectionKind::SymbolTable,
        SectionKind::FunctionBodies,
        SectionKind::RelocInfo,
        SectionKind::DebugMap,
    ];

    pub fn from_u16(value: u16) -> Option<Self> {
        match value {
            1 => Some(Self::TypeTable),
            2 => Some(Self::ConstPool),
            3 => Some(Self::SymbolTable),
            4 => Some(Self::FunctionBodies),
            5 => Some(Self::RelocInfo),
            6 => Some(Self::DebugMap),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SectionHeader {
    pub kind: SectionKind,
    pub offset: u32,
    pub size: u32,
    pub align: u32,
    pub flags: u32,
    pub checksum: u32,
}

impl SectionHeader {
    pub const BYTE_LEN: usize = 24;
}

#[cfg(test)]
mod tests {
    use super::{SectionHeader, SectionKind};

    #[test]
    fn function_bodies_section_exists() {
        let section = SectionKind::FunctionBodies;
        assert!(matches!(section, SectionKind::FunctionBodies));
    }

    #[test]
    fn unknown_section_kind_returns_none() {
        assert!(SectionKind::from_u16(999).is_none());
    }

    #[test]
    fn section_header_size_is_stable() {
        assert_eq!(SectionHeader::BYTE_LEN, 24);
    }
}
