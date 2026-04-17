//! On-disk header and version declarations.

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FileHeader {
    pub magic: [u8; 8],
    pub version: u16,
    pub header_size: u16,
    pub endianness: u8,
    pub pointer_width: u8,
    pub section_count: u16,
    pub reserved: u16,
    pub section_directory_offset: u32,
    pub flags: u32,
    pub header_checksum: u32,
}

impl FileHeader {
    pub const MAGIC: [u8; 8] = *b"ORCHIR\0\0";
    pub const CURRENT_VERSION: u16 = 1;
    pub const LITTLE_ENDIAN: u8 = 1;
    pub const PTR_WIDTH_64: u8 = 8;
    pub const BYTE_LEN: usize = 32;

    pub fn new(section_count: u16, section_directory_offset: u32) -> Self {
        Self {
            magic: Self::MAGIC,
            version: Self::CURRENT_VERSION,
            header_size: Self::BYTE_LEN as u16,
            endianness: Self::LITTLE_ENDIAN,
            pointer_width: Self::PTR_WIDTH_64,
            section_count,
            reserved: 0,
            section_directory_offset,
            flags: 0,
            header_checksum: 0,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::FileHeader;

    #[test]
    fn current_version_is_non_zero() {
        assert!(FileHeader::CURRENT_VERSION > 0);
    }

    #[test]
    fn header_size_is_stable() {
        assert_eq!(FileHeader::BYTE_LEN, 32);
    }
}
