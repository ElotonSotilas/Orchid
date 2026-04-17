//! Object container formats produced by backends.

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ObjectFormat {
    Elf,
    Coff,
    MachO,
}

#[cfg(test)]
mod tests {
    use super::ObjectFormat;

    #[test]
    fn multiple_formats_are_available() {
        let all = [ObjectFormat::Elf, ObjectFormat::Coff, ObjectFormat::MachO];
        assert_eq!(all.len(), 3);
    }
}
