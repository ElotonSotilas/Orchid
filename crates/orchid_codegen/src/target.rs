//! Target architecture declarations.

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TargetIsa {
    X86_64SysVElf,
    Aarch64Elf,
}

#[cfg(test)]
mod tests {
    use super::TargetIsa;

    #[test]
    fn x86_64_target_exists() {
        assert!(matches!(TargetIsa::X86_64SysVElf, TargetIsa::X86_64SysVElf));
    }
}
