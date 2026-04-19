//! Inline assembly symbols.
//!
//! An [`InlineAsm`] symbol is a function-shaped escape hatch: a unit of machine code
//! assembled from [`iced_x86::Instruction`] values, emitted into `.text` under a
//! caller-chosen linker name, and invoked through the ordinary [`crate::instruction::Opcode::Call`]
//! instruction. Inputs and outputs travel through the declared [`InlineAsmCallConv`] — there is
//! no separate GCC-style operand binding; arguments are passed and return values returned per
//! the selected ABI just like any other function.
//!
//! Unlike a raw-bytes blob, the payload is built from typed iced instructions, so construction
//! is safe: iced validates the instruction shape, and the assembler only produces legal x86-64
//! encodings. The caller is still responsible for respecting the ABI they claim to implement
//! (preserve callee-saved registers, return via `ret`, etc.); that contract is not checked by
//! the compiler.
//!
//! Example:
//!
//! ```no_run
//! use iced_x86::code_asm::*;
//! use orchid_ir::{InlineAsm, InlineAsmCallConv, SymbolGraph};
//!
//! let mut a = CodeAssembler::new(64).unwrap();
//! a.mov(rax, 60u64).unwrap(); // __NR_exit
//! a.xor(edi, edi).unwrap();
//! a.syscall().unwrap();
//!
//! let asm = InlineAsm::new("orchid_exit", InlineAsmCallConv::SysVAmd64, a.take_instructions());
//! let mut graph = SymbolGraph::new();
//! let _ = graph.add_inline_asm_symbol(asm);
//! ```

use iced_x86::{BlockEncoder, BlockEncoderOptions, Decoder, DecoderOptions, Instruction, InstructionBlock};

/// Calling convention advertised by an [`InlineAsm`] symbol.
///
/// Call sites resolving to this symbol lower their argument marshalling using this ABI. Codegen
/// rejects the IR if a call's emission context uses a different native call convention (for
/// example, calling a `Win64` inline-asm symbol from x86-64 System V lowering).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum InlineAsmCallConv {
    /// System V AMD64 ABI (Linux/macOS/BSD on x86-64).
    SysVAmd64,
    /// Microsoft x64 ABI (Windows on x86-64).
    Win64,
    /// AArch64 Procedure Call Standard (AAPCS64).
    Aapcs64,
}

impl InlineAsmCallConv {
    /// Stable tag for binary-IR encoding. Values are frozen and must not be reused.
    pub const fn as_tag(self) -> u8 {
        match self {
            InlineAsmCallConv::SysVAmd64 => 0,
            InlineAsmCallConv::Win64 => 1,
            InlineAsmCallConv::Aapcs64 => 2,
        }
    }

    pub fn from_tag(tag: u8) -> Option<Self> {
        match tag {
            0 => Some(InlineAsmCallConv::SysVAmd64),
            1 => Some(InlineAsmCallConv::Win64),
            2 => Some(InlineAsmCallConv::Aapcs64),
            _ => None,
        }
    }
}

/// Errors that can arise while assembling an [`InlineAsm`] body to bytes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum InlineAsmError {
    /// iced rejected the instruction block during encoding.
    EncodeFailed(String),
    /// The recovered byte stream could not be re-decoded back to instructions.
    DecodeFailed(String),
}

impl std::fmt::Display for InlineAsmError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            InlineAsmError::EncodeFailed(msg) => write!(f, "inline-asm encode failed: {msg}"),
            InlineAsmError::DecodeFailed(msg) => write!(f, "inline-asm decode failed: {msg}"),
        }
    }
}

impl std::error::Error for InlineAsmError {}

/// Function-shaped inline-assembly symbol.
///
/// The [`program`](Self::program) is a typed iced-x86 instruction list that codegen
/// assembles to bytes and emits into `.text` under [`link_name`](Self::link_name).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InlineAsm {
    link_name: String,
    call_conv: InlineAsmCallConv,
    program: Vec<Instruction>,
}

impl InlineAsm {
    /// Build an inline-asm symbol payload.
    ///
    /// Construction is safe: the caller supplies typed iced-x86 [`Instruction`]s and the
    /// assembler rejects malformed encodings at emission time. The caller remains responsible
    /// for the ABI contract they advertise through `call_conv` (preserve callee-saved registers,
    /// terminate with `ret`, return the result in the ABI-specified register, …).
    pub fn new(
        link_name: impl Into<String>,
        call_conv: InlineAsmCallConv,
        program: Vec<Instruction>,
    ) -> Self {
        Self {
            link_name: link_name.into(),
            call_conv,
            program,
        }
    }

    pub fn link_name(&self) -> &str {
        &self.link_name
    }

    pub fn call_conv(&self) -> InlineAsmCallConv {
        self.call_conv
    }

    pub fn program(&self) -> &[Instruction] {
        &self.program
    }

    /// Assemble the [`program`](Self::program) to a position-independent byte sequence
    /// starting at RIP 0.
    ///
    /// Branches internal to the block are resolved by iced's [`BlockEncoder`]. External symbol
    /// references are not supported yet in this escape hatch; callers that need them should
    /// split the logic across multiple inline-asm symbols and rely on the linker.
    pub fn assemble_bytes(&self) -> Result<Vec<u8>, InlineAsmError> {
        let block = InstructionBlock::new(&self.program, 0);
        let encoded = BlockEncoder::encode(64, block, BlockEncoderOptions::NONE)
            .map_err(|e| InlineAsmError::EncodeFailed(e.to_string()))?;
        Ok(encoded.code_buffer)
    }

    /// Reverse of [`assemble_bytes`](Self::assemble_bytes): decode a stored byte stream back
    /// into typed instructions using iced's 64-bit decoder.
    pub fn decode_program(bytes: &[u8]) -> Result<Vec<Instruction>, InlineAsmError> {
        let mut decoder = Decoder::with_ip(64, bytes, 0, DecoderOptions::NONE);
        let mut out = Vec::new();
        while decoder.can_decode() {
            let instr = decoder.decode();
            if instr.is_invalid() {
                return Err(InlineAsmError::DecodeFailed(format!(
                    "invalid instruction at rip=0x{:x}",
                    instr.ip()
                )));
            }
            out.push(instr);
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use iced_x86::code_asm::{CodeAssembler, edi, rax};

    fn make_exit_program() -> Vec<Instruction> {
        let mut a = CodeAssembler::new(64).expect("assembler");
        a.mov(rax, 60u64).expect("mov rax, 60");
        a.xor(edi, edi).expect("xor edi, edi");
        a.syscall().expect("syscall");
        a.take_instructions()
    }

    #[test]
    fn call_conv_tags_round_trip() {
        for cc in [
            InlineAsmCallConv::SysVAmd64,
            InlineAsmCallConv::Win64,
            InlineAsmCallConv::Aapcs64,
        ] {
            assert_eq!(InlineAsmCallConv::from_tag(cc.as_tag()), Some(cc));
        }
        assert!(InlineAsmCallConv::from_tag(255).is_none());
    }

    #[test]
    fn accessors_round_trip() {
        let program = make_exit_program();
        let asm = InlineAsm::new("exit_now", InlineAsmCallConv::SysVAmd64, program.clone());
        assert_eq!(asm.link_name(), "exit_now");
        assert_eq!(asm.call_conv(), InlineAsmCallConv::SysVAmd64);
        assert_eq!(asm.program(), program.as_slice());
    }

    #[test]
    fn assemble_and_decode_round_trip_bytes() {
        let asm = InlineAsm::new("exit_now", InlineAsmCallConv::SysVAmd64, make_exit_program());
        let bytes = asm.assemble_bytes().expect("encode");
        assert!(!bytes.is_empty());
        let decoded = InlineAsm::decode_program(&bytes).expect("decode");
        // Re-encode the decoded program and compare bytes; iced may normalize instruction
        // variants, so we compare by encoded output rather than by Instruction struct equality.
        let reencoded = InlineAsm::new("x", InlineAsmCallConv::SysVAmd64, decoded)
            .assemble_bytes()
            .expect("reencode");
        assert_eq!(bytes, reencoded);
    }

    #[test]
    fn decode_rejects_garbage() {
        let result = InlineAsm::decode_program(&[0x06, 0x07, 0x0f, 0x04]);
        assert!(matches!(result, Err(InlineAsmError::DecodeFailed(_))));
    }
}
