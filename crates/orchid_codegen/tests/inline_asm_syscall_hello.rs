//! Linux-only end-to-end smoke: a tier-0 Orchid object whose `_start` is an
//! [`orchid_ir::InlineAsm`] symbol that issues `write(2)` + `exit(2)` via the x86-64 syscall
//! interface. No libc, no `.s` helper — the assembly body is built from typed iced-x86
//! instructions, assembled to bytes by [`BlockEncoder`](iced_x86::BlockEncoder) inside codegen,
//! and linked with plain `ld -static` (or `cc -nostdlib -static`) to produce an executable that
//! prints a message and exits.
//!
//! This exercises the full escape-hatch pipeline in one go:
//! IR ([`SymbolData::InlineAsm`]) → iced encoder → `.text` bytes → ELF64 ET_REL → link → run.

#[cfg(target_os = "linux")]
mod linux {
    use iced_x86::code_asm::{CodeAssembler, edi, qword_ptr, rax, rdi, rdx, rsi};
    use orchid_codegen::target::TargetIsa;
    use orchid_codegen::{Codegen, CompileOptions, CpuArch, CpuSubset};
    use orchid_ir::graph::SymbolGraph;
    use orchid_ir::{InlineAsm, InlineAsmCallConv};
    use std::fs;
    use std::process::Command;

    const MESSAGE: &[u8] = b"Hello from orchid inline asm\n";

    /// Build a self-contained `_start` inline-asm symbol:
    ///
    /// ```asm,ignore
    ///     jmp msg_end
    /// msg_start:
    ///     db "Hello from orchid inline asm\n"
    /// msg_end:
    ///     mov rax, 1                    ; __NR_write
    ///     mov rdi, 1                    ; fd = stdout
    ///     lea rsi, [rip + msg_start]    ; buf
    ///     mov rdx, MESSAGE.len()        ; count
    ///     syscall
    ///     mov rax, 60                   ; __NR_exit
    ///     xor edi, edi                  ; status = 0
    ///     syscall
    ///     ud2                           ; unreachable guard
    /// ```
    fn build_start_inline_asm() -> InlineAsm {
        let mut a = CodeAssembler::new(64).expect("code assembler");
        let mut msg_start = a.create_label();
        let mut msg_end = a.create_label();

        a.jmp(msg_end).expect("jmp over data");
        a.set_label(&mut msg_start).expect("set msg_start");
        a.db(MESSAGE).expect("embed message bytes");
        a.set_label(&mut msg_end).expect("set msg_end");

        a.mov(rax, 1u64).expect("mov rax, 1 (write)");
        a.mov(rdi, 1u64).expect("mov rdi, 1 (stdout)");
        a.lea(rsi, qword_ptr(msg_start))
            .expect("lea rsi, [rip + msg_start]");
        a.mov(rdx, MESSAGE.len() as u64).expect("mov rdx, len");
        a.syscall().expect("syscall write");

        a.mov(rax, 60u64).expect("mov rax, 60 (exit)");
        a.xor(edi, edi).expect("xor edi, edi (status=0)");
        a.syscall().expect("syscall exit");
        a.ud2().expect("ud2 guard");

        InlineAsm::new(
            "_start",
            InlineAsmCallConv::SysVAmd64,
            a.take_instructions(),
        )
    }

    pub fn inline_asm_hello_world_via_syscalls() {
        // Find a Linux linker. Prefer `ld` directly (avoids libc crt*). Fall back to
        // `cc -nostdlib -static`, which most Linux systems have.
        let has_ld = Command::new("ld").arg("--version").output().is_ok();
        let has_cc = Command::new("cc").arg("--version").output().is_ok();
        if !has_ld && !has_cc {
            eprintln!("inline_asm_syscall_hello: skipping (no `ld` or `cc` in PATH)");
            return;
        }

        let pid = std::process::id();
        let tmp = std::env::temp_dir();
        let orchid_o = tmp.join(format!("orchid_inline_asm_hello_{pid}.o"));
        let exe_path = tmp.join(format!("orchid_inline_asm_hello_exe_{pid}"));

        let mut graph = SymbolGraph::new();
        let ns = graph.add_namespace("m");
        let start_sym = graph.add_inline_asm_symbol(build_start_inline_asm());
        graph
            .attach_symbol_to_namespace(ns, start_sym)
            .expect("attach _start");

        let mut opts = CompileOptions::default();
        opts.target = TargetIsa::X86_64SysVElf;
        opts.arch = CpuArch::X86_64;
        opts.subset = CpuSubset::X86_64V2;
        opts.verify_ir = true;

        let compiled = Codegen
            .compile(&graph, &opts)
            .expect("codegen should succeed");

        // The inline-asm blob is entirely self-contained: no relocations, one TextSymbol.
        assert!(
            compiled.relocations.is_empty(),
            "inline-asm body should not emit relocations (got {:?})",
            compiled.relocations
        );
        assert_eq!(compiled.function_symbols.len(), 1);
        assert_eq!(compiled.function_symbols[0].name, "_start");
        assert!(compiled.function_symbols[0].size > 0);

        let elf = compiled
            .to_elf64_relocatable_x86_64()
            .expect("ELF build should succeed");
        fs::write(&orchid_o, &elf).expect("write orchid .o");

        // Link with a plain linker — no libc, freestanding entry at `_start`.
        let link_status = if has_ld {
            Command::new("ld")
                .arg("-static")
                .arg("-e")
                .arg("_start")
                .arg("-o")
                .arg(&exe_path)
                .arg(&orchid_o)
                .status()
        } else {
            Command::new("cc")
                .arg("-nostdlib")
                .arg("-static")
                .arg("-no-pie")
                .arg("-Wl,-e,_start")
                .arg("-o")
                .arg(&exe_path)
                .arg(&orchid_o)
                .status()
        };
        let link_ok = link_status.expect("spawn linker");

        let _ = fs::remove_file(&orchid_o);

        assert!(
            link_ok.success(),
            "linker failed with {link_ok}; the inline-asm body may reference an unresolved symbol"
        );

        let run = Command::new(&exe_path).output().expect("run executable");
        let _ = fs::remove_file(&exe_path);

        let stdout = String::from_utf8_lossy(&run.stdout);
        let stderr = String::from_utf8_lossy(&run.stderr);
        assert_eq!(
            run.stdout.as_slice(),
            MESSAGE,
            "expected exact message on stdout; got stdout={stdout:?} stderr={stderr:?} status={:?}",
            run.status
        );
        assert!(
            run.status.success(),
            "exit(0) must report a success status; status={:?} stderr={stderr:?}",
            run.status
        );
    }
}

#[cfg(target_os = "linux")]
#[test]
fn inline_asm_hello_world_via_syscalls() {
    linux::inline_asm_hello_world_via_syscalls();
}

#[cfg(not(target_os = "linux"))]
#[test]
fn inline_asm_hello_world_via_syscalls() {
    // Linux-only: exercises a freestanding ELF with x86-64 syscalls from inline asm.
}
