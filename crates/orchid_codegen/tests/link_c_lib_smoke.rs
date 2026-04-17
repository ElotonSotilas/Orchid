//! Link-time smoke test: a fully **self-contained** tier-0 Orchid object.
//!
//! The IR graph carries the `"Hello…"` string as a `RawPtr` [`Constant::c_string_utf8`] whose
//! bytes are emitted into `.rodata` by the ELF writer. The test links the object with libc
//! `puts` and checks stdout. No `.s` helper, no GAS, no external `orchid_smoke::msg` symbol.

#[cfg(target_os = "linux")]
mod linux {
    use orchid_codegen::target::TargetIsa;
    use orchid_codegen::{Codegen, CompileOptions, CpuArch, CpuSubset};
    use orchid_ir::block::{Block, BlockId};
    use orchid_ir::constant::Constant;
    use orchid_ir::function::Function;
    use orchid_ir::graph::SymbolGraph;
    use orchid_ir::instruction::{Instruction, Opcode, Operand};
    use orchid_ir::types::Type;
    use orchid_ir::value::ValueId;
    use std::fs;
    use std::process::Command;

    pub fn link_elf_libc_puts_prints_message() {
        if Command::new("cc").arg("--version").output().is_err() {
            eprintln!("link_c_lib_smoke: skipping (no `cc` in PATH)");
            return;
        }

        let pid = std::process::id();
        let tmp = std::env::temp_dir();
        let orchid_o = tmp.join(format!("orchid_puts_main_{pid}.o"));
        let exe_path = tmp.join(format!("orchid_puts_exe_{pid}"));

        let mut graph = SymbolGraph::new();
        let ns = graph.add_namespace("m");

        let msg_sym =
            graph.add_constant_symbol(Constant::c_string_utf8("Hello from orchid link smoke"));
        let puts_sym = graph.add_extern_function("puts");
        graph
            .attach_symbol_to_namespace(ns, msg_sym)
            .expect("attach msg");
        graph
            .attach_symbol_to_namespace(ns, puts_sym)
            .expect("attach puts");

        let mut main_fn = Function::new("main");
        let mut block = Block::new(BlockId(0));
        block.append_instruction(Instruction {
            opcode: Opcode::Call,
            ty: Type::I64,
            result: Some(ValueId(0)),
            operands: vec![Operand::Symbol(puts_sym), Operand::Symbol(msg_sym)],
            mem_flags: 0,
            mem_order: 0,
            mem_align: 0,
        });
        block.append_instruction(Instruction::ret(Operand::Value(ValueId(0))));
        main_fn.add_block(block);
        let main_sym = graph.add_function_symbol(main_fn);
        graph
            .attach_symbol_to_namespace(ns, main_sym)
            .expect("attach main");

        let mut opts = CompileOptions::default();
        opts.target = TargetIsa::X86_64SysVElf;
        opts.arch = CpuArch::X86_64;
        opts.subset = CpuSubset::X86_64V2;
        opts.verify_ir = true;

        let compiled = Codegen
            .compile(&graph, &opts)
            .expect("codegen should succeed");

        let elf = compiled
            .to_elf64_relocatable_x86_64()
            .expect("ELF build should succeed");

        fs::write(&orchid_o, &elf).expect("write orchid .o");

        let link_ok = Command::new("cc")
            .arg("-no-pie")
            .arg("-o")
            .arg(&exe_path)
            .arg(&orchid_o)
            .status()
            .expect("spawn cc link");

        let _ = fs::remove_file(&orchid_o);

        assert!(
            link_ok.success(),
            "`cc -no-pie` link failed with {link_ok}; stderr may show missing `__orchid_rodata_*` or `puts`"
        );

        let run = Command::new(&exe_path)
            .output()
            .expect("run linked executable");

        let _ = fs::remove_file(&exe_path);

        let stdout = String::from_utf8_lossy(&run.stdout);
        let stderr = String::from_utf8_lossy(&run.stderr);
        assert!(
            stdout.contains("Hello from orchid link smoke"),
            "expected libc to print our string; stdout={stdout:?} stderr={stderr:?} status={:?}",
            run.status
        );
        // `main` returns the `puts` result in RAX; glibc often leaves a small non-zero process
        // exit code even on success, so we assert on stdout instead of `status.success()`.
    }
}

#[cfg(target_os = "linux")]
#[test]
fn link_elf_libc_puts_prints_message() {
    linux::link_elf_libc_puts_prints_message();
}

#[cfg(not(target_os = "linux"))]
#[test]
fn link_elf_libc_puts_prints_message() {
    // Linux-only: real `cc` + libc `puts` against an IR-only Orchid object.
}
