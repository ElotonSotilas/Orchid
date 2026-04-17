//! CLI command implementations.

use clap::{CommandFactory, Parser, Subcommand, ValueEnum};
use orchid_codegen::{Codegen, CompileOptions, CpuArch, CpuSubset};
use orchid_codegen::target::TargetIsa;
use std::borrow::Cow;
use serde_json::json;
use std::fs;
use std::path::PathBuf;

const JSON_SCHEMA_VERSION: u32 = 1;

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, ValueEnum)]
pub enum CompileOutputFormat {
    /// Raw machine bytes from the tier-0 lowering (default).
    #[default]
    Raw,
    /// Minimal ELF64 ET_REL wrapping the same bytes (requires `-o` unless `--json`).
    Elf64,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, ValueEnum)]
pub enum CompileArchArg {
    #[default]
    X86_64,
    Aarch64,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, ValueEnum)]
pub enum CompileSubsetArg {
    #[default]
    Baseline,
    X86_64V2,
    X86_64V3,
    Haswell,
    Skylake,
    Znver2,
    Armv8A,
    NeoverseN1,
}

#[derive(Debug, Parser)]
#[command(name = "orchid")]
#[command(about = "Development CLI for binary IR workflows")]
pub struct Cli {
    #[command(subcommand)]
    pub command: Option<CliCommand>,
}

#[derive(Debug, Subcommand)]
pub enum CliCommand {
    VerifyBin {
        #[arg(value_name = "PATH")]
        path: PathBuf,
        #[arg(long)]
        strict: bool,
        #[arg(long)]
        json: bool,
    },
    /// Decode binary IR, optionally re-verify, and emit tier-0 x86-64 machine bytes.
    CompileBin {
        #[arg(value_name = "PATH")]
        path: PathBuf,
        #[arg(long)]
        strict: bool,
        /// Write raw machine code to this file (binary). If omitted, machine code is printed as hex to stdout (unless `--json`).
        #[arg(short = 'o', long)]
        output: Option<PathBuf>,
        /// With `--output`, write lowercase hex text instead of raw bytes. Without `--output`, hex goes to stdout (default).
        #[arg(long)]
        hex: bool,
        #[arg(long)]
        json: bool,
        /// Run [`orchid_verify::Verifier`] again inside codegen (the graph is already verified during decode by default).
        #[arg(long)]
        verify_ir_again: bool,
        /// Emit a relocatable ELF64 object instead of a raw machine-code blob.
        #[arg(long, value_enum, default_value_t = CompileOutputFormat::Raw)]
        format: CompileOutputFormat,
        /// Target architecture profile for codegen policy/diagnostics.
        #[arg(long, value_enum, default_value_t = CompileArchArg::X86_64)]
        arch: CompileArchArg,
        /// CPU subset/codename profile (e.g. `haswell`).
        #[arg(long, value_enum, default_value_t = CompileSubsetArg::Baseline)]
        subset: CompileSubsetArg,
    },
    EmitObj,
}

pub fn run(cli: Cli) -> String {
    match cli.command {
        None => help_text(),
        Some(CliCommand::VerifyBin { path, strict, json }) => verify_bin(path, strict, json),
        Some(CliCommand::CompileBin {
            path,
            strict,
            output,
            hex,
            json,
            verify_ir_again,
            format,
            arch,
            subset,
        }) => compile_bin(
            path,
            strict,
            output,
            hex,
            json,
            verify_ir_again,
            format,
            arch,
            subset,
        ),
        Some(CliCommand::EmitObj) => "emit-obj is scaffolded".to_string(),
    }
}

fn help_text() -> String {
    let mut command = Cli::command();
    command.render_help().to_string()
}

fn verify_bin(path: PathBuf, strict: bool, json_output: bool) -> String {
    let bytes = match fs::read(&path) {
        Ok(bytes) => bytes,
        Err(error) => {
            if json_output {
                return json!({
                    "schema_version": JSON_SCHEMA_VERSION,
                    "status": "error",
                    "phase": "io",
                    "strict": strict,
                    "path": path.display().to_string(),
                    "message": format!("failed to read file: {error}")
                })
                .to_string();
            }
            return format!("error: failed to read '{}': {error}", path.display());
        }
    };

    let result = if strict {
        orchid_binfmt::read_and_verify_graph_strict(&bytes)
    } else {
        orchid_binfmt::read_and_verify_graph(&bytes)
    };

    match result {
        Ok(graph) => {
            if json_output {
                json!({
                    "schema_version": JSON_SCHEMA_VERSION,
                    "status": "ok",
                    "phase": "verify",
                    "strict": strict,
                    "graph": {
                        "namespaces": graph.namespaces().len(),
                        "symbols": graph.symbols().len()
                    }
                })
                .to_string()
            } else {
                format!(
                    "ok: graph verified (strict={strict}, namespaces={}, symbols={})",
                    graph.namespaces().len(),
                    graph.symbols().len()
                )
            }
        }
        Err(orchid_binfmt::ReadVerifyError::Read(error)) => {
            if json_output {
                json!({
                    "schema_version": JSON_SCHEMA_VERSION,
                    "status": "error",
                    "phase": "decode",
                    "strict": strict,
                    "message": format!("{error:?}")
                })
                .to_string()
            } else {
                format!("error: decode failed: {error:?}")
            }
        }
        Err(orchid_binfmt::ReadVerifyError::Verify(error)) => {
            if json_output {
                let location = error.location.as_ref().map(|location| {
                    json!({
                        "function_name": location.function_name,
                        "function_index": location.function_index,
                        "block_index": location.block_index,
                        "instruction_index": location.instruction_index
                    })
                });

                json!({
                    "schema_version": JSON_SCHEMA_VERSION,
                    "status": "error",
                    "phase": "verify",
                    "strict": strict,
                    "code": error.code,
                    "message": error.message,
                    "location": location
                })
                .to_string()
            } else {
                format!(
                    "error: verify failed [{}]{}: {}",
                    error.code,
                    format_location(error.location.as_ref()),
                    error.message
                )
            }
        }
    }
}

fn bytes_to_hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

fn arch_label(arch: CompileArchArg) -> &'static str {
    match arch {
        CompileArchArg::X86_64 => "x86-64",
        CompileArchArg::Aarch64 => "aarch64",
    }
}

fn subset_label(subset: CompileSubsetArg) -> &'static str {
    match subset {
        CompileSubsetArg::Baseline => "baseline",
        CompileSubsetArg::X86_64V2 => "x86-64-v2",
        CompileSubsetArg::X86_64V3 => "x86-64-v3",
        CompileSubsetArg::Haswell => "haswell",
        CompileSubsetArg::Skylake => "skylake",
        CompileSubsetArg::Znver2 => "znver2",
        CompileSubsetArg::Armv8A => "armv8-a",
        CompileSubsetArg::NeoverseN1 => "neoverse-n1",
    }
}

fn subset_is_compatible(arch: CompileArchArg, subset: CompileSubsetArg) -> bool {
    match arch {
        CompileArchArg::X86_64 => matches!(
            subset,
            CompileSubsetArg::Baseline
                | CompileSubsetArg::X86_64V2
                | CompileSubsetArg::X86_64V3
                | CompileSubsetArg::Haswell
                | CompileSubsetArg::Skylake
                | CompileSubsetArg::Znver2
        ),
        CompileArchArg::Aarch64 => matches!(
            subset,
            CompileSubsetArg::Baseline | CompileSubsetArg::Armv8A | CompileSubsetArg::NeoverseN1
        ),
    }
}

fn compile_bin(
    path: PathBuf,
    strict: bool,
    output: Option<PathBuf>,
    hex: bool,
    json_output: bool,
    verify_ir_again: bool,
    format: CompileOutputFormat,
    arch: CompileArchArg,
    subset: CompileSubsetArg,
) -> String {
    if !subset_is_compatible(arch, subset) {
        return format!(
            "error: incompatible arch/subset: --arch {} does not accept --subset {}",
            arch_label(arch),
            subset_label(subset)
        );
    }

    let bytes = match fs::read(&path) {
        Ok(bytes) => bytes,
        Err(error) => {
            if json_output {
                return json!({
                    "schema_version": JSON_SCHEMA_VERSION,
                    "status": "error",
                    "phase": "io",
                    "strict": strict,
                    "path": path.display().to_string(),
                    "message": format!("failed to read file: {error}")
                })
                .to_string();
            }
            return format!("error: failed to read '{}': {error}", path.display());
        }
    };

    let graph_result = if strict {
        orchid_binfmt::read_and_verify_graph_strict(&bytes)
    } else {
        orchid_binfmt::read_and_verify_graph(&bytes)
    };

    let graph = match graph_result {
        Ok(g) => g,
        Err(orchid_binfmt::ReadVerifyError::Read(error)) => {
            if json_output {
                return json!({
                    "schema_version": JSON_SCHEMA_VERSION,
                    "status": "error",
                    "phase": "decode",
                    "strict": strict,
                    "message": format!("{error:?}")
                })
                .to_string();
            }
            return format!("error: decode failed: {error:?}");
        }
        Err(orchid_binfmt::ReadVerifyError::Verify(error)) => {
            if json_output {
                let location = error.location.as_ref().map(|location| {
                    json!({
                        "function_name": location.function_name,
                        "function_index": location.function_index,
                        "block_index": location.block_index,
                        "instruction_index": location.instruction_index
                    })
                });

                return json!({
                    "schema_version": JSON_SCHEMA_VERSION,
                    "status": "error",
                    "phase": "decode_verify",
                    "strict": strict,
                    "code": error.code,
                    "message": error.message,
                    "location": location
                })
                .to_string();
            }
            return format!(
                "error: verify failed while loading binary [{}]{}: {}",
                error.code,
                format_location(error.location.as_ref()),
                error.message
            );
        }
    };

    let mut options = CompileOptions::default();
    options.verify_ir = verify_ir_again;
    options.target = match arch {
        CompileArchArg::X86_64 => TargetIsa::X86_64SysVElf,
        CompileArchArg::Aarch64 => TargetIsa::Aarch64Elf,
    };
    options.arch = match arch {
        CompileArchArg::X86_64 => CpuArch::X86_64,
        CompileArchArg::Aarch64 => CpuArch::Aarch64,
    };
    options.subset = match subset {
        CompileSubsetArg::Baseline => CpuSubset::Baseline,
        CompileSubsetArg::X86_64V2 => CpuSubset::X86_64V2,
        CompileSubsetArg::X86_64V3 => CpuSubset::X86_64V3,
        CompileSubsetArg::Haswell => CpuSubset::Haswell,
        CompileSubsetArg::Skylake => CpuSubset::Skylake,
        CompileSubsetArg::Znver2 => CpuSubset::Znver2,
        CompileSubsetArg::Armv8A => CpuSubset::Armv8A,
        CompileSubsetArg::NeoverseN1 => CpuSubset::NeoverseN1,
    };

    let compile_result = Codegen::default().compile(&graph, &options);

    let out = match compile_result {
        Ok(o) => o,
        Err(orchid_codegen::CodegenError::IrVerification(error)) => {
            if json_output {
                let location = error.location.as_ref().map(|location| {
                    json!({
                        "function_name": location.function_name,
                        "function_index": location.function_index,
                        "block_index": location.block_index,
                        "instruction_index": location.instruction_index
                    })
                });
                return json!({
                    "schema_version": JSON_SCHEMA_VERSION,
                    "status": "error",
                    "phase": "compile_verify",
                    "strict": strict,
                    "code": error.code,
                    "message": error.message,
                    "location": location
                })
                .to_string();
            }
            return format!(
                "error: codegen IR verify failed [{}]{}: {}",
                error.code,
                format_location(error.location.as_ref()),
                error.message
            );
        }
        Err(orchid_codegen::CodegenError::Unsupported {
            function_name,
            message,
        }) => {
            if json_output {
                return json!({
                    "schema_version": JSON_SCHEMA_VERSION,
                    "status": "error",
                    "phase": "compile",
                    "strict": strict,
                    "function_name": function_name,
                    "message": message
                })
                .to_string();
            }
            return format!("error: codegen: {message}");
        }
    };

    if matches!(format, CompileOutputFormat::Elf64) && output.is_none() && !json_output {
        return "error: --format elf64 requires `-o` (ELF output is binary; use `--json` for stdout only)"
            .to_string();
    }

    let artifact: Cow<'_, [u8]> = match format {
        CompileOutputFormat::Raw => Cow::Borrowed(out.object.bytes.as_slice()),
        CompileOutputFormat::Elf64 => match out.to_elf64_relocatable_x86_64() {
            Ok(bytes) => Cow::Owned(bytes),
            Err(error) => {
                if json_output {
                    return json!({
                        "schema_version": JSON_SCHEMA_VERSION,
                        "status": "error",
                        "phase": "elf",
                        "message": error.to_string()
                    })
                    .to_string();
                }
                return format!("error: failed to build ELF object: {error}");
            }
        },
    };

    let hex_str = bytes_to_hex(artifact.as_ref());

    let wrote_to_file = if let Some(ref out_path) = output {
        let write_result = if hex {
            fs::write(out_path, hex_str.as_bytes())
        } else {
            fs::write(out_path, artifact.as_ref())
        };
        if let Err(error) = write_result {
            if json_output {
                return json!({
                    "schema_version": JSON_SCHEMA_VERSION,
                    "status": "error",
                    "phase": "io",
                    "message": format!("failed to write {}: {error}", out_path.display())
                })
                .to_string();
            }
            return format!(
                "error: failed to write '{}': {error}",
                out_path.display()
            );
        }
        true
    } else {
        if !json_output {
            println!("{hex_str}");
        }
        false
    };

    if json_output {
        let relocs: Vec<_> = out
            .relocations
            .iter()
            .map(|r| {
                json!({
                    "offset": r.offset,
                    "symbol": r.symbol
                })
            })
            .collect();
        let artifact_format = match format {
            CompileOutputFormat::Raw => "raw",
            CompileOutputFormat::Elf64 => "elf64",
        };
        return json!({
            "schema_version": JSON_SCHEMA_VERSION,
            "status": "ok",
            "phase": "compile",
            "strict": strict,
            "path": path.display().to_string(),
            "verify_ir_again": verify_ir_again,
            "arch": arch_label(arch),
            "subset": subset_label(subset),
            "artifact_format": artifact_format,
            "artifact_bytes": artifact.len(),
            "hex": hex_str,
            "relocations": relocs
        })
        .to_string();
    }

    let reloc_summary = if out.relocations.is_empty() {
        String::new()
    } else {
        format!(", {} relocation(s)", out.relocations.len())
    };

    let format_label = match format {
        CompileOutputFormat::Raw => "raw machine",
        CompileOutputFormat::Elf64 => "ELF64 relocatable",
    };

    if wrote_to_file {
        format!(
            "ok: wrote {} {} bytes{} (strict={strict}, verify_ir_again={verify_ir_again}, arch={}, subset={})",
            artifact.len(),
            format_label,
            reloc_summary,
            arch_label(arch),
            subset_label(subset)
        )
    } else {
        format!(
            "ok: emitted {} {} bytes as hex to stdout{} (strict={strict}, verify_ir_again={verify_ir_again}, arch={}, subset={})",
            artifact.len(),
            format_label,
            reloc_summary,
            arch_label(arch),
            subset_label(subset)
        )
    }
}

fn format_location(location: Option<&orchid_verify::VerifyLocation>) -> String {
    let Some(location) = location else {
        return String::new();
    };

    let mut parts = Vec::new();
    if let Some(name) = &location.function_name {
        parts.push(format!("fn='{name}'"));
    }
    if let Some(index) = location.function_index {
        parts.push(format!("f#{index}"));
    }
    if let Some(index) = location.block_index {
        parts.push(format!("b#{index}"));
    }
    if let Some(index) = location.instruction_index {
        parts.push(format!("i#{index}"));
    }

    if parts.is_empty() {
        String::new()
    } else {
        format!(" @{}", parts.join("/"))
    }
}

#[cfg(test)]
mod tests {
    use super::{
        Cli, CliCommand, CompileArchArg, CompileOutputFormat, CompileSubsetArg, run,
    };
    use orchid_binfmt::write_graph;
    use orchid_ir::builder::IrBuilder;
    use orchid_ir::instruction::{Instruction, Opcode, Operand};
    use orchid_ir::types::Type;
    use orchid_ir::value::ValueId;
    use serde_json::Value;
    use std::path::PathBuf;
    use std::time::{SystemTime, UNIX_EPOCH};

    #[test]
    fn no_command_returns_help() {
        let output = run(Cli { command: None });
        assert!(output.contains("Usage"));
    }

    #[test]
    fn verify_bin_command_is_scaffolded() {
        let mut builder = IrBuilder::new("verify");
        let imported = builder.add_imported_value("std.env", "arg0", Type::I64);
        let function = builder.add_function("entry");
        let block = builder.append_block(function).expect("block");
        builder
            .append_instruction(function, block, Instruction::ret(Operand::Symbol(imported)))
            .expect("ret");
        let graph = builder.finish_graph();
        let bytes = write_graph(&graph).expect("write should succeed");

        let unique = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("clock")
            .as_nanos();
        let path = std::env::temp_dir().join(format!("orchid-verify-{unique}.bin"));
        std::fs::write(&path, &bytes).expect("write fixture");

        let output = run(Cli {
            command: Some(CliCommand::VerifyBin {
                path: path.clone(),
                strict: true,
                json: false,
            }),
        });
        assert!(output.contains("ok: graph verified"));

        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn verify_bin_reports_location_on_semantic_failure() {
        let mut builder = IrBuilder::new("verify");
        let function = builder.add_function("entry");
        let block = builder.append_block(function).expect("block");
        builder
            .append_instruction(
                function,
                block,
                Instruction {
                    opcode: Opcode::Add,
                    ty: Type::I64,
                    result: None,
                    operands: vec![Operand::Value(ValueId(0))],
                    mem_flags: 0,
                    mem_order: 0,
                    mem_align: 0,
                },
            )
            .expect("add");
        builder
            .append_instruction(
                function,
                block,
                Instruction::ret(Operand::Value(ValueId(0))),
            )
            .expect("ret");
        let graph = builder.finish_graph();
        let bytes = write_graph(&graph).expect("write should succeed");

        let unique = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("clock")
            .as_nanos();
        let path = std::env::temp_dir().join(format!("orchid-verify-fail-{unique}.bin"));
        std::fs::write(&path, &bytes).expect("write fixture");

        let output = run(Cli {
            command: Some(CliCommand::VerifyBin {
                path: path.clone(),
                strict: true,
                json: false,
            }),
        });
        assert!(output.contains("error: verify failed [E0300]"));
        assert!(output.contains("@fn='entry'/f#0/b#0/i#0"));

        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn verify_bin_json_output_is_machine_readable() {
        let mut builder = IrBuilder::new("verify-json");
        let imported = builder.add_imported_value("std.env", "arg0", Type::I64);
        let function = builder.add_function("entry");
        let block = builder.append_block(function).expect("block");
        builder
            .append_instruction(function, block, Instruction::ret(Operand::Symbol(imported)))
            .expect("ret");
        let graph = builder.finish_graph();
        let bytes = write_graph(&graph).expect("write should succeed");

        let unique = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("clock")
            .as_nanos();
        let path = std::env::temp_dir().join(format!("orchid-verify-json-{unique}.bin"));
        std::fs::write(&path, &bytes).expect("write fixture");

        let output = run(Cli {
            command: Some(CliCommand::VerifyBin {
                path: path.clone(),
                strict: true,
                json: true,
            }),
        });
        let parsed: Value = serde_json::from_str(&output).expect("valid json");
        assert_eq!(parsed["schema_version"], 1);
        assert_eq!(parsed["status"], "ok");
        assert_eq!(parsed["graph"]["namespaces"], 1);
        assert_eq!(parsed["graph"]["symbols"], 2);

        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn compile_bin_writes_raw_machine_code() {
        let mut builder = IrBuilder::new("compile");
        let k = builder.add_i64_constant(7);
        let function = builder.add_function("entry");
        let block = builder.append_block(function).expect("block");
        builder
            .append_instruction(
                function,
                block,
                Instruction::ret(Operand::Symbol(k)),
            )
            .expect("ret");
        let graph = builder.finish_graph();
        let bytes = write_graph(&graph).expect("write should succeed");

        let unique = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("clock")
            .as_nanos();
        let in_path = std::env::temp_dir().join(format!("orchid-compile-in-{unique}.bin"));
        let out_path = std::env::temp_dir().join(format!("orchid-compile-out-{unique}.raw"));
        std::fs::write(&in_path, &bytes).expect("write fixture");

        let output = run(Cli {
            command: Some(CliCommand::CompileBin {
                path: in_path.clone(),
                strict: true,
                output: Some(out_path.clone()),
                hex: false,
                json: false,
                verify_ir_again: false,
                format: CompileOutputFormat::Raw,
                arch: CompileArchArg::X86_64,
                subset: CompileSubsetArg::Baseline,
            }),
        });
        assert!(output.contains("ok: wrote"));

        let raw = std::fs::read(&out_path).expect("read compiled");
        let mut want = vec![0x48, 0xB8];
        want.extend_from_slice(&7i64.to_le_bytes());
        want.push(0xC3);
        assert_eq!(raw, want);

        let _ = std::fs::remove_file(in_path);
        let _ = std::fs::remove_file(out_path);
    }

    #[test]
    fn compile_bin_json_reports_relocations_for_import() {
        let mut builder = IrBuilder::new("compile-json");
        let import = builder.add_imported_value("std.env", "arg0", Type::I64);
        let function = builder.add_function("entry");
        let block = builder.append_block(function).expect("block");
        builder
            .append_instruction(
                function,
                block,
                Instruction::ret(Operand::Symbol(import)),
            )
            .expect("ret");
        let graph = builder.finish_graph();
        let bytes = write_graph(&graph).expect("write");

        let unique = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("clock")
            .as_nanos();
        let in_path = std::env::temp_dir().join(format!("orchid-compile-json-{unique}.bin"));
        std::fs::write(&in_path, &bytes).expect("write fixture");

        let output = run(Cli {
            command: Some(CliCommand::CompileBin {
                path: in_path.clone(),
                strict: true,
                output: None,
                hex: false,
                json: true,
                verify_ir_again: false,
                format: CompileOutputFormat::Raw,
                arch: CompileArchArg::X86_64,
                subset: CompileSubsetArg::Baseline,
            }),
        });
        let parsed: Value = serde_json::from_str(&output).expect("valid json");
        assert_eq!(parsed["status"], "ok");
        assert_eq!(parsed["artifact_format"], "raw");
        assert_eq!(parsed["relocations"].as_array().unwrap().len(), 1);
        assert_eq!(parsed["relocations"][0]["symbol"], "std.env::arg0");

        let _ = std::fs::remove_file(in_path);
    }

    #[test]
    fn compile_bin_writes_elf64_relocatable() {
        let mut builder = IrBuilder::new("elf");
        let k = builder.add_i64_constant(1);
        let function = builder.add_function("entry");
        let block = builder.append_block(function).expect("block");
        builder
            .append_instruction(
                function,
                block,
                Instruction::ret(Operand::Symbol(k)),
            )
            .expect("ret");
        let graph = builder.finish_graph();
        let bytes = write_graph(&graph).expect("write");

        let unique = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("clock")
            .as_nanos();
        let in_path = std::env::temp_dir().join(format!("orchid-elf-in-{unique}.bin"));
        let out_path = std::env::temp_dir().join(format!("orchid-elf-out-{unique}.o"));
        std::fs::write(&in_path, &bytes).expect("write fixture");

        let output = run(Cli {
            command: Some(CliCommand::CompileBin {
                path: in_path.clone(),
                strict: true,
                output: Some(out_path.clone()),
                hex: false,
                json: false,
                verify_ir_again: false,
                format: CompileOutputFormat::Elf64,
                arch: CompileArchArg::X86_64,
                subset: CompileSubsetArg::Baseline,
            }),
        });
        assert!(output.contains("ELF64"));

        let elf = std::fs::read(&out_path).expect("read elf");
        assert_eq!(&elf[0..4], b"\x7fELF");
        assert_eq!(u16::from_le_bytes(elf[16..18].try_into().unwrap()), 1);

        let _ = std::fs::remove_file(in_path);
        let _ = std::fs::remove_file(out_path);
    }

    #[test]
    fn compile_bin_rejects_incompatible_arch_subset_pair() {
        let output = run(Cli {
            command: Some(CliCommand::CompileBin {
                path: PathBuf::from("/tmp/does-not-matter.bin"),
                strict: true,
                output: None,
                hex: false,
                json: false,
                verify_ir_again: false,
                format: CompileOutputFormat::Raw,
                arch: CompileArchArg::Aarch64,
                subset: CompileSubsetArg::Haswell,
            }),
        });
        assert!(output.contains("incompatible arch/subset"));
    }
}
