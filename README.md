# Orchid

Orchid is an experimental compiler toolchain built around a small, **binary-first**
intermediate representation.

**It can compile, link, and run a native program in ~20ms (cold).**

An Orchid program — including its string literals and
static byte blobs — lives entirely inside a single IR graph, which the codegen
then lowers to a native object file with no external helper sources required.

The project is pre-1.0. Interfaces, opcodes, and container formats may change.

## Highlights

- **Self-contained IR graph.** Functions, constants, imports, and string/byte
  blobs (`ConstantValue::Bytes` with `RawPtr` / `CapPtr` type) are all symbols in
  one graph. No external `.s` helpers or sidecar sources are needed to emit a
  linkable object.
- **Deterministic binary container.** Fixed-width header + canonical section
  order, described in [`docs/spec/binary_ir.md`](docs/spec/binary_ir.md). Reader
  has a strict mode that rejects non-canonical binaries.
- **Staged verifier.** [`orchid_verify`](crates/orchid_verify) enforces typing,
  dominance, `phi` placement, atomic/memory metadata, vector alignment, and
  constant-kind rules (e.g. `E0320` — `Bytes` is only valid for pointer types)
  before codegen runs.
- **Tier-0 x86-64 codegen.** [`orchid_codegen`](crates/orchid_codegen) emits a
  conservative, explicitly documented set of tier-0 patterns on top of a System V
  AMD64 ABI, with a `--subset` / `--arch` policy for feature gating.
- **Minimal ELF64 writer.** [`orchid_obj`](crates/orchid_obj) produces relocatable
  ET_REL objects with `.text`, optional `.rodata` for byte constants, and
  `R_X86_64_64` relocations against symbolic targets.

## Workspace layout

| Crate | Purpose |
|-------|---------|
| [`orchid_ir`](crates/orchid_ir)         | Core IR object model: symbols, graph, blocks, instructions, constants, types, alias/effects. |
| [`orchid_verify`](crates/orchid_verify) | Semantic verification (diagnostics + rules + verifier driver). |
| [`orchid_binfmt`](crates/orchid_binfmt) | Binary container codec (reader, writer, section table, const pool, type table, symbol table, function bodies). |
| [`orchid_opt`](crates/orchid_opt)       | Optimization pass pipeline (tier-0 / tier-1) and invalidation engine. |
| [`orchid_codegen`](crates/orchid_codegen) | Codegen driver, x86-64 tier-0 lowering, target/subset policy, register allocator scaffolding. |
| [`orchid_obj`](crates/orchid_obj)       | Native object-file primitives (ELF64 ET_REL writer, relocations, rodata symbols). |
| [`orchid_link`](crates/orchid_link)     | Pluggable linker facade that defers to the host C compiler driver. |
| [`orchid_cli`](crates/orchid_cli)       | Development CLI (`verify-bin`, `compile-bin`) for binary IR workflows. |

## Building

Orchid is a standard Cargo workspace and requires a recent stable Rust toolchain
(edition 2024).

```bash
cargo build
cargo test
```

To run just the integration smoke test that builds a relocatable ELF from a
fully IR-native `"Hello, …"` constant and links it with libc `puts`:

```bash
cargo test -p orchid_codegen --test link_c_lib_smoke
```

The smoke test is Linux-only and requires `cc` in `PATH`; on other platforms it
compiles to a no-op.

## CLI usage

The CLI is named `orchid` (binary produced by the [`orchid_cli`](crates/orchid_cli)
crate).

```bash
# Verify a serialized binary IR container.
cargo run -p orchid_cli -- verify-bin path/to/module.oir --strict --json

# Lower a binary IR to tier-0 x86-64 machine code.
cargo run -p orchid_cli -- compile-bin path/to/module.oir \
    --arch x86-64 --subset x86-64-v2 \
    --format elf64 -o module.o
```

`compile-bin` can emit either raw machine bytes (`--format raw`, default) or a
minimal ELF64 relocatable (`--format elf64`), including the `.rodata` section
for string/byte constants.

## Representing strings in IR

Strings and static byte blobs live in the graph, not in external assembly:

```rust
use orchid_ir::constant::Constant;
use orchid_ir::graph::SymbolGraph;

let mut graph = SymbolGraph::new();

// UTF-8 with implicit trailing NUL, typed `RawPtr` (C string).
let hello = graph.add_constant_symbol(Constant::c_string_utf8("hello, world"));

// Arbitrary byte payload, typed `RawPtr` or `CapPtr`.
let blob = graph.add_constant_symbol(
    Constant::ptr_bytes(orchid_ir::types::Type::CapPtr, vec![0xDE, 0xAD]).unwrap(),
);
```

Each such constant becomes a global `STT_OBJECT` in `.rodata` whose linker
symbol is `__orchid_rodata_{SymbolId}`. See
[`docs/spec/binary_ir.md`](docs/spec/binary_ir.md) for the full specification,
including const tag `5` (`bytes`) encoding rules and object-emission layout.

## Documentation

- [`docs/spec/binary_ir.md`](docs/spec/binary_ir.md) — binary IR container spec
  (header, section directory, type / const / symbol / function-bodies payloads,
  opcode/const tags, codegen subset policy, tier-0 vector and multi-block rules).
- [`docs/spec/ir_api.md`](docs/spec/ir_api.md) — in-memory IR API notes.

## License

Licensed under the [MIT License](LICENSE). The workspace `Cargo.toml` currently
declares `license = "MIT OR Apache-2.0"` for crate metadata convenience; this
repository only ships the MIT text.
