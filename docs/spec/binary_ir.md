# Orchid Binary IR Specification (v1 container, **format version 1** payload rules)

This document defines the Orchid binary IR container as a stable, binary-first format.
The design goal is deterministic parsing, simple validation, and long-term extensibility
without frequent format churn.

## Design Principles

- Fixed-width header and section entries for O(1) random access.
- Canonical section order to avoid parser ambiguity.
- Forward-compatible versioning: unknown fields can be ignored safely.
- Parsing requires only bounds checks + little-endian integer decoding.
- No host OS assumptions (no POSIX-specific semantics in format rules).
- Logical ownership is symbol-level: modules are namespace views over symbols.

## Logical Model (Namespace-Over-Graph, v1)

The in-memory architecture targets a symbol graph model:

- symbols (functions/constants/imports) are global graph nodes
- modules are namespace labels that reference symbols
- edges represent dependencies between symbols

v1 binary payloads are graph-native: symbols are serialized globally, namespaces map to
symbol indices, and dependency edges are serialized explicitly.

## File Layout

The container is composed of:

1. File header (`32` bytes, fixed width)
2. Section directory (`section_count * 24` bytes)
3. Section payloads (aligned, raw bytes)

```text
+------------------+
| FileHeader (32)  |
+------------------+
| SectionDir[N]    |  N entries, each 24 bytes
+------------------+
| Payload Region   |  aligned section data
+------------------+
```

All integer fields are little-endian in v1.

## File Header (32 bytes)

| Offset | Size | Field                    | Meaning |
|--------|------|--------------------------|---------|
| 0      | 8    | `magic`                  | Must be `ORCHIR\\0\\0` |
| 8      | 2    | `version`                | Format version (`3` current; `2` / `1` legacy) |
| 10     | 2    | `header_size`            | Must be `32` in v1 |
| 12     | 1    | `endianness`             | `1 = little-endian` |
| 13     | 1    | `pointer_width`          | `8 = 64-bit pointers` in v1 |
| 14     | 2    | `section_count`          | Number of section entries |
| 16     | 2    | `reserved`               | Must be `0` in v1 |
| 18     | 4    | `section_directory_offset` | Byte offset to section directory |
| 22     | 4    | `flags`                  | Global format flags (0 in v1) |
| 26     | 4    | `header_checksum`        | Optional checksum field (0 in v1) |
| 30     | 2    | `padding`                | Reserved padding, must be zero |

## Section Directory Entry (24 bytes)

| Offset | Size | Field      | Meaning |
|--------|------|------------|---------|
| 0      | 2    | `kind`     | Section kind discriminator |
| 2      | 2    | `reserved` | Must be `0` in v1 |
| 4      | 4    | `offset`   | Section payload start offset |
| 8      | 4    | `size`     | Payload byte length |
| 12     | 4    | `align`    | Required alignment (`8` in v1) |
| 16     | 4    | `flags`    | Section-specific flags (0 in v1) |
| 20     | 4    | `checksum` | Section payload checksum |

Parser requirements:

- `offset + size` must be within file bounds.
- `align` must be power-of-two and non-zero.
- Directory entries should be sorted by `offset` for canonical encoding.

## Section Kinds

Section IDs are stable and reserved:

| ID | Name             | Required | Purpose |
|----|------------------|----------|---------|
| 1  | `type_table`     | yes      | Type descriptors used by IR values/instructions |
| 2  | `const_pool`     | yes      | Canonical constants |
| 3  | `symbol_table`   | yes      | Module/function/value symbols and metadata |
| 4  | `function_bodies`| yes      | CFG + instruction streams |
| 5  | `reloc_info`     | yes      | Relocation descriptors |
| 6  | `debug_map`      | yes      | Optional source/debug mapping |

v1 requires all six sections to be present in canonical order.

## Canonical v1 Encoding Rules

- Header is always 32 bytes.
- Section entry is always 24 bytes.
- Section payload alignment is 8 bytes.
- Empty sections are allowed (`size = 0`).
- Checksums use wrapping sum over section bytes in v1 implementation.
- Writer canonicalizes const IDs to dense ascending order (`0..const_count-1`) at serialization time.
- Writer canonicalizes function IDs to dense ascending order (`0..function_count-1`) at serialization time.
- Writer canonicalizes block IDs to dense ascending order (`0..block_count-1`) within each function.
- Reader strict mode enforces canonical IDs for constants/functions/blocks and rejects non-canonical binaries.
- Symbol table payload:
  - `u32 symbol_count`
  - repeated symbol records:
    - `u8 symbol_kind`:
      - `0 = function`
      - `1 = constant`
      - `2 = imported_value`
      - `3 = external_function`
      - `4 = inline_asm`
    - if `symbol_kind == 2` (`imported_value`):
      - `u16 type_index` (index into decoded type table, little-endian)
      - `u32 source_module_len` + UTF-8 bytes
      - `u32 symbol_name_len` + UTF-8 bytes
    - if `symbol_kind == 3` (`external_function`):
      - `u32 link_name_len` + UTF-8 bytes (linker-visible symbol name, must be non-empty)
    - if `symbol_kind == 4` (`inline_asm`):
      - `u8 call_conv_tag`:
        - `0 = sysv_amd64`
        - `1 = win64`
        - `2 = aapcs64`
      - `u32 link_name_len` + UTF-8 bytes (must be non-empty)
      - `u32 program_bytes_len` + raw bytes. The byte stream is the iced-x86 encoding of
        the instruction body at RIP 0; the reader runs the iced 64-bit decoder to rehydrate
        the [`Vec<iced_x86::Instruction>`] carried by the in-memory node.
    - `u32 tag_count`
    - repeated symbol tag records:
      - `u32 key_len` + UTF-8 bytes
      - `u32 value_len` + UTF-8 bytes
  - `u32 namespace_count`
  - repeated namespace records:
    - `u32 namespace_name_len` + UTF-8 bytes
    - `u8 match_all` (`0=false`, `1=true`)
    - `u32 required_tag_count`
    - repeated selector tag records:
      - `u32 key_len` + UTF-8 bytes
      - `u32 value_len` + UTF-8 bytes
    - Note: namespace membership is rebuilt by the reader by matching each symbol's tags against the selector.
  - Reserved (semantic) symbol tags:
    - `call.effect_kind` (function symbol)
      - `pure` | `read` | `write` | `readwrite` | `unknown`
      - Optional. If missing, the verifier treats the call as `unknown`.
    - `call.barrier` (function symbol)
      - `none` | `memory` | `full`
      - Optional. If missing, the verifier derives a conservative barrier class from `call.effect_kind`.
  - `u32 edge_count`
  - repeated edge records:
    - `u32 from_symbol_index`
    - `u32 to_symbol_index`
    - `u8 dependency_kind` (`0=call`, `1=type`, `2=value`, `3=control`)
    - `u32 dependency_flags` (bitset; current defined bits are in-memory, and the binary stores the raw bitset)

### Dependency Kind Tags (v1)

| Tag | Meaning |
|-----|----------|
| 0   | `call`   |
| 1   | `type`   |
| 2   | `value`  |
| 3   | `control`|
- Type table payload (**format v2**):
  - `u32 type_count`
  - repeated **type record** (one per logical type; variable width):
    - Scalar: single `u8 type_tag` (`1`..=`8` as below).
    - Vector (`tag = 9`): `u8 elem_type_tag` (`1`..=`4` = `i32`/`i64`/`f32`/`f64` only), then `u8 lanes` (power of two, `2`..=`128`). Represents `orchid_ir::Type::Vector`.
- Const pool payload:
  - `u32 const_count`
  - repeated records:
    - `u32 const_id`
    - `u8 const_tag`
    - `u16 type_index` (index into decoded type table, little-endian)
    - `u16 reserved`
    - `u32 payload_len`
    - `payload_len` bytes
- Function bodies payload:
  - `u32 function_count`
  - repeated function records:
    - `u32 function_id`
    - `u32 name_len` + UTF-8 bytes
    - `u32 block_count`
    - repeated block records:
      - `u32 block_id`
      - `u32 instruction_count`
      - repeated instruction records:
        - `u8 opcode_tag`
        - `u16 result_type_index` (index into decoded type table, little-endian)
        - `u8 has_result` (`0=no result`, `1=has result id`)
        - `u32 result_value_id` (`0` when `has_result=0`)
        - `u8 mem_flags` (memory metadata bitset; currently used by `load`/`store`/`vload`/`vstore` and atomic RMW ops. Known bits: bit0=volatile, bit1=atomic; higher bits are reserved and preserved)
        - `u8 mem_order` (memory-order metadata byte; known encodings: 0=relaxed, 1=acquire, 2=release, 3=acq_rel, 4=seq_cst. Scalar `load`/`store` may carry any byte; atomic RMW and vector ops apply stricter verifier checks)
        - `u8 mem_align` (**format v3**): `log2` of guaranteed memory access alignment in bytes (`1 << mem_align`) for memory loads/stores. Verifier enforces vector alignment semantics for `vload`/`vstore`: non-zero, bounded, and `(1 << mem_align) >=` vector access size; scalar `load`/`store` currently accept non-zero values without extra verifier constraints.
        - `u16 operand_count`
        - repeated operand records:
          - `u8 operand_kind` (`0=value`, `1=const`, `2=block`)
          - `u32 operand_id`
        - `phi` uses flattened incoming pairs:
          - `[incoming_value_or_const, incoming_block, ...]`
        - verifier rule: all `phi` instructions in a block must be contiguous and appear before any non-`phi` instruction
        - verifier rule: every `Operand::Value` must resolve to either:
          - a local dominating definition (`instruction.result`), or
          - a symbol-table import record with matching `value_id`

### Type table scalar tags (v2)

| Tag | Type |
|-----|------|
| 1   | `i32` |
| 2   | `i64` |
| 3   | `f32` |
| 4   | `f64` |
| 5   | `raw_ptr` |
| 6   | `cap_ptr` |
| 7   | `void` |
| 8   | `never` |
| 9   | `vector` — followed by `elem` tag (`1`..=`4`) and `lanes` (`2`..=`128`, power of two) |

Instructions, constants, and imported-value symbols store **`u16` indices** into the type table for their logical `Type` (including `vector` rows), not a 1-byte scalar tag.

### v1 Opcode Tags

| Tag | Opcode |
|-----|--------|
| 1   | `add` |
| 2   | `sub` |
| 3   | `mul` |
| 4   | `div` |
| 5   | `divu` |
| 6   | `mod` |
| 7   | `modu` |
| 8   | `shl` |
| 9   | `shr` |
| 10  | `shru` |
| 11  | `and` |
| 12  | `or` |
| 13  | `xor` |
| 14  | `cmpeq` |
| 15  | `cmpne` |
| 16  | `cmplt` |
| 17  | `cmple` |
| 18  | `cmpgt` |
| 19  | `cmpge` |
| 20  | `cap_from_raw` |
| 21  | `raw_from_cap` |
| 22  | `cap_restrict` |
| 23  | `ptr_add` |
| 24  | `ptr_sub` |
| 25  | `load` |
| 26  | `store` |
| 27  | `phi` |
| 28  | `br` |
| 29  | `cond_br` |
| 30  | `ret` |
| 31  | `call` |
| 32  | `cast` |
| 33  | `select` |
| 34  | `atomic_add` |
| 35  | `atomic_sub` |
| 36  | `cmpxchg` |
| 37  | `vload` |
| 38  | `vstore` |
| 39  | `vadd` |
| 40  | `vsub` |
| 41  | `vmul` |
| 42  | `vbroadcast` |

### v1 Const Tags

| Tag | Constant |
|-----|----------|
| 1   | `i64` |
| 2   | `i32` |
| 3   | `f32` (IEEE-754 bits) |
| 4   | `f64` (IEEE-754 bits) |
| 5   | `bytes` — raw payload (`payload_len` bytes). Valid only when `type_index` resolves to `raw_ptr` or `cap_ptr`. Semantically a symbol whose runtime value is a pointer to an immutable byte blob in the link image. |

#### Const tag `5` (`bytes`) object-emission rules

- The verifier rejects the IR if `ConstantValue::Bytes` is paired with any type other than
  `raw_ptr` or `cap_ptr` (diagnostic code `E0320`, `CONSTANT_BYTES_TYPE_INVALID`).
- Object emitters materialize every such constant as one **global `STT_OBJECT`** in a dedicated
  `.rodata` section. The ELF linker symbol name is **stable** and **derived only from the
  constant symbol's `SymbolId`**:

  ```text
  __orchid_rodata_{SymbolId.0}
  ```

  This is the same mangling used by codegen to emit pointer relocations for loads/stores/calls
  whose operand is a `Bytes` constant. UTF-8 strings created via
  `Constant::c_string_utf8(s)` include an implicit trailing `\0`; arbitrary payloads created via
  `Constant::ptr_bytes(ty, bytes)` are emitted exactly as supplied.
- `.rodata` entries are written in ascending `SymbolId` order with a default alignment of 16.
  The writer concatenates payloads respecting each entry's alignment and emits one
  `R_X86_64_64` relocation per use, targeting the mangled symbol above.

This keeps string/blob literals **entirely inside the IR graph** — no separate `.s` helper,
GAS source, or external object is required to link a program that references them.

## Inline Assembly Symbols (`symbol_kind = 4`)

Inline assembly is a function-shaped escape hatch: a unit of machine code described as a
typed [`iced_x86::Instruction`] list and emitted into `.text` under a caller-chosen linker
name. Call sites invoke an inline-assembly symbol through the ordinary `call` opcode with a
`Symbol` operand; argument marshalling follows the advertised calling convention
(`sysv_amd64`, `win64`, `aapcs64`) just like any other function.

Construction is **safe** at the Rust API level — iced rejects malformed encodings at
assemble time — but the caller remains responsible for honoring the ABI contract of the CC
they declare (preserving callee-saved registers, returning via `ret`, placing the return
value in the ABI-specified register, …).

### Codegen rules

- The x86-64 SysV tier-0 backend emits only SysV call sequences, so it requires every
  inline-assembly symbol in the graph to declare `call_conv = sysv_amd64`. Any other CC
  (including on symbols that are never directly referenced) causes the backend to reject
  the IR with `CodegenError::Unsupported` up front.
- A `call` whose callee is an inline-assembly symbol is lowered identically to a call to a
  regular function declared with the same CC, including the standard relocation pointing
  at the symbol's `link_name`.
- The assembled body is spliced verbatim into `.text` at the symbol's `link_name` offset;
  the inline-assembly machinery emits no relocations of its own. References to external
  symbols from inside the body are not supported yet — split the logic across multiple
  inline-assembly symbols and rely on the linker for cross-symbol references.

### Binary encoding

See the `symbol_kind = 4` row in the symbol table payload description above for the exact
record layout. The `call_conv_tag` byte values are frozen and must not be reused:

| Tag | Calling convention |
|-----|---------------------|
| `0` | `sysv_amd64` (Linux/macOS/BSD on x86-64) |
| `1` | `win64` (Windows on x86-64) |
| `2` | `aapcs64` (AArch64 Procedure Call Standard) |

Reads use iced's 64-bit `Decoder` to rehydrate the instruction list from the stored byte
stream; re-encoding the decoded instructions is guaranteed to produce the original byte
sequence, so the binary form is the canonical one for round-trip comparisons.

## Native Codegen Subset Policy

`compile-bin` accepts `--arch` and `--subset` to declare which CPU profile the
generated native code is allowed to assume. The binary IR container format itself
is unchanged; this policy applies to native lowering behavior.

### Arch/Subset Compatibility

- `x86-64` allows: `baseline`, `x86-64-v2`, `x86-64-v3`, `haswell`, `skylake`, `znver2`
- `aarch64` allows: `baseline`, `armv8-a`, `neoverse-n1`

### x86-64 Tier-0 Feature Matrix (current)

| Instruction family | Native tier | Older-tier behavior |
|---|---|---|
| Integer/pointer scalar tier-0 patterns | `baseline` | native |
| Scalar floating-point behavior (`f32`/`f64` arithmetic, float compares, float-result selects/loads/casts) | `x86-64-v2` (or codename subset) | compatibility fallback lowering (does not hard-fail on `baseline`): constant-op folds emit integer `mov` result bits instead of SSE arithmetic/compare sequences when shapes permit |
| Atomic RMW (`atomic_add`, `atomic_sub`, `cmpxchg`) | `x86-64-v2` (or codename subset) | compatibility fallback lowering (does not hard-fail on `baseline`): `atomic_add`/`atomic_sub` use a lock-`cmpxchg` retry loop alternative instead of lock-`xadd` fast path |
| Vector/SIMD opcodes (`vload`/`vstore`/`vadd`/`vsub`/`vmul`/`vbroadcast`) in the **supported tier-0 shapes** below | `x86-64-v2` and codename subsets where native SIMD is enabled | `baseline` (and any subset without native SIMD): **scalar lane** lowering (GPR integer lanes; scalar `movss`/`addss`/… and `movsd`/`addsd`/… for float lanes). Tier-0 does **not** hard-fail the compile solely because these opcodes appear; it picks the path from `--subset`. |

### x86-64 Tier-0 vector lowering (shapes, types, ABI)

Tier-0 x86-64 codegen recognizes **only fixed-length, single-block** functions whose
instruction count is 1, 2, a supported 3-instruction pattern, or a supported
4-instruction pattern. Vector opcodes are accepted **only** in the shapes listed
below; other multi-instruction programs use unrelated tier-0 patterns (for
example `call` + `load`, compare + `select`, and so on).

**Vector width.** Lowering accepts **128-bit (16-byte) vectors only**: the logical
`Type::Vector` must have `lanes × sizeof(lane) == 16` (for example `i32x4`,
`f32x4`, `i64x2`, `f64x2`). Wider or narrower packed types are rejected at
lowering time even if the binary IR and verifier allow other lane counts.

**Native vs portable path.** On subsets that advertise native x86-64 vector SIMD
(for example `x86-64-v2` and matching codename profiles), loads/stores use
`movups`-style memory operations where appropriate, splats use packed shuffle
patterns, and lane-wise `vadd`/`vsub`/`vmul` use packed SSE instructions for
**floating-point** lanes and packed integer add/sub for **integer** lanes.
On `baseline` (and subsets without that SIMD tier), the same IR is lowered with
explicit **per-lane** memory traffic and scalar ALU or scalar SSE operations.

**Integer `vmul`.** Even on the native SIMD tier, **`vmul` on integer vectors**
(`i32`/`i64` lanes) is always lowered with the **scalar lane** path (no reliance
on `pmulld`-style packed integer multiply in tier-0).

**Machine return convention (tier-0).** When a supported pattern returns a
vector SSA value, the **`ret` operand** is still the IR `ValueId` of that value,
but the emitted tier-0 code leaves the **bits of the vector in XMM0** at the
`ret` instruction (analogous to integer results living in RAX). Toolchains that
glue tier-0 blobs into a larger ABI must treat vector returns accordingly.

**Supported vector patterns (x86-64 tier-0).**

| Instructions in block (last is always `ret`) | Constraints |
|------------------------------------------------|-------------|
| `vload` → `ret` | Result `ValueId(0)`; one pointer operand; `ret` operand is `ValueId(0)`. |
| `vbroadcast` → `ret` | Result `ValueId(0)`; one **constant symbol** operand whose type is the **lane** scalar (`i32`/`i64`/`f32`/`f64`); `ret` operand is `ValueId(0)`. |
| `vbroadcast` → `vstore` → `ret` | `vbroadcast` result `ValueId(0)`; `vstore(ptr, ValueId(0))`; `vbroadcast` and `vstore` vector types must match; **`ret` must use the same pointer operand as the `vstore` address** (same as scalar `store`+`ret` idiom). |
| `vload` → `vstore` → `ret` | `vload` result `ValueId(0)`; `vstore(dst, ValueId(0))`; load and store vector types must match; **`ret` must use the same pointer operand as the `vstore` destination**. |
| `vbroadcast` → `vbroadcast` → `vadd` \| `vsub` \| `vmul` → `ret` | First splat → `ValueId(0)`, second → `ValueId(1)`; third instruction is `vadd`/`vsub`/`vmul` with operands `ValueId(0)`, `ValueId(1)` and result `ValueId(2)`; **`ret` operand is `ValueId(2)`**. All three data instructions share the same vector type. |

Memory metadata (`mem_flags`, `mem_order`, `mem_align`) on `vload`/`vstore` follow
the same instruction encoding as scalar loads/stores; the verifier continues to
enforce alignment rules for `vload`/`vstore` as described in the function-bodies
section above.

### x86-64 Tier-0 multi-block CFG, calls, and ABI (current)

Tier-0 may lower functions with **more than one basic block** when the CFG matches
the supported shapes below. **`phi` is not lowered yet** (multi-block functions that
contain any `phi` are rejected at codegen time). The entry block must be
**`BlockId(0)`**; block IDs must be unique.

**Supported terminators per block**

| Block shape | Meaning |
|-------------|---------|
| **Leaf** (ends in `ret`) | Same instruction-count / pattern rules as the historical **single-block** tier-0 body: 1 to 4 instructions ending in `ret`, or a single `ret ValueId(0)` when control arrives with **`i64` already in RAX** (used after `add`/`sub`/`mul` + `br`). |
| **`br`** only | Unconditional near `jmp` (32-bit displacement) to the target block. |
| **`i64` `add` / `sub` / `mul` + `br`** | Constant-symbol `add`/`sub`/`mul` with `ValueId(0)` and two symbol operands (same rules as the 2-instruction leaf form), result in RAX, then near `jmp` to the target block. |
| **`cmp` + `cond_br`** | Exactly two instructions: a tier-0-supported **`cmp_*`** producing **`i32` 0/1 in EAX** as `ValueId(k)` (same rules as existing compare lowering), then **`cond_br`** whose condition operand is **that same `ValueId(k)`**. Branch semantics: **`jnz` to the “then” block** if EAX is non-zero, then **`jmp` to the “else” block**. |

Branch displacements are **32-bit PC-relative** fixups after all blocks are laid out
in ascending **`BlockId`** order.

**`call` with arguments (System V AMD64).** Tier-0 places up to **six** trailing
**`Operand::Symbol`** arguments (each resolving to an **`i32` or `i64`** constant or
import) into **`RDI`, `RSI`, `RDX`, `RCX`, `R8`, `R9`** in order, then loads the
callee pointer into **`RAX`** and performs an indirect **`call *%rax`**. Floating-point
arguments in XMM registers are **not** implemented in this tier yet.

For feature families with compatibility fallback, codegen prefers a portable
lowering path on older subsets instead of emitting a subset-policy hard failure.

## Compatibility Model

### Backward Compatibility

- Readers must reject unsupported `version`.
- Readers must reject malformed bounds/alignment.
- Readers may ignore unknown `flags` bits only if explicitly documented safe.

### Forward Extensibility

- New section kinds must use new IDs (never repurpose old IDs).
- Existing field offsets/sizes are frozen for v1.
- Additive evolution path:
  - bump `version`
  - append optional records within existing sections
  - add new optional section kinds at end of directory

### Stability Constraints

- Section kind IDs are immutable after release.
- Header byte layout is immutable per version.
- Canonical section order for required sections is immutable per version.

## Validation Checklist (Reader)

1. Check minimum file length >= 32.
2. Validate magic/version/header_size/endianness.
3. Validate section directory bounds.
4. Decode each section entry and verify bounds + alignment.
5. Validate required section set and canonical order.
6. Validate section-local payload schemas.

## Why This Is Easy To Parse And Extend

- Parsing is linear and table-driven: header -> entries -> payload slices.
- No variable-width control metadata in the structural envelope.
- Extensibility is explicit through section IDs and version gating.
- Deterministic canonical ordering avoids fragile heuristics.
