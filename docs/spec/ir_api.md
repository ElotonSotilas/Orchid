# Orchid IR API Guide (Draft)

Orchid exposes a Rust library API for building IR in memory.

## Initial Builder Flow

1. Create `IrBuilder`.
2. Add a function and keep its `FunctionId`.
3. Add blocks with `append_block(function_id)` and keep `BlockId`.
4. Emit instructions with `append_instruction(function_id, block_id, instruction)`.
4. Validate with `orchid_verify`.
5. Serialize with `orchid_binfmt`.

## Invariant Model

- Function/block/value IDs are typed handle wrappers.
- Builder rejects unknown function/block IDs.
- Builder rejects appending instructions after a terminator.
- Verifier enforces structural correctness independent of builder usage.

## Instruction Semantics Notes (Draft)

### `CondBr`
- `Opcode::CondBr` expects:
  - `operands[0]` = condition (must be `i32` or `i64`)
  - `operands[1]` = `then` block label
  - `operands[2]` = `else` block label

### `Select`
- `Opcode::Select` is a dataflow mux:
  - `operands[0]` = condition (must be `i32` or `i64`)
  - `operands[1]` = `then` value
  - `operands[2]` = `else` value
- `Select` result type must match both arm value operand types.
