//! Effect summaries for IR instructions.
//!
//! This is intentionally conservative and tag-driven for now.
//! It provides a single "side-effect boundary" model that optimizers can
//! later use for legality checks (reordering, speculation, invalidation, etc.).

use crate::graph::{SymbolTag, SymbolGraph};
use crate::instruction::{Instruction, Opcode, Operand};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CallEffectKind {
    Pure,
    MayRead,
    MayWrite,
    MayReadWrite,
    Unknown,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BarrierClass {
    /// No observable boundary for reordering (within a basic block).
    None,
    /// Memory ordering boundary (conservative without aliasing).
    Memory,
    /// Full boundary (unknown or write-like effects).
    Full,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct EffectFlags(pub u8);

impl EffectFlags {
    pub const MAY_READ_MEM: Self = Self(1 << 0);
    pub const MAY_WRITE_MEM: Self = Self(1 << 1);
    pub const OTHER_SIDE_EFFECTS: Self = Self(1 << 2);

    pub fn contains(self, other: Self) -> bool {
        (self.0 & other.0) != 0
    }
}

impl std::ops::BitOr for EffectFlags {
    type Output = Self;
    fn bitor(self, rhs: Self) -> Self::Output {
        Self(self.0 | rhs.0)
    }
}

impl std::ops::BitOrAssign for EffectFlags {
    fn bitor_assign(&mut self, rhs: Self) {
        self.0 |= rhs.0;
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InstructionEffect {
    pub flags: EffectFlags,
    pub barrier: BarrierClass,
}

impl Default for InstructionEffect {
    fn default() -> Self {
        Self {
            flags: EffectFlags::default(),
            barrier: BarrierClass::None,
        }
    }
}

/// Reserved symbol tag key that describes what memory the callee `Call` may interact with.
pub const TAG_CALL_EFFECT_KIND_KEY: &str = "call.effect_kind";
/// Reserved symbol tag key that describes the optimizer barrier class for the call.
pub const TAG_CALL_BARRIER_KEY: &str = "call.barrier";

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CallEffectTagError {
    InvalidEffectKindValue { value: String },
    InvalidBarrierValue { value: String },
}

fn parse_call_effect_kind_value(value: &str) -> Result<CallEffectKind, CallEffectTagError> {
    match value {
        "pure" => Ok(CallEffectKind::Pure),
        "read" => Ok(CallEffectKind::MayRead),
        "write" => Ok(CallEffectKind::MayWrite),
        "readwrite" => Ok(CallEffectKind::MayReadWrite),
        "unknown" => Ok(CallEffectKind::Unknown),
        other => Err(CallEffectTagError::InvalidEffectKindValue {
            value: other.to_string(),
        }),
    }
}

fn parse_barrier_value(value: &str) -> Result<BarrierClass, CallEffectTagError> {
    match value {
        "none" => Ok(BarrierClass::None),
        "memory" => Ok(BarrierClass::Memory),
        "full" => Ok(BarrierClass::Full),
        other => Err(CallEffectTagError::InvalidBarrierValue {
            value: other.to_string(),
        }),
    }
}

/// Computes the effect kind for a call from reserved `SymbolTag`s.
///
/// Missing tags are allowed and default to `Unknown` + conservative barriers.
pub fn call_effect_kind_from_symbol_tags(tags: &[SymbolTag]) -> Result<CallEffectKind, CallEffectTagError> {
    let mut effect_kind: Option<CallEffectKind> = None;

    for tag in tags {
        if tag.key == TAG_CALL_EFFECT_KIND_KEY {
            effect_kind = Some(parse_call_effect_kind_value(&tag.value)?);
        }
    }

    Ok(effect_kind.unwrap_or(CallEffectKind::Unknown))
}

/// Computes the optimizer barrier for the call from reserved `SymbolTag`s.
///
/// If `call.barrier` is missing, the barrier defaults based on `call.effect_kind`.
pub fn call_barrier_from_symbol_tags(
    tags: &[SymbolTag],
    effect_kind: CallEffectKind,
) -> Result<BarrierClass, CallEffectTagError> {
    for tag in tags {
        if tag.key == TAG_CALL_BARRIER_KEY {
            return parse_barrier_value(&tag.value);
        }
    }

    Ok(match effect_kind {
        CallEffectKind::Pure => BarrierClass::None,
        CallEffectKind::MayRead => BarrierClass::Memory,
        CallEffectKind::MayWrite => BarrierClass::Full,
        CallEffectKind::MayReadWrite => BarrierClass::Full,
        CallEffectKind::Unknown => BarrierClass::Full,
    })
}

/// Converts the call effect summary into conservative effect flags.
fn flags_from_call_effect_kind(effect_kind: CallEffectKind) -> EffectFlags {
    match effect_kind {
        CallEffectKind::Pure => EffectFlags::default(),
        CallEffectKind::MayRead => EffectFlags::MAY_READ_MEM,
        CallEffectKind::MayWrite => EffectFlags::MAY_WRITE_MEM,
        CallEffectKind::MayReadWrite => EffectFlags::MAY_READ_MEM | EffectFlags::MAY_WRITE_MEM,
        CallEffectKind::Unknown => {
            EffectFlags::MAY_READ_MEM | EffectFlags::MAY_WRITE_MEM | EffectFlags::OTHER_SIDE_EFFECTS
        }
    }
}

/// Computes a conservative instruction effect summary.
///
/// Notes:
/// - For now, this is tag-driven for `Call`.
/// - `Load`/`Store`/`VLoad`/`VStore` effects are driven by `Instruction.mem_flags/mem_order` (see verifier).
/// - For non-memory/value ops, we currently assume `None`.
pub fn compute_instruction_effect(
    graph: &SymbolGraph,
    instruction: &Instruction,
) -> InstructionEffect {
    match instruction.opcode {
        Opcode::Load => {
            let volatile = (instruction.mem_flags & 0b01) != 0;
            let atomic = (instruction.mem_flags & 0b10) != 0;

            let flags = EffectFlags::MAY_READ_MEM;
            let barrier = if volatile {
                BarrierClass::Full
            } else if atomic && instruction.mem_order == 4 {
                BarrierClass::Full
            } else {
                BarrierClass::Memory
            };

            InstructionEffect { flags, barrier }
        }
        Opcode::Store => {
            let volatile = (instruction.mem_flags & 0b01) != 0;
            let atomic = (instruction.mem_flags & 0b10) != 0;

            let flags = EffectFlags::MAY_WRITE_MEM;
            let barrier = if volatile {
                BarrierClass::Full
            } else if atomic && instruction.mem_order == 4 {
                BarrierClass::Full
            } else {
                BarrierClass::Full
            };

            InstructionEffect { flags, barrier }
        }
        Opcode::VLoad => {
            let volatile = (instruction.mem_flags & 0b01) != 0;
            let atomic = (instruction.mem_flags & 0b10) != 0;

            let flags = EffectFlags::MAY_READ_MEM;
            let barrier = if volatile {
                BarrierClass::Full
            } else if atomic && instruction.mem_order == 4 {
                BarrierClass::Full
            } else {
                BarrierClass::Memory
            };

            InstructionEffect { flags, barrier }
        }
        Opcode::VStore => {
            let volatile = (instruction.mem_flags & 0b01) != 0;
            let atomic = (instruction.mem_flags & 0b10) != 0;

            let flags = EffectFlags::MAY_WRITE_MEM;
            let barrier = if volatile {
                BarrierClass::Full
            } else if atomic && instruction.mem_order == 4 {
                BarrierClass::Full
            } else {
                BarrierClass::Full
            };

            InstructionEffect { flags, barrier }
        }
        Opcode::AtomicAdd | Opcode::AtomicSub | Opcode::CmpXchg => {
            let volatile = (instruction.mem_flags & 0b01) != 0;
            let atomic = (instruction.mem_flags & 0b10) != 0;

            let flags = EffectFlags::MAY_READ_MEM | EffectFlags::MAY_WRITE_MEM;
            let barrier = if volatile {
                BarrierClass::Full
            } else if atomic && instruction.mem_order == 4 {
                BarrierClass::Full
            } else {
                BarrierClass::Memory
            };

            InstructionEffect { flags, barrier }
        }
        Opcode::Call => {
            let callee = match instruction.operands.get(0) {
                Some(Operand::Symbol(id)) => *id,
                _ => return InstructionEffect::default(),
            };

            // Look up callee tags.
            let callee_node = graph.symbols().iter().find(|n| n.id() == callee);
            let tags = callee_node.map(|n| n.tags()).unwrap_or(&[]);

            let effect_kind = call_effect_kind_from_symbol_tags(tags).unwrap_or(CallEffectKind::Unknown);
            let barrier = call_barrier_from_symbol_tags(tags, effect_kind)
                .unwrap_or(BarrierClass::Full);

            let flags = flags_from_call_effect_kind(effect_kind);
            InstructionEffect { flags, barrier }
        }
        _ => InstructionEffect::default(),
    }
}

/// Convenience function: parse reserved call tags and produce an `InstructionEffect`.
pub fn call_effect_from_symbol_tags(tags: &[SymbolTag]) -> Result<InstructionEffect, CallEffectTagError> {
    let effect_kind = call_effect_kind_from_symbol_tags(tags)?;
    let barrier = call_barrier_from_symbol_tags(tags, effect_kind)?;
    let flags = flags_from_call_effect_kind(effect_kind);
    Ok(InstructionEffect { flags, barrier })
}

