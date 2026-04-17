//! Structured verification error reporting.

pub mod code {
    pub const MODULE_NAME_EMPTY: &str = "E0001";

    pub const DUPLICATE_FUNCTION_NAME: &str = "E0100";
    pub const FUNCTION_HAS_NO_BLOCKS: &str = "E0101";

    pub const EMPTY_BLOCK: &str = "E0200";
    pub const BLOCK_MISSING_TERMINATOR: &str = "E0201";
    pub const BLOCK_INSTRUCTION_AFTER_TERMINATOR: &str = "E0202";

    pub const OPCODE_OPERAND_ARITY: &str = "E0300";
    pub const ARITHMETIC_RESULT_TYPE_INVALID: &str = "E0301";
    pub const TERMINATOR_RESULT_TYPE_INVALID: &str = "E0302";
    pub const BRANCH_RESULT_TYPE_INVALID: &str = "E0303";
    pub const OPERAND_KIND_INVALID: &str = "E0304";
    pub const BRANCH_TARGET_UNKNOWN: &str = "E0305";
    pub const PHI_RESULT_TYPE_INVALID: &str = "E0306";
    pub const PHI_OPERAND_SHAPE_INVALID: &str = "E0307";
    pub const PHI_INCOMING_COUNT_MISMATCH: &str = "E0308";
    pub const PHI_INCOMING_NOT_PREDECESSOR: &str = "E0309";
    pub const PHI_POSITION_INVALID: &str = "E0310";
    pub const VALUE_REDEFINED: &str = "E0311";
    pub const VALUE_USE_NOT_DOMINATED: &str = "E0312";
    pub const RESULT_PRESENCE_INVALID: &str = "E0313";
    pub const UNDEFINED_VALUE_USE: &str = "E0314";
    pub const CALL_CALLEE_NOT_FUNCTION: &str = "E0315";
    pub const CALL_EFFECT_TAG_INVALID: &str = "E0316";
    pub const COND_BR_CONDITION_TYPE_INVALID: &str = "E0317";
    pub const SELECT_CONDITION_TYPE_INVALID: &str = "E0318";
    pub const SELECT_ARM_TYPE_MISMATCH: &str = "E0319";
    pub const CONSTANT_BYTES_TYPE_INVALID: &str = "E0320";
}

#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct VerifyLocation {
    pub function_name: Option<String>,
    pub function_index: Option<usize>,
    pub block_index: Option<usize>,
    pub instruction_index: Option<usize>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VerifyError {
    pub code: &'static str,
    pub message: String,
    pub location: Option<VerifyLocation>,
}

impl VerifyError {
    pub fn new(code: &'static str, message: impl Into<String>) -> Self {
        Self {
            code,
            message: message.into(),
            location: None,
        }
    }

    pub fn with_location(mut self, location: VerifyLocation) -> Self {
        self.location = Some(location);
        self
    }
}

#[cfg(test)]
mod tests {
    use super::{VerifyError, VerifyLocation, code};

    #[test]
    fn error_contains_code() {
        let error = VerifyError::new(code::MODULE_NAME_EMPTY, "invalid module");
        assert_eq!(error.code, code::MODULE_NAME_EMPTY);
    }

    #[test]
    fn error_can_attach_location() {
        let error = VerifyError::new(code::EMPTY_BLOCK, "empty").with_location(VerifyLocation {
            function_name: Some("f".to_string()),
            function_index: Some(0),
            block_index: Some(1),
            instruction_index: None,
        });
        assert!(error.location.is_some());
    }
}
