//! Errors returned by the codegen pipeline.

use std::fmt;

/// Failure while compiling IR to machine code.
///
/// This type is intentionally conservative: many IR programs are rejected as
/// [`CodegenError::Unsupported`] until lowering catches up with the verifier.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CodegenError {
    /// IR did not pass [`orchid_verify::Verifier::verify`].
    IrVerification(orchid_verify::VerifyError),
    /// Known-safe IR shape, but lowering is not implemented yet.
    Unsupported {
        function_name: String,
        message: String,
    },
}

impl CodegenError {
    pub(crate) fn unsupported(function_name: &str, message: impl Into<String>) -> Self {
        Self::Unsupported {
            function_name: function_name.to_string(),
            message: message.into(),
        }
    }
}

impl fmt::Display for CodegenError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            CodegenError::IrVerification(e) => {
                write!(f, "IR verification failed ({}): {}", e.code, e.message)
            }
            CodegenError::Unsupported {
                function_name,
                message,
            } => {
                if function_name.is_empty() {
                    write!(f, "unsupported for codegen: {message}")
                } else {
                    write!(f, "unsupported for codegen in `{function_name}`: {message}")
                }
            }
        }
    }
}

impl std::error::Error for CodegenError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        None
    }
}

impl From<orchid_verify::VerifyError> for CodegenError {
    fn from(value: orchid_verify::VerifyError) -> Self {
        CodegenError::IrVerification(value)
    }
}
