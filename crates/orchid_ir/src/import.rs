//! Imported values (graph nodes) available to functions.

use crate::types::Type;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ImportedValue {
    source_module: String,
    symbol: String,
    ty: Type,
}

impl ImportedValue {
    pub fn new(
        source_module: impl Into<String>,
        symbol: impl Into<String>,
        ty: Type,
    ) -> Self {
        Self {
            source_module: source_module.into(),
            symbol: symbol.into(),
            ty,
        }
    }

    pub fn source_module(&self) -> &str {
        &self.source_module
    }

    pub fn symbol(&self) -> &str {
        &self.symbol
    }

    pub fn ty(&self) -> Type {
        self.ty
    }
}

#[cfg(test)]
mod tests {
    use super::ImportedValue;
    use crate::types::Type;

    #[test]
    fn imported_value_round_trip() {
        let imported = ImportedValue::new("std.math", "pi", Type::F64);
        assert_eq!(imported.source_module(), "std.math");
        assert_eq!(imported.symbol(), "pi");
        assert_eq!(imported.ty(), Type::F64);
    }
}
