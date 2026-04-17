//! Verification rule definitions.

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Rule {
    ModuleHasUniqueFunctionNames,
    FunctionBlocksEndWithTerminator,
}

pub fn default_rules() -> &'static [Rule] {
    &[
        Rule::ModuleHasUniqueFunctionNames,
        Rule::FunctionBlocksEndWithTerminator,
    ]
}

#[cfg(test)]
mod tests {
    use super::default_rules;

    #[test]
    fn default_rule_set_is_not_empty() {
        assert!(!default_rules().is_empty());
    }
}
