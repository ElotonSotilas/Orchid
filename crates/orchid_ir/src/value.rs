//! Value handles used by instructions and blocks.

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ValueId(pub usize);

#[cfg(test)]
mod tests {
    use super::ValueId;

    #[test]
    fn value_id_wraps_index() {
        let id = ValueId(3);
        assert_eq!(id.0, 3);
    }
}
