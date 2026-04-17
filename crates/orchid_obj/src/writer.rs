//! Object buffer writer interface.

#[derive(Debug, Default, Clone)]
pub struct ObjectBuffer {
    pub bytes: Vec<u8>,
}

impl ObjectBuffer {
    pub fn new() -> Self {
        Self { bytes: Vec::new() }
    }
}

#[cfg(test)]
mod tests {
    use super::ObjectBuffer;

    #[test]
    fn new_buffer_starts_empty() {
        let buffer = ObjectBuffer::new();
        assert!(buffer.bytes.is_empty());
    }
}
