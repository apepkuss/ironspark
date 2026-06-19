//! Runtime dtype boundary.

/// Element type used by runtime tensors.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DType {
    F32,
}

impl DType {
    /// Byte width for one element of this dtype.
    pub fn byte_size(self) -> usize {
        match self {
            Self::F32 => std::mem::size_of::<f32>(),
        }
    }
}
