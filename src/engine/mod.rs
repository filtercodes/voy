mod engine;
mod hash;

#[cfg(test)]
mod tests;

pub use self::engine::{add_batch, add_single_embedding, clear, remove_single_embedding, search, size, Index, Query};
pub use hash::hash;
