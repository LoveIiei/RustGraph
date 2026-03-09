// Copyright (c) 2026 RustGraph Contributors
// SPDX-License-Identifier: MIT OR Apache-2.0

//! The [`GraphState`] trait — the contract every user-defined state type must satisfy.
//!
//! RustGraph is generic over the state type `S` that flows through a graph.
//! Any type that is `Clone + Send + Sync + 'static` automatically implements
//! [`GraphState`] via the blanket implementation, so in practice you only need to
//! `#[derive(Clone)]` on your struct and you're good to go.
//!
//! # Examples
//!
//! ```
//! // Any Clone + Send + Sync + 'static type satisfies GraphState automatically.
//! #[derive(Clone, Debug)]
//! struct AgentState {
//!     messages: Vec<String>,
//!     turn: u32,
//! }
//!
//! // No manual impl needed — the blanket impl handles it.
//! fn assert_graph_state<S: rustgraph::GraphState>() {}
//! assert_graph_state::<AgentState>();
//! ```

/// Marker trait for types that can serve as the state flowing through a
/// [`CompiledGraph`](crate::CompiledGraph).
///
/// A blanket implementation covers every type that is
/// `Clone + Send + Sync + 'static`, so you never need to implement this
/// trait manually.
///
/// # Required Bounds
///
/// | Bound | Why |
/// |---|---|
/// | `Clone` | State is cloned for checkpointing and event streaming. |
/// | `Send`  | State is sent across `await` points and potentially across threads. |
/// | `Sync`  | The compiled graph may be shared behind an `Arc` for concurrent invocations. |
/// | `'static` | Nodes and edges are stored as trait objects; the state must outlive any borrow. |
pub trait GraphState: Clone + Send + Sync + 'static {}

/// Blanket implementation: every `Clone + Send + Sync + 'static` type is a
/// valid graph state.
impl<T> GraphState for T where T: Clone + Send + Sync + 'static {}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Clone, Debug)]
    struct SimpleState {
        _value: i32,
    }

    #[derive(Clone)]
    struct UnitState;

    fn assert_graph_state<S: GraphState>() {}

    #[test]
    fn simple_struct_satisfies_graph_state() {
        assert_graph_state::<SimpleState>();
    }

    #[test]
    fn unit_struct_satisfies_graph_state() {
        assert_graph_state::<UnitState>();
    }

    #[test]
    fn primitive_satisfies_graph_state() {
        assert_graph_state::<u64>();
        assert_graph_state::<String>();
    }

    #[test]
    fn vec_satisfies_graph_state() {
        assert_graph_state::<Vec<String>>();
    }
}
