// Copyright (c) 2026 RustGraph Contributors
// SPDX-License-Identifier: MIT OR Apache-2.0

//! # RustGraph
//!
//! A high-performance, type-safe Rust implementation of
//! [LangGraph](https://langchain-ai.github.io/langgraph/) for building
//! **stateful, multi-actor LLM applications**.
//!
//! RustGraph provides a directed-graph execution engine where:
//!
//! * **Nodes** are async functions (or trait implementations) that process state.
//! * **Edges** define the control flow — direct links or conditional routers.
//! * **State** is a user-defined type that flows through the graph.
//! * **Checkpointing** enables state persistence and resumability.
//! * **Cycles** are first-class: conditional edges can loop back to earlier
//!   nodes, bounded by a configurable recursion limit.
//!
//! ## Quick Start
//!
//! ```rust
//! use rustgraph::prelude::*;
//!
//! #[derive(Clone, Debug)]
//! struct MyState {
//!     counter: u32,
//!     should_continue: bool,
//! }
//!
//! async fn increment(mut state: MyState) -> Result<MyState, GraphError> {
//!     state.counter += 1;
//!     state.should_continue = state.counter < 3;
//!     Ok(state)
//! }
//!
//! fn router(state: &MyState) -> String {
//!     if state.should_continue {
//!         "continue".to_string()
//!     } else {
//!         "done".to_string()
//!     }
//! }
//!
//! #[tokio::main]
//! async fn main() -> Result<(), GraphError> {
//!     let mut builder = GraphBuilder::<MyState>::new();
//!     builder
//!         .add_node("increment", increment)?
//!         .add_edge(START, "increment")
//!         .add_conditional_edge(
//!             "increment",
//!             router,
//!             &[("continue", "increment"), ("done", END)],
//!         );
//!
//!     let graph = builder.compile()?;
//!     let result = graph
//!         .invoke(MyState {
//!             counter: 0,
//!             should_continue: true,
//!         })
//!         .await?;
//!
//!     assert_eq!(result.counter, 3);
//!     Ok(())
//! }
//! ```
//!
//! ## Architecture Overview
//!
//! ```text
//! ┌──────────────────────────────────────────────┐
//! │                GraphBuilder<S>                │
//! │  ┌────────┐  ┌────────┐  ┌──────────────┐   │
//! │  │ Nodes  │  │ Edges  │  │ Checkpointer │   │
//! │  └────────┘  └────────┘  └──────────────┘   │
//! │                    │                         │
//! │               compile()                      │
//! │                    ▼                         │
//! │           CompiledGraph<S>                   │
//! │   invoke() / stream() / invoke_with_thread() │
//! └──────────────────────────────────────────────┘
//! ```
//!
//! ## Module Guide
//!
//! | Module | Purpose |
//! |---|---|
//! | [`state`] | The [`GraphState`] trait — any `Clone + Send + Sync + 'static` type. |
//! | [`node`] | The [`Node`] trait and [`FnNode`](node::FnNode) wrapper. |
//! | [`edge`] | [`EdgeCondition`](edge::EdgeCondition) trait, [`DirectEdge`](edge::DirectEdge), [`ConditionalEdge`](edge::ConditionalEdge), [`START`]/[`END`]. |
//! | [`graph`] | [`GraphBuilder`] — construct and validate a graph. |
//! | [`engine`] | [`CompiledGraph`] — execute a compiled graph. |
//! | [`checkpoint`] | [`Checkpointer`](checkpoint::Checkpointer) trait and [`InMemoryCheckpointer`](checkpoint::InMemoryCheckpointer). |
//! | [`error`] | [`GraphError`] — comprehensive error enum. |
//!
//! ## Design Principles
//!
//! 1. **Zero-cost abstractions** — generics, not dynamic dispatch (except at
//!    the graph boundary where trait objects are necessary).
//! 2. **Async-first** — all node execution is `async` with `tokio`.
//! 3. **Thread-safe by default** — everything is `Send + Sync`.
//! 4. **No `unwrap()` / `expect()`** — all errors propagate via `Result`.
//! 5. **Extensible** — implement [`Node`] or [`EdgeCondition`](edge::EdgeCondition)
//!    to plug in custom logic.

#![warn(missing_docs)]

pub mod checkpoint;
pub mod edge;
pub mod engine;
pub mod error;
pub mod graph;
pub mod node;
pub mod state;

// ── Re-exports ──────────────────────────────────────────────────────

pub use edge::{END, START};
pub use engine::{CompiledGraph, GraphEvent};
pub use error::GraphError;
pub use graph::GraphBuilder;
pub use node::Node;
pub use state::GraphState;

/// Convenience re-exports for common usage.
///
/// ```
/// use rustgraph::prelude::*;
/// ```
pub mod prelude {
    //! Re-exports the most commonly used types and traits.

    pub use crate::checkpoint::{Checkpoint, Checkpointer, InMemoryCheckpointer};
    pub use crate::edge::{ConditionalEdge, DirectEdge, EdgeCondition, END, START};
    pub use crate::engine::{CompiledGraph, GraphEvent};
    pub use crate::error::GraphError;
    pub use crate::graph::GraphBuilder;
    pub use crate::node::{FnNode, Node};
    pub use crate::state::GraphState;
}
