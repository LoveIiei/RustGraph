// Copyright (c) 2026 RustGraph Contributors
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Checkpointing — persist and restore graph state between node executions.
//!
//! A **checkpoint** is a snapshot of the graph state at a particular step in
//! execution.  Checkpoints enable:
//!
//! * **Resumability** — pick up a partially completed run.
//! * **Auditability** — inspect the state at every step after execution.
//! * **Time-travel debugging** — replay from any saved point.
//!
//! # Using Checkpoints
//!
//! 1. Implement or use the built-in [`InMemoryCheckpointer`].
//! 2. Attach it to the graph builder via
//!    [`GraphBuilder::with_checkpointer`](crate::GraphBuilder::with_checkpointer).
//! 3. Call [`CompiledGraph::invoke_with_thread`](crate::CompiledGraph::invoke_with_thread)
//!    with a thread identifier to enable checkpoint persistence.
//!
//! ```
//! # // This is a conceptual example; see the integration test for a working demo.
//! use rustgraph::checkpoint::InMemoryCheckpointer;
//! use rustgraph::{GraphBuilder, START, END};
//!
//! #[derive(Clone)]
//! struct MyState { step: u32 }
//!
//! # async fn demo() -> Result<(), rustgraph::GraphError> {
//! let mut builder = GraphBuilder::<MyState>::new();
//! builder
//!     .add_node("a", |mut s: MyState| async move { s.step += 1; Ok(s) })?
//!     .add_edge(START, "a")
//!     .add_edge("a", END)
//!     .with_checkpointer(InMemoryCheckpointer::new());
//!
//! let graph = builder.compile()?;
//! let result = graph.invoke_with_thread(MyState { step: 0 }, "thread-1").await?;
//! # Ok(())
//! # }
//! ```

use async_trait::async_trait;

use crate::error::GraphError;
use crate::state::GraphState;

/// Unique identifier for a logical execution thread / conversation.
///
/// Using different thread IDs allows multiple independent runs to be
/// checkpointed in the same [`Checkpointer`] without collisions.
pub type ThreadId = String;

/// A snapshot of graph state captured after a node execution.
///
/// Checkpoints are created automatically by the execution engine when a
/// [`Checkpointer`] is configured and a `thread_id` is provided.
#[derive(Debug, Clone)]
pub struct Checkpoint<S: GraphState> {
    /// The thread / conversation this checkpoint belongs to.
    pub thread_id: ThreadId,
    /// The name of the node that was just executed.
    pub node_name: String,
    /// Zero-based step index within this run.
    pub step: usize,
    /// The state captured *after* the node execution completed.
    pub state: S,
}

/// Trait for persisting graph state between node executions.
///
/// Implement this trait to save checkpoints to a database, file system, or
/// any other durable storage.  The built-in [`InMemoryCheckpointer`] is
/// suitable for testing and ephemeral workloads.
///
/// All methods are asynchronous to support non-blocking I/O backends
/// (e.g., async database drivers).
///
/// # Thread Safety
///
/// Implementations must be `Send + Sync` so the compiled graph (which holds
/// an `Arc<dyn Checkpointer>`) can be invoked from multiple threads.
///
/// # Examples
///
/// ```
/// use async_trait::async_trait;
/// use rustgraph::checkpoint::{Checkpoint, Checkpointer};
/// use rustgraph::{GraphError, GraphState};
///
/// struct NoOpCheckpointer;
///
/// #[async_trait]
/// impl<S: GraphState> Checkpointer<S> for NoOpCheckpointer {
///     async fn save(&self, _cp: Checkpoint<S>) -> Result<(), GraphError> { Ok(()) }
///     async fn load(&self, _tid: &str) -> Result<Option<Checkpoint<S>>, GraphError> { Ok(None) }
///     async fn list(&self, _tid: &str) -> Result<Vec<Checkpoint<S>>, GraphError> { Ok(vec![]) }
/// }
/// ```
#[async_trait]
pub trait Checkpointer<S: GraphState>: Send + Sync {
    /// Persist a checkpoint.
    ///
    /// Called once after every successful node execution when a `thread_id`
    /// has been supplied.
    async fn save(&self, checkpoint: Checkpoint<S>) -> Result<(), GraphError>;

    /// Load the most recent checkpoint for the given thread.
    ///
    /// Returns `None` if no checkpoints exist for this thread.
    async fn load(&self, thread_id: &str) -> Result<Option<Checkpoint<S>>, GraphError>;

    /// List all checkpoints for the given thread, ordered by step (ascending).
    async fn list(&self, thread_id: &str) -> Result<Vec<Checkpoint<S>>, GraphError>;
}

// ── InMemoryCheckpointer ────────────────────────────────────────────

/// A simple in-memory checkpointer backed by a `tokio::sync::RwLock<Vec<…>>`.
///
/// Suitable for testing, development, and short-lived processes where
/// durability is not required.
///
/// # Examples
///
/// ```
/// use rustgraph::checkpoint::InMemoryCheckpointer;
///
/// #[derive(Clone)]
/// struct MyState { value: i32 }
///
/// let cp: InMemoryCheckpointer<MyState> = InMemoryCheckpointer::new();
/// ```
pub struct InMemoryCheckpointer<S: GraphState> {
    store: tokio::sync::RwLock<Vec<Checkpoint<S>>>,
}

impl<S: GraphState> InMemoryCheckpointer<S> {
    /// Create a new, empty in-memory checkpointer.
    pub fn new() -> Self {
        Self {
            store: tokio::sync::RwLock::new(Vec::new()),
        }
    }
}

impl<S: GraphState> Default for InMemoryCheckpointer<S> {
    fn default() -> Self {
        Self::new()
    }
}

#[async_trait]
impl<S: GraphState> Checkpointer<S> for InMemoryCheckpointer<S> {
    async fn save(&self, checkpoint: Checkpoint<S>) -> Result<(), GraphError> {
        let mut store = self.store.write().await;
        store.push(checkpoint);
        Ok(())
    }

    async fn load(&self, thread_id: &str) -> Result<Option<Checkpoint<S>>, GraphError> {
        let store = self.store.read().await;
        let last = store
            .iter()
            .filter(|c| c.thread_id == thread_id)
            .last()
            .cloned();
        Ok(last)
    }

    async fn list(&self, thread_id: &str) -> Result<Vec<Checkpoint<S>>, GraphError> {
        let store = self.store.read().await;
        let filtered: Vec<Checkpoint<S>> = store
            .iter()
            .filter(|c| c.thread_id == thread_id)
            .cloned()
            .collect();
        Ok(filtered)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Clone, Debug, PartialEq)]
    struct S {
        value: i32,
    }

    fn make_checkpoint(thread: &str, node: &str, step: usize, value: i32) -> Checkpoint<S> {
        Checkpoint {
            thread_id: thread.to_string(),
            node_name: node.to_string(),
            step,
            state: S { value },
        }
    }

    #[tokio::test]
    async fn save_and_load_latest() {
        let cp = InMemoryCheckpointer::<S>::new();
        cp.save(make_checkpoint("t1", "a", 0, 1)).await.unwrap();
        cp.save(make_checkpoint("t1", "b", 1, 2)).await.unwrap();

        let latest = cp.load("t1").await.unwrap().unwrap();
        assert_eq!(latest.node_name, "b");
        assert_eq!(latest.step, 1);
        assert_eq!(latest.state.value, 2);
    }

    #[tokio::test]
    async fn load_returns_none_for_unknown_thread() {
        let cp = InMemoryCheckpointer::<S>::new();
        assert!(cp.load("nonexistent").await.unwrap().is_none());
    }

    #[tokio::test]
    async fn list_returns_ordered_checkpoints() {
        let cp = InMemoryCheckpointer::<S>::new();
        cp.save(make_checkpoint("t1", "a", 0, 10)).await.unwrap();
        cp.save(make_checkpoint("t1", "b", 1, 20)).await.unwrap();
        cp.save(make_checkpoint("t2", "a", 0, 99)).await.unwrap();
        cp.save(make_checkpoint("t1", "c", 2, 30)).await.unwrap();

        let t1_list = cp.list("t1").await.unwrap();
        assert_eq!(t1_list.len(), 3);
        assert_eq!(t1_list[0].state.value, 10);
        assert_eq!(t1_list[1].state.value, 20);
        assert_eq!(t1_list[2].state.value, 30);

        let t2_list = cp.list("t2").await.unwrap();
        assert_eq!(t2_list.len(), 1);
        assert_eq!(t2_list[0].state.value, 99);
    }

    #[tokio::test]
    async fn list_empty_thread() {
        let cp = InMemoryCheckpointer::<S>::new();
        assert!(cp.list("empty").await.unwrap().is_empty());
    }
}
