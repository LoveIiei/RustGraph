// Copyright (c) 2026 RustGraph Contributors
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Graph node abstraction.
//!
//! A **node** is the fundamental unit of computation in a RustGraph.
//! Each node receives the current graph state, performs some (potentially
//! asynchronous) work, and returns the updated state.
//!
//! # Implementing a node
//!
//! There are two ways to provide node logic:
//!
//! 1. **Async functions / closures** — pass them directly to
//!    [`GraphBuilder::add_node`](crate::GraphBuilder::add_node).
//!    Internally they are wrapped in a [`FnNode`](FnNode).
//!
//! 2. **Trait objects** — implement [`Node`] on your own struct (useful when
//!    the node needs to hold configuration, API clients, etc.) and pass it to
//!    [`GraphBuilder::add_node_impl`](crate::GraphBuilder::add_node_impl).
//!
//! # Examples
//!
//! ## Using an async function
//!
//! ```
//! use rustgraph::{GraphError, GraphState};
//!
//! #[derive(Clone, Debug)]
//! struct MyState { counter: u32 }
//!
//! async fn increment(mut state: MyState) -> Result<MyState, GraphError> {
//!     state.counter += 1;
//!     Ok(state)
//! }
//! ```
//!
//! ## Implementing the `Node` trait
//!
//! ```
//! use async_trait::async_trait;
//! use rustgraph::{GraphError, GraphState, Node};
//!
//! #[derive(Clone, Debug)]
//! struct MyState { value: String }
//!
//! struct UpperCaseNode;
//!
//! #[async_trait]
//! impl Node<MyState> for UpperCaseNode {
//!     async fn process(&self, mut state: MyState) -> Result<MyState, GraphError> {
//!         state.value = state.value.to_uppercase();
//!         Ok(state)
//!     }
//! }
//! ```

use async_trait::async_trait;

use crate::error::GraphError;
use crate::state::GraphState;

/// Trait representing a single processing step within a graph.
///
/// Implementors receive the current state, perform work, and return the
/// (potentially modified) state.  All node operations are asynchronous to
/// accommodate I/O-bound work such as LLM API calls, database queries, or
/// network requests.
///
/// # Thread Safety
///
/// `Node` requires `Send + Sync` so that a compiled graph can be shared
/// across threads (e.g., behind an `Arc`) and invoked concurrently.
///
/// # Examples
///
/// ```
/// use async_trait::async_trait;
/// use rustgraph::{GraphError, Node};
///
/// #[derive(Clone)]
/// struct PingState { pings: u32 }
///
/// struct PingNode;
///
/// #[async_trait]
/// impl Node<PingState> for PingNode {
///     async fn process(&self, mut state: PingState) -> Result<PingState, GraphError> {
///         state.pings += 1;
///         Ok(state)
///     }
/// }
/// ```
#[async_trait]
pub trait Node<S: GraphState>: Send + Sync {
    /// Execute this node's logic.
    ///
    /// # Arguments
    ///
    /// * `state` — the current graph state, taken by value.
    ///
    /// # Returns
    ///
    /// The updated state on success, or a [`GraphError`] on failure.
    async fn process(&self, state: S) -> Result<S, GraphError>;
}

// ── FnNode: wraps an async Fn(S) -> Result<S, GraphError> ───────────

/// A wrapper that adapts an async function or closure into a [`Node`].
///
/// You will rarely construct this directly; instead, use
/// [`GraphBuilder::add_node`](crate::GraphBuilder::add_node) which creates
/// it for you.
pub struct FnNode<F> {
    pub(crate) func: F,
}

impl<F> FnNode<F> {
    /// Create a new `FnNode` wrapping the given async function.
    pub fn new(func: F) -> Self {
        Self { func }
    }
}

#[async_trait]
impl<S, F, Fut> Node<S> for FnNode<F>
where
    S: GraphState,
    F: Fn(S) -> Fut + Send + Sync,
    Fut: std::future::Future<Output = Result<S, GraphError>> + Send,
{
    async fn process(&self, state: S) -> Result<S, GraphError> {
        (self.func)(state).await
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Clone, Debug, PartialEq)]
    struct TestState {
        value: i32,
    }

    #[tokio::test]
    async fn fn_node_with_async_fn() {
        async fn add_one(mut state: TestState) -> Result<TestState, GraphError> {
            state.value += 1;
            Ok(state)
        }

        let node = FnNode::new(add_one);
        let result = node.process(TestState { value: 10 }).await.unwrap();
        assert_eq!(result.value, 11);
    }

    #[tokio::test]
    async fn fn_node_with_closure() {
        let node = FnNode::new(|mut state: TestState| async move {
            state.value *= 2;
            Ok(state)
        });

        let result = node.process(TestState { value: 5 }).await.unwrap();
        assert_eq!(result.value, 10);
    }

    #[tokio::test]
    async fn fn_node_propagates_error() {
        let node = FnNode::new(|_state: TestState| async move {
            Err(GraphError::Custom("test error".into()))
        });

        let err = node.process(TestState { value: 0 }).await.unwrap_err();
        assert_eq!(err, GraphError::Custom("test error".into()));
    }

    #[tokio::test]
    async fn trait_object_node() {
        struct DoubleNode;

        #[async_trait]
        impl Node<TestState> for DoubleNode {
            async fn process(&self, mut state: TestState) -> Result<TestState, GraphError> {
                state.value *= 2;
                Ok(state)
            }
        }

        let node: Box<dyn Node<TestState>> = Box::new(DoubleNode);
        let result = node.process(TestState { value: 7 }).await.unwrap();
        assert_eq!(result.value, 14);
    }

    #[test]
    fn fn_node_is_send_sync() {
        fn assert_send_sync<T: Send + Sync>() {}

        assert_send_sync::<FnNode<fn(TestState) -> std::pin::Pin<Box<dyn std::future::Future<Output = Result<TestState, GraphError>> + Send>>>>();
    }
}
