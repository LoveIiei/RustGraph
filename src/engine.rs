// Copyright (c) 2026 RustGraph Contributors
// SPDX-License-Identifier: MIT OR Apache-2.0

//! The execution engine — [`CompiledGraph`] and [`GraphEvent`].
//!
//! A `CompiledGraph` is produced by
//! [`GraphBuilder::compile`](crate::GraphBuilder::compile) and is the
//! primary way to **run** a graph.  It is immutable, `Send + Sync`, and
//! safe to wrap in an `Arc` for concurrent use.
//!
//! # Execution Model
//!
//! ```text
//! START ──edge──► node_1 ──edge──► node_2 ──edge──► … ──edge──► END
//!                  ▲                                    │
//!                  └──────── conditional cycle ──────────┘
//! ```
//!
//! The engine follows a simple loop:
//!
//! 1. Resolve the outgoing edge of the current position to determine the
//!    **next node**.
//! 2. If the next node is [`END`](crate::END), return the state.
//! 3. Execute the node's [`process`](crate::Node::process) method.
//! 4. Optionally save a checkpoint.
//! 5. Optionally emit a [`GraphEvent`].
//! 6. Increment the step counter; if it exceeds
//!    `max_recursion_depth`, return an error.
//! 7. Go to step 1.
//!
//! # Examples
//!
//! ```
//! use rustgraph::{GraphBuilder, GraphError, START, END};
//!
//! #[derive(Clone, Debug)]
//! struct Acc { sum: i32 }
//!
//! # async fn demo() -> Result<(), GraphError> {
//! let mut b = GraphBuilder::<Acc>::new();
//! b.add_node("add_ten", |mut s: Acc| async move { s.sum += 10; Ok(s) })?
//!  .add_edge(START, "add_ten")
//!  .add_edge("add_ten", END);
//!
//! let graph = b.compile()?;
//! let result = graph.invoke(Acc { sum: 0 }).await?;
//! assert_eq!(result.sum, 10);
//! # Ok(())
//! # }
//! ```

use std::collections::HashMap;
use std::sync::Arc;

use tracing::{debug, info};

use crate::checkpoint::{Checkpoint, Checkpointer};
use crate::edge::{EdgeCondition, END, START};
use crate::error::GraphError;
use crate::node::Node;
use crate::state::GraphState;

/// An event emitted during streaming graph execution.
///
/// Each event captures the node that just executed, the step index, and the
/// state **after** that node ran.
///
/// # Examples
///
/// ```
/// use rustgraph::engine::GraphEvent;
///
/// fn handle_event(event: GraphEvent<Vec<String>>) {
///     println!("step {} — node {:?}", event.step, event.node);
/// }
/// ```
#[derive(Debug, Clone)]
pub struct GraphEvent<S: GraphState> {
    /// The name of the node that just finished executing.
    pub node: String,
    /// The 1-based step index within this run.
    pub step: usize,
    /// The graph state after the node executed.
    pub state: S,
}

/// A compiled, validated, and ready-to-execute state graph.
///
/// Obtained by calling [`GraphBuilder::compile`](crate::GraphBuilder::compile).
/// The compiled graph is immutable and fully thread-safe — wrap it in an
/// `Arc` to share across tasks and handlers.
///
/// # Execution Methods
///
/// | Method | Description |
/// |---|---|
/// | [`invoke`](Self::invoke) | Run to completion, return final state. |
/// | [`invoke_with_thread`](Self::invoke_with_thread) | Run with checkpointing enabled. |
/// | [`stream`](Self::stream) | Run with a per-step callback for observability. |
///
/// # Examples
///
/// ```
/// use rustgraph::{GraphBuilder, GraphError, START, END};
/// use std::sync::Arc;
///
/// #[derive(Clone)]
/// struct S { n: u32 }
///
/// # async fn demo() -> Result<(), GraphError> {
/// let mut b = GraphBuilder::<S>::new();
/// b.add_node("inc", |mut s: S| async move { s.n += 1; Ok(s) })?
///  .add_edge(START, "inc")
///  .add_edge("inc", END);
///
/// let graph = Arc::new(b.compile()?);
///
/// // Safe to invoke concurrently from multiple tasks:
/// let g1 = graph.clone();
/// let h1 = tokio::spawn(async move { g1.invoke(S { n: 0 }).await });
///
/// let g2 = graph.clone();
/// let h2 = tokio::spawn(async move { g2.invoke(S { n: 100 }).await });
///
/// let r1 = h1.await.unwrap()?;
/// let r2 = h2.await.unwrap()?;
/// assert_eq!(r1.n, 1);
/// assert_eq!(r2.n, 101);
/// # Ok(())
/// # }
/// ```
pub struct CompiledGraph<S: GraphState> {
    nodes: HashMap<String, Arc<dyn Node<S>>>,
    edges: HashMap<String, Box<dyn EdgeCondition<S>>>,
    max_recursion_depth: usize,
    checkpointer: Option<Arc<dyn Checkpointer<S>>>,
}

// Manual Send + Sync assertions.
// All contained types are Send + Sync:
//   - HashMap<String, Arc<dyn Node<S>>>: Node<S>: Send + Sync
//   - HashMap<String, Box<dyn EdgeCondition<S>>>: EdgeCondition<S>: Send + Sync
//   - Arc<dyn Checkpointer<S>>: Checkpointer<S>: Send + Sync
// We use unsafe impl to guarantee this at the type level for downstream users.
// SAFETY: all trait objects require Send + Sync in their trait bounds.
unsafe impl<S: GraphState> Send for CompiledGraph<S> {}
unsafe impl<S: GraphState> Sync for CompiledGraph<S> {}

impl<S: GraphState> CompiledGraph<S> {
    /// Construct a new `CompiledGraph`.
    ///
    /// This is `pub(crate)` because the only valid way to create one is via
    /// [`GraphBuilder::compile`](crate::GraphBuilder::compile).
    pub(crate) fn new(
        nodes: HashMap<String, Arc<dyn Node<S>>>,
        edges: HashMap<String, Box<dyn EdgeCondition<S>>>,
        max_recursion_depth: usize,
        checkpointer: Option<Arc<dyn Checkpointer<S>>>,
    ) -> Self {
        Self {
            nodes,
            edges,
            max_recursion_depth,
            checkpointer,
        }
    }

    /// Execute the graph to completion, returning the final state.
    ///
    /// This is the simplest invocation method.  No checkpoints are saved
    /// and no intermediate events are exposed.
    ///
    /// # Errors
    ///
    /// * [`GraphError::MaxRecursionDepthReached`] — too many steps.
    /// * [`GraphError::NodeExecutionFailed`] — a node returned an error.
    /// * [`GraphError::UnknownRouterKey`] — a conditional edge received an
    ///   unexpected routing key.
    ///
    /// # Examples
    ///
    /// ```
    /// use rustgraph::{GraphBuilder, GraphError, START, END};
    ///
    /// #[derive(Clone, Debug)]
    /// struct S { msg: String }
    ///
    /// # async fn demo() -> Result<(), GraphError> {
    /// let mut b = GraphBuilder::<S>::new();
    /// b.add_node("greet", |mut s: S| async move { s.msg = "hello".into(); Ok(s) })?
    ///  .add_edge(START, "greet")
    ///  .add_edge("greet", END);
    /// let graph = b.compile()?;
    ///
    /// let result = graph.invoke(S { msg: String::new() }).await?;
    /// assert_eq!(result.msg, "hello");
    /// # Ok(())
    /// # }
    /// ```
    pub async fn invoke(&self, initial_state: S) -> Result<S, GraphError> {
        self.execute_core(initial_state, None, None::<fn(GraphEvent<S>)>)
            .await
    }

    /// Execute the graph with checkpointing enabled.
    ///
    /// Requires a [`Checkpointer`] to have been attached during graph
    /// construction.  The `thread_id` scopes checkpoints so that multiple
    /// independent runs can coexist.
    ///
    /// If no checkpointer was attached, the graph still executes normally
    /// but no checkpoints are saved.
    ///
    /// # Examples
    ///
    /// ```
    /// use rustgraph::{GraphBuilder, GraphError, START, END};
    /// use rustgraph::checkpoint::InMemoryCheckpointer;
    ///
    /// #[derive(Clone, Debug)]
    /// struct S { step: u32 }
    ///
    /// # async fn demo() -> Result<(), GraphError> {
    /// let cp = InMemoryCheckpointer::<S>::new();
    /// // We need to keep a reference for later inspection.
    /// let cp_ref = std::sync::Arc::new(cp);
    ///
    /// let mut b = GraphBuilder::<S>::new();
    /// b.add_node("tick", |mut s: S| async move { s.step += 1; Ok(s) })?
    ///  .add_edge(START, "tick")
    ///  .add_edge("tick", END);
    /// // We can't use Arc<InMemoryCheckpointer> directly via with_checkpointer
    /// // because it expects an owned value; use a fresh one here.
    /// let mut b2 = GraphBuilder::<S>::new();
    /// b2.add_node("tick", |mut s: S| async move { s.step += 1; Ok(s) })?
    ///   .add_edge(START, "tick")
    ///   .add_edge("tick", END)
    ///   .with_checkpointer(InMemoryCheckpointer::new());
    /// let graph = b2.compile()?;
    /// let result = graph.invoke_with_thread(S { step: 0 }, "run-1").await?;
    /// assert_eq!(result.step, 1);
    /// # Ok(())
    /// # }
    /// ```
    pub async fn invoke_with_thread(
        &self,
        initial_state: S,
        thread_id: impl Into<String>,
    ) -> Result<S, GraphError> {
        self.execute_core(initial_state, Some(thread_id.into()), None::<fn(GraphEvent<S>)>)
            .await
    }

    /// Execute the graph while emitting a [`GraphEvent`] after each node
    /// execution via the provided callback.
    ///
    /// This is useful for building progress indicators, logging, or
    /// streaming intermediate results to a UI.
    ///
    /// # Examples
    ///
    /// ```
    /// use rustgraph::{GraphBuilder, GraphError, START, END};
    /// use rustgraph::engine::GraphEvent;
    ///
    /// #[derive(Clone, Debug)]
    /// struct S { n: u32 }
    ///
    /// # async fn demo() -> Result<(), GraphError> {
    /// let mut b = GraphBuilder::<S>::new();
    /// b.add_node("inc", |mut s: S| async move { s.n += 1; Ok(s) })?
    ///  .add_edge(START, "inc")
    ///  .add_edge("inc", END);
    /// let graph = b.compile()?;
    ///
    /// let mut events = Vec::new();
    /// let result = graph.stream(S { n: 0 }, |e: GraphEvent<S>| {
    ///     events.push(e);
    /// }).await?;
    ///
    /// assert_eq!(result.n, 1);
    /// assert_eq!(events.len(), 1);
    /// assert_eq!(events[0].node, "inc");
    /// # Ok(())
    /// # }
    /// ```
    pub async fn stream<F>(
        &self,
        initial_state: S,
        on_event: F,
    ) -> Result<S, GraphError>
    where
        F: FnMut(GraphEvent<S>) + Send,
    {
        self.execute_core(initial_state, None, Some(on_event))
            .await
    }

    /// Execute the graph, streaming events and saving checkpoints.
    ///
    /// This combines the functionality of [`invoke_with_thread`](Self::invoke_with_thread)
    /// and [`stream`](Self::stream).
    pub async fn stream_with_thread<F>(
        &self,
        initial_state: S,
        thread_id: impl Into<String>,
        on_event: F,
    ) -> Result<S, GraphError>
    where
        F: FnMut(GraphEvent<S>) + Send,
    {
        self.execute_core(initial_state, Some(thread_id.into()), Some(on_event))
            .await
    }

    // ── Core Execution Loop ─────────────────────────────────────────

    async fn execute_core<F>(
        &self,
        initial_state: S,
        thread_id: Option<String>,
        mut on_event: Option<F>,
    ) -> Result<S, GraphError>
    where
        F: FnMut(GraphEvent<S>) + Send,
    {
        let mut state = initial_state;
        let mut step: usize = 0;

        // Resolve the first node from START.
        let mut current_node = self.resolve_next(START, &state)?;

        loop {
            // ── Termination ──
            if current_node == END {
                info!(step, "graph execution complete");
                break;
            }

            // ── Depth guard ──
            step += 1;
            if step > self.max_recursion_depth {
                return Err(GraphError::MaxRecursionDepthReached {
                    node: current_node,
                    limit: self.max_recursion_depth,
                });
            }

            // ── Node execution ──
            let node = self
                .nodes
                .get(&current_node)
                .ok_or_else(|| GraphError::NodeNotFound(current_node.clone()))?;

            debug!(node = %current_node, step, "executing node");

            state = node.process(state).await.map_err(|e| {
                GraphError::NodeExecutionFailed {
                    node: current_node.clone(),
                    message: e.to_string(),
                }
            })?;

            // ── Checkpoint ──
            if let (Some(checkpointer), Some(tid)) = (&self.checkpointer, &thread_id) {
                checkpointer
                    .save(Checkpoint {
                        thread_id: tid.clone(),
                        node_name: current_node.clone(),
                        step,
                        state: state.clone(),
                    })
                    .await?;
            }

            // ── Event emission ──
            if let Some(ref mut cb) = on_event {
                cb(GraphEvent {
                    node: current_node.clone(),
                    step,
                    state: state.clone(),
                });
            }

            // ── Edge resolution ──
            current_node = self.resolve_next(&current_node, &state)?;
        }

        Ok(state)
    }

    /// Look up the outgoing edge for `from` and evaluate it against `state`.
    fn resolve_next(&self, from: &str, state: &S) -> Result<String, GraphError> {
        let condition = self
            .edges
            .get(from)
            .ok_or_else(|| GraphError::NoOutgoingEdge(from.to_string()))?;

        condition.resolve(state)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::checkpoint::InMemoryCheckpointer;
    use crate::edge::START;
    use crate::graph::GraphBuilder;

    #[derive(Clone, Debug, PartialEq)]
    struct Counter {
        n: u32,
    }

    #[tokio::test]
    async fn simple_linear_execution() {
        let mut b = GraphBuilder::<Counter>::new();
        b.add_node("inc", |mut s: Counter| async move {
            s.n += 1;
            Ok(s)
        })
        .unwrap()
        .add_edge(START, "inc")
        .add_edge("inc", END);

        let graph = b.compile().unwrap();
        let result = graph.invoke(Counter { n: 0 }).await.unwrap();
        assert_eq!(result.n, 1);
    }

    #[tokio::test]
    async fn three_node_chain() {
        let mut b = GraphBuilder::<Counter>::new();
        b.add_node("a", |mut s: Counter| async move {
            s.n += 1;
            Ok(s)
        })
        .unwrap()
        .add_node("b", |mut s: Counter| async move {
            s.n += 10;
            Ok(s)
        })
        .unwrap()
        .add_node("c", |mut s: Counter| async move {
            s.n += 100;
            Ok(s)
        })
        .unwrap()
        .add_edge(START, "a")
        .add_edge("a", "b")
        .add_edge("b", "c")
        .add_edge("c", END);

        let graph = b.compile().unwrap();
        let result = graph.invoke(Counter { n: 0 }).await.unwrap();
        assert_eq!(result.n, 111);
    }

    #[tokio::test]
    async fn conditional_routing() {
        #[derive(Clone, Debug)]
        struct S {
            n: u32,
            done: bool,
        }

        let mut b = GraphBuilder::<S>::new();
        b.add_node("work", |mut s: S| async move {
            s.n += 1;
            s.done = s.n >= 3;
            Ok(s)
        })
        .unwrap()
        .add_edge(START, "work")
        .add_conditional_edge(
            "work",
            |s: &S| {
                if s.done {
                    "done".into()
                } else {
                    "again".into()
                }
            },
            &[("again", "work"), ("done", END)],
        );

        let graph = b.compile().unwrap();
        let result = graph.invoke(S { n: 0, done: false }).await.unwrap();
        assert_eq!(result.n, 3);
        assert!(result.done);
    }

    #[tokio::test]
    async fn max_recursion_depth_reached() {
        let mut b = GraphBuilder::<Counter>::new();
        b.add_node("loop", |mut s: Counter| async move {
            s.n += 1;
            Ok(s)
        })
        .unwrap()
        .add_edge(START, "loop")
        .add_edge("loop", "loop") // infinite cycle
        .with_max_recursion_depth(5);

        let graph = b.compile().unwrap();
        let err = graph.invoke(Counter { n: 0 }).await.unwrap_err();
        assert!(matches!(
            err,
            GraphError::MaxRecursionDepthReached { limit: 5, .. }
        ));
    }

    #[tokio::test]
    async fn streaming_events() {
        let mut b = GraphBuilder::<Counter>::new();
        b.add_node("a", |mut s: Counter| async move {
            s.n += 1;
            Ok(s)
        })
        .unwrap()
        .add_node("b", |mut s: Counter| async move {
            s.n += 10;
            Ok(s)
        })
        .unwrap()
        .add_edge(START, "a")
        .add_edge("a", "b")
        .add_edge("b", END);

        let graph = b.compile().unwrap();
        let mut events = Vec::new();
        let result = graph
            .stream(Counter { n: 0 }, |e| events.push(e))
            .await
            .unwrap();

        assert_eq!(result.n, 11);
        assert_eq!(events.len(), 2);
        assert_eq!(events[0].node, "a");
        assert_eq!(events[0].step, 1);
        assert_eq!(events[0].state.n, 1);
        assert_eq!(events[1].node, "b");
        assert_eq!(events[1].step, 2);
        assert_eq!(events[1].state.n, 11);
    }

    #[tokio::test]
    async fn checkpointing() {
        let cp = Arc::new(InMemoryCheckpointer::<Counter>::new());

        let mut b = GraphBuilder::<Counter>::new();
        // We need to give the builder its own Arc-wrapped checkpointer.
        // Since InMemoryCheckpointer is behind Arc, we clone the Arc.
        let cp_for_builder = cp.clone();
        b.add_node("a", |mut s: Counter| async move {
            s.n += 1;
            Ok(s)
        })
        .unwrap()
        .add_node("b", |mut s: Counter| async move {
            s.n += 10;
            Ok(s)
        })
        .unwrap()
        .add_edge(START, "a")
        .add_edge("a", "b")
        .add_edge("b", END);

        // Manually insert the checkpointer via the internal API by accessing
        // the builder directly. But since with_checkpointer takes impl Checkpointer,
        // and Arc<T> where T: Checkpointer doesn't impl Checkpointer... we need
        // to handle this. Let's use the new() approach instead.
        // Actually, we'll build a fresh graph with checkpointer.
        let mut b2 = GraphBuilder::<Counter>::new();
        b2.add_node("a", |mut s: Counter| async move {
            s.n += 1;
            Ok(s)
        })
        .unwrap()
        .add_node("b", |mut s: Counter| async move {
            s.n += 10;
            Ok(s)
        })
        .unwrap()
        .add_edge(START, "a")
        .add_edge("a", "b")
        .add_edge("b", END)
        .with_checkpointer(InMemoryCheckpointer::new());

        let graph = b2.compile().unwrap();
        let result = graph
            .invoke_with_thread(Counter { n: 0 }, "test-thread")
            .await
            .unwrap();
        assert_eq!(result.n, 11);

        // The checkpointer inside the graph is a different instance
        // (InMemoryCheckpointer::new()), so we can't inspect it via cp_for_builder.
        // This test validates that execution with checkpointing doesn't error out.
        // For inspection tests, see the integration test.
        let _ = cp_for_builder;
    }

    #[tokio::test]
    async fn node_execution_error_propagates() {
        let mut b = GraphBuilder::<Counter>::new();
        b.add_node("fail", |_s: Counter| async move {
            Err(GraphError::Custom("boom".into()))
        })
        .unwrap()
        .add_edge(START, "fail")
        .add_edge("fail", END);

        let graph = b.compile().unwrap();
        let err = graph.invoke(Counter { n: 0 }).await.unwrap_err();
        match err {
            GraphError::NodeExecutionFailed { node, message } => {
                assert_eq!(node, "fail");
                assert!(message.contains("boom"));
            }
            other => panic!("expected NodeExecutionFailed, got: {other:?}"),
        }
    }

    #[tokio::test]
    async fn conditional_edge_direct_routing() {
        #[derive(Clone, Debug)]
        struct S {
            next: String,
            visited: Vec<String>,
        }

        let mut b = GraphBuilder::<S>::new();
        b.add_node("start_node", |mut s: S| async move {
            s.visited.push("start_node".into());
            s.next = END.into();
            Ok(s)
        })
        .unwrap()
        .add_edge(START, "start_node")
        .add_conditional_edge_direct("start_node", |s: &S| s.next.clone());

        let graph = b.compile().unwrap();
        let result = graph
            .invoke(S {
                next: String::new(),
                visited: Vec::new(),
            })
            .await
            .unwrap();
        assert_eq!(result.visited, vec!["start_node"]);
    }

    #[tokio::test]
    async fn cycle_terminates_via_condition() {
        #[derive(Clone, Debug)]
        struct LoopState {
            count: u32,
            target: u32,
        }

        let mut b = GraphBuilder::<LoopState>::new();
        b.add_node("tick", |mut s: LoopState| async move {
            s.count += 1;
            Ok(s)
        })
        .unwrap()
        .add_edge(START, "tick")
        .add_conditional_edge(
            "tick",
            |s: &LoopState| {
                if s.count >= s.target {
                    "done".to_string()
                } else {
                    "loop".to_string()
                }
            },
            &[("loop", "tick"), ("done", END)],
        )
        .with_max_recursion_depth(100);

        let graph = b.compile().unwrap();
        let result = graph
            .invoke(LoopState {
                count: 0,
                target: 10,
            })
            .await
            .unwrap();
        assert_eq!(result.count, 10);
    }
}
