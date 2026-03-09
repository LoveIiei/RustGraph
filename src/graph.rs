// Copyright (c) 2026 RustGraph Contributors
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Graph construction via the builder pattern.
//!
//! [`GraphBuilder`] is the primary entry point for constructing a state graph.
//! It provides a fluent API for registering nodes, wiring edges, configuring
//! execution limits, and attaching checkpointers.  Once all components are in
//! place, call [`compile()`](GraphBuilder::compile) to validate the graph and
//! produce an executable [`CompiledGraph`](crate::CompiledGraph).
//!
//! # Lifecycle
//!
//! ```text
//! GraphBuilder::new()
//!     ─► add_node(…)        // register processing nodes
//!     ─► add_edge(…)        // wire direct / conditional edges
//!     ─► with_*(…)          // optional: checkpointer, recursion depth
//!     ─► compile()           // validate & freeze → CompiledGraph
//!     ─► invoke(state)       // execute the graph
//! ```
//!
//! # Examples
//!
//! ```
//! use rustgraph::{GraphBuilder, GraphError, START, END};
//!
//! #[derive(Clone, Debug)]
//! struct Counter { n: u32 }
//!
//! async fn step(mut s: Counter) -> Result<Counter, GraphError> {
//!     s.n += 1;
//!     Ok(s)
//! }
//!
//! # async fn demo() -> Result<(), GraphError> {
//! let mut builder = GraphBuilder::<Counter>::new();
//! builder
//!     .add_node("step", step)?
//!     .add_edge(START, "step")
//!     .add_edge("step", END);
//!
//! let graph = builder.compile()?;
//! let result = graph.invoke(Counter { n: 0 }).await?;
//! assert_eq!(result.n, 1);
//! # Ok(())
//! # }
//! ```

use std::collections::HashMap;
use std::sync::Arc;

use tracing::warn;

use crate::checkpoint::Checkpointer;
use crate::edge::{ConditionalEdge, DirectEdge, EdgeCondition, END, START};
use crate::engine::CompiledGraph;
use crate::error::GraphError;
use crate::node::{FnNode, Node};
use crate::state::GraphState;

/// Default maximum number of node executions before the engine raises
/// [`GraphError::MaxRecursionDepthReached`].
const DEFAULT_MAX_RECURSION_DEPTH: usize = 25;

/// A builder for constructing a validated, executable state graph.
///
/// `GraphBuilder` is generic over the state type `S` that flows through the
/// graph.  Any type satisfying [`GraphState`] (i.e., `Clone + Send + Sync +
/// 'static`) can be used.
///
/// # Panics
///
/// None of the builder methods panic.  All errors are returned as
/// [`GraphError`] values so the caller can handle them gracefully.
///
/// # Examples
///
/// ```
/// use rustgraph::{GraphBuilder, GraphError, START, END};
///
/// #[derive(Clone)]
/// struct St { val: i32 }
///
/// # async fn demo() -> Result<(), GraphError> {
/// let mut builder = GraphBuilder::<St>::new();
/// builder
///     .add_node("double", |mut s: St| async move { s.val *= 2; Ok(s) })?
///     .add_edge(START, "double")
///     .add_edge("double", END);
///
/// let graph = builder.compile()?;
/// let result = graph.invoke(St { val: 3 }).await?;
/// assert_eq!(result.val, 6);
/// # Ok(())
/// # }
/// ```
pub struct GraphBuilder<S: GraphState> {
    nodes: HashMap<String, Arc<dyn Node<S>>>,
    /// Edges are collected as `(from, condition)` pairs.  Conflict detection
    /// (multiple outgoing edges from one node) happens in [`compile()`].
    edges: Vec<(String, Box<dyn EdgeCondition<S>>)>,
    max_recursion_depth: usize,
    checkpointer: Option<Arc<dyn Checkpointer<S>>>,
}

impl<S: GraphState> Default for GraphBuilder<S> {
    fn default() -> Self {
        Self::new()
    }
}

impl<S: GraphState> GraphBuilder<S> {
    // ── Construction ────────────────────────────────────────────────

    /// Create a new, empty graph builder.
    pub fn new() -> Self {
        Self {
            nodes: HashMap::new(),
            edges: Vec::new(),
            max_recursion_depth: DEFAULT_MAX_RECURSION_DEPTH,
            checkpointer: None,
        }
    }

    // ── Node Registration ───────────────────────────────────────────

    /// Register a processing node backed by an async function or closure.
    ///
    /// The function signature must be
    /// `Fn(S) -> impl Future<Output = Result<S, GraphError>> + Send`.
    ///
    /// # Errors
    ///
    /// * [`GraphError::DuplicateNode`] — a node with this name already exists.
    /// * [`GraphError::ReservedNodeName`] — `name` is `"__start__"` or
    ///   `"__end__"`.
    ///
    /// # Examples
    ///
    /// ```
    /// use rustgraph::{GraphBuilder, GraphError};
    ///
    /// #[derive(Clone)]
    /// struct S { v: u32 }
    ///
    /// let mut b = GraphBuilder::<S>::new();
    /// b.add_node("inc", |mut s: S| async move { s.v += 1; Ok(s) }).unwrap();
    ///
    /// // Duplicate names are rejected:
    /// let err = b.add_node("inc", |s: S| async move { Ok(s) })
    ///     .err()
    ///     .expect("expected DuplicateNode error");
    /// assert!(matches!(err, GraphError::DuplicateNode(_)));
    /// ```
    pub fn add_node<F, Fut>(
        &mut self,
        name: impl Into<String>,
        func: F,
    ) -> Result<&mut Self, GraphError>
    where
        F: Fn(S) -> Fut + Send + Sync + 'static,
        Fut: std::future::Future<Output = Result<S, GraphError>> + Send + 'static,
    {
        self.add_node_impl(name, FnNode::new(func))
    }

    /// Register a processing node backed by a [`Node`] trait implementation.
    ///
    /// Use this when your node needs to carry configuration or stateful
    /// resources (e.g., API clients) beyond what a simple closure can capture.
    ///
    /// # Errors
    ///
    /// Same as [`add_node`](Self::add_node).
    ///
    /// # Examples
    ///
    /// ```
    /// use async_trait::async_trait;
    /// use rustgraph::{GraphBuilder, GraphError, Node};
    ///
    /// #[derive(Clone)]
    /// struct S { text: String }
    ///
    /// struct Uppercaser;
    ///
    /// #[async_trait]
    /// impl Node<S> for Uppercaser {
    ///     async fn process(&self, mut s: S) -> Result<S, GraphError> {
    ///         s.text = s.text.to_uppercase();
    ///         Ok(s)
    ///     }
    /// }
    ///
    /// let mut b = GraphBuilder::<S>::new();
    /// b.add_node_impl("upper", Uppercaser).unwrap();
    /// ```
    pub fn add_node_impl(
        &mut self,
        name: impl Into<String>,
        node: impl Node<S> + 'static,
    ) -> Result<&mut Self, GraphError> {
        let name = name.into();

        if name == START || name == END {
            return Err(GraphError::ReservedNodeName(name));
        }
        if self.nodes.contains_key(&name) {
            return Err(GraphError::DuplicateNode(name));
        }

        self.nodes.insert(name, Arc::new(node));
        Ok(self)
    }

    // ── Edge Wiring ─────────────────────────────────────────────────

    /// Add a direct (unconditional) edge from one node to another.
    ///
    /// Use the [`START`] and [`END`] constants for the graph's virtual entry
    /// and exit points.
    ///
    /// # Examples
    ///
    /// ```
    /// use rustgraph::{GraphBuilder, GraphError, START, END};
    ///
    /// #[derive(Clone)]
    /// struct S;
    ///
    /// let mut b = GraphBuilder::<S>::new();
    /// b.add_node("a", |s: S| async move { Ok(s) }).unwrap()
    ///  .add_edge(START, "a")
    ///  .add_edge("a", END);
    /// ```
    pub fn add_edge(
        &mut self,
        from: impl Into<String>,
        to: impl Into<String>,
    ) -> &mut Self {
        let from = from.into();
        let to = to.into();
        self.edges.push((from, Box::new(DirectEdge::new(to))));
        self
    }

    /// Add a conditional edge with a router function and an explicit path map.
    ///
    /// The `router` function inspects the current state and returns a **key**
    /// string.  That key is looked up in `path_map` to obtain the actual
    /// target node name.  If the key is not found, execution fails with
    /// [`GraphError::UnknownRouterKey`].
    ///
    /// # Arguments
    ///
    /// * `from` — the source node name.
    /// * `router` — `Fn(&S) -> String`: inspects state and returns a routing key.
    /// * `path_map` — `&[(&str, &str)]`: `(key, target_node)` pairs.
    ///
    /// # Examples
    ///
    /// ```
    /// use rustgraph::{GraphBuilder, GraphError, START, END};
    ///
    /// #[derive(Clone)]
    /// struct S { done: bool }
    ///
    /// fn route(s: &S) -> String {
    ///     if s.done { "stop".into() } else { "go".into() }
    /// }
    ///
    /// let mut b = GraphBuilder::<S>::new();
    /// b.add_node("work", |mut s: S| async move { s.done = true; Ok(s) })
    ///  .unwrap()
    ///  .add_edge(START, "work")
    ///  .add_conditional_edge("work", route, &[("go", "work"), ("stop", END)]);
    /// ```
    pub fn add_conditional_edge<F>(
        &mut self,
        from: impl Into<String>,
        router: F,
        path_map: &[(&str, &str)],
    ) -> &mut Self
    where
        F: Fn(&S) -> String + Send + Sync + 'static,
    {
        let from = from.into();
        let map: HashMap<String, String> = path_map
            .iter()
            .map(|(k, v)| (k.to_string(), v.to_string()))
            .collect();
        let edge = ConditionalEdge::with_path_map(Arc::new(router), map)
            .with_source(from.clone());
        self.edges.push((from, Box::new(edge)));
        self
    }

    /// Add a conditional edge where the router returns the target node name
    /// directly (no path map).
    ///
    /// This is a convenience for cases where the router function already
    /// returns valid node names (or [`END`]).
    ///
    /// # Warning
    ///
    /// Because there is no static path map, the compiler *cannot* verify that
    /// the router's return values correspond to registered nodes.  Invalid
    /// names will surface as runtime errors during execution.
    ///
    /// # Examples
    ///
    /// ```
    /// use rustgraph::{GraphBuilder, GraphError, START, END};
    ///
    /// #[derive(Clone)]
    /// struct S { next: String }
    ///
    /// let mut b = GraphBuilder::<S>::new();
    /// b.add_node("a", |s: S| async move { Ok(s) }).unwrap()
    ///  .add_node("b", |s: S| async move { Ok(s) }).unwrap()
    ///  .add_edge(START, "a")
    ///  .add_conditional_edge_direct("a", |s: &S| s.next.clone())
    ///  .add_edge("b", END);
    /// ```
    pub fn add_conditional_edge_direct<F>(
        &mut self,
        from: impl Into<String>,
        router: F,
    ) -> &mut Self
    where
        F: Fn(&S) -> String + Send + Sync + 'static,
    {
        let from = from.into();
        let edge = ConditionalEdge::direct(Arc::new(router))
            .with_source(from.clone());
        self.edges.push((from, Box::new(edge)));
        self
    }

    /// Add a fully custom edge condition.
    ///
    /// Use this when neither [`add_edge`](Self::add_edge) nor
    /// [`add_conditional_edge`](Self::add_conditional_edge) provides enough
    /// flexibility.  Implement the [`EdgeCondition`] trait on your own type
    /// and pass it here.
    ///
    /// # Examples
    ///
    /// ```
    /// use rustgraph::{GraphBuilder, GraphError, START, END};
    /// use rustgraph::edge::EdgeCondition;
    ///
    /// #[derive(Clone)]
    /// struct S { n: u32 }
    ///
    /// struct MyEdge;
    /// impl EdgeCondition<S> for MyEdge {
    ///     fn resolve(&self, s: &S) -> Result<String, GraphError> {
    ///         Ok(if s.n > 5 { END.to_string() } else { "loop".to_string() })
    ///     }
    ///     fn possible_targets(&self) -> Option<Vec<String>> {
    ///         Some(vec![END.to_string(), "loop".to_string()])
    ///     }
    /// }
    ///
    /// let mut b = GraphBuilder::<S>::new();
    /// b.add_node("loop", |mut s: S| async move { s.n += 1; Ok(s) }).unwrap()
    ///  .add_edge(START, "loop")
    ///  .add_edge_condition("loop", MyEdge);
    /// ```
    pub fn add_edge_condition(
        &mut self,
        from: impl Into<String>,
        condition: impl EdgeCondition<S> + 'static,
    ) -> &mut Self {
        let from = from.into();
        self.edges.push((from, Box::new(condition)));
        self
    }

    /// Convenience alias for `add_edge(START, node)`.
    ///
    /// Sets the entry point of the graph.
    ///
    /// # Examples
    ///
    /// ```
    /// # use rustgraph::{GraphBuilder, GraphError, END};
    /// # #[derive(Clone)] struct S;
    /// # let mut b = GraphBuilder::<S>::new();
    /// # b.add_node("first", |s: S| async move { Ok(s) }).unwrap();
    /// b.set_entry_point("first");
    /// // Equivalent to: b.add_edge(START, "first");
    /// ```
    pub fn set_entry_point(&mut self, node: impl Into<String>) -> &mut Self {
        self.add_edge(START, node)
    }

    /// Convenience alias for `add_edge(node, END)`.
    ///
    /// Sets a node as a terminal / finish point of the graph.
    ///
    /// # Examples
    ///
    /// ```
    /// # use rustgraph::{GraphBuilder, GraphError, START};
    /// # #[derive(Clone)] struct S;
    /// # let mut b = GraphBuilder::<S>::new();
    /// # b.add_node("last", |s: S| async move { Ok(s) }).unwrap();
    /// b.set_finish_point("last");
    /// // Equivalent to: b.add_edge("last", END);
    /// ```
    pub fn set_finish_point(&mut self, node: impl Into<String>) -> &mut Self {
        self.add_edge(node, END)
    }

    // ── Configuration ───────────────────────────────────────────────

    /// Override the maximum number of node executions before the engine
    /// terminates with [`GraphError::MaxRecursionDepthReached`].
    ///
    /// The default is **25**.  Set a higher value for graphs with intentional
    /// long-running cycles.
    ///
    /// # Examples
    ///
    /// ```
    /// # use rustgraph::GraphBuilder;
    /// # #[derive(Clone)] struct S;
    /// let mut b = GraphBuilder::<S>::new();
    /// b.with_max_recursion_depth(100);
    /// ```
    pub fn with_max_recursion_depth(&mut self, depth: usize) -> &mut Self {
        self.max_recursion_depth = depth;
        self
    }

    /// Attach a [`Checkpointer`] implementation for state persistence.
    ///
    /// When a checkpointer is attached and a `thread_id` is provided to
    /// [`CompiledGraph::invoke_with_thread`](crate::CompiledGraph::invoke_with_thread),
    /// the engine saves a checkpoint after every successful node execution.
    ///
    /// # Examples
    ///
    /// ```
    /// use rustgraph::checkpoint::InMemoryCheckpointer;
    /// use rustgraph::GraphBuilder;
    ///
    /// #[derive(Clone)]
    /// struct S;
    ///
    /// let mut b = GraphBuilder::<S>::new();
    /// b.with_checkpointer(InMemoryCheckpointer::new());
    /// ```
    pub fn with_checkpointer(
        &mut self,
        checkpointer: impl Checkpointer<S> + 'static,
    ) -> &mut Self {
        self.checkpointer = Some(Arc::new(checkpointer));
        self
    }

    // ── Compilation ─────────────────────────────────────────────────

    /// Validate the graph structure and produce an executable
    /// [`CompiledGraph`](crate::CompiledGraph).
    ///
    /// # Validation Rules
    ///
    /// 1. At least one edge must originate from [`START`].
    /// 2. Every non-`END` node must have exactly one outgoing edge.
    /// 3. All edge targets must reference registered nodes or [`END`].
    /// 4. No two edges may share the same source node.
    ///
    /// # Errors
    ///
    /// Returns a [`GraphError`] describing the first validation failure found.
    ///
    /// # Examples
    ///
    /// ```
    /// use rustgraph::{GraphBuilder, GraphError, START, END};
    ///
    /// #[derive(Clone)]
    /// struct S;
    ///
    /// // Missing entry point → NoEntryPoint error
    /// let b = GraphBuilder::<S>::new();
    /// assert!(matches!(b.compile(), Err(GraphError::NoEntryPoint)));
    /// ```
    pub fn compile(self) -> Result<CompiledGraph<S>, GraphError> {
        // Destructure self so we can move fields independently.
        let Self {
            nodes,
            edges,
            max_recursion_depth,
            checkpointer,
        } = self;

        // ── 1. Deduplicate edges into a HashMap, detecting conflicts ──
        let mut edge_map: HashMap<String, Box<dyn EdgeCondition<S>>> =
            HashMap::with_capacity(edges.len());

        for (from, condition) in edges {
            if edge_map.contains_key(&from) {
                return Err(GraphError::ConflictingEdges(from));
            }
            edge_map.insert(from, condition);
        }

        // ── 2. Must have an entry point (edge from START) ──
        if !edge_map.contains_key(START) {
            return Err(GraphError::NoEntryPoint);
        }

        // ── 3. Validate edge source nodes exist ──
        for from in edge_map.keys() {
            if from != START && !nodes.contains_key(from) {
                return Err(GraphError::NodeNotFound(from.clone()));
            }
        }

        // ── 4. Validate edge targets where possible ──
        for (from, condition) in &edge_map {
            if let Some(targets) = condition.possible_targets() {
                for target in targets {
                    if target != END && !nodes.contains_key(&target) {
                        return Err(GraphError::EdgeTargetNotFound {
                            from: from.clone(),
                            to: target,
                        });
                    }
                }
            }
        }

        // ── 5. Every registered node must have an outgoing edge ──
        for name in nodes.keys() {
            if !edge_map.contains_key(name) {
                return Err(GraphError::NoOutgoingEdge(name.clone()));
            }
        }

        // ── 6. Warn about unreachable nodes ──
        let reachable = reachable_from_start(&nodes, &edge_map);
        for name in nodes.keys() {
            if !reachable.contains(name.as_str()) {
                warn!(node = %name, "node is registered but unreachable from START");
            }
        }

        Ok(CompiledGraph::new(
            nodes,
            edge_map,
            max_recursion_depth,
            checkpointer,
        ))
    }
}

/// BFS from START to find all reachable node names (best-effort for
/// edges with known static targets).
fn reachable_from_start<S: GraphState>(
    nodes: &HashMap<String, Arc<dyn Node<S>>>,
    edge_map: &HashMap<String, Box<dyn EdgeCondition<S>>>,
) -> std::collections::HashSet<String> {
    use std::collections::HashSet;
    use std::collections::VecDeque;

    let mut visited: HashSet<String> = HashSet::new();
    let mut queue: VecDeque<String> = VecDeque::new();
    queue.push_back(START.to_string());
    visited.insert(START.to_string());

    while let Some(current) = queue.pop_front() {
        if let Some(condition) = edge_map.get(current.as_str()) {
            if let Some(targets) = condition.possible_targets() {
                for target in targets {
                    if target != END && !visited.contains(&target) {
                        if nodes.contains_key(&target) {
                            queue.push_back(target.clone());
                        }
                        visited.insert(target);
                    }
                }
            }
        }
    }

    visited
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Clone, Debug)]
    struct S {
        _v: i32,
    }

    async fn noop(s: S) -> Result<S, GraphError> {
        Ok(s)
    }

    #[test]
    fn duplicate_node_error() {
        let mut b = GraphBuilder::<S>::new();
        b.add_node("a", noop).unwrap();
        let err = b.add_node("a", noop).err().expect("expected DuplicateNode error");
        assert_eq!(err, GraphError::DuplicateNode("a".into()));
    }

    #[test]
    fn reserved_name_start() {
        let mut b = GraphBuilder::<S>::new();
        let err = b.add_node(START, noop).err().expect("expected ReservedNodeName error");
        assert!(matches!(err, GraphError::ReservedNodeName(_)));
    }

    #[test]
    fn reserved_name_end() {
        let mut b = GraphBuilder::<S>::new();
        let err = b.add_node(END, noop).err().expect("expected ReservedNodeName error");
        assert!(matches!(err, GraphError::ReservedNodeName(_)));
    }

    #[test]
    fn compile_no_entry_point() {
        let mut b = GraphBuilder::<S>::new();
        b.add_node("a", noop).unwrap()
         .add_edge("a", END);

        let err = b.compile().err().expect("expected NoEntryPoint error");
        assert_eq!(err, GraphError::NoEntryPoint);
    }

    #[test]
    fn compile_edge_target_not_found() {
        let mut b = GraphBuilder::<S>::new();
        b.add_node("a", noop).unwrap()
         .add_edge(START, "a")
         .add_edge("a", "nonexistent");

        let err = b.compile().err().expect("expected EdgeTargetNotFound error");
        assert!(matches!(err, GraphError::EdgeTargetNotFound { .. }));
    }

    #[test]
    fn compile_conflicting_edges() {
        let mut b = GraphBuilder::<S>::new();
        b.add_node("a", noop).unwrap()
         .add_node("b", noop).unwrap()
         .add_edge(START, "a")
         .add_edge("a", "b")
         .add_edge("a", END)   // conflict: two edges from "a"
         .add_edge("b", END);

        let err = b.compile().err().expect("expected ConflictingEdges error");
        assert_eq!(err, GraphError::ConflictingEdges("a".into()));
    }

    #[test]
    fn compile_no_outgoing_edge() {
        let mut b = GraphBuilder::<S>::new();
        b.add_node("a", noop).unwrap()
         .add_node("b", noop).unwrap()  // "b" has no outgoing edge
         .add_edge(START, "a")
         .add_edge("a", "b");

        let err = b.compile().err().expect("expected NoOutgoingEdge error");
        assert_eq!(err, GraphError::NoOutgoingEdge("b".into()));
    }

    #[test]
    fn compile_simple_graph_ok() {
        let mut b = GraphBuilder::<S>::new();
        b.add_node("a", noop).unwrap()
         .add_edge(START, "a")
         .add_edge("a", END);

        assert!(b.compile().is_ok());
    }

    #[test]
    fn compile_linear_chain() {
        let mut b = GraphBuilder::<S>::new();
        b.add_node("a", noop).unwrap()
         .add_node("b", noop).unwrap()
         .add_node("c", noop).unwrap()
         .add_edge(START, "a")
         .add_edge("a", "b")
         .add_edge("b", "c")
         .add_edge("c", END);

        assert!(b.compile().is_ok());
    }

    #[test]
    fn compile_cycle_ok() {
        let mut b = GraphBuilder::<S>::new();
        b.add_node("loop_node", noop).unwrap()
         .add_edge(START, "loop_node")
         .add_conditional_edge(
            "loop_node",
            |_: &S| "again".into(),
            &[("again", "loop_node"), ("done", END)],
         );

        assert!(b.compile().is_ok());
    }

    #[test]
    fn set_entry_and_finish_point() {
        let mut b = GraphBuilder::<S>::new();
        b.add_node("x", noop).unwrap();
        b.set_entry_point("x");
        b.set_finish_point("x");

        assert!(b.compile().is_ok());
    }

    #[test]
    fn default_builder() {
        let b = GraphBuilder::<S>::default();
        // Should have no nodes and fail to compile
        let err = b.compile().err().expect("expected NoEntryPoint error");
        assert_eq!(err, GraphError::NoEntryPoint);
    }

    #[test]
    fn compile_source_node_not_found() {
        let mut b = GraphBuilder::<S>::new();
        b.add_node("a", noop).unwrap()
         .add_edge(START, "a")
         .add_edge("a", END)
         .add_edge("ghost", "a");  // "ghost" is not registered

        let err = b.compile().err().expect("expected NodeNotFound error");
        assert_eq!(err, GraphError::NodeNotFound("ghost".into()));
    }
}
