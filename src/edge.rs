// Copyright (c) 2026 RustGraph Contributors
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Edge abstractions for routing control flow between nodes.
//!
//! An **edge** determines which node (or the special [`END`] sentinel) executes
//! next after a given node completes.  RustGraph ships with two built-in edge
//! types:
//!
//! | Type | Description |
//! |---|---|
//! | [`DirectEdge`] | Always routes to a fixed target. |
//! | [`ConditionalEdge`] | Calls a router function on the state and maps the returned key to a target. |
//!
//! For fully custom routing, implement the [`EdgeCondition`] trait.
//!
//! # Constants
//!
//! * [`START`] — virtual source node representing the graph entry point.
//! * [`END`]   — virtual sink node representing graph termination.
//!
//! # Examples
//!
//! ```
//! use rustgraph::edge::{DirectEdge, EdgeCondition, END};
//!
//! #[derive(Clone)]
//! struct St;
//!
//! let edge = DirectEdge::new(END);
//! // Resolve always returns END regardless of state.
//! let target = edge.resolve(&St).unwrap();
//! assert_eq!(target, END);
//! ```

use std::collections::HashMap;
use std::sync::Arc;

use crate::error::GraphError;
use crate::state::GraphState;

// ── Sentinel Constants ──────────────────────────────────────────────

/// Virtual node representing the **start** of the graph.
///
/// Use this as the `from` argument when calling
/// [`GraphBuilder::add_edge`](crate::GraphBuilder::add_edge) or
/// [`GraphBuilder::add_conditional_edge`](crate::GraphBuilder::add_conditional_edge)
/// to define the graph's entry point.
///
/// ```
/// use rustgraph::edge::START;
/// assert_eq!(START, "__start__");
/// ```
pub const START: &str = "__start__";

/// Virtual node representing the **end** of the graph.
///
/// When the execution engine resolves an edge that targets `END`, it
/// terminates the run and returns the final state.
///
/// ```
/// use rustgraph::edge::END;
/// assert_eq!(END, "__end__");
/// ```
pub const END: &str = "__end__";

// ── EdgeCondition Trait ─────────────────────────────────────────────

/// Trait for determining the next node to execute after a given node.
///
/// Implement this trait when the built-in [`DirectEdge`] and
/// [`ConditionalEdge`] types are not sufficient for your routing needs
/// (e.g., routing based on multiple state fields with complex logic).
///
/// # Thread Safety
///
/// Implementations must be `Send + Sync` so the compiled graph can be
/// shared across threads.
///
/// # Examples
///
/// ```
/// use rustgraph::{GraphError, GraphState};
/// use rustgraph::edge::{EdgeCondition, END};
///
/// #[derive(Clone)]
/// struct LoopState { iteration: u32, max: u32 }
///
/// struct LoopOrEnd;
///
/// impl EdgeCondition<LoopState> for LoopOrEnd {
///     fn resolve(&self, state: &LoopState) -> Result<String, GraphError> {
///         if state.iteration < state.max {
///             Ok("loop_body".to_string())
///         } else {
///             Ok(END.to_string())
///         }
///     }
///
///     fn possible_targets(&self) -> Option<Vec<String>> {
///         Some(vec!["loop_body".to_string(), END.to_string()])
///     }
/// }
/// ```
pub trait EdgeCondition<S: GraphState>: Send + Sync {
    /// Inspect the current state and return the name of the next node.
    ///
    /// Return [`END`] to signal that the graph should terminate.
    fn resolve(&self, state: &S) -> Result<String, GraphError>;

    /// Return all node names this edge could possibly route to.
    ///
    /// The graph compiler uses this for static validation (ensuring all
    /// targets exist).  Return `None` if targets cannot be determined
    /// statically; the compiler will skip target validation for this edge.
    ///
    /// The default implementation returns `None`.
    fn possible_targets(&self) -> Option<Vec<String>> {
        None
    }
}

// ── DirectEdge ──────────────────────────────────────────────────────

/// An unconditional edge that always routes to a fixed target node.
///
/// This is the most common edge type, used when the control flow after a
/// node is deterministic.
///
/// # Examples
///
/// ```
/// use rustgraph::edge::{DirectEdge, EdgeCondition};
///
/// #[derive(Clone)]
/// struct S;
///
/// let edge = DirectEdge::new("next_node");
/// assert_eq!(edge.resolve(&S).unwrap(), "next_node");
/// assert_eq!(EdgeCondition::<S>::possible_targets(&edge), Some(vec!["next_node".to_string()]));
/// ```
pub struct DirectEdge {
    target: String,
}

impl DirectEdge {
    /// Create a new direct edge targeting the given node name.
    ///
    /// Pass [`END`] to create an edge that terminates the graph.
    pub fn new(target: impl Into<String>) -> Self {
        Self {
            target: target.into(),
        }
    }
}

impl<S: GraphState> EdgeCondition<S> for DirectEdge {
    fn resolve(&self, _state: &S) -> Result<String, GraphError> {
        Ok(self.target.clone())
    }

    fn possible_targets(&self) -> Option<Vec<String>> {
        Some(vec![self.target.clone()])
    }
}

// ── ConditionalEdge ─────────────────────────────────────────────────

/// A conditional edge whose target is determined at runtime by a router
/// function.
///
/// The router function inspects the current state and returns a **key**.
///
/// * If a `path_map` was provided (via
///   [`GraphBuilder::add_conditional_edge`](crate::GraphBuilder::add_conditional_edge)),
///   the key is looked up in the map to obtain the actual node name.
/// * If no `path_map` was provided (via
///   [`GraphBuilder::add_conditional_edge_direct`](crate::GraphBuilder::add_conditional_edge_direct)),
///   the key is used directly as the node name.
///
/// # Examples
///
/// ```
/// use std::collections::HashMap;
/// use std::sync::Arc;
/// use rustgraph::edge::{ConditionalEdge, EdgeCondition, END};
///
/// #[derive(Clone)]
/// struct Decision { done: bool }
///
/// let router = Arc::new(|state: &Decision| {
///     if state.done { "stop".to_string() } else { "continue".to_string() }
/// });
///
/// let path_map = HashMap::from([
///     ("stop".to_string(), END.to_string()),
///     ("continue".to_string(), "process".to_string()),
/// ]);
///
/// let edge = ConditionalEdge::with_path_map(router, path_map);
///
/// let target = edge.resolve(&Decision { done: false }).unwrap();
/// assert_eq!(target, "process");
///
/// let target = edge.resolve(&Decision { done: true }).unwrap();
/// assert_eq!(target, END);
/// ```
pub struct ConditionalEdge<S: GraphState> {
    router: Arc<dyn Fn(&S) -> String + Send + Sync>,
    /// If `Some`, router return values are mapped through this.
    /// If `None`, the router return value is used as the node name directly.
    path_map: Option<HashMap<String, String>>,
    /// The source node name, used only for error messages.
    source: String,
}

impl<S: GraphState> ConditionalEdge<S> {
    /// Create a conditional edge with an explicit path map.
    ///
    /// The `router` returns a key that is looked up in `path_map` to obtain
    /// the actual target node name.
    pub fn with_path_map(
        router: Arc<dyn Fn(&S) -> String + Send + Sync>,
        path_map: HashMap<String, String>,
    ) -> Self {
        Self {
            router,
            path_map: Some(path_map),
            source: String::new(),
        }
    }

    /// Create a conditional edge where the router returns the target node name
    /// directly (no path map).
    pub fn direct(router: Arc<dyn Fn(&S) -> String + Send + Sync>) -> Self {
        Self {
            router,
            path_map: None,
            source: String::new(),
        }
    }

    /// Set the source node name (used for error diagnostics).
    pub(crate) fn with_source(mut self, source: impl Into<String>) -> Self {
        self.source = source.into();
        self
    }
}

impl<S: GraphState> EdgeCondition<S> for ConditionalEdge<S> {
    fn resolve(&self, state: &S) -> Result<String, GraphError> {
        let key = (self.router)(state);

        match &self.path_map {
            Some(map) => map.get(&key).cloned().ok_or_else(|| {
                let valid = map.keys().cloned().collect::<Vec<_>>().join(", ");
                GraphError::UnknownRouterKey {
                    node: self.source.clone(),
                    key,
                    valid_keys: valid,
                }
            }),
            None => Ok(key),
        }
    }

    fn possible_targets(&self) -> Option<Vec<String>> {
        self.path_map
            .as_ref()
            .map(|map| map.values().cloned().collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Clone)]
    struct TestState {
        route: String,
    }

    #[test]
    fn direct_edge_always_returns_target() {
        let edge = DirectEdge::new("my_node");
        let state = TestState {
            route: "ignored".into(),
        };
        assert_eq!(edge.resolve(&state).unwrap(), "my_node");
    }

    #[test]
    fn direct_edge_to_end() {
        let edge = DirectEdge::new(END);
        let state = TestState {
            route: "anything".into(),
        };
        assert_eq!(edge.resolve(&state).unwrap(), END);
    }

    #[test]
    fn direct_edge_possible_targets() {
        let edge = DirectEdge::new("target_a");
        assert_eq!(
            EdgeCondition::<TestState>::possible_targets(&edge),
            Some(vec!["target_a".to_string()])
        );
    }

    #[test]
    fn conditional_edge_with_path_map() {
        let router = Arc::new(|state: &TestState| state.route.clone());
        let path_map = HashMap::from([
            ("go".to_string(), "next_node".to_string()),
            ("stop".to_string(), END.to_string()),
        ]);

        let edge = ConditionalEdge::with_path_map(router, path_map)
            .with_source("test_source");

        let state = TestState {
            route: "go".into(),
        };
        assert_eq!(edge.resolve(&state).unwrap(), "next_node");

        let state = TestState {
            route: "stop".into(),
        };
        assert_eq!(edge.resolve(&state).unwrap(), END);
    }

    #[test]
    fn conditional_edge_unknown_key_error() {
        let router = Arc::new(|state: &TestState| state.route.clone());
        let path_map = HashMap::from([("a".to_string(), "node_a".to_string())]);

        let edge = ConditionalEdge::with_path_map(router, path_map)
            .with_source("my_router");

        let state = TestState {
            route: "unknown".into(),
        };
        let err = edge.resolve(&state).unwrap_err();
        match err {
            GraphError::UnknownRouterKey { node, key, .. } => {
                assert_eq!(node, "my_router");
                assert_eq!(key, "unknown");
            }
            other => panic!("expected UnknownRouterKey, got: {other:?}"),
        }
    }

    #[test]
    fn conditional_edge_direct_routing() {
        let router = Arc::new(|state: &TestState| state.route.clone());
        let edge = ConditionalEdge::<TestState>::direct(router);

        let state = TestState {
            route: "node_xyz".into(),
        };
        assert_eq!(edge.resolve(&state).unwrap(), "node_xyz");
    }

    #[test]
    fn conditional_edge_direct_has_no_possible_targets() {
        let router = Arc::new(|_: &TestState| "anything".to_string());
        let edge = ConditionalEdge::<TestState>::direct(router);
        assert_eq!(EdgeCondition::<TestState>::possible_targets(&edge), None);
    }

    #[test]
    fn conditional_edge_path_map_possible_targets() {
        let router = Arc::new(|_: &TestState| String::new());
        let path_map = HashMap::from([
            ("a".to_string(), "node_a".to_string()),
            ("b".to_string(), "node_b".to_string()),
        ]);
        let edge = ConditionalEdge::with_path_map(router, path_map);
        let mut targets = EdgeCondition::<TestState>::possible_targets(&edge).unwrap();
        targets.sort();
        assert_eq!(targets, vec!["node_a", "node_b"]);
    }

    #[test]
    fn constants() {
        assert_eq!(START, "__start__");
        assert_eq!(END, "__end__");
        assert_ne!(START, END);
    }
}
