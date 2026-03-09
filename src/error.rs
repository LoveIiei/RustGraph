// Copyright (c) 2026 RustGraph Contributors
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Error types for graph construction, compilation, and execution.
//!
//! All fallible operations in RustGraph return [`GraphError`] as the error type.
//! This enum covers the full spectrum of failure modes from graph building through execution.
//!
//! # Error Categories
//!
//! | Category | Variants | When |
//! |---|---|---|
//! | **Construction** | [`DuplicateNode`](GraphError::DuplicateNode), [`ReservedNodeName`](GraphError::ReservedNodeName) | Adding nodes to the builder |
//! | **Compilation** | [`NoEntryPoint`](GraphError::NoEntryPoint), [`NodeNotFound`](GraphError::NodeNotFound), [`EdgeTargetNotFound`](GraphError::EdgeTargetNotFound), [`ConflictingEdges`](GraphError::ConflictingEdges), [`NoOutgoingEdge`](GraphError::NoOutgoingEdge) | Calling [`compile()`](crate::GraphBuilder::compile) |
//! | **Execution** | [`MaxRecursionDepthReached`](GraphError::MaxRecursionDepthReached), [`UnknownRouterKey`](GraphError::UnknownRouterKey), [`NodeExecutionFailed`](GraphError::NodeExecutionFailed) | Calling [`invoke()`](crate::CompiledGraph::invoke) |
//! | **Checkpoint** | [`CheckpointError`](GraphError::CheckpointError) | Persistence operations |
//! | **Custom** | [`Custom`](GraphError::Custom) | User-defined node/edge logic |

use thiserror::Error;

/// Comprehensive error type for all graph operations.
///
/// Every fallible function in RustGraph returns `Result<T, GraphError>`.
/// Variants are grouped by the phase in which they occur (construction,
/// compilation, or execution).
///
/// # Examples
///
/// ```
/// use rustgraph::GraphError;
///
/// fn my_fallible_operation() -> Result<(), GraphError> {
///     Err(GraphError::Custom("something went wrong".into()))
/// }
///
/// let err = my_fallible_operation().unwrap_err();
/// assert_eq!(err.to_string(), "something went wrong");
/// ```
#[derive(Debug, Clone, PartialEq, Error)]
pub enum GraphError {
    // ── Construction Errors ──────────────────────────────────────────

    /// A node with the given name was already registered.
    #[error("duplicate node: `{0}`")]
    DuplicateNode(String),

    /// The name `__start__` or `__end__` was used for a user-defined node.
    #[error("reserved node name: `{0}` (use START / END constants for edges)")]
    ReservedNodeName(String),

    // ── Compilation Errors ──────────────────────────────────────────

    /// No edge originating from `START` was found; the graph has no entry point.
    #[error("no entry point: add an edge from START to a node")]
    NoEntryPoint,

    /// A node referenced in an edge does not exist in the graph.
    #[error("node not found: `{0}`")]
    NodeNotFound(String),

    /// An edge targets a node that does not exist.
    #[error("edge target not found: `{from}` -> `{to}`")]
    EdgeTargetNotFound {
        /// Source of the edge.
        from: String,
        /// Missing target.
        to: String,
    },

    /// Two or more outgoing edges were defined for the same source node.
    #[error("conflicting outgoing edges from node `{0}` (a node may have only one outgoing edge or conditional)")]
    ConflictingEdges(String),

    /// A non-END node has no outgoing edge, creating a dead end.
    #[error("node `{0}` has no outgoing edge (add an edge to another node or END)")]
    NoOutgoingEdge(String),

    // ── Execution Errors ────────────────────────────────────────────

    /// The graph execution exceeded the configured maximum step count.
    /// This usually indicates an unintended infinite cycle.
    #[error("maximum recursion depth of {limit} reached at node `{node}`")]
    MaxRecursionDepthReached {
        /// The node that was about to be executed when the limit was hit.
        node: String,
        /// The configured limit.
        limit: usize,
    },

    /// A conditional edge's router function returned a key not present in the
    /// path map.
    #[error("router at node `{node}` returned unknown key `{key}`; valid keys: [{valid_keys}]")]
    UnknownRouterKey {
        /// The node whose conditional edge was being evaluated.
        node: String,
        /// The key returned by the router function.
        key: String,
        /// Comma-separated list of valid keys.
        valid_keys: String,
    },

    /// A node's [`process`](crate::Node::process) method returned an error.
    #[error("node `{node}` execution failed: {message}")]
    NodeExecutionFailed {
        /// The name of the node that failed.
        node: String,
        /// The stringified error from the node.
        message: String,
    },

    // ── Checkpoint Errors ───────────────────────────────────────────

    /// A checkpoint save or load operation failed.
    #[error("checkpoint error: {0}")]
    CheckpointError(String),

    // ── General ─────────────────────────────────────────────────────

    /// Catch-all for user-defined or third-party errors.
    ///
    /// Use this variant when propagating errors from external systems
    /// (e.g., HTTP clients, databases) inside node implementations.
    #[error("{0}")]
    Custom(String),
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn display_duplicate_node() {
        let err = GraphError::DuplicateNode("analyze".into());
        assert_eq!(err.to_string(), "duplicate node: `analyze`");
    }

    #[test]
    fn display_max_recursion() {
        let err = GraphError::MaxRecursionDepthReached {
            node: "loop_node".into(),
            limit: 25,
        };
        assert_eq!(
            err.to_string(),
            "maximum recursion depth of 25 reached at node `loop_node`"
        );
    }

    #[test]
    fn display_edge_target_not_found() {
        let err = GraphError::EdgeTargetNotFound {
            from: "a".into(),
            to: "b".into(),
        };
        assert_eq!(err.to_string(), "edge target not found: `a` -> `b`");
    }

    #[test]
    fn display_unknown_router_key() {
        let err = GraphError::UnknownRouterKey {
            node: "router".into(),
            key: "bad_key".into(),
            valid_keys: "continue, done".into(),
        };
        assert_eq!(
            err.to_string(),
            "router at node `router` returned unknown key `bad_key`; valid keys: [continue, done]"
        );
    }

    #[test]
    fn display_custom() {
        let err = GraphError::Custom("oops".into());
        assert_eq!(err.to_string(), "oops");
    }

    #[test]
    fn error_is_clone_and_eq() {
        let a = GraphError::NoEntryPoint;
        let b = a.clone();
        assert_eq!(a, b);
    }
}
