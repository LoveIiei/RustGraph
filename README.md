# RustGraph

A high-performance, type-safe Rust implementation of [LangGraph](https://langchain-ai.github.io/langgraph/) for building **stateful, multi-actor LLM applications**.

RustGraph lets you model any agentic workflow — linear pipelines, ReAct loops, multi-agent supervisors, human-in-the-loop systems — as a typed state graph that executes asynchronously over `tokio`.

---

## Why RustGraph?

| | Python LangGraph | RustGraph |
|---|---|---|
| **Type safety** | Runtime dicts / TypedDict | Compile-time generics (`Graph<S>`) |
| **Performance** | Python GIL, async overhead | Zero-cost abstractions, true async |
| **Memory** | GC pressure | Deterministic, no GC |
| **Concurrency** | asyncio (single-threaded) | `tokio` multi-thread, `Send + Sync` |
| **Error handling** | Exceptions | `Result<T, GraphError>` |
| **Deployment** | Python runtime required | Single static binary |

---

## Features

- **Strongly typed state** — define your own struct; no `HashMap<String, Any>` stringly-typed state
- **Async-first** — all nodes execute as `async fn` on `tokio`
- **Cyclic graphs** — conditional edges can route back to earlier nodes, bounded by a configurable recursion limit
- **Builder API** — fluent `GraphBuilder<S>` with compile-time validation before the graph runs
- **Streaming** — receive a `GraphEvent` after every node execution for real-time observability
- **Checkpointing** — plug in any `Checkpointer<S>` implementation for state persistence and resumability
- **Extensible traits** — `Node<S>`, `EdgeCondition<S>`, and `Checkpointer<S>` are all user-implementable
- **Comprehensive errors** — a rich `GraphError` enum covering every failure mode

---

## Installation

Add `rustgraph` to your `Cargo.toml`:

```toml
[dependencies]
rustgraph = "0.1"
tokio = { version = "1", features = ["rt-multi-thread", "macros"] }
async-trait = "0.1"   # only needed if you implement the Node trait directly
```

---

## Quick Start

```rust
use rustgraph::prelude::*;

// 1. Define your state — any Clone + Send + Sync + 'static type works.
#[derive(Clone, Debug)]
struct MyState {
    counter: u32,
    should_continue: bool,
}

// 2. Write nodes as plain async functions.
async fn increment(mut state: MyState) -> Result<MyState, GraphError> {
    state.counter += 1;
    state.should_continue = state.counter < 3;
    Ok(state)
}

// 3. Write a router for conditional edges.
fn router(state: &MyState) -> String {
    if state.should_continue { "continue".into() } else { "done".into() }
}

#[tokio::main]
async fn main() -> Result<(), GraphError> {
    // 4. Build the graph.
    let mut builder = GraphBuilder::<MyState>::new();
    builder
        .add_node("increment", increment)?
        .add_edge(START, "increment")
        .add_conditional_edge(
            "increment",
            router,
            &[("continue", "increment"), ("done", END)],
        );

    // 5. Compile (validates the graph structure).
    let graph = builder.compile()?;

    // 6. Run it.
    let result = graph
        .invoke(MyState { counter: 0, should_continue: true })
        .await?;

    assert_eq!(result.counter, 3);
    Ok(())
}
```

---

## Core Concepts

### State

Any type satisfying `Clone + Send + Sync + 'static` is automatically a valid graph state — no manual trait implementation required.

```rust
#[derive(Clone)]
struct AgentState {
    messages: Vec<String>,
    tool_results: Vec<String>,
    final_answer: Option<String>,
}
```

### Nodes

A node is the fundamental unit of computation. It receives the current state, does work, and returns the updated state.

**Option A — async function (simplest):**

```rust
async fn call_llm(mut state: AgentState) -> Result<AgentState, GraphError> {
    // call your LLM API here...
    state.messages.push("LLM response".into());
    Ok(state)
}

builder.add_node("llm", call_llm)?;
```

**Option B — implement the `Node` trait (for stateful nodes with dependencies):**

```rust
use async_trait::async_trait;
use rustgraph::{Node, GraphError};

struct LlmNode {
    client: MyLlmClient,
    model: String,
}

#[async_trait]
impl Node<AgentState> for LlmNode {
    async fn process(&self, mut state: AgentState) -> Result<AgentState, GraphError> {
        let response = self.client
            .complete(&self.model, &state.messages)
            .await
            .map_err(|e| GraphError::Custom(e.to_string()))?;
        state.messages.push(response);
        Ok(state)
    }
}

builder.add_node_impl("llm", LlmNode { client, model: "gpt-4".into() })?;
```

### Edges

Edges define control flow. There are three ways to add them:

**Direct edge** — always routes to a fixed target:

```rust
builder.add_edge("node_a", "node_b");
builder.add_edge("node_b", END);
```

**Conditional edge with path map** — router returns a key, key is mapped to a node:

```rust
fn my_router(state: &AgentState) -> String {
    match state.final_answer {
        Some(_) => "finish".into(),
        None    => "use_tool".into(),
    }
}

builder.add_conditional_edge(
    "agent",
    my_router,
    &[
        ("use_tool", "tool_executor"),
        ("finish",   END),
    ],
);
```

**Conditional edge (direct routing)** — router returns the target node name directly:

```rust
// router returns a node name or END; no path map needed.
builder.add_conditional_edge_direct("agent", |s: &AgentState| {
    s.next_node.clone()
});
```

**Custom `EdgeCondition`** — implement the trait for complex routing logic:

```rust
use rustgraph::edge::EdgeCondition;

struct RetryEdge { max_retries: u32 }

impl EdgeCondition<AgentState> for RetryEdge {
    fn resolve(&self, state: &AgentState) -> Result<String, GraphError> {
        if state.retries < self.max_retries {
            Ok("retry".into())
        } else {
            Ok(END.into())
        }
    }
    fn possible_targets(&self) -> Option<Vec<String>> {
        Some(vec!["retry".into(), END.into()])
    }
}

builder.add_edge_condition("worker", RetryEdge { max_retries: 3 });
```

### Sentinels

```rust
use rustgraph::{START, END};
// START = "__start__"  — virtual entry point
// END   = "__end__"   — signals graph termination
```

### Graph Builder

The builder validates the graph at compile time (before execution time):

```rust
let mut builder = GraphBuilder::<S>::new();

builder
    .add_node("a", node_a_fn)?
    .add_node_impl("b", MyStatefulNode::new())?
    .add_edge(START, "a")
    .add_edge("a", "b")
    .add_edge("b", END)
    .set_entry_point("a")       // alias for add_edge(START, "a")
    .set_finish_point("b")       // alias for add_edge("b", END)
    .with_max_recursion_depth(50)                         // default: 25
    .with_checkpointer(InMemoryCheckpointer::new());

let graph = builder.compile()?;   // returns Err if graph is invalid
```

**Validation rules enforced by `compile()`:**

| Rule | Error |
|---|---|
| At least one edge from `START` | `GraphError::NoEntryPoint` |
| Every node has exactly one outgoing edge | `GraphError::NoOutgoingEdge` / `GraphError::ConflictingEdges` |
| All edge targets exist | `GraphError::EdgeTargetNotFound` |
| No duplicate node names | `GraphError::DuplicateNode` |
| `__start__` / `__end__` not used as node names | `GraphError::ReservedNodeName` |

---

## Execution Methods

Once you have a `CompiledGraph<S>`, there are four ways to run it:

```rust
// 1. Simple invocation — returns final state.
let result = graph.invoke(initial_state).await?;

// 2. With checkpointing — saves a snapshot after every node.
let result = graph
    .invoke_with_thread(initial_state, "conversation-42")
    .await?;

// 3. Streaming — callback fires after each node with the intermediate state.
let mut events = Vec::new();
let result = graph
    .stream(initial_state, |event: GraphEvent<S>| {
        println!("step {} — node {:?}", event.step, event.node);
        events.push(event);
    })
    .await?;

// 4. Both streaming and checkpointing.
let result = graph
    .stream_with_thread(initial_state, "thread-id", |event| { /* ... */ })
    .await?;
```

### GraphEvent

```rust
pub struct GraphEvent<S: GraphState> {
    pub node:  String,   // name of the node that just ran
    pub step:  usize,    // 1-based execution step
    pub state: S,        // state after the node ran (cloned)
}
```

---

## Checkpointing

Checkpointing persists state after each node, enabling resumability and auditability.

### Using the built-in in-memory checkpointer

```rust
use rustgraph::checkpoint::InMemoryCheckpointer;

let mut builder = GraphBuilder::<MyState>::new();
builder
    // ... add nodes and edges ...
    .with_checkpointer(InMemoryCheckpointer::new());

let graph = builder.compile()?;
let result = graph.invoke_with_thread(state, "session-1").await?;
```

### Implementing a custom checkpointer (e.g., Redis, PostgreSQL)

```rust
use async_trait::async_trait;
use rustgraph::checkpoint::{Checkpoint, Checkpointer};
use rustgraph::GraphError;

struct RedisCheckpointer {
    client: redis::Client,
}

#[async_trait]
impl Checkpointer<MyState> for RedisCheckpointer {
    async fn save(&self, cp: Checkpoint<MyState>) -> Result<(), GraphError> {
        let json = serde_json::to_string(&cp.state)
            .map_err(|e| GraphError::CheckpointError(e.to_string()))?;
        // store json in Redis under cp.thread_id + cp.step ...
        Ok(())
    }

    async fn load(&self, thread_id: &str) -> Result<Option<Checkpoint<MyState>>, GraphError> {
        // load latest checkpoint from Redis ...
        Ok(None)
    }

    async fn list(&self, thread_id: &str) -> Result<Vec<Checkpoint<MyState>>, GraphError> {
        // load all checkpoints for thread_id, ordered by step ...
        Ok(vec![])
    }
}
```

The `Checkpoint<S>` struct:

```rust
pub struct Checkpoint<S: GraphState> {
    pub thread_id: String,   // the run identifier
    pub node_name: String,   // node that just completed
    pub step:      usize,    // 0-based step index
    pub state:     S,        // state after the node ran
}
```

---

## Error Handling

All fallible operations return `Result<T, GraphError>`. The error enum covers every failure
mode precisely so you can handle them individually:

```rust
use rustgraph::GraphError;

match graph.invoke(state).await {
    Ok(final_state) => { /* success */ }
    Err(GraphError::MaxRecursionDepthReached { node, limit }) => {
        eprintln!("Infinite loop detected at `{node}` (limit={limit})");
    }
    Err(GraphError::NodeExecutionFailed { node, message }) => {
        eprintln!("Node `{node}` failed: {message}");
    }
    Err(GraphError::UnknownRouterKey { node, key, valid_keys }) => {
        eprintln!("Router at `{node}` returned unknown key `{key}` (valid: {valid_keys})");
    }
    Err(e) => eprintln!("Graph error: {e}"),
}
```

Full list of `GraphError` variants:

| Variant | Phase | Cause |
|---|---|---|
| `DuplicateNode(name)` | Construction | `add_node` called twice with same name |
| `ReservedNodeName(name)` | Construction | Used `__start__` or `__end__` as a node name |
| `NoEntryPoint` | Compilation | No edge from `START` |
| `NodeNotFound(name)` | Compilation | Edge source references a non-existent node |
| `EdgeTargetNotFound { from, to }` | Compilation | Edge target references a non-existent node |
| `ConflictingEdges(name)` | Compilation | Two outgoing edges from the same node |
| `NoOutgoingEdge(name)` | Compilation | Non-END node has no outgoing edge |
| `MaxRecursionDepthReached { node, limit }` | Execution | Step count exceeded limit |
| `UnknownRouterKey { node, key, valid_keys }` | Execution | Conditional edge returned unmapped key |
| `NodeExecutionFailed { node, message }` | Execution | Node's `process` returned `Err` |
| `CheckpointError(msg)` | Checkpointing | A save/load operation failed |
| `Custom(msg)` | Any | User-defined or third-party errors |

---

## Example Patterns

### Pattern 1: Linear Agent Pipeline

```text
START → perceive → assess_risk → plan → act → END
```

```rust
builder
    .add_node("perceive",    perceive_fn)?
    .add_node("assess_risk", assess_risk_fn)?
    .add_node("plan",        plan_fn)?
    .add_node("act",         act_fn)?
    .add_edge(START,         "perceive")
    .add_edge("perceive",    "assess_risk")
    .add_edge("assess_risk", "plan")
    .add_edge("plan",        "act")
    .add_edge("act",         END);
```

### Pattern 2: ReAct Agent (Reason + Act + Observe loop)

```text
START → agent ──(use_tool)──→ tool → agent
                └──(finish)──→ END
```

```rust
fn react_router(state: &AgentState) -> String {
    if state.final_answer.is_some() { "finish".into() } else { "use_tool".into() }
}

builder
    .add_node("agent", agent_fn)?
    .add_node("tool",  tool_fn)?
    .add_edge(START, "agent")
    .add_conditional_edge("agent", react_router, &[
        ("use_tool", "tool"),
        ("finish",   END),
    ])
    .add_edge("tool", "agent")   // cycle back
    .with_max_recursion_depth(20);
```

### Pattern 3: Multi-Agent Supervisor

```text
START → supervisor ──(research)──→ researcher → supervisor
                   ──(write)────→ writer     → supervisor
                   ──(finish)───→ END
```

```rust
fn supervisor_router(state: &WorkflowState) -> String {
    match state.phase.as_str() {
        "start"      => "research".into(),
        "researched" => "write".into(),
        _            => "finish".into(),
    }
}

builder
    .add_node("supervisor", supervisor_fn)?
    .add_node("researcher", researcher_fn)?
    .add_node("writer",     writer_fn)?
    .add_edge(START, "supervisor")
    .add_conditional_edge("supervisor", supervisor_router, &[
        ("research", "researcher"),
        ("write",    "writer"),
        ("finish",   END),
    ])
    .add_edge("researcher", "supervisor")
    .add_edge("writer",     "supervisor");
```

### Pattern 4: Parallel Fan-out (manual)

Route state through multiple processing nodes in sequence, collecting results into the state:

```rust
// Fan-out is implemented by making each sub-agent write to its own
// state field; they run sequentially but are logically independent.
builder
    .add_node("search_web",   search_web_fn)?
    .add_node("search_db",    search_db_fn)?
    .add_node("search_files", search_files_fn)?
    .add_node("merge",        merge_fn)?
    .add_edge(START,          "search_web")
    .add_edge("search_web",   "search_db")
    .add_edge("search_db",    "search_files")
    .add_edge("search_files", "merge")
    .add_edge("merge",        END);
```

---

## Concurrency

`CompiledGraph<S>` is `Send + Sync`, so a single compiled graph can be shared across threads by wrapping it in an `Arc`:

```rust
use std::sync::Arc;

let graph = Arc::new(builder.compile()?);

let mut handles = Vec::new();
for request in incoming_requests {
    let g = graph.clone();  // cheap Arc clone
    handles.push(tokio::spawn(async move {
        g.invoke(MyState::from(request)).await
    }));
}

for handle in handles {
    let result = handle.await??;
}
```

---

## Module Overview

```
rustgraph
├── prelude         — Re-exports all commonly used types (recommended import)
├── state           — GraphState trait
├── node            — Node<S> trait + FnNode wrapper
├── edge            — EdgeCondition trait, DirectEdge, ConditionalEdge, START/END
├── graph           — GraphBuilder<S>
├── engine          — CompiledGraph<S>, GraphEvent<S>
├── checkpoint      — Checkpointer<S> trait + InMemoryCheckpointer<S>
└── error           — GraphError
```

Import everything you need via the prelude:

```rust
use rustgraph::prelude::*;
```

Or import selectively:

```rust
use rustgraph::{GraphBuilder, GraphError, CompiledGraph, START, END};
use rustgraph::edge::{EdgeCondition, ConditionalEdge};
use rustgraph::checkpoint::{Checkpointer, InMemoryCheckpointer, Checkpoint};
use rustgraph::engine::GraphEvent;
use rustgraph::node::Node;
```

---

## Minimum Supported Rust Version

**1.75** (stable). RustGraph uses `async fn` in traits via the `async-trait` crate and standard async/await syntax throughout.

---

## Dependencies

| Crate | Purpose |
|---|---|
| `tokio` | Async runtime and synchronization primitives |
| `async-trait` | Enables `async fn` in traits |
| `thiserror` | Derive macro for the `GraphError` enum |
| `serde` + `serde_json` | Optional: serialize state for checkpointing |
| `tracing` | Structured logging from the execution engine |

---

## License

Licensed under:

- MIT License ([LICENSE-MIT](./LICENSE))
