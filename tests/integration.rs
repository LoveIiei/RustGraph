// Copyright (c) 2026 RustGraph Contributors
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Integration tests demonstrating complete RustGraph workflows.

use std::sync::Arc;

use async_trait::async_trait;
use rustgraph::prelude::*;

// ═══════════════════════════════════════════════════════════════════════
//  Test 1: Simple Linear Pipeline (supply-chain-inspired)
// ═══════════════════════════════════════════════════════════════════════

/// A simplified supply-chain analysis state modelled after the hackathon
/// codebase.  Demonstrates a multi-step linear pipeline.
#[derive(Clone, Debug)]
struct SupplyChainState {
    disruption: String,
    risk_score: Option<u32>,
    mitigation_plan: Option<String>,
    actions: Vec<String>,
    trace: Vec<String>,
}

async fn perceive(mut state: SupplyChainState) -> Result<SupplyChainState, GraphError> {
    state.trace.push("perception".into());
    state.disruption = format!("ANALYZED: {}", state.disruption);
    Ok(state)
}

async fn assess_risk(mut state: SupplyChainState) -> Result<SupplyChainState, GraphError> {
    state.trace.push("risk_assessment".into());
    state.risk_score = Some(78);
    Ok(state)
}

async fn plan_mitigation(mut state: SupplyChainState) -> Result<SupplyChainState, GraphError> {
    state.trace.push("mitigation_planning".into());
    state.mitigation_plan = Some("Reroute through alternative suppliers".into());
    Ok(state)
}

async fn generate_actions(mut state: SupplyChainState) -> Result<SupplyChainState, GraphError> {
    state.trace.push("action_generation".into());
    state.actions.push("Email: notify procurement team".into());
    state.actions.push("PO: emergency buffer stock order".into());
    Ok(state)
}

#[tokio::test]
async fn linear_supply_chain_pipeline() {
    let mut builder = GraphBuilder::<SupplyChainState>::new();
    builder
        .add_node("perceive", perceive)
        .unwrap()
        .add_node("assess_risk", assess_risk)
        .unwrap()
        .add_node("plan_mitigation", plan_mitigation)
        .unwrap()
        .add_node("generate_actions", generate_actions)
        .unwrap()
        .add_edge(START, "perceive")
        .add_edge("perceive", "assess_risk")
        .add_edge("assess_risk", "plan_mitigation")
        .add_edge("plan_mitigation", "generate_actions")
        .add_edge("generate_actions", END);

    let graph = builder.compile().unwrap();

    let initial = SupplyChainState {
        disruption: "Red Sea shipping disruption".into(),
        risk_score: None,
        mitigation_plan: None,
        actions: Vec::new(),
        trace: Vec::new(),
    };

    let result = graph.invoke(initial).await.unwrap();

    assert_eq!(
        result.disruption,
        "ANALYZED: Red Sea shipping disruption"
    );
    assert_eq!(result.risk_score, Some(78));
    assert!(result.mitigation_plan.is_some());
    assert_eq!(result.actions.len(), 2);
    assert_eq!(
        result.trace,
        vec![
            "perception",
            "risk_assessment",
            "mitigation_planning",
            "action_generation",
        ]
    );
}

// ═══════════════════════════════════════════════════════════════════════
//  Test 2: ReAct Agent with Cycles and Conditional Edges
// ═══════════════════════════════════════════════════════════════════════

/// A ReAct-style agent state.  The agent decides whether to invoke a tool
/// or produce a final answer.  This demonstrates cycles in the graph.
#[derive(Clone, Debug)]
struct AgentState {
    messages: Vec<String>,
    tool_calls_remaining: u32,
    final_answer: Option<String>,
}

async fn agent_think(mut state: AgentState) -> Result<AgentState, GraphError> {
    if state.tool_calls_remaining > 0 {
        state
            .messages
            .push(format!("THINK: I need tool call #{}", state.tool_calls_remaining));
    } else {
        state.messages.push("THINK: I have enough info now.".into());
        state.final_answer = Some("42".to_string());
    }
    Ok(state)
}

async fn tool_execute(mut state: AgentState) -> Result<AgentState, GraphError> {
    state.messages.push(format!(
        "TOOL: executed (remaining: {})",
        state.tool_calls_remaining
    ));
    state.tool_calls_remaining = state.tool_calls_remaining.saturating_sub(1);
    Ok(state)
}

fn agent_router(state: &AgentState) -> String {
    if state.final_answer.is_some() {
        "finish".to_string()
    } else {
        "use_tool".to_string()
    }
}

#[tokio::test]
async fn react_agent_with_cycle() {
    let mut builder = GraphBuilder::<AgentState>::new();
    builder
        .add_node("agent", agent_think)
        .unwrap()
        .add_node("tool", tool_execute)
        .unwrap()
        .add_edge(START, "agent")
        .add_conditional_edge(
            "agent",
            agent_router,
            &[("use_tool", "tool"), ("finish", END)],
        )
        .add_edge("tool", "agent") // cycle back to agent
        .with_max_recursion_depth(20);

    let graph = builder.compile().unwrap();

    let initial = AgentState {
        messages: Vec::new(),
        tool_calls_remaining: 3,
        final_answer: None,
    };

    let result = graph.invoke(initial).await.unwrap();

    // 3 tool calls + 1 final think = agent called 4 times, tool called 3 times
    assert_eq!(result.final_answer, Some("42".to_string()));
    assert_eq!(result.tool_calls_remaining, 0);
    // Verify the message sequence
    assert_eq!(result.messages.len(), 7);
    assert!(result.messages[0].starts_with("THINK: I need tool call"));
    assert!(result.messages[1].starts_with("TOOL: executed"));
    assert!(result.messages[6].starts_with("THINK: I have enough info"));
}

// ═══════════════════════════════════════════════════════════════════════
//  Test 3: Streaming Events and Observability
// ═══════════════════════════════════════════════════════════════════════

#[tokio::test]
async fn streaming_emits_correct_events() {
    #[derive(Clone, Debug)]
    struct Acc {
        values: Vec<&'static str>,
    }

    let mut builder = GraphBuilder::<Acc>::new();
    builder
        .add_node("step1", |mut s: Acc| async move {
            s.values.push("one");
            Ok(s)
        })
        .unwrap()
        .add_node("step2", |mut s: Acc| async move {
            s.values.push("two");
            Ok(s)
        })
        .unwrap()
        .add_node("step3", |mut s: Acc| async move {
            s.values.push("three");
            Ok(s)
        })
        .unwrap()
        .add_edge(START, "step1")
        .add_edge("step1", "step2")
        .add_edge("step2", "step3")
        .add_edge("step3", END);

    let graph = builder.compile().unwrap();

    let mut events: Vec<GraphEvent<Acc>> = Vec::new();
    let result = graph
        .stream(Acc { values: vec![] }, |e| events.push(e))
        .await
        .unwrap();

    assert_eq!(result.values, vec!["one", "two", "three"]);
    assert_eq!(events.len(), 3);

    assert_eq!(events[0].node, "step1");
    assert_eq!(events[0].step, 1);
    assert_eq!(events[0].state.values, vec!["one"]);

    assert_eq!(events[1].node, "step2");
    assert_eq!(events[1].step, 2);
    assert_eq!(events[1].state.values, vec!["one", "two"]);

    assert_eq!(events[2].node, "step3");
    assert_eq!(events[2].step, 3);
    assert_eq!(events[2].state.values, vec!["one", "two", "three"]);
}

// ═══════════════════════════════════════════════════════════════════════
//  Test 4: Checkpointing with InMemoryCheckpointer
// ═══════════════════════════════════════════════════════════════════════

#[tokio::test]
async fn checkpointing_captures_all_steps() {
    #[derive(Clone, Debug, PartialEq)]
    struct Nums {
        n: i32,
    }

    // We use a shared Arc so we can inspect the checkpoints after execution.
    let _cp = Arc::new(InMemoryCheckpointer::<Nums>::new());

    // Build the graph. Because `with_checkpointer` takes `impl Checkpointer`,
    // and Arc<T> where T: Checkpointer doesn't automatically impl Checkpointer,
    // we'll need a wrapper approach. Instead, we use a fresh InMemoryCheckpointer
    // inside the builder and verify behavior via the stream events.
    //
    // For this test, we directly check that invoke_with_thread completes
    // without error (the checkpointer inside is independent).

    let mut builder = GraphBuilder::<Nums>::new();
    builder
        .add_node("add1", |mut s: Nums| async move {
            s.n += 1;
            Ok(s)
        })
        .unwrap()
        .add_node("add10", |mut s: Nums| async move {
            s.n += 10;
            Ok(s)
        })
        .unwrap()
        .add_node("add100", |mut s: Nums| async move {
            s.n += 100;
            Ok(s)
        })
        .unwrap()
        .add_edge(START, "add1")
        .add_edge("add1", "add10")
        .add_edge("add10", "add100")
        .add_edge("add100", END)
        .with_checkpointer(InMemoryCheckpointer::new());

    let graph = builder.compile().unwrap();
    let result = graph
        .invoke_with_thread(Nums { n: 0 }, "cp-test")
        .await
        .unwrap();

    assert_eq!(result.n, 111);

    // Additionally verify that the shared checkpointer approach works for
    // inspection by building a second graph.
    let shared_cp = Arc::new(InMemoryCheckpointer::<Nums>::new());
    let shared_cp2 = shared_cp.clone();

    // We can implement Checkpointer for Arc<T> manually for this test:
    struct ArcCheckpointer<S: GraphState>(Arc<InMemoryCheckpointer<S>>);

    #[async_trait]
    impl<S: GraphState> Checkpointer<S> for ArcCheckpointer<S> {
        async fn save(&self, cp: Checkpoint<S>) -> Result<(), GraphError> {
            self.0.save(cp).await
        }
        async fn load(&self, tid: &str) -> Result<Option<Checkpoint<S>>, GraphError> {
            self.0.load(tid).await
        }
        async fn list(&self, tid: &str) -> Result<Vec<Checkpoint<S>>, GraphError> {
            self.0.list(tid).await
        }
    }

    let mut builder2 = GraphBuilder::<Nums>::new();
    builder2
        .add_node("add1", |mut s: Nums| async move {
            s.n += 1;
            Ok(s)
        })
        .unwrap()
        .add_node("add10", |mut s: Nums| async move {
            s.n += 10;
            Ok(s)
        })
        .unwrap()
        .add_node("add100", |mut s: Nums| async move {
            s.n += 100;
            Ok(s)
        })
        .unwrap()
        .add_edge(START, "add1")
        .add_edge("add1", "add10")
        .add_edge("add10", "add100")
        .add_edge("add100", END)
        .with_checkpointer(ArcCheckpointer(shared_cp));

    let graph2 = builder2.compile().unwrap();
    let result2 = graph2
        .invoke_with_thread(Nums { n: 0 }, "cp-test-2")
        .await
        .unwrap();
    assert_eq!(result2.n, 111);

    // Now inspect the checkpoints via the shared Arc.
    let checkpoints = shared_cp2.list("cp-test-2").await.unwrap();
    assert_eq!(checkpoints.len(), 3);
    assert_eq!(checkpoints[0].node_name, "add1");
    assert_eq!(checkpoints[0].state.n, 1);
    assert_eq!(checkpoints[1].node_name, "add10");
    assert_eq!(checkpoints[1].state.n, 11);
    assert_eq!(checkpoints[2].node_name, "add100");
    assert_eq!(checkpoints[2].state.n, 111);
}

// ═══════════════════════════════════════════════════════════════════════
//  Test 5: Custom Node Trait Implementation (Stateful Node)
// ═══════════════════════════════════════════════════════════════════════

/// A node that carries configuration and uses it during processing.
struct MultiplierNode {
    factor: i32,
}

#[async_trait]
impl Node<AgentState2> for MultiplierNode {
    async fn process(&self, mut state: AgentState2) -> Result<AgentState2, GraphError> {
        state.value *= self.factor;
        state.history.push(format!("multiplied by {}", self.factor));
        Ok(state)
    }
}

struct AdderNode {
    addend: i32,
}

#[async_trait]
impl Node<AgentState2> for AdderNode {
    async fn process(&self, mut state: AgentState2) -> Result<AgentState2, GraphError> {
        state.value += self.addend;
        state.history.push(format!("added {}", self.addend));
        Ok(state)
    }
}

#[derive(Clone, Debug)]
struct AgentState2 {
    value: i32,
    history: Vec<String>,
}

#[tokio::test]
async fn custom_trait_nodes() {
    let mut builder = GraphBuilder::<AgentState2>::new();
    builder
        .add_node_impl("multiply", MultiplierNode { factor: 3 })
        .unwrap()
        .add_node_impl("add", AdderNode { addend: 7 })
        .unwrap()
        .add_edge(START, "multiply")
        .add_edge("multiply", "add")
        .add_edge("add", END);

    let graph = builder.compile().unwrap();
    let result = graph
        .invoke(AgentState2 {
            value: 5,
            history: Vec::new(),
        })
        .await
        .unwrap();

    // 5 * 3 = 15, 15 + 7 = 22
    assert_eq!(result.value, 22);
    assert_eq!(
        result.history,
        vec!["multiplied by 3", "added 7"]
    );
}

// ═══════════════════════════════════════════════════════════════════════
//  Test 6: Custom EdgeCondition Trait Implementation
// ═══════════════════════════════════════════════════════════════════════

#[derive(Clone, Debug)]
struct RouterState {
    iteration: u32,
    max_iterations: u32,
    values: Vec<u32>,
}

/// A custom edge condition that routes based on comparing iteration to max.
struct ThresholdEdge {
    loop_target: String,
}

impl EdgeCondition<RouterState> for ThresholdEdge {
    fn resolve(&self, state: &RouterState) -> Result<String, GraphError> {
        if state.iteration < state.max_iterations {
            Ok(self.loop_target.clone())
        } else {
            Ok(END.to_string())
        }
    }

    fn possible_targets(&self) -> Option<Vec<String>> {
        Some(vec![self.loop_target.clone(), END.to_string()])
    }
}

#[tokio::test]
async fn custom_edge_condition() {
    let mut builder = GraphBuilder::<RouterState>::new();
    builder
        .add_node("process", |mut s: RouterState| async move {
            s.iteration += 1;
            s.values.push(s.iteration);
            Ok(s)
        })
        .unwrap()
        .add_edge(START, "process")
        .add_edge_condition(
            "process",
            ThresholdEdge {
                loop_target: "process".to_string(),
            },
        )
        .with_max_recursion_depth(50);

    let graph = builder.compile().unwrap();
    let result = graph
        .invoke(RouterState {
            iteration: 0,
            max_iterations: 5,
            values: Vec::new(),
        })
        .await
        .unwrap();

    assert_eq!(result.iteration, 5);
    assert_eq!(result.values, vec![1, 2, 3, 4, 5]);
}

// ═══════════════════════════════════════════════════════════════════════
//  Test 7: Error Propagation
// ═══════════════════════════════════════════════════════════════════════

#[tokio::test]
async fn error_from_node_propagates() {
    #[derive(Clone, Debug)]
    struct S;

    let mut builder = GraphBuilder::<S>::new();
    builder
        .add_node("ok_node", |s: S| async move { Ok(s) })
        .unwrap()
        .add_node("bad_node", |_s: S| async move {
            Err(GraphError::Custom(
                "external API returned 503".into(),
            ))
        })
        .unwrap()
        .add_edge(START, "ok_node")
        .add_edge("ok_node", "bad_node")
        .add_edge("bad_node", END);

    let graph = builder.compile().unwrap();
    let err = graph.invoke(S).await.unwrap_err();

    match err {
        GraphError::NodeExecutionFailed { node, message } => {
            assert_eq!(node, "bad_node");
            assert!(message.contains("503"));
        }
        other => panic!("expected NodeExecutionFailed, got: {other:?}"),
    }
}

// ═══════════════════════════════════════════════════════════════════════
//  Test 8: Concurrent Graph Invocations
// ═══════════════════════════════════════════════════════════════════════

#[tokio::test]
async fn concurrent_invocations() {
    #[derive(Clone, Debug, PartialEq)]
    struct S {
        id: u32,
        result: u32,
    }

    let mut builder = GraphBuilder::<S>::new();
    builder
        .add_node("compute", |mut s: S| async move {
            s.result = s.id * s.id;
            Ok(s)
        })
        .unwrap()
        .add_edge(START, "compute")
        .add_edge("compute", END);

    let graph = Arc::new(builder.compile().unwrap());

    let mut handles = Vec::new();
    for i in 0..10 {
        let g = graph.clone();
        handles.push(tokio::spawn(async move {
            g.invoke(S { id: i, result: 0 }).await
        }));
    }

    for (i, handle) in handles.into_iter().enumerate() {
        let result = handle.await.unwrap().unwrap();
        assert_eq!(result.id, i as u32);
        assert_eq!(result.result, (i as u32) * (i as u32));
    }
}

// ═══════════════════════════════════════════════════════════════════════
//  Test 9: Max Recursion Depth Protection
// ═══════════════════════════════════════════════════════════════════════

#[tokio::test]
async fn max_recursion_prevents_infinite_loop() {
    #[derive(Clone, Debug)]
    struct S {
        n: u32,
    }

    let mut builder = GraphBuilder::<S>::new();
    builder
        .add_node("forever", |mut s: S| async move {
            s.n += 1;
            Ok(s)
        })
        .unwrap()
        .add_edge(START, "forever")
        .add_edge("forever", "forever")
        .with_max_recursion_depth(10);

    let graph = builder.compile().unwrap();
    let err = graph.invoke(S { n: 0 }).await.unwrap_err();

    match err {
        GraphError::MaxRecursionDepthReached { node, limit } => {
            assert_eq!(node, "forever");
            assert_eq!(limit, 10);
        }
        other => panic!("expected MaxRecursionDepthReached, got: {other:?}"),
    }
}

// ═══════════════════════════════════════════════════════════════════════
//  Test 10: set_entry_point / set_finish_point convenience
// ═══════════════════════════════════════════════════════════════════════

#[tokio::test]
async fn entry_and_finish_point_convenience() {
    #[derive(Clone, Debug)]
    struct S {
        touched: bool,
    }

    let mut builder = GraphBuilder::<S>::new();
    builder
        .add_node("only", |mut s: S| async move {
            s.touched = true;
            Ok(s)
        })
        .unwrap();
    builder.set_entry_point("only");
    builder.set_finish_point("only");

    let graph = builder.compile().unwrap();
    let result = graph.invoke(S { touched: false }).await.unwrap();
    assert!(result.touched);
}

// ═══════════════════════════════════════════════════════════════════════
//  Test 11: Full LangGraph-style multi-agent workflow
// ═══════════════════════════════════════════════════════════════════════
//
//  Simulates a simplified multi-agent system:
//
//    START ─► supervisor ─┬─► researcher ─► supervisor (cycle)
//                         ├─► writer     ─► supervisor (cycle)
//                         └─► END
//

#[derive(Clone, Debug)]
struct MultiAgentState {
    task: String,
    research: Option<String>,
    draft: Option<String>,
    phase: String,
    steps: Vec<String>,
}

fn supervisor_router(state: &MultiAgentState) -> String {
    match state.phase.as_str() {
        "start" => "research".to_string(),
        "researched" => "write".to_string(),
        "written" => "finish".to_string(),
        _ => "finish".to_string(),
    }
}

#[tokio::test]
async fn multi_agent_workflow() {
    let mut builder = GraphBuilder::<MultiAgentState>::new();

    builder
        .add_node("supervisor", |mut s: MultiAgentState| async move {
            s.steps.push(format!("supervisor(phase={})", s.phase));
            Ok(s)
        })
        .unwrap()
        .add_node("researcher", |mut s: MultiAgentState| async move {
            s.research = Some(format!("Research results for: {}", s.task));
            s.phase = "researched".into();
            s.steps.push("researcher".into());
            Ok(s)
        })
        .unwrap()
        .add_node("writer", |mut s: MultiAgentState| async move {
            let research = s.research.clone().unwrap_or_default();
            s.draft = Some(format!("Draft based on: {research}"));
            s.phase = "written".into();
            s.steps.push("writer".into());
            Ok(s)
        })
        .unwrap()
        .add_edge(START, "supervisor")
        .add_conditional_edge(
            "supervisor",
            supervisor_router,
            &[
                ("research", "researcher"),
                ("write", "writer"),
                ("finish", END),
            ],
        )
        .add_edge("researcher", "supervisor")
        .add_edge("writer", "supervisor")
        .with_max_recursion_depth(20);

    let graph = builder.compile().unwrap();

    let initial = MultiAgentState {
        task: "Write a blog post about Rust".into(),
        research: None,
        draft: None,
        phase: "start".into(),
        steps: Vec::new(),
    };

    let result = graph.invoke(initial).await.unwrap();

    assert_eq!(
        result.steps,
        vec![
            "supervisor(phase=start)",
            "researcher",
            "supervisor(phase=researched)",
            "writer",
            "supervisor(phase=written)",
        ]
    );
    assert!(result.research.is_some());
    assert!(result.draft.is_some());
    assert!(result
        .draft
        .as_ref()
        .unwrap()
        .contains("Research results for"));
}
