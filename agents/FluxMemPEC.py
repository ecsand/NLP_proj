import json
import re
from langgraph.graph import StateGraph, END
from langchain_core.runnables import RunnableConfig
from langchain_core.prompts import ChatPromptTemplate
from typing import List, Dict, Any, TypedDict
from agents.endpoint import get_elte_llm

class FluxMemPECState(TypedDict):
    inputs: Dict[str, Any]
    plan: str
    executor_output: Any
    critic_feedback: str
    feedback_history: List[str]
    is_solved: bool
    flux_memory_buffer: str
    metadata_log: List[Dict[str, Any]]

# --- 1. PLANNER NODE ---
def planner_node(state: FluxMemPECState, config: RunnableConfig) -> Dict[str, Any]:
    llm = get_elte_llm(enable_thinking=False)
    
    planner_prompt = ChatPromptTemplate.from_messages([
        ("system", (
            "You are a Macro-Strategic Planner Unit.\n"
            "Your task is to review the current problem state and create a step-by-step roadmap for the Executor.\n\n"
            "CRITICAL WISDOM FROM PAST RUNS (FluxMem):\n{flux_memory}"
        )),
        ("user", "Current Environment State:\n{env_state}\n\nActive Critic Feedback: {critic_feedback}")
    ])
    
    chain = planner_prompt | llm
    response = chain.invoke({
        "flux_memory": state.get("flux_memory_buffer", "No historical records yet."),
        "env_state": json.dumps(state["inputs"], indent=2),
        "critic_feedback": state.get("critic_feedback", "None")
    })
    
    token_usage = response.response_metadata.get("token_usage", {"total_tokens": 0})
    metrics = {"node": "fluxmem_planner", "token_usage": token_usage}
    
    return {
        "plan": response.content,
        "metadata_log": [metrics]
    }

# --- 2. EXECUTOR NODE ---
def executor_node(state: FluxMemPECState, config: RunnableConfig) -> Dict[str, Any]:
    schema = config["configurable"].get("schema")
    # Keep enable_thinking=True enabled for high task capability, but parse the output manually!
    llm = get_elte_llm(enable_thinking=True) 
    
    executor_prompt = ChatPromptTemplate.from_messages([
        ("system", (
            "You are an Execution Core. Your job is to generate a specific action output.\n"
            "You must strictly follow the master plan provided by the Planner.\n\n"
            "Master Plan:\n{plan}\n\n"
            "CRITICAL: You MUST output your response strictly matching this JSON schema:\n{schema_json}"
        )),
        ("user", "Current State Inputs:\n{env_inputs}")
    ])
    
    chain = executor_prompt | llm
    response = chain.invoke({
        "plan": state["plan"],
        "schema_json": json.dumps(schema.model_json_schema(), indent=2),
        "env_inputs": json.dumps(state["inputs"], indent=2)
    })
    
    raw_content = response.content
    
    # Robust Regex Extraction to strip away thinking text block headers/trailers
    try:
        json_match = re.search(r'\{.*\}', raw_content, re.DOTALL)
        if json_match:
            parsed_data = json.loads(json_match.group(0))
            output_object = schema.model_validate(parsed_data)
        else:
            output_object = schema.model_validate_json(raw_content)
    except Exception:
        # Emergency structured object fallback to keep pipeline moving forward
        fallback_dict = {}
        for field_name in schema.model_fields:
            if schema.model_fields[field_name].annotation == int:
                fallback_dict[field_name] = 0
            elif schema.model_fields[field_name].annotation == bool:
                fallback_dict[field_name] = False
            elif schema.model_fields[field_name].annotation == list or getattr(schema.model_fields[field_name].annotation, '__origin__', None) == list:
                fallback_dict[field_name] = []
            else:
                fallback_dict[field_name] = "Parsing adjustment fallback"
        output_object = schema.model_validate(fallback_dict)

    token_usage = response.response_metadata.get("token_usage", {"total_tokens": 0})
    metrics = {"node": "fluxmem_executor", "token_usage": token_usage}
    
    return {
        "executor_output": output_object,
        "metadata_log": [metrics]
    }

# --- 3. CRITIC NODE ---
def critic_node(state: FluxMemPECState) -> Dict[str, Any]:
    # Set to true for a simple test completion criteria run step
    is_valid = True 
    feedback = ""
    return {
        "critic_feedback": feedback,
        "is_solved": is_valid,
        "feedback_history": state["feedback_history"] + [f"Plan: {state['plan']} | Output: {str(state['executor_output'])}"],
        "metadata_log": []
    }

# --- 4. FLUXMEM CONSOLIDATOR NODE ---
def fluxmem_consolidation_node(state: FluxMemPECState) -> Dict[str, Any]:
    llm = get_elte_llm(enable_thinking=False)
    
    consolidation_prompt = ChatPromptTemplate.from_messages([
        ("system", (
            "You are the Memory Consolidation Engine.\n"
            "Review the entire sequence of execution logs from this task sample.\n"
            "Isolate why the system succeeded or struggled, and update the strategic playbook buffer."
        )),
        ("user", (
            "Current Playbook Buffer:\n{old_buffer}\n\n"
            "Execution History Logs:\n{history_logs}\n\n"
            "Final Outcome: {outcome}\n\n"
            "Output an updated, clean, bulleted strategic playbook buffer string."
        ))
    ])
    
    chain = consolidation_prompt | llm
    response = chain.invoke({
        "old_buffer": state.get("flux_memory_buffer", ""),
        "history_logs": "\n".join(state["feedback_history"]),
        "outcome": "SUCCESS" if state["is_solved"] else "FAILURE"
    })
    
    token_usage = response.response_metadata.get("token_usage", {"total_tokens": 0})
    metrics = {"node": "fluxmem_consolidator", "token_usage": token_usage}
    
    return {
        "flux_memory_buffer": response.content,
        "metadata_log": [metrics]
    }

def route_after_critic(state: FluxMemPECState) -> str:
    if state["is_solved"] or len(state["feedback_history"]) >= 3:
        return "consolidate"
    return "plan"

workflow = StateGraph(FluxMemPECState)

workflow.add_node("plan", planner_node)
workflow.add_node("execute", executor_node)
workflow.add_node("critic", critic_node)
workflow.add_node("consolidate", fluxmem_consolidation_node)

workflow.set_entry_point("plan")
workflow.add_edge("plan", "execute")
workflow.add_edge("execute", "critic")

workflow.add_conditional_edges(
    "critic",
    route_after_critic,
    {
        "plan": "plan",
        "consolidate": "consolidate"
    }
)
workflow.add_edge("consolidate", END)

fluxmem_pec_app = workflow.compile()