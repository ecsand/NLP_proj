# agents/level2_solver_critic.py
from typing import List, Dict, Any, Tuple, TypedDict
from agents.endpoint import get_elte_llm
from langchain_core.prompts import ChatPromptTemplate
from langgraph.graph import StateGraph, END
import json
# Define maximum internal loops allowed before forcing an exit
MAX_CRITIQUE_ROUNDS = 3

class SolverCriticState(TypedDict):
    task: str                         # The original problem statement
    current_solution: str             # The current answer draft from the Solver
    critic_feedback: str              # Feedback notes from the Critic
    is_approved: bool                 # Verdict flag
    loop_count: int                   # Tracks how many times they have looped
    metadata_log: List[Dict[str, Any]] # Stores token usage records for reporting

# ==========================================
# NODE 1: THE SOLVER
# ==========================================
def solver_node(state: SolverCriticState):
    print(f"--- [SOLVER] Generating/Revising Solution (Round {state['loop_count'] + 1}) ---")
    
    # Enable reasoning for the generation phase to maximize core capabilities
    llm = get_elte_llm(enable_thinking=True)
    
    # We alter the instruction if it's an initial attempt vs a rewrite round
    if state["loop_count"] == 0:
        system_msg = "You are an expert problem solver. Provide a complete, high-quality solution to the user's task."
        user_msg = "Task: {task}"
    else:
        system_msg = "You are an adaptive problem solver. Fix your previous solution by addresssing the critic's feedback carefully."
        user_msg = "Original Task: {task}\n\nYour Previous Attempt:\n{previous}\n\nCritic's Feedback:\n{feedback}"

    prompt = ChatPromptTemplate.from_messages([
        ("system", system_msg),
        ("user", user_msg)
    ])
    
    chain = prompt | llm
    response = chain.invoke({
        "task": state["task"],
        "previous": state.get("current_solution", ""),
        "feedback": state.get("critic_feedback", "")
    })
    
    token_usage = response.response_metadata.get("token_usage", {"total_tokens": 0})
    metrics = {"node": f"solver_r{state['loop_count']+1}", "token_usage": token_usage}
    
    return {
        "current_solution": response.content,
        "metadata_log": [metrics]
    }

# ==========================================
# NODE 2: THE CRITIC
# ==========================================
def critic_node(state: SolverCriticState):
    print("--- [CRITIC] Reviewing Solution Candidate ---")
    
    # We turn off reasoning here to keep the critique concise and structurally targeted
    llm = get_elte_llm(enable_thinking=False)
    
    prompt = ChatPromptTemplate.from_messages([
        ("system", (
            "You are a strict QA inspector. Review the provided solution against the task description.\n"
            "If the solution is entirely complete, correct, and bug-free, output exactly: APPROVED\n"
            "If there are any issues, flaws, or missing items, list them clearly so the solver can fix them."
        )),
        ("user", "Task Requirement: {task}\n\nCandidate Solution:\n{solution}")
    ])
    
    chain = prompt | llm
    response = chain.invoke({"task": state["task"], "solution": state["current_solution"]})
    
    verdict = response.content.strip()
    is_approved = "APPROVED" in verdict
    
    token_usage = response.response_metadata.get("token_usage", {"total_tokens": 0})
    metrics = {"node": f"critic_r{state['loop_count']+1}", "token_usage": token_usage}
    
    return {
        "critic_feedback": verdict,
        "is_approved": is_approved,
        "loop_count": state["loop_count"] + 1,
        "metadata_log": [metrics]
    }

# Conditional routing logic to determine if we loop or stop
def route_verdict(state: SolverCriticState):
    if state["is_approved"]:
        print("--> [ROUTER] Solution Approved by Critic.")
        return "finish"
    elif state["loop_count"] >= MAX_CRITIQUE_ROUNDS:
        print("--> [ROUTER] Maximum critique rounds reached. Forcing termination.")
        return "finish"
    else:
        print("--> [ROUTER] Solution rejected. Routing back to Solver.")
        return "loop_back"

# Connect the nodes into a workflow
workflow = StateGraph(SolverCriticState)

workflow.add_node("solver", solver_node)
workflow.add_node("critic", critic_node)

workflow.set_entry_point("solver")
workflow.add_edge("solver", "critic")

# Add the conditional edge after the Critic execution
workflow.add_conditional_edges(
    "critic",
    route_verdict,
    {
        "finish": END,
        "loop_back": "solver"
    }
)

solver_critic_app = workflow.compile()

def run_level2_solver_critic(full_prompt_string: str, schema: Any) -> Tuple[str, List[Dict[str, Any]], int]:
    """
    Runner helper function for your empirical experiments.
    Returns: (final_answer, metadata_metrics_list, total_loops_run)
    """
    schema_json_string = json.dumps(schema.model_json_schema(), indent=2)
    
    # Simply pair the original task with its target data schema validation model
    task_with_schema = f"Task Specification:\n{full_prompt_string}\n\nTarget Output Schema:\n{schema_json_string}"

    initial_state = {
        "task": task_with_schema,
        "current_solution": "",
        "critic_feedback": "",
        "is_approved": False,
        "loop_count": 0,
        "metadata_log": []
    }
    
    final_output = solver_critic_app.invoke(initial_state)
    return (
        final_output["current_solution"], 
        final_output["metadata_log"], 
        final_output["loop_count"]
    )