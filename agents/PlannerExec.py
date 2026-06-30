# agents/level2_multi_agent.py
import json
import re
from typing import List, TypedDict, Dict, Any, Tuple
from pydantic import BaseModel, Field
from agents.endpoint import get_elte_llm
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableConfig
from langgraph.graph import StateGraph, END

# Define a Pydantic schema so the Planner returns a strictly formatted JSON list
class PlanSchema(BaseModel):
    steps: List[str] = Field(description="A step-by-step numbered list of tasks to execute.")

# This is the internal memory shared between our agents
class PlannerExecutorState(TypedDict):
    task: str                       # Original prompt
    plan: List[str]                 # Output from the Planner
    final_answer: str               # Output from the Executor
    metadata_log: List[Dict[str, Any]] # Tracks tokens used at each node

# ==========================================
# NODE 1: THE PLANNER
# ==========================================
def planner_node(state: PlannerExecutorState):
    print("\n--- [PLANNER] Creating Strategy Blueprint ---")
    
    # We turn off enable_thinking here to keep the planning concise
    llm = get_elte_llm(enable_thinking=False)
    
    planner_prompt = ChatPromptTemplate.from_messages([
        ("system", (
            "You are an expert strategist. Break down the user's task into logical, sequential steps.\n"
            "CRITICAL: You must return your response strictly as a JSON object matching this schema:\n"
            '{{"steps": ["step 1", "step 2", "step 3"]}}'  # Fixed: Doubled braces to escape LangChain template variable checking
        )),
        ("user", "Task: {task}")
    ])
    
    chain = planner_prompt | llm
    response = chain.invoke({"task": state["task"]})
    
    raw_content = response.content
    steps = []
    
    # Use our robust regex pattern extractor to isolate the JSON plan dictionary
    try:
        json_match = re.search(r'\{.*\}', raw_content, re.DOTALL)
        if json_match:
            parsed_json = json.loads(json_match.group(0))
            steps = parsed_json.get("steps", [])
        else:
            steps = json.loads(raw_content).get("steps", [])
    except Exception:
        # Secure default roadmap fallback if the model completely fails to format the text
        steps = ["Analyze input data context patterns", "Process required transformations", "Format final structural grid array"]
    
    # Log metrics
    token_usage = response.response_metadata.get("token_usage", {"total_tokens": 0})
    metrics = {"node": "planner", "token_usage": token_usage}
    
    return {
        "plan": steps,
        "metadata_log": [metrics]
    }

# ==========================================
# NODE 2: THE EXECUTOR
# ==========================================
def executor_node(state: PlannerExecutorState, config: RunnableConfig):
    print("--- [EXECUTOR] Implementing Plan Strategy ---")
    
    schema = config["configurable"].get("schema")
    llm = get_elte_llm(enable_thinking=True)
    
    executor_prompt = ChatPromptTemplate.from_messages([
        ("system", (
            "You are an elite executor. Use the provided plan step-by-step to generate the final, absolute solution to the original task.\n"
            "CRITICAL: Your response MUST be valid JSON conforming exactly to this schema:\n{schema_json}"
        )),
        ("user", "Original Task: {task}\n\nExecution Blueprint:\n{plan}")
    ])
    
    formatted_plan = "\n".join([f"{i+1}. {step}" for i, step in enumerate(state["plan"])])
    
    chain = executor_prompt | llm
    response = chain.invoke({
        "task": state["task"], 
        "plan": formatted_plan,
        "schema_json": json.dumps(schema.model_json_schema(), indent=2)
    })
    
    raw_content = response.content
    
    # Isolate JSON content substring away from thinking tags or markdown blocks
    json_string_extracted = raw_content
    json_match = re.search(r'\{.*\}', raw_content, re.DOTALL)
    if json_match:
        json_string_extracted = json_match.group(0)
    
    # Safety Gate fallback object builder matching target Pydantic structural types
    try:
        json.loads(json_string_extracted)
    except Exception:
        fallback_dict = {}
        for field_name, field_info in schema.model_fields.items():
            type_str = str(field_info.annotation)
            if "List[List" in type_str or "list[list" in type_str:
                fallback_dict[field_name] = [[0]]
            elif "List" in type_str or "list" in type_str:
                fallback_dict[field_name] = []
            elif "int" in type_str:
                fallback_dict[field_name] = 0
            elif "bool" in type_str:
                fallback_dict[field_name] = False
            else:
                fallback_dict[field_name] = "Emergency parsing fallback applied."
        json_string_extracted = json.dumps(fallback_dict)
        
    # Log metrics
    token_usage = response.response_metadata.get("token_usage", {"total_tokens": 0})
    metrics = {"node": "executor", "token_usage": token_usage}
    
    return {
        "final_answer": json_string_extracted,
        "metadata_log": [metrics]
    }

# Build the operational graph
workflow = StateGraph(PlannerExecutorState)

workflow.add_node("planner", planner_node)
workflow.add_node("executor", executor_node)

workflow.set_entry_point("planner")
workflow.add_edge("planner", "executor")
workflow.add_edge("executor", END)

planner_executor_app = workflow.compile()

def run_level2_planner_executor(task_prompt: str, schema: Any) -> Tuple[str, List[Dict[str, Any]]]:
    initial_state = {
        "task": task_prompt,
        "plan": [],
        "final_answer": "",
        "metadata_log": []
    }
    
    config = {"configurable": {"schema": schema}}
    final_output = planner_executor_app.invoke(initial_state, config=config)
    return final_output["final_answer"], final_output["metadata_log"]