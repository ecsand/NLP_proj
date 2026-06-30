import json
import time
from typing import List, Dict, Any
# Assuming your folders are in python path
from tasks.reasoning.arc.prompts import ARC_TASK_PROMPT
from tasks.reasoning.arc.schema import ARCSolution

def run_arc_experiment(
    challenges_json_path: str,
    solutions_json_path: str,
    architecture_name: str,
    agent_runner_func: Any,
    max_samples: int = 10,
    num_runs: int = 3
) -> List[Dict[str, Any]]:
    """
    Runs abstract visual-spatial reasoning matrix tasks from the ARC dataset,
    handling 3 independent execution loops per task matrix.
    """
    # Load raw JSON structures
    with open(challenges_json_path, 'r') as f:
        challenges = json.load(f)
        
    with open(solutions_json_path, 'r') as f:
        solutions = json.load(f)
        
    # Pick a list of task IDs
    task_ids = list(challenges.keys())[:max_samples]
    all_results = []
    
    for idx, task_id in enumerate(task_ids):
        task_data = challenges[task_id]
        gold_solution_grids = solutions[task_id] # This is a list of 2D lists (since test can have multiple inputs)
        
        # Build the examples demonstration string out of 'train' pairs
        examples_list = []
        for pair_idx, pair in enumerate(task_data['train']):
            inp = pair['input']
            out = pair['output']
            examples_list.append(f"Example {pair_idx+1}:\nInput Grid:\n{json.dumps(inp)}\nOutput Grid:\n{json.dumps(out)}\n")
        examples_string = "\n".join(examples_list)
        
        # Target the first test instance (standard for evaluation)
        test_input_grid = task_data['test'][0]['input']
        gold_output_grid = gold_solution_grids[0]
        
        # ARC difficulty proxy: let's classify grids larger than 10x10 as 'hard' 
        # and grids equal to or smaller than 10x10 as 'easy'
        grid_height = len(test_input_grid)
        grid_width = len(test_input_grid[0]) if grid_height > 0 else 0
        difficulty_tier = "hard" if (grid_height > 10 or grid_width > 10) else "easy"
        
        for run_idx in range(1, num_runs + 1):
            print(f"[{architecture_name}] ARC Task {task_id} ({difficulty_tier}) - Run {run_idx}/3")
            
            prompt_input = {
                "examples_string": examples_string,
                "test_input_string": json.dumps(test_input_grid)
            }
            
            start_time = time.time()
            
            # Invoke architecture framework loop
            agent_output, tokens = agent_runner_func(
                prompt=ARC_TASK_PROMPT,
                schema=ARCSolution,
                inputs=prompt_input
            )
            
            runtime = time.time() - start_time
            
            # Verify structural matrix equality
            predicted_grid = agent_output.predicted_output_grid
            passed = (predicted_grid == gold_output_grid)
            
            # Extract token details safely
            prompt_tokens = tokens.get("prompt_tokens", 0)
            completion_tokens = tokens.get("completion_tokens", 0)
            print("grids")
            print(str(agent_output.predicted_output_grid))
            print(str(gold_output_grid))
            run_summary = {
                "task": "arc",
                "task_id": task_id,
                "difficulty": difficulty_tier,
                "architecture": architecture_name,
                "run_index": run_idx,
                "passed": passed,
                "runtime_seconds": round(runtime, 3),
                "tokens": {
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                    "total_tokens": prompt_tokens + completion_tokens
                },
                "deduced_rule": agent_output.deduced_transformation_rule
            }
            
            all_results.append(run_summary)
            
    return all_results