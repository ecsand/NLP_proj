import pandas as pd
import time
import re
from typing import List, Dict, Any
# Assuming your folders are in python path
from tasks.interactive.babybench.prompts import BABYBENCH_PROMPT
from tasks.interactive.babybench.schema import GridworldPrediction

def run_babybench_experiment(
    easy_csv_path: str,
    hard_csv_path: str,
    architecture_name: str,
    agent_runner_func: Any,  # Function executing your agent level (1, 2, or 3)
    max_samples_per_difficulty: int = 10,
    num_runs: int = 3
) -> List[Dict[str, Any]]:
    """
    Runs BabyBench gridworld navigation tracking experiments across Easy and Hard sets,
    handling 3 independent execution loops per condition.
    """
    # Load and tag datasets
    df_easy = pd.read_csv(easy_csv_path)
    df_easy['difficulty_tier'] = 'easy'
    
    df_hard = pd.read_csv(hard_csv_path)
    df_hard['difficulty_tier'] = 'hard'
    
    # Combine datasets for unified orchestration loop
    combined_df = pd.concat([
        df_easy.head(max_samples_per_difficulty),
        df_hard.head(max_samples_per_difficulty)
    ], ignore_index=True)
    
    all_results = []
    
    for idx, row in combined_df.iterrows():
        # Extracted variables matching BABYBENCH_PROMPT expected input names
        env_desc = row.get('env_description', 'A standard 2D discrete grid world.')
        initial_state = row['initial_state']
        action_sequence = row['action_sequence']
        difficulty_tier = row['difficulty_tier']
        
        # --- FIXED: Robust Ground Truth Extraction from 'target_state' ---
        try:
            if 'final_x' in row and pd.notna(row['final_x']):
                gold_x = int(row['final_x'])
                gold_y = int(row['final_y'])
                gold_dir = int(row['final_dir'])
                print("gold")
                print(gold_x)
                print(gold_y)
                print(gold_dir)
            else:
                # Parse target_state format: "((3, 4), 2)"
                target_str = str(row['target_state'])
                numbers = [int(s) for s in re.findall(r'\d+', target_str)]
                gold_x = numbers[0]
                gold_y = numbers[1]
                gold_dir = numbers[2]
                print("gold1")
                print(gold_x)
                print(gold_y)
                print(gold_dir)
        except Exception as e:
            print(f"⚠️ Warning: Skipping row {idx} due to target ground-truth parsing layout failure: {e}")
            continue
        
        for run_idx in range(1, num_runs + 1):
            print(f"[{architecture_name}] BabyBench Index {idx} ({difficulty_tier}) - Run {run_idx}/3 - {target_str}")
            
            prompt_input = {
                "env_description": env_desc,
                "initial_state": initial_state,
                "action_sequence": action_sequence
            }
            
            start_time = time.time()
            
            # Invoke architecture framework loop
            try:
                agent_output, tokens = agent_runner_func(
                    prompt=BABYBENCH_PROMPT,
                    schema=GridworldPrediction,
                    inputs=prompt_input
                )
            except Exception as e:
                print(f"    ❌ Agent runtime crash on run {run_idx}: {e}")
                continue
            
            runtime = time.time() - start_time
            
            # Verify coordinates and direction strictly match ground truth
            print("agent output")
            print(str(agent_output.predicted_final_x))
            match_x = (agent_output.predicted_final_x == gold_x)
            match_y = (agent_output.predicted_final_y == gold_y)
            match_dir = (agent_output.predicted_final_dir == gold_dir)
            
            passed = (match_x and match_y and match_dir)
            
            # Extract token details safely
            prompt_tokens = tokens.get("prompt_tokens", 0)
            completion_tokens = tokens.get("completion_tokens", 0)
            
            run_summary = {
                "task": "babybench",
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
                "coordinates_matched": {
                    "x": match_x,
                    "y": match_y,
                    "dir": match_dir
                },
                "trace_log": getattr(agent_output, 'step_by_step_coordinate_tracking', []),
                "target":target_str,
                "output": str(agent_output)
            }
            
            all_results.append(run_summary)

            
    return all_results