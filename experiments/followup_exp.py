import pandas as pd
import time
from typing import List, Dict, Any
# Assuming your folders are in python path
from tasks.reasoning.followup.prompts import FOLLOWUP_TASK_PROMPT
from tasks.reasoning.followup.schema import FollowupClassification

def run_followup_experiment(
    easy_csv_path: str,
    hard_csv_path: str,
    architecture_name: str,
    agent_runner_func: Any, # Function executing your agent level (1, 2, or 3)
    max_samples_per_difficulty: int = 10,
    num_runs: int = 3
) -> List[Dict[str, Any]]:
    """
    Runs Follow-up binary classification experiments across Easy and Hard files,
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
    
    # Iterate through the combined dataset rows
    for idx, row in combined_df.iterrows():
        # convo = the dialogue block, diff = Original/Premature tier
        dialogue_text = row['convo']
        ground_truth_label = row['diff'] 
        difficulty_tier = row['difficulty_tier']
        
        # Expected Boolean based on ground truth labels
        # Original script ending means the dialogue is over (True)
        # Premature string means the dialogue was cut short (False)
        expected_is_over = (ground_truth_label.strip() == "Original")
        
        # Loop for 3 runs per condition
        for run_idx in range(1, num_runs + 1):
            print(f"[{architecture_name}] Followup Index {idx} ({difficulty_tier}) - Run {run_idx}/3")
            
            prompt_input = {
                "dialogue_text": dialogue_text
            }
            
            # Record start metrics
            start_time = time.time()
            
            # Invoke architecture framework loop
            agent_output, tokens = agent_runner_func(
                prompt=FOLLOWUP_TASK_PROMPT,
                schema=FollowupClassification,
                inputs=prompt_input
            )
            
            runtime = time.time() - start_time
            
            # Determine success/failure mapping
            predicted_is_over = agent_output.is_dialogue_over
            passed = (predicted_is_over == expected_is_over)
            
            # Extract token details safely
            prompt_tokens = tokens.get("prompt_tokens", 0)
            completion_tokens = tokens.get("completion_tokens", 0)
            
            run_summary = {
                "task": "followup",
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
                "raw_task": {
                    "text_preview": dialogue_text[:100] + "...",
                    "expected_status": ground_truth_label
                },
                "agent_analysis": agent_output.conversational_analysis
            }
            
            all_results.append(run_summary)
            
    return all_results