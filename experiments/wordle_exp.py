import pandas as pd
import time
import json
import os
from typing import List, Dict, Any

from tasks.interactive.wordle.wordle import WordleEngine
from tasks.interactive.wordle.prompts import WORDLE_TASK_PROMPT
from tasks.interactive.wordle.schema import WordleGuess

def run_wordle_experiment(
    csv_path: str, 
    architecture_name: str, 
    agent_runner_func: Any, # Function executing your agent level (1, 2, or 3)
    max_samples: int = 5,  # Limit samples for testing/token budgeting
    num_runs: int = 1
) -> List[Dict[str, Any]]:
    """
    Runs Wordle experiments across multiple samples and multiple runs per condition.
    """
    # Load shared dataset
    df = pd.read_csv(csv_path)
    # Ensure column name matches your dataset's column for single words
    wordle_words = df['wordle'].dropna().str.upper().tolist()[:max_samples]
    print('wordle words')
    print(wordle_words)
    all_results = []
    
    for sample_idx, target_word in enumerate(wordle_words):
        for run_idx in range(1, num_runs + 1):
            print(f"[{architecture_name}] Wordle Sample {sample_idx+1}/{max_samples} - Run {run_idx}/3: Target = {target_word}")
            
            # Initialize metrics and engine
            engine = WordleEngine(target_word=target_word, max_guesses=6)
            total_prompt_tokens = 0
            total_completion_tokens = 0
            total_runtime = 0.0
            passed = False
            turns_taken = 0
            
            # Game Loop (Max 6 guesses)
            while len(engine.guesses_made) < engine.max_guesses and not engine.is_solved:
                current_state = engine.get_game_state()
                formatted_state = json.dumps(current_state, indent=2)
                
                # Format prompt context
                prompt_input = {
                    "game_state": formatted_state
                }
                
                # Time and invoke agent architecture
                start_time = time.time()
                # agent_runner_func handles the LangChain schema/prompt invocation
                agent_output, tokens = agent_runner_func(
                    prompt=WORDLE_TASK_PROMPT, 
                    schema=WordleGuess, 
                    inputs=prompt_input
                )
                total_runtime += (time.time() - start_time)
                
                # Extract tokens
                total_prompt_tokens += tokens.get("prompt_tokens", 0)
                total_completion_tokens += tokens.get("completion_tokens", 0)
                
                # Clean and submit guess
                guess_word = agent_output.predicted_word.strip().upper()
                turns_taken += 1
                
                try:
                    engine.submit_guess(guess_word)
                except ValueError as e:
                    print(f"  Invalid guess format '{guess_word}': {e}. Penalizing as a failed turn.")
                    # Manually append an empty/failed turn to history to avoid infinite loop
                    engine.guesses_made.append("FFFFF")
            
            passed = engine.is_solved
            
            # Structure required experiment metrics
            print("guess word wordle")
            print(agent_output.predicted_word.strip().upper())
            run_summary = {
                "task": "wordle",
                "target_word": target_word,
                "difficulty": "easy",
                "architecture": architecture_name,
                "run_index": run_idx,
                "passed": passed,
                "turns_used": turns_taken,
                "runtime_seconds": round(total_runtime, 3),
                "tokens": {
                    "prompt_tokens": total_prompt_tokens,
                    "completion_tokens": total_completion_tokens,
                    "total_tokens": total_prompt_tokens + total_completion_tokens
                }
            }
            all_results.append(run_summary)
            
    return all_results