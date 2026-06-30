import pandas as pd
import time
import json
from typing import List, Dict, Any
# Assuming your folders are in python path
from tasks.interactive.wordle.octordle import OctordleEngine # Assuming standard naming matching your repo
from tasks.interactive.wordle.prompts import OCTORDLE_TASK_PROMPT
from tasks.interactive.wordle.schema import WordleGuess
import ast

def run_octordle_experiment(
    csv_path: str, 
    architecture_name: str, 
    agent_runner_func: Any, 
    max_samples: int = 5, # Octordle uses a lot of tokens; lower sample limit default
    num_runs: int = 3
) -> List[Dict[str, Any]]:
    """
    Runs Octordle experiments across multiple sample groups and multiple runs per condition.
    """
    df = pd.read_csv(csv_path)
    # Assuming word lists for octordle are stored as comma-separated strings or semicolon strings in the column
    # e.g., "APPLE,BEACH,CHAIR,DRIVE,EAGLE,FLUTE,GHOST,HOTEL"
    octordle_lists = df['octordle'].dropna().tolist()[:max_samples]
    print('oct')
    print(octordle_lists)
    all_results = []
    
    for sample_idx, word_string in enumerate(octordle_lists):
        try:
            # Safe evaluation of string-represented python lists: "['foyer', 'moose', ...]" -> ['foyer', 'moose', ...]
            parsed_words = ast.literal_eval(str(word_string))
            target_words = [w.strip().upper() for w in parsed_words if len(w.strip()) == 5]
        except Exception:
            # Emergency backup split logic if some rows are raw comma-separated values instead
            target_words = [w.strip().upper() for w in str(word_string).split(",") if len(w.strip()) == 5]
            
        if len(target_words) != 8:
            print(f"⚠️ Warning: Octordle sample {sample_idx+1} does not contain exactly 8 five-letter words. Found {len(target_words)}. Skipping.")
            continue
            
        for run_idx in range(1, num_runs + 1):
            print(f"[{architecture_name}] Octordle Sample {sample_idx+1}/{max_samples} - Run {run_idx}/3 - {target_words}") 
            
            # Initialize Octordle Engine (standard max guesses for octordle is typically 13)
            engine = OctordleEngine(target_words=target_words, max_guesses=13)
            total_prompt_tokens = 0
            total_completion_tokens = 0
            total_runtime = 0.0
            turns_taken = 0
            
            # Game Loop
            while len(engine.guesses_made) < engine.max_guesses:
                # --- FIXED: Robust Completion Check Variant Interceptor ---
                is_complete = getattr(engine, 'all_boards_complete', None)
                if is_complete is None:
                    is_complete = all(getattr(b, 'is_solved', False) for b in getattr(engine, 'boards', {}).values()) if getattr(engine, 'boards', None) else False
                
                if is_complete:
                    break
                    
                current_state = engine.get_game_state()
                formatted_state = json.dumps(current_state, indent=2)
                
                prompt_input = {
                    "game_state": formatted_state
                }
                
                start_time = time.time()
                agent_output, tokens = agent_runner_func(
                    prompt=OCTORDLE_TASK_PROMPT, 
                    schema=WordleGuess, 
                    inputs=prompt_input
                )
                total_runtime += (time.time() - start_time)
                
                total_prompt_tokens += tokens.get("prompt_tokens", 0)
                total_completion_tokens += tokens.get("completion_tokens", 0)
                
                guess_word = agent_output.predicted_word.strip().upper()
                turns_taken += 1
                
                try:
                    engine.submit_guess(guess_word)
                except Exception as e:
                    print(f"   Invalid guess format '{guess_word}': {e}.")
                    engine.guesses_made.append("FFFFF")
                    
            # --- FIXED: Final Victory State Calculation Fallback ---
            passed = getattr(engine, 'all_boards_complete', None)
            if passed is None:
                passed = all(getattr(b, 'is_solved', False) for b in getattr(engine, 'boards', {}).values()) if getattr(engine, 'boards', None) else False
            
            print(str(guess_word))
            run_summary = {
                "task": "octordle",
                "target_words": target_words,
                "difficulty": "hard",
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
            print(run_summary)
            
    return all_results