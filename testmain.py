import json
import time
import re
import pandas as pd
from typing import Dict, Any

from agents.baseline import run_level1_baseline
from agents.PlannerExec import run_level2_planner_executor
from agents.SolverCritic import run_level2_solver_critic
from agents.FluxMemPEC import fluxmem_pec_app

from tasks.interactive.wordle.prompts import WORDLE_TASK_PROMPT, OCTORDLE_TASK_PROMPT
from tasks.interactive.wordle.schema import WordleGuess
from tasks.interactive.babybench.prompts import BABYBENCH_PROMPT
from tasks.interactive.babybench.schema import GridworldPrediction
from tasks.interactive.wordle.octordle import OctordleEngine

# Re-use your unified runner logic to mimic main.py exactly
from main import unified_agent_runner

def get_single_test_tasks() -> Dict[str, Dict[str, Any]]:
    """Loads exactly one valid task context sample for Octordle and BabyBench."""
    tasks = {}

    # 1. Octordle Data Matching Loop
    df_words = pd.read_csv("tasks/interactive/wordle/words.csv")
    octordle_lists = df_words['octordle'].dropna().tolist()
    target_words = []
    for raw_string in octordle_lists:
        words = [w.strip().upper() for w in str(raw_string).split(",") if len(w.strip()) == 5]
        if len(words) != 8:
            words = [w.strip().upper() for w in str(raw_string).split(";") if len(w.strip()) == 5]
        if len(words) == 8:
            target_words = words
            break

    if not target_words:
        # Emergency backup fallback targets if your dataset row is empty
        target_words = ["APPLE", "BEACH", "CHAIR", "DRIVE", "EAGLE", "FLUTE", "GHOST", "HOTEL"]

    tasks["Octordle (Hard)"] = {
        "prompt": OCTORDLE_TASK_PROMPT,
        "schema": WordleGuess,
        "target_words": target_words,
        "is_interactive_loop": True,
        "type": "octordle"
    }

    # 2. BabyBench Ground-Truth Extraction
    df_baby = pd.read_csv("tasks/interactive/babybench/easy_babybench_set.csv")
    row = df_baby.iloc[0]
    
    # Direct ground truth parse block matching babybench_exp updates
    target_str = str(row['target_state'])
    numbers = [int(s) for s in re.findall(r'\d+', target_str)]
    
    tasks["BabyBench (Easy/Hard)"] = {
        "prompt": BABYBENCH_PROMPT,
        "schema": GridworldPrediction,
        "is_interactive_loop": True,
        "type": "babybench",
        "gold_metrics": {"x": numbers[0], "y": numbers[1], "dir": numbers[2]},
        "inputs": {
            "env_description": row.get('env_description', 'A standard 2D discrete grid world.'),
            "initial_state": row['initial_state'],
            "action_sequence": row['action_sequence']
        }
    }

    return tasks

def main():
    print("=====================================================================")
    print("      RUNNING INTERACTIVE LOOP TELEMETRY DIAGNOSTIC BENCHMARK")
    print("=====================================================================\n")

    test_tasks = get_single_test_tasks()
    architectures = ["baseline"]
    mock_flux_mem = {"buffer": "Initial Setup: Focus on strict step-by-step logic checks."}

    scorecard = []

    for task_name, payload in test_tasks.items():
        print(f"\nEvaluating Category Domain: {task_name.upper()}")
        print("-" * 60)
        
        for arch in architectures:
            print(f" -> Invoking Interactive Runner: {arch}...")
            start_time = time.time()
            
            try:
                # ----------------- OCTORDLE INTERACTIVE ENGINE LOOP -----------------
                if payload.get("type") == "octordle":
                    engine = OctordleEngine(target_words=payload["target_words"], max_guesses=13)
                    total_prompt_tokens = 0
                    total_completion_tokens = 0
                    total_runtime = 0.0
                    turns_taken = 0
                    
                    while len(engine.guesses_made) < engine.max_guesses and not engine.all_boards_complete:
                        current_state = engine.get_game_state()
                        step_start = time.time()
                        
                        agent_output, tokens = unified_agent_runner(
                            prompt=payload["prompt"],
                            schema=payload["schema"],
                            inputs={"game_state": json.dumps(current_state, indent=2)},
                            architecture_name=arch,
                            flux_mem=mock_flux_mem
                        )
                        total_runtime += (time.time() - step_start)
                        total_prompt_tokens += tokens.get("prompt_tokens", 0)
                        total_completion_tokens += tokens.get("completion_tokens", 0)
                        
                        guess_word = str(agent_output.predicted_word if hasattr(agent_output, 'predicted_word') else agent_output).strip().upper()[:5]
                        turns_taken += 1
                        
                        try:
                            engine.submit_guess(guess_word)
                        except Exception:
                            engine.guesses_made.append("FFFFF")
                            
                    run_summary = {
                        "task": "octordle",
                        "target_words": payload["target_words"],
                        "difficulty": "hard",
                        "architecture": arch,
                        "passed": engine.all_boards_complete,
                        "turns_used": turns_taken,
                        "runtime_seconds": round(total_runtime, 3),
                        "tokens": {
                            "prompt_tokens": total_prompt_tokens,
                            "completion_tokens": total_completion_tokens,
                            "total_tokens": total_prompt_tokens + total_completion_tokens
                        }
                    }

                # ----------------- BABYBENCH INTERACTIVE EVALUATION -----------------
                elif payload.get("type") == "babybench":
                    step_start = time.time()
                    agent_output, tokens = unified_agent_runner(
                        prompt=payload["prompt"],
                        schema=payload["schema"],
                        inputs=payload["inputs"],
                        architecture_name=arch,
                        flux_mem=mock_flux_mem
                    )
                    total_runtime = time.time() - step_start
                    
                    gold = payload["gold_metrics"]
                    match_x = (getattr(agent_output, 'predicted_final_x', -1) == gold["x"])
                    match_y = (getattr(agent_output, 'predicted_final_y', -1) == gold["y"])
                    match_dir = (getattr(agent_output, 'predicted_final_dir', -1) == gold["dir"])
                    
                    run_summary = {
                        "task": "babybench",
                        "difficulty": "easy",
                        "architecture": arch,
                        "passed": (match_x and match_y and match_dir),
                        "runtime_seconds": round(total_runtime, 3),
                        "tokens": tokens,
                        "coordinates_matched": {"x": match_x, "y": match_y, "dir": match_dir},
                        "trace_log": getattr(agent_output, 'step_by_step_coordinate_tracking', [])
                    }

                # Print out raw structured formatting payload mapping to stdout
                print("\n" + f"--- [METRICS DICTIONARY LOG: {task_name}] ---")
                print(json.dumps(run_summary, indent=2))
                
                scorecard.append({
                    "Category": task_name,
                    "Architecture": arch,
                    "Status": "SUCCESS",
                    "Runtime (s)": run_summary["runtime_seconds"],
                    "Tokens Used": run_summary["tokens"].get("total_tokens", 0)
                })

            except Exception as e:
                elapsed = time.time() - start_time
                print(f" ❌ CRASHED! [{elapsed:.2f}s] Error: {e}")
                scorecard.append({
                    "Category": task_name,
                    "Architecture": arch,
                    "Status": f"ERROR: {str(e)[:25]}",
                    "Runtime (s)": round(elapsed, 2),
                    "Tokens Used": 0
                })

    print("\n" + "="*70)
    print("                      BENCHMARK SCORECARD SUMMARY")
    print("="*70)
    print(f"{'Category':<25} | {'Architecture':<18} | {'Status':<10} | {'Runtime':<10} | {'Tokens':<6}")
    print("-" * 75)
    for entry in scorecard:
        print(f"{entry['Category']:<25} | {entry['Architecture']:<18} | {entry['Status']:<10} | {entry['Runtime (s)']:<8}s | {entry['Tokens Used']:<6}")
    print("="*70)

if __name__ == "__main__":
    main()