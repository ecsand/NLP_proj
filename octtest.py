import json
import time
import pandas as pd
from typing import Dict, Any

# Import architecture and setup configurations
from agents.PlannerExec import run_level2_planner_executor
from tasks.interactive.wordle.prompts import OCTORDLE_TASK_PROMPT
from tasks.interactive.wordle.schema import WordleGuess
from tasks.interactive.wordle.octordle import OctordleEngine

# Mock unified runner exactly imitating main.py's structural framework
def mock_unified_agent_runner(prompt: Any, schema: Any, inputs: Dict[str, Any]) -> tuple:
    # Level 2 Planner-Executor routing block
    final_answer, metadata_log = run_level2_planner_executor(prompt.format(**inputs), schema)
    
    token_usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    for log in metadata_log:
        usage = log.get("token_usage", {})
        token_usage["prompt_tokens"] += usage.get("prompt_tokens", 0)
        token_usage["completion_tokens"] += usage.get("completion_tokens", 0)
    token_usage["total_tokens"] = token_usage["prompt_tokens"] + token_usage["completion_tokens"]
    
    # Isolate valid JSON block string via fallback parser regex
    import re
    try:
        parsed_output = schema.model_validate_json(final_answer)
    except Exception:
        try:
            json_str = re.search(r'\{.*\}', final_answer, re.DOTALL).group(0)
            parsed_output = schema.model_validate_json(json_str)
        except Exception:
            fallback_dict = {"reasoning": "Fallback applied", "predicted_word": "CRANE"}
            parsed_output = schema.model_validate(fallback_dict)
            
    return parsed_output, token_usage

def main():
    print("=====================================================================")
    print("      RUNNING ISOLATED PLANNER-EXECUTOR OCTORDLE LIVE DIAGNOSTIC")
    print("=====================================================================\n")

    # Load from target dataset and pull the row from the 'octordle' column

    csv_path = "tasks/interactive/wordle/words.csv"
    df = pd.read_csv(csv_path)
    
    # Clean and extract rows containing values, discarding empty entries
    octordle_lists = df['octordle'].dropna().tolist()
    
    target_words = []
    for raw_string in octordle_lists:
        # Try comma separation first
        words = [w.strip().upper() for w in str(raw_string).split(",") if len(w.strip()) == 5]
        if len(words) != 8:
            # Fallback semicolon check
            words = [w.strip().upper() for w in str(raw_string).split(";") if len(w.strip()) == 5]
            
        if len(words) == 8:
            target_words = words
            break # Valid 8-board puzzle dataset cluster captured!

    if not target_words:
        raise ValueError("Could not find any valid row with exactly 8 five-letter words in the 'octordle' column.")

    print(f"Target Secret Words Identified for Octordle Boards:\n{target_words}\n")
    print("-" * 70)
    # Initialize Engine
    engine = OctordleEngine(target_words=target_words, max_guesses=13)
    total_prompt_tokens = 0
    total_completion_tokens = 0
    total_runtime = 0.0
    turns_taken = 0

    # Process Interactive Engine turns
    while len(engine.guesses_made) < engine.max_guesses and not engine.all_boards_complete:
        current_state = engine.get_game_state()
        print(f"\n[TURN {len(engine.guesses_made) + 1}] Processing State Inputs...")
        
        start_time = time.time()
        agent_output, tokens = mock_unified_agent_runner(
            prompt=OCTORDLE_TASK_PROMPT,
            schema=WordleGuess,
            inputs={"game_state": json.dumps(current_state, indent=2)}
        )
        total_runtime += (time.time() - start_time)
        
        total_prompt_tokens += tokens.get("prompt_tokens", 0)
        total_completion_tokens += tokens.get("completion_tokens", 0)
        
        guess_word = agent_output.predicted_word.strip().upper()
        turns_taken += 1
        
        print(f" -> Planner-Executor Guess: '{guess_word}' (Reasoning: {agent_output.reasoning})")
        
        try:
            engine.submit_guess(guess_word)
        except ValueError as e:
            print(f"    ⚠️ Invalid layout formatting on guess '{guess_word}': {e}.")
            engine.guesses_made.append("FFFFF")

    # Generate final run dictionary object formatting matching experiment criteria
    run_summary = {
        "task": "octordle",
        "target_words": target_words,
        "difficulty": "hard",
        "architecture": "planner_executor",
        "passed": engine.all_boards_complete,
        "turns_used": turns_taken,
        "runtime_seconds": round(total_runtime, 3),
        "tokens": {
            "prompt_tokens": total_prompt_tokens,
            "completion_tokens": total_completion_tokens,
            "total_tokens": total_prompt_tokens + total_completion_tokens
        }
    }

    print("\n" + "="*70)
    print("                 LIVE RUN OBJECT SUMMARY OUTPUT")
    print("="*70)
    print(json.dumps(run_summary, indent=2))
    print("="*70)

if __name__ == "__main__":
    main()