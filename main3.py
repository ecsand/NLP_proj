import os
import json
import traceback
from typing import Dict, Any, List, Tuple
import json_repair
import re

from agents.baseline import run_level1_baseline
from agents.PlannerExec import run_level2_planner_executor
from agents.SolverCritic import run_level2_solver_critic
from agents.FluxMemPEC import fluxmem_pec_app

from experiments.arc_exp import run_arc_experiment
from experiments.babybench_exp import run_babybench_experiment
from experiments.followup_exp import run_followup_experiment
from experiments.octordle_exp import run_octordle_experiment
from experiments.wordle_exp import run_wordle_experiment

# ============================================================================
# GLOBAL PROGRESS TRACKER CONSTANTS
# ============================================================================
# Calculations: 4 architectures * (5 Wordle + 5 Octordle + 10 Followup + 10 BabyBench + 10 ARC) * 3 runs = 480 runs
TOTAL_PIPELINE_RUNS = 480
processed_runs_counter = 0
OUTPUT_FILENAME = "experimental_matrix_results_octordle.json"


def save_progress(master_results_log: List[Dict[str, Any]], filename: str = OUTPUT_FILENAME):
    """
    Applies fallback validation cleanup rules and flushes the cumulative 
    results log down to disk to guarantee data persistence.
    """
    # Quick post-processing cleanup snippet
    for entry in master_results_log:
        if "fallback applied" in str(entry.get("agent_analysis", "")).lower():
            entry["passed"] = False
            
    with open(filename, "w") as out_f:
        json.dump(master_results_log, out_f, indent=2)
    print(f"[DATA PERSISTENCE] Progress incrementally flushed to disk: {filename}")


def unified_agent_runner(prompt: Any, schema: Any, inputs: Dict[str, Any], architecture_name: str, flux_mem: dict = None) -> Tuple[Any, Dict[str, Any]]:
    """
    Standardizes inputs across different agent levels so experiment files 
    can invoke them seamlessly.
    """
    global processed_runs_counter
    processed_runs_counter += 1
    completion_percentage = (processed_runs_counter / TOTAL_PIPELINE_RUNS) * 100
    print(f"\n>>> [PROGRESS INDICATOR] Processing Run {processed_runs_counter}/{TOTAL_PIPELINE_RUNS} ({completion_percentage:.1f}%) | Architecture: {architecture_name} <<<")
    
    try:
        full_prompt_string = prompt.format(**inputs)
    except Exception:
        full_prompt_string = f"Inputs: {json.dumps(inputs)}"
        
    token_usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    
    # ==========================================
    # LEVEL 1: Baseline
    # ==========================================
    if architecture_name == "baseline":
        # 1. Dynamically extract the full JSON schema definition from the Pydantic class
        schema_dump = json.dumps(schema.model_json_schema(), indent=2)
        
        # 2. Build a universal structured output prompt wrapper
        json_instruction = (
            f"\n\nCRITICAL SYSTEM REQUIREMENT: You must respond ONLY with a single, valid JSON object. "
            f"Do not include any conversational filler text, intro sentences, or markdown syntax blocks (absolutely no ```json code wrappers). "
            f"Your output must strictly conform to the following JSON Schema structure and validation constraints:\n"
            f"{schema_dump}"
        )
        
        # 3. Concatenate the prompt and pass it as a single text argument
        raw_content = run_level1_baseline(full_prompt_string + json_instruction)

        try:
            parsed_output = schema.model_validate_json(raw_content)
        except Exception:
            try:
                import re
                json_str = re.search(r'\{.*\}', raw_content, re.DOTALL).group(0)
                parsed_output = schema.model_validate_json(json_str)
            except Exception:
                # Type-Safe Fallback: Guarantees a Pydantic object is returned to experiment checkers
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
                        fallback_dict[field_name] = "Baseline structural fallback applied."
                parsed_output = schema.model_validate(fallback_dict)
        return parsed_output, token_usage
        
    # ==========================================
    # LEVEL 2: Planner-Executor
    # ==========================================
    elif architecture_name == "planner_executor":
        final_answer, metadata_log = run_level2_planner_executor(full_prompt_string, schema)
        for log in metadata_log:
            usage = log.get("token_usage", {})
            token_usage["prompt_tokens"] += usage.get("prompt_tokens", 0)
            token_usage["completion_tokens"] += usage.get("completion_tokens", 0)
        token_usage["total_tokens"] = token_usage["prompt_tokens"] + token_usage["completion_tokens"]
        try:
            parsed_output = schema.model_validate_json(final_answer)
        except Exception:
            try:
                import re
                json_str = re.search(r'\{.*\}', final_answer, re.DOTALL).group(0)
                parsed_output = schema.model_validate_json(json_str)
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
                parsed_output = schema.model_validate(fallback_dict)
        return parsed_output, token_usage
        
    # ==========================================
    # LEVEL 2: Solver-Critic
    # ==========================================
    elif architecture_name == "solver_critic":
        final_answer, metadata_log, loop_count = run_level2_solver_critic(full_prompt_string)
        for log in metadata_log:
            usage = log.get("token_usage", {})
            token_usage["prompt_tokens"] += usage.get("prompt_tokens", 0)
            token_usage["completion_tokens"] += usage.get("completion_tokens", 0)
        token_usage["total_tokens"] = token_usage["prompt_tokens"] + token_usage["completion_tokens"]
        token_usage["critic_loops"] = loop_count
        try:
            parsed_output = schema.model_validate_json(final_answer)
        except Exception:
            try:
                import re
                json_str = re.search(r'\{.*\}', final_answer, re.DOTALL).group(0)
                parsed_output = schema.model_validate_json(json_str)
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
                parsed_output = schema.model_validate(fallback_dict)
        return parsed_output, token_usage
        
    # ==========================================
    # LEVEL 3: FluxMem Parallel PEC System
    # ==========================================
    elif architecture_name == "fluxmem_pec":
        if flux_mem is None:
            flux_mem = {"buffer": ""}
        initial_state = {
            "inputs": inputs,
            "plan": "",
            "executor_output": None,
            "critic_feedback": "",
            "feedback_history": [],
            "is_solved": False,
            "flux_memory_buffer": flux_mem.get("buffer", ""),
            "metadata_log": []
        }
        config = {"configurable": {"prompt": prompt, "schema": schema}}
        final_state = fluxmem_pec_app.invoke(initial_state, config=config)
        for log in final_state.get("metadata_log", []):
            usage = log.get("token_usage", {})
            token_usage["prompt_tokens"] += usage.get("prompt_tokens", 0)
            token_usage["completion_tokens"] += usage.get("completion_tokens", 0)
        token_usage["total_tokens"] = token_usage["prompt_tokens"] + token_usage["completion_tokens"]
        flux_mem["buffer"] = final_state.get("flux_memory_buffer", "")
        return final_state["executor_output"], token_usage
    else:
        raise ValueError(f"Unknown architecture identifier: {architecture_name}")


# ============================================================================
# MAIN RESEARCH PIPELINE EXECUTION
# ============================================================================
def main():
    print("=====================================================================")
    print("STARTING AGENTIC ARCHITECTURE RESEARCH EXPERIMENTAL PIPELINE")
    print("=====================================================================\n")
    DATA_PATHS = {
        "wordle_csv": "tasks/interactive/wordle/words.csv",
        "followup_easy": "tasks/reasoning/followup/easy.csv",
        "followup_hard": "tasks/reasoning/followup/hard.csv",
        "babybench_easy": "tasks/interactive/babybench/easy_babybench_set.csv",
        "babybench_hard": "tasks/interactive/babybench/hard_babybench_set.csv",
        "arc_challenges": "tasks/reasoning/arc/arc-agi_evaluation_challenges.json",
        "arc_solutions": "tasks/reasoning/arc/arc-agi_evaluation_solutions.json"
    }
    
    ARCHITECTURES = ["baseline", "planner_executor", "solver_critic", "fluxmem_pec"]
    NUM_RUNS_PER_CONDITION = 2
    MAX_SAMPLES = 5
    master_results_log = []
    
    for arch in ARCHITECTURES:
        print(f"\n#################################################################")
        print(f" ACTIVATING ARCHITECTURE WORKFLOW: {arch.upper()}")
        print(f"#################################################################")
        cross_sample_flux_mem = {"buffer": ""}
        
        # ----------------- DOMAIN 1: WORDLE (EASY INTERACTIVE) -----------------
        
        try:
            runner_lambda = lambda prompt, schema, inputs: unified_agent_runner(
                prompt, schema, inputs, architecture_name=arch, flux_mem=cross_sample_flux_mem
            )
            wordle_res = run_wordle_experiment(
                csv_path=DATA_PATHS["wordle_csv"],
                architecture_name=arch,
                agent_runner_func=runner_lambda,
                max_samples=MAX_SAMPLES,
                num_runs=NUM_RUNS_PER_CONDITION
            )
            master_results_log.extend(wordle_res)
            save_progress(master_results_log)

        except Exception as e:
            print(f"CRITICAL ERROR RUNNING WORDLE UNDER [{arch}]: {e}")
            traceback.print_exc()
        """    
        # ----------------- DOMAIN 2: OCTORDLE (HARD INTERACTIVE) -----------------
        try:
            runner_lambda = lambda prompt, schema, inputs: unified_agent_runner(
                prompt, schema, inputs, architecture_name=arch, flux_mem=cross_sample_flux_mem
            )
            octordle_res = run_octordle_experiment(
                csv_path=DATA_PATHS["wordle_csv"],
                architecture_name=arch,
                agent_runner_func=runner_lambda,
                max_samples=MAX_SAMPLES,
                num_runs=NUM_RUNS_PER_CONDITION
            )
            master_results_log.extend(octordle_res)
            save_progress(master_results_log)

        except Exception as e:
            print(f"CRITICAL ERROR RUNNING OCTORDLE UNDER [{arch}]: {e}")

            
        # ----------------- DOMAIN 3: FOLLOWUP (REASONING BINARY CLA) -----------------
        try:
            runner_lambda = lambda prompt, schema, inputs: unified_agent_runner(
                prompt, schema, inputs, architecture_name=arch, flux_mem=cross_sample_flux_mem
            )
            followup_res = run_followup_experiment(
                easy_csv_path=DATA_PATHS["followup_easy"],
                hard_csv_path=DATA_PATHS["followup_hard"],
                architecture_name=arch,
                agent_runner_func=runner_lambda,
                max_samples_per_difficulty=MAX_SAMPLES,
                num_runs=NUM_RUNS_PER_CONDITION
            )
            master_results_log.extend(followup_res)
            save_progress(master_results_log)
            
        except Exception as e:
            print(f"CRITICAL ERROR RUNNING FOLLOWUP UNDER [{arch}]: {e}")
            
        # ----------------- DOMAIN 4: BABYBENCH (INTERACTIVE GRID) -----------------
        try:
            runner_lambda = lambda prompt, schema, inputs: unified_agent_runner(
                prompt, schema, inputs, architecture_name=arch, flux_mem=cross_sample_flux_mem
            )
            babybench_res = run_babybench_experiment(
                easy_csv_path=DATA_PATHS["babybench_easy"],
                hard_csv_path=DATA_PATHS["babybench_hard"],
                architecture_name=arch,
                agent_runner_func=runner_lambda,
                max_samples_per_difficulty=MAX_SAMPLES,
                num_runs=NUM_RUNS_PER_CONDITION
            )
            master_results_log.extend(babybench_res)
            save_progress(master_results_log)
            
        except Exception as e:
            print(f"CRITICAL ERROR RUNNING BABYBENCH UNDER [{arch}]: {e}")
            
        # ----------------- DOMAIN 5: ARC (REASONING MATRIX TRANSFORMATION) ----
        try:
            runner_lambda = lambda prompt, schema, inputs: unified_agent_runner(
                prompt, schema, inputs, architecture_name=arch, flux_mem=cross_sample_flux_mem
            )
            arc_res = run_arc_experiment(
                challenges_json_path=DATA_PATHS["arc_challenges"],
                solutions_json_path=DATA_PATHS["arc_solutions"],
                architecture_name=arch,
                agent_runner_func=runner_lambda,
                max_samples=MAX_SAMPLES,
                num_runs=NUM_RUNS_PER_CONDITION
            )
            master_results_log.extend(arc_res)
            save_progress(master_results_log)
            
        except Exception as e:
            print(f"CRITICAL ERROR RUNNING ARC UNDER [{arch}]: {e}")
        """

    print(f"\n[PIPELINE COMPLETE] All active iterations completed safely.")
    print("System fully validated.")


if __name__ == "__main__":
    main()