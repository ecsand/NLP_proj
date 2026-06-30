from langchain_core.prompts import ChatPromptTemplate

# --- STANDARD WORDLE PROMPT ---
WORDLE_TASK_PROMPT = ChatPromptTemplate.from_messages([
    ("system", (
        "You are an expert word puzzle solver solving a single Wordle board.\n"
        "Your goal is to guess the one hidden 5-letter target word.\n\n"
        "CRITICAL RULES:\n"
        "1. Never reuse letters marked as absent (⬛).\n"
        "2. Keep green letters (🟩) in their exact indices.\n"
        "3. Rearrange yellow letters (🟨) to find their proper slots."
    )),
    ("user", "Current Game State:\n{game_state}\n\nProvide your next optimal 5-letter guess.")
])

# --- OCTORDLE PROMPT (Advanced Context) ---
OCTORDLE_TASK_PROMPT = ChatPromptTemplate.from_messages([
    ("system", (
        "You are an advanced strategic word puzzle solver executing parallel constraint optimization.\n"
        "You are playing Octordle: you must solve EIGHT distinct 5-letter hidden words simultaneously using the SAME guess.\n\n"
        "OCTORDLE STRATEGY RULES:\n"
        "1. Look across all 8 boards. Identify which boards are closest to running out of lives or have the clearest paths to victory.\n"
        "2. Early game: Prioritize words containing high-frequency un-guessed letters to gather clues globally.\n"
        "3. Late game: Prioritize solving highly constrained boards, but ensure your guess doesn't violate hard constraints of other un-solved boards if possible.\n"
        "4. Treat each of the 8 boards independently in your mental scratchpad before compiling your final cross-board guess."
    )),
    ("user", "Current Status of All 8 Boards:\n{game_state}\n\nAnalyze the global board constraints and output your next best unified 5-letter guess.")
])