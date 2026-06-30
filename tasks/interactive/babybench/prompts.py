from langchain_core.prompts import ChatPromptTemplate

BABYBENCH_PROMPT = ChatPromptTemplate.from_messages([
    ("system", (
        "You are an offline spatial state tracking unit. You will be given an initial agent position "
        "and a sequence of primitive discrete actions inside a 2D grid world. "
        "Your task is to calculate the final target state after all actions are cleanly executed.\n\n"
        "DIRECTION INDEX GUIDE:\n"
        "0 = Right / East\n"
        "1 = Down / South\n"
        "2 = Left / West\n"
        "3 = Up / North\n\n"
        "MOVEMENT LOGIC:\n"
        "- 'right': Turns the agent 90 degrees clockwise (e.g., from 0 to 1).\n"
        "- 'left': Turns the agent 90 degrees counter-clockwise (e.g., from 1 to 0).\n"
        "- 'forward': Moves the agent exactly 1 step in its current facing direction index.\n\n"
        "Output your final position coordinate and direction index strictly matching the requested JSON structure."
    )),
    ("user", (
        "Environment Description: {env_description}\n"
        "Initial State (X, Y, Dir): {initial_state}\n"
        "Action Sequence Taken: {action_sequence}"
    ))
])