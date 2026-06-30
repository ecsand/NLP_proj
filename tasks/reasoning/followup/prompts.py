from langchain_core.prompts import ChatPromptTemplate

FOLLOWUP_TASK_PROMPT = ChatPromptTemplate.from_messages([
    ("system", (
        "You are an advanced conversational tracking unit analyzing script dynamics.\n"
        "You will be given a segment of multi-turn dialogue between two or more characters. "
        "Your task is to determine if this dialogue segment has reached its natural conclusion (is over) or if it has been pruned prematurely (is not over).\n\n"
        "SIGNS A DIALOGUE IS OVER:\n"
        "- Conversational closure (e.g., 'See you later', 'Goodbye', 'Okay').\n"
        "- A topic is fully exhausted, or characters explicitly state they are leaving or sleeping.\n\n"
        "SIGNS A DIALOGUE IS NOT OVER (PREMATURE):\n"
        "- The dialogue ends on an open question or an unresolved demand.\n"
        "- An emotional or argumentative tension is left dangling without a rebuttal or reaction.\n\n"
        "Ignore any metadata tags like '' in the text. "
        "Output your final judgment strictly matching the requested JSON structure."
    )),
    ("user", (
        "Dialogue Segment to Analyze:\n\"\"\"\n{dialogue_text}\n\"\"\"\n\n"
        "Carefully evaluate the flow and determine if this conversation is fully complete."
    ))
])