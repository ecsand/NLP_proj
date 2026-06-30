# agents/level1_baseline.py

from agents.endpoint import get_elte_llm
from langchain_core.prompts import ChatPromptTemplate

def run_level1_baseline(task_prompt: str) -> str:

    llm = get_elte_llm(enable_thinking=False)
    

    prompt = ChatPromptTemplate.from_messages([
        ("system", "You are a helpful assistant. Solve the user's task directly and accurately."),
        ("user", "{task}")
    ])
    
    chain = prompt | llm
    response = chain.invoke({"task": task_prompt})
    
    return response.content