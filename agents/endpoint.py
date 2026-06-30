
import os
from langchain_openai import ChatOpenAI
from dotenv import load_model, load_dotenv

load_dotenv()

def get_elte_llm(enable_thinking: bool = False) -> ChatOpenAI:
    """Returns a configured LangChain LLM instance for the ELTE endpoint."""
    return ChatOpenAI(
        base_url="http://mobydick.elte-dh.hu:23432/v1",
        api_key=os.getenv("API_KEY"),
        model_name="Qwen/Qwen3.6-27B",
        temperature=0.2,
        max_tokens=2048,
        model_kwargs={
            "extra_body": {
                "top_k": 40,
                "chat_template_kwargs": {"enable_thinking": enable_thinking}
            }
        }
    )