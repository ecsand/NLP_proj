from pydantic import BaseModel, Field

class WordleGuess(BaseModel):
    reasoning: str = Field(
        description="A 1-2 sentence rationalization of why this 5-letter word is optimal based on past hints (green/yellow/black letters)."
    )
    predicted_word: str = Field(
        description="The exactly 5-letter English word guess. Must contain only characters from A-Z."
    )