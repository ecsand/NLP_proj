from pydantic import BaseModel, Field

class FollowupClassification(BaseModel):
    conversational_analysis: str = Field(
        description="A 1-2 sentence analysis of the dialogue rhythm, checking if the topic wraps up naturally, or if there are pending questions, cliffhangers, or unreciprocated statements."
    )
    is_dialogue_over: bool = Field(
        description="Set to True if the dialogue has reached a natural conclusion and is completely over. Set to False if the dialogue was cut short prematurely."
    )