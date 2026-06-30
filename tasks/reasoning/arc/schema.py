from pydantic import BaseModel, Field
from typing import List

class ARCSolution(BaseModel):
    deduced_transformation_rule: str = Field(
        description="A concise 1-2 sentence explanation of the logical rule governing the input-to-output matrix changes."
    )
    predicted_output_grid: List[List[int]] = Field(
        description="The final 2D integer array solution calculated by applying the rule to the test input."
    )