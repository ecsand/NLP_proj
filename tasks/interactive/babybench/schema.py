
from pydantic import BaseModel, Field
from typing import List

class GridworldPrediction(BaseModel):
    step_by_step_coordinate_tracking: str = Field(
        description="A short 1-2 sentence trace log calculating the intermediate coordinates step-by-step."
    )
    predicted_final_x: int = Field(description="The final X coordinate.")
    predicted_final_y: int = Field(description="The final Y coordinate.")
    predicted_final_dir: int = Field(description="The final direction integer index (0-3).")