from typing import Any
from pydantic import BaseModel,Field

class BoundingBox(BaseModel):
    x0: float
    y0: float
    x1: float
    y1: float
    
    
class NormalizedElement(BaseModel):
    type:str
    content:str
    page:int
    coordinates: BoundingBox | None = None
    metadata:dict[str,Any] = Field(default_factory=dict)
    structure:dict[str,Any] = Field(default_factory=dict)
    