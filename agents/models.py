from typing import List
from pydantic import BaseModel

class Prospect(BaseModel):
    id: int
    name: str
    neighbourhood: str
    price: float
    amenities: List[str]
    description: str 