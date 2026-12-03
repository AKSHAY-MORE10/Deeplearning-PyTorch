import os
from typing import TypedDict



# 1 typed dict
class state(TypedDict):
    topic : str
    summary : str
    score : str


# 2 pydantic approach
from pydantic import BaseModel, field_validator

class State(BaseModel):
    topic : str
    summary : str
    score : str = ""

    @field_validator("score")
    def validate_score(cls, value):
        if value not in ["", "low", "medium", "high"]:
            raise ValueError("score must be one of: '', 'low', 'medium', 'high'")
        return value


# 3 python dataclass approach
from dataclasses import dataclass, field

class StateDataClass:
    topic : str
    summary : str
    score : str = field(default="")

    def __post_init__(self):
        if self.score not in ["", "low", "medium", "high"]:
            raise ValueError("score must be one of: '', 'low', 'medium', 'high'")




from langgraph.graph import MessageState

class StateMessageState(MessageState):
    def __init__(self, topic: str, summary: str, score: str = ""):
        super().__init__()
        self.state = State(topic=topic, summary=summary, score=score)


