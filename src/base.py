from abc import ABC, abstractmethod
from dataclasses import dataclass, field


@dataclass
class Prediction:
    question: str
    prediction: str
    retrieved_ids: list[str] = field(default_factory=list)
    latency_s: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    web_calls: int = 0


class BaseQAPipeline(ABC):
    def __init__(self, name: str):
        self.name = name

    @abstractmethod
    def predict(self, question: str) -> Prediction:
        pass