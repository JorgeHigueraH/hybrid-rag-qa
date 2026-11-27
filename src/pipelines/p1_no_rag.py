
import time
from pydantic import BaseModel, Field
from langchain_ollama import ChatOllama

from src.base import BaseQAPipeline, Prediction


class ShortAnswer(BaseModel):
    answer: str = Field(
        description=(
            "The shortest complete factual answer supported by the model's "
            "knowledge, or exactly UNANSWERABLE when the question cannot "
            "be answered reliably."
        )
    )


# Shared instructions: identical for both experimental conditions.
BASE_SYSTEM = """
# Role
You are a precise factual question-answering system.

# Task
Answer factual questions using your existing knowledge.
This is a NO-RAG system: you cannot access external documents,
search engines, previous conversations or the user's environment.

# Answering rules
- Return only the answer, never a complete explanatory sentence.
- Provide the shortest complete answer that preserves the necessary
  information.
- Include all essential names, dates, numbers and distinguishing words.
- Do not impose an arbitrary word limit.
- Do not add explanations, introductions or confidence statements.
- Never invent information or guess.
- If you cannot reliably determine the exact answer, return UNANSWERABLE.

# Unanswerable questions
Return exactly UNANSWERABLE when:
- The question is incomplete, corrupted or meaningless.
- The question depends on missing conversational context.
- It refers to unspecified people, objects or previous messages.
- It asks about private information or the user's physical environment
  that you cannot observe.
- It is impossible to answer from the available information.

# Output
Return only the answer in the structured answer field.
For unanswerable questions, use exactly: UNANSWERABLE.
"""


FEW_SHOT_EXAMPLES = """
# Examples

Question: In what region are the Zagorci found?
Answer: northern Croatia

Question: Which railway opened beneath central London in May 2022?
Answer: Elizabeth line

Question: Who won Mexico's 2024 presidential election?
Answer: Claudia Sheinbaum

Question: What is the Alaska ferry network called?
Answer: the Alaska Marine Highway

Question: Is that the one you meant?
Answer: UNANSWERABLE

Question: What is in my left pocket right now?
Answer: UNANSWERABLE

Question: kjhgfdsa mnbvcxz
Answer: UNANSWERABLE
"""


class NoRAGPipeline(BaseQAPipeline):

    def __init__(
        self,
        model_name: str = "qwen2.5:7b",
        mode: str = "few_shot"
    ):
        if mode not in ("zero_shot", "few_shot"):
            raise ValueError(
                "mode must be 'zero_shot' or 'few_shot'"
            )

        super().__init__(
            name=f"p1_no_rag_{mode}_{model_name}"
        )

        self.mode = mode
        self.model_name = model_name

        # Identical model configuration for both conditions.
        llm = ChatOllama(
            model=model_name,
            temperature=0,
            num_predict=64,
            client_kwargs={"timeout": 15.0},
        )

        self.structured_llm = llm.with_structured_output(
            ShortAnswer,
            include_raw=True
        )

        # Only the examples change between experimental conditions.
        self.system_prompt = BASE_SYSTEM

        if mode == "few_shot":
            self.system_prompt += FEW_SHOT_EXAMPLES

    @staticmethod
    def _extract_answer(parsed) -> str:
        """Safely extract and validate the structured answer."""

        if parsed is None:
            return "UNANSWERABLE"

        if isinstance(parsed, dict):
            answer = parsed.get("answer")
        else:
            answer = getattr(parsed, "answer", None)

        if answer is None:
            return "UNANSWERABLE"

        answer = str(answer).strip()

        if not answer:
            return "UNANSWERABLE"

        if answer.upper().strip(" .") == "UNANSWERABLE":
            return "UNANSWERABLE"

        return answer

    def predict(self, question: str) -> Prediction:

        messages = [
            {
                "role": "system",
                "content": self.system_prompt
            },
            {
                "role": "user",
                "content": f"Question: {question}"
            }
        ]

        start_time = time.perf_counter()

        input_tokens = 0
        output_tokens = 0

        try:
            response = self.structured_llm.invoke(messages)

            elapsed = time.perf_counter() - start_time

            parsed = response.get("parsed")
            raw_msg = response.get("raw")

            answer_text = self._extract_answer(parsed)

            # Extract token usage when available.
            if raw_msg is not None:
                usage = getattr(
                    raw_msg,
                    "usage_metadata",
                    None
                )

                if usage:
                    input_tokens = usage.get(
                        "input_tokens", 0
                    )

                    output_tokens = usage.get(
                        "output_tokens", 0
                    )

        except Exception:
            elapsed = time.perf_counter() - start_time
            answer_text = "UNANSWERABLE"

        return Prediction(
            question=question,
            prediction=answer_text,
            retrieved_ids=[],
            latency_s=elapsed,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            web_calls=0,
        )
