from dataclasses import dataclass, field
from typing import List, Tuple, Optional, Dict, Any
from enum import Enum

from lifelm_v02_week_3.inference.prompting import format_prompt
from lifelm_v02_week_3.inference.config import validate_config


class HistorySelection(Enum):
    RECENT_TURNS = "recent_turns"
    TOKEN_BUDGET = "token_budget"
    ALL = "all"


class TruncationBehavior(Enum):
    DROP_OLDEST = "drop_oldest"
    DROP_NEWEST = "drop_newest"
    ERROR = "error"


@dataclass(frozen=True)
class ConversationConfig:
    enabled: bool = True
    max_previous_turns: int = 2
    history_token_budget: int = 384
    include_user_messages: bool = True
    include_assistant_messages: bool = True
    include_calculator_results: bool = False
    include_retrieved_evidence: bool = False
    history_selection: HistorySelection = HistorySelection.RECENT_TURNS
    truncation_behavior: TruncationBehavior = TruncationBehavior.DROP_OLDEST


DEFAULT_CONVERSATION_CONFIG = ConversationConfig()


@dataclass
class ConversationTurn:
    user_message: str
    assistant_message: str
    calculator_result: Optional[str] = None
    retrieved_evidence: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


class ConversationHistory:
    def __init__(self, config: Optional[ConversationConfig] = None):
        self.config = config or DEFAULT_CONVERSATION_CONFIG
        self.turns: List[ConversationTurn] = []

    def add_turn(
        self,
        user_message: str,
        assistant_message: str,
        calculator_result: Optional[str] = None,
        retrieved_evidence: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ):
        turn = ConversationTurn(
            user_message=user_message,
            assistant_message=assistant_message,
            calculator_result=calculator_result,
            retrieved_evidence=retrieved_evidence,
            metadata=metadata or {},
        )
        self.turns.append(turn)
        self._trim_history()

    def _trim_history(self):
        if not self.config.enabled:
            self.turns.clear()
            return

        cap = self.config.max_previous_turns
        if self.config.history_selection != HistorySelection.RECENT_TURNS and cap:
            cap = 10  # Hard cap for modes that select by token budget.
        self.turns[:] = self.turns[-cap:] if cap else []

    def pack(self, tokenizer, current="", system="", prompt_budget=2048, user_prefix="User: ",
             assistant_prefix="Assistant: ", turn_separator="\n", chat=True):
        def encode(text):
            return tokenizer.encode(text).ids

        current_ids = encode(system + current)
        if len(current_ids) > prompt_budget:
            raise ValueError(f"Prompt needs {len(current_ids)} tokens, but only {prompt_budget} are available")
        if not self.config.enabled or not self.turns or not self.config.history_token_budget:
            return system + current, current_ids, len(self.turns)

        turns = []
        for turn in self.turns:
            parts = []
            if self.config.include_user_messages and turn.user_message:
                parts.append(user_prefix + turn.user_message)
            if self.config.include_assistant_messages and turn.assistant_message:
                parts.append(assistant_prefix + turn.assistant_message)
            if self.config.include_calculator_results and turn.calculator_result:
                parts.append("Calculator: " + turn.calculator_result)
            if self.config.include_retrieved_evidence and turn.retrieved_evidence:
                parts.append("Evidence: " + turn.retrieved_evidence)
            if parts and chat:
                turns.append(turn_separator.join(parts) + turn_separator)
        dropped = len(self.turns) - len(turns)
        policy = self.config.truncation_behavior
        while turns:
            prefix = "".join(turns)
            prompt = system + prefix + current
            ids = encode(prompt)
            if (len(encode(prefix)) <= self.config.history_token_budget
                    and len(ids) - len(current_ids) <= self.config.history_token_budget
                    and len(ids) <= prompt_budget):
                return prompt, ids, dropped
            if policy == TruncationBehavior.ERROR:
                raise ValueError("Conversation history exceeds budget")
            turns.pop(0 if policy == TruncationBehavior.DROP_OLDEST else -1)
            dropped += 1
        return system + current, current_ids, dropped

    def get_formatted_history(
        self, tokenizer, context_length=2048, max_new_tokens=96, user_prefix="User: ",
        assistant_prefix="Assistant: ", assistant_prefix_final="Assistant:", turn_separator="\n",
    ) -> Tuple[str, List[int], int]:
        return self.pack(tokenizer, prompt_budget=context_length - max_new_tokens,
                         user_prefix=user_prefix, assistant_prefix=assistant_prefix, turn_separator=turn_separator)

    def clear(self):
        self.turns.clear()

    def __len__(self):
        return len(self.turns)

    def __iter__(self):
        return iter(self.turns)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "turns": [
                {
                    "user_message": t.user_message,
                    "assistant_message": t.assistant_message,
                    "calculator_result": t.calculator_result,
                    "retrieved_evidence": t.retrieved_evidence,
                    "metadata": t.metadata,
                }
                for t in self.turns
            ],
            "config": {
                "enabled": self.config.enabled,
                "max_previous_turns": self.config.max_previous_turns,
                "history_token_budget": self.config.history_token_budget,
                "include_user_messages": self.config.include_user_messages,
                "include_assistant_messages": self.config.include_assistant_messages,
                "include_calculator_results": self.config.include_calculator_results,
                "include_retrieved_evidence": self.config.include_retrieved_evidence,
                "history_selection": self.config.history_selection.value,
                "truncation_behavior": self.config.truncation_behavior.value,
            },
        }


def encode_prompt(
    user_text,
    tokenizer,
    context_length=2048,
    max_new_tokens=96,
    mode="qa",
    examples=(),
    evidence=(),
    history_text: str = "",
    user_prefix: str = "User: ",
    assistant_prefix: str = "Assistant: ",
    turn_separator: str = "\n",
):
    if not 0 <= max_new_tokens < context_length:
        raise ValueError("Invalid generation budget")

    input_budget = context_length - max_new_tokens

    if history_text:
        if mode == "chat":
            prompt = f"{history_text}{user_prefix}{user_text}{turn_separator}{assistant_prefix}"
        else:
            prompt = history_text + user_text
    else:
        prompt = format_prompt(
            user_text,
            mode=mode,
            examples=examples,
            evidence=evidence,
        )

    prompt_ids = tokenizer.encode(prompt).ids

    if len(prompt_ids) > input_budget:
        raise ValueError(
            f"Prompt needs {len(prompt_ids)} tokens, "
            f"but only {input_budget} are available"
        )

    return prompt, prompt_ids


def pack_chat_history(
    user_text,
    history: ConversationHistory,
    tokenizer,
    context_length=2048,
    max_new_tokens=96,
    user_prefix: str = "User: ",
    assistant_prefix: str = "Assistant: ",
    assistant_prefix_final: str = "Assistant:",
    turn_separator: str = "\n",
):
    if not user_text.strip() or not 0 <= max_new_tokens < context_length:
        raise ValueError("Invalid prompt or generation budget")
    current = f"{user_prefix}{user_text}{turn_separator}{assistant_prefix_final}"
    return history.pack(tokenizer, current=current, prompt_budget=context_length - max_new_tokens,
                        user_prefix=user_prefix, assistant_prefix=assistant_prefix, turn_separator=turn_separator)


def build_conversation_config_from_dict(config_dict: Dict[str, Any]) -> ConversationConfig:
    validated = validate_config(config_dict)
    return ConversationConfig(
        enabled=validated.get("conversation_enabled", True),
        max_previous_turns=validated.get("max_previous_turns", 2),
        history_token_budget=validated.get("history_token_budget", 384),
        include_user_messages=validated.get("include_user_messages", True),
        include_assistant_messages=validated.get("include_assistant_messages", True),
        include_calculator_results=validated.get("include_calculator_results", False),
        include_retrieved_evidence=validated.get("include_retrieved_evidence", False),
        history_selection=HistorySelection(validated.get("history_selection", "recent_turns")),
        truncation_behavior=TruncationBehavior(validated.get("truncation_behavior", "drop_oldest")),
    )


if __name__ == "__main__":
    from pathlib import Path
    from tokenizers import Tokenizer

    tokenizer_path = (
        Path(__file__).resolve().parents[1]
        / "data/bpe_16k/tokenizer.json"
    )

    tokenizer = Tokenizer.from_file(str(tokenizer_path))

    print("=== Conversation History Tests ===")

    history = ConversationHistory(DEFAULT_CONVERSATION_CONFIG)
    history.add_turn("What is a tensor?", "A multidimensional array.")
    history.add_turn("What is a matrix?", "A two-dimensional array.")

    prompt, ids, dropped = pack_chat_history(
        "Give me an example.",
        history,
        tokenizer
    )

    print("\nPacked conversation:")
    print(prompt)
    print("Prompt tokens:", len(ids))
    print("Dropped turns:", dropped)

    assert dropped == 0
    assert len(ids) <= 1952

    expected = (
        "User: What is a matrix?\n"
        "Assistant: A two-dimensional array.\n"
        "User: Give me an example.\n"
        "Assistant:"
    )

    expected_ids = tokenizer.encode(expected).ids

    prompt, ids, dropped = pack_chat_history(
        "Give me an example.",
        history,
        tokenizer,
        context_length=len(expected_ids) + 100,
        max_new_tokens=100
    )

    assert prompt == expected
    assert ids == expected_ids
    assert dropped == 1

    print("Conversation history tests passed")

    current_question = "Give me an example."
    current_prompt = format_prompt(current_question, "chat")
    current_ids = tokenizer.encode(current_prompt).ids

    try:
        pack_chat_history(
            current_question,
            history,
            tokenizer,
            context_length=len(current_ids) + 99,
            max_new_tokens=100
        )
    except ValueError as error:
        print("Expected error:", error)
    else:
        raise AssertionError("Oversized prompt was accepted")

    print("Current prompt protection test passed")

    print("\n=== Config Tests ===")
    config = ConversationConfig(
        enabled=True,
        max_previous_turns=1,
        history_token_budget=100,
        include_calculator_results=True,
        include_retrieved_evidence=True,
    )
    history2 = ConversationHistory(config)
    history2.add_turn("Q1", "A1", calculator_result="calc1", retrieved_evidence="ev1")
    history2.add_turn("Q2", "A2", calculator_result="calc2", retrieved_evidence="ev2")
    print(f"History length: {len(history2)}")
    print(f"Turns: {history2.to_dict()}")

    print("\n=== All context tests passed ===")
