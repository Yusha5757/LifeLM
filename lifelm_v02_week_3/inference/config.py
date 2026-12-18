from copy import deepcopy
from dataclasses import dataclass, field
from typing import Optional, List, Dict, Any, Union
from enum import Enum
import json
import math


class ConfigCategory(Enum):
    MODEL = "model"
    SAMPLING = "sampling"
    REPETITION = "repetition"
    STOPPING = "stopping"
    GENERATION = "generation"
    LOGITS = "logits"
    PROMPT = "prompt"
    TOKENIZER = "tokenizer"
    PERFORMANCE = "performance"
    DIAGNOSTICS = "diagnostics"


class ParameterType(Enum):
    STRING = "string"
    INTEGER = "integer"
    FLOAT = "float"
    BOOLEAN = "boolean"
    ENUM = "enum"
    LIST = "list"
    DICT = "dict"


@dataclass(frozen=True)
class ConfigParameter:
    name: str
    category: ConfigCategory
    param_type: ParameterType
    default: Any
    description: str
    min_value: Optional[Union[int, float]] = None
    max_value: Optional[Union[int, float]] = None
    allowed_values: Optional[List[Any]] = None
    dependencies: List[str] = field(default_factory=list)
    is_experimental: bool = False
    is_read_only: bool = False
    is_implemented: bool = True


CONFIG_PARAMETERS = [
    ConfigParameter(
        name="checkpoint",
        category=ConfigCategory.MODEL,
        param_type=ParameterType.ENUM,
        default="fcl03_final",
        description="Model checkpoint to use",
        allowed_values=["fcl03_final", "fcl03_s075"],
        dependencies=[],
        is_read_only=False,
    ),
    ConfigParameter(
        name="precision",
        category=ConfigCategory.MODEL,
        param_type=ParameterType.ENUM,
        default="fp32",
        description="Numerical precision for inference",
        allowed_values=["fp32", "int8_dynamic"],
        is_experimental=True,
    ),
    ConfigParameter(
        name="quantization",
        category=ConfigCategory.MODEL,
        param_type=ParameterType.ENUM,
        default="none",
        description="Quantization mode",
        allowed_values=["none", "dynamic_int8"],
        is_experimental=True,
    ),
    ConfigParameter(
        name="device",
        category=ConfigCategory.MODEL,
        param_type=ParameterType.STRING,
        default="cpu",
        description="Device for inference",
        is_read_only=True,
    ),
    ConfigParameter(
        name="context_length",
        category=ConfigCategory.MODEL,
        param_type=ParameterType.INTEGER,
        default=2048,
        description="Native context length",
        min_value=1,
        max_value=2048,
        is_read_only=True,
    ),
    ConfigParameter(
        name="kv_cache_enabled",
        category=ConfigCategory.MODEL,
        param_type=ParameterType.BOOLEAN,
        default=True,
        description="Enable KV cache for faster generation",
    ),
    ConfigParameter(
        name="optimized_inference",
        category=ConfigCategory.MODEL,
        param_type=ParameterType.BOOLEAN,
        default=True,
        description="Use optimized inference path (preallocated KV, precomputed RoPE)",
    ),
    ConfigParameter(
        name="intra_op_threads",
        category=ConfigCategory.MODEL,
        param_type=ParameterType.INTEGER,
        default=4,
        description="Number of intra-op CPU threads",
        min_value=1,
        max_value=16,
    ),
    ConfigParameter(
        name="inter_op_threads",
        category=ConfigCategory.MODEL,
        param_type=ParameterType.INTEGER,
        default=1,
        description="Number of inter-op CPU threads",
        min_value=1,
        max_value=16,
    ),
    ConfigParameter(
        name="sampling_mode",
        category=ConfigCategory.SAMPLING,
        param_type=ParameterType.ENUM,
        default="greedy",
        description="Decoding mode",
        allowed_values=["greedy", "stochastic"],
    ),
    ConfigParameter(
        name="temperature",
        category=ConfigCategory.SAMPLING,
        param_type=ParameterType.FLOAT,
        default=0.0,
        description="Sampling temperature (0 = greedy)",
        min_value=0.0,
        max_value=2.0,
    ),
    ConfigParameter(
        name="top_k",
        category=ConfigCategory.SAMPLING,
        param_type=ParameterType.INTEGER,
        default=None,
        description="Top-k sampling (None = disabled)",
        min_value=1,
    ),
    ConfigParameter(
        name="top_p",
        category=ConfigCategory.SAMPLING,
        param_type=ParameterType.FLOAT,
        default=1.0,
        description="Top-p (nucleus) sampling",
        min_value=0.0,
        max_value=1.0,
    ),
    ConfigParameter(
        name="min_p",
        category=ConfigCategory.SAMPLING,
        param_type=ParameterType.FLOAT,
        default=0.0,
        description="Min-p sampling threshold",
        min_value=0.0,
        max_value=1.0,
    ),
    ConfigParameter(
        name="eta",
        category=ConfigCategory.SAMPLING,
        param_type=ParameterType.FLOAT,
        default=0.0,
        description="Eta sampling parameter",
        min_value=0.0,
        max_value=1.0,
        is_experimental=True,
    ),
    ConfigParameter(
        name="typical_p",
        category=ConfigCategory.SAMPLING,
        param_type=ParameterType.FLOAT,
        default=1.0,
        description="Typical sampling parameter",
        min_value=0.0,
        max_value=1.0,
        is_experimental=True,
    ),
    ConfigParameter(
        name="seed",
        category=ConfigCategory.SAMPLING,
        param_type=ParameterType.INTEGER,
        default=42,
        description="Random seed for reproducibility",
        min_value=-(2**63),
        max_value=2**64 - 1,
    ),
    ConfigParameter(
        name="randomize_seed",
        category=ConfigCategory.SAMPLING,
        param_type=ParameterType.BOOLEAN,
        default=False,
        description="Randomize seed for each generation",
    ),
    ConfigParameter(
        name="dynamic_temperature_min",
        category=ConfigCategory.SAMPLING,
        param_type=ParameterType.FLOAT,
        default=None,
        description="Minimum temperature for dynamic temperature scheduling",
        min_value=0.0,
        max_value=2.0,
    ),
    ConfigParameter(
        name="repetition_penalty",
        category=ConfigCategory.REPETITION,
        param_type=ParameterType.FLOAT,
        default=1.12,
        description="Repetition penalty (1.0 = disabled)",
        min_value=1.0,
        max_value=2.0,
    ),
    ConfigParameter(
        name="repetition_window",
        category=ConfigCategory.REPETITION,
        param_type=ParameterType.INTEGER,
        default=64,
        description="Window of recent tokens for repetition penalty",
        min_value=1,
        max_value=2048,
    ),
    ConfigParameter(
        name="repetition_scope",
        category=ConfigCategory.REPETITION,
        param_type=ParameterType.ENUM,
        default="generated",
        description="Scope of repetition penalty",
        allowed_values=["generated", "full_context"],
    ),
    ConfigParameter(
        name="frequency_penalty",
        category=ConfigCategory.REPETITION,
        param_type=ParameterType.FLOAT,
        default=0.0,
        description="Frequency penalty",
        min_value=0.0,
        max_value=2.0,
    ),
    ConfigParameter(
        name="presence_penalty",
        category=ConfigCategory.REPETITION,
        param_type=ParameterType.FLOAT,
        default=0.0,
        description="Presence penalty",
        min_value=0.0,
        max_value=2.0,
    ),
    ConfigParameter(
        name="no_repeat_ngram_size",
        category=ConfigCategory.REPETITION,
        param_type=ParameterType.INTEGER,
        default=0,
        description="No-repeat n-gram size (0 = disabled)",
        min_value=0,
        max_value=10,
    ),
    ConfigParameter(
        name="short_cycle_detection",
        category=ConfigCategory.REPETITION,
        param_type=ParameterType.BOOLEAN,
        default=False,
        description="Enable short cycle detection",
    ),
    ConfigParameter(
        name="repetition_threshold",
        category=ConfigCategory.REPETITION,
        param_type=ParameterType.INTEGER,
        default=3,
        description="Minimum repetitions for cycle detection",
        min_value=2,
        max_value=10,
    ),
    ConfigParameter(
        name="eos_stopping",
        category=ConfigCategory.STOPPING,
        param_type=ParameterType.BOOLEAN,
        default=True,
        description="Stop on EOS token",
    ),
    ConfigParameter(
        name="eos_suppression",
        category=ConfigCategory.STOPPING,
        param_type=ParameterType.BOOLEAN,
        default=False,
        description="Suppress EOS in early generation",
    ),
    ConfigParameter(
        name="eos_logit_bias",
        category=ConfigCategory.STOPPING,
        param_type=ParameterType.FLOAT,
        default=0.0,
        description="Logit bias for EOS token",
        min_value=-10.0,
        max_value=10.0,
    ),
    ConfigParameter(
        name="custom_stop_tokens",
        category=ConfigCategory.STOPPING,
        param_type=ParameterType.LIST,
        default=[],
        description="Custom stop token IDs",
    ),
    ConfigParameter(
        name="custom_stop_strings",
        category=ConfigCategory.STOPPING,
        param_type=ParameterType.LIST,
        default=[],
        description="Custom stop strings",
    ),
    ConfigParameter(
        name="role_delimiter_stopping",
        category=ConfigCategory.STOPPING,
        param_type=ParameterType.BOOLEAN,
        default=False,
        description="Stop on role delimiters (User:, Assistant:)",
    ),
    ConfigParameter(
        name="soft_stop_tokens",
        category=ConfigCategory.STOPPING,
        param_type=ParameterType.INTEGER,
        default=None,
        description="Soft stop token limit",
        min_value=1,
    ),
    ConfigParameter(
        name="stop_string_display",
        category=ConfigCategory.STOPPING,
        param_type=ParameterType.ENUM,
        default="trim",
        description="How to display stop strings",
        allowed_values=["trim", "include"],
    ),
    ConfigParameter(
        name="max_new_tokens",
        category=ConfigCategory.GENERATION,
        param_type=ParameterType.INTEGER,
        default=96,
        description="Maximum new tokens to generate",
        min_value=0,
        max_value=2048,
    ),
    ConfigParameter(
        name="min_new_tokens",
        category=ConfigCategory.GENERATION,
        param_type=ParameterType.INTEGER,
        default=0,
        description="Minimum new tokens before allowing stop",
        min_value=0,
        max_value=2048,
    ),
    ConfigParameter(
        name="prompt_mode",
        category=ConfigCategory.PROMPT,
        param_type=ParameterType.ENUM,
        default="chat",
        description="Prompt formatting mode",
        allowed_values=["raw", "qa", "chat", "definition", "worked_solution", "few_shot", "grounded"],
    ),
    ConfigParameter(
        name="system_prefix",
        category=ConfigCategory.PROMPT,
        param_type=ParameterType.STRING,
        default="",
        description="System prefix text",
    ),
    ConfigParameter(
        name="user_prefix",
        category=ConfigCategory.PROMPT,
        param_type=ParameterType.STRING,
        default="User: ",
        description="User role prefix",
    ),
    ConfigParameter(
        name="assistant_prefix",
        category=ConfigCategory.PROMPT,
        param_type=ParameterType.STRING,
        default="Assistant: ",
        description="Assistant role prefix",
    ),
    ConfigParameter(
        name="turn_separator",
        category=ConfigCategory.PROMPT,
        param_type=ParameterType.STRING,
        default="\n",
        description="Turn separator",
    ),
    ConfigParameter(
        name="answer_prefix",
        category=ConfigCategory.PROMPT,
        param_type=ParameterType.STRING,
        default="",
        description="Answer prefix",
    ),
    ConfigParameter(
        name="raw_continuation",
        category=ConfigCategory.PROMPT,
        param_type=ParameterType.BOOLEAN,
        default=False,
        description="Raw continuation mode (no formatting)",
    ),
    ConfigParameter(
        name="context_budget",
        category=ConfigCategory.PROMPT,
        param_type=ParameterType.INTEGER,
        default=384,
        description="Token budget for conversation history",
        min_value=0,
        max_value=2048,
        is_implemented=False,
    ),
    ConfigParameter(
        name="input_truncation",
        category=ConfigCategory.PROMPT,
        param_type=ParameterType.ENUM,
        default="error",
        description="Input truncation behavior",
        allowed_values=["left", "right", "error"],
    ),
    ConfigParameter(
        name="output_reservation",
        category=ConfigCategory.PROMPT,
        param_type=ParameterType.INTEGER,
        default=96,
        description="Reserved tokens for output",
        min_value=0,
        max_value=2048,
    ),
    ConfigParameter(
        name="tokenizer_path",
        category=ConfigCategory.TOKENIZER,
        param_type=ParameterType.STRING,
        default="FCL05_R5_FINAL_RESULTS/fcl04-production/context-fixed-data/tokenizer.json",
        description="Path to tokenizer file",
        is_read_only=True,
    ),
    ConfigParameter(
        name="stream_tokens",
        category=ConfigCategory.PERFORMANCE,
        param_type=ParameterType.BOOLEAN,
        default=False,
        description="Stream tokens as generated",
    ),
    ConfigParameter(
        name="collect_token_ids",
        category=ConfigCategory.DIAGNOSTICS,
        param_type=ParameterType.BOOLEAN,
        default=False,
        description="Collect generated token IDs",
    ),
    ConfigParameter(
        name="collect_probabilities",
        category=ConfigCategory.DIAGNOSTICS,
        param_type=ParameterType.BOOLEAN,
        default=False,
        description="Collect token probabilities",
    ),
    ConfigParameter(
        name="collect_top_k",
        category=ConfigCategory.DIAGNOSTICS,
        param_type=ParameterType.INTEGER,
        default=0,
        description="Collect top-k predictions (0 = disabled)",
        min_value=0,
        max_value=32,
    ),
    ConfigParameter(
        name="collect_entropy",
        category=ConfigCategory.DIAGNOSTICS,
        param_type=ParameterType.BOOLEAN,
        default=False,
        description="Collect entropy per step",
    ),
    ConfigParameter(
        name="auto_routing_enabled",
        category=ConfigCategory.MODEL,
        param_type=ParameterType.BOOLEAN,
        default=True,
        description="Enable automatic route detection",
    ),
    ConfigParameter(
        name="calculator_enabled",
        category=ConfigCategory.MODEL,
        param_type=ParameterType.BOOLEAN,
        default=True,
        description="Enable calculator tool",
    ),
    ConfigParameter(
        name="auto_calculator_detection",
        category=ConfigCategory.MODEL,
        param_type=ParameterType.BOOLEAN,
        default=True,
        description="Auto-detect calculator expressions",
    ),
    ConfigParameter(
        name="explicit_calculator_command",
        category=ConfigCategory.MODEL,
        param_type=ParameterType.BOOLEAN,
        default=True,
        description="Enable /calc command",
    ),
    ConfigParameter(
        name="lookup_enabled",
        category=ConfigCategory.MODEL,
        param_type=ParameterType.BOOLEAN,
        default=True,
        description="Enable lookup tool",
    ),
    ConfigParameter(
        name="native_only_mode",
        category=ConfigCategory.MODEL,
        param_type=ParameterType.BOOLEAN,
        default=False,
        description="Force native generation only (disable tools)",
    ),
    ConfigParameter(
        name="show_routing_decision",
        category=ConfigCategory.MODEL,
        param_type=ParameterType.BOOLEAN,
        default=True,
        description="Show routing decision in output",
    ),
    ConfigParameter(
        name="calculator_decimal_precision",
        category=ConfigCategory.MODEL,
        param_type=ParameterType.INTEGER,
        default=34,
        description="Decimal precision for calculator",
        min_value=10,
        max_value=100,
    ),
    ConfigParameter(
        name="calculator_rounding_mode",
        category=ConfigCategory.MODEL,
        param_type=ParameterType.ENUM,
        default="ROUND_HALF_EVEN",
        description="Rounding mode for calculator",
        allowed_values=["ROUND_HALF_EVEN", "ROUND_HALF_UP", "ROUND_DOWN", "ROUND_UP"],
    ),
    ConfigParameter(
        name="lookup_bm25_k1",
        category=ConfigCategory.MODEL,
        param_type=ParameterType.FLOAT,
        default=1.2,
        description="BM25 k1 parameter",
        min_value=0.0,
        max_value=3.0,
    ),
    ConfigParameter(
        name="lookup_bm25_b",
        category=ConfigCategory.MODEL,
        param_type=ParameterType.FLOAT,
        default=0.75,
        description="BM25 b parameter",
        min_value=0.0,
        max_value=1.0,
    ),
    ConfigParameter(
        name="lookup_top_k",
        category=ConfigCategory.MODEL,
        param_type=ParameterType.INTEGER,
        default=3,
        description="Number of passages to retrieve",
        min_value=1,
        max_value=20,
    ),
    ConfigParameter(
        name="lookup_chunk_size",
        category=ConfigCategory.MODEL,
        param_type=ParameterType.INTEGER,
        default=128,
        description="Chunk size for document indexing",
        min_value=32,
        max_value=512,
    ),
    ConfigParameter(
        name="lookup_chunk_overlap",
        category=ConfigCategory.MODEL,
        param_type=ParameterType.INTEGER,
        default=32,
        description="Chunk overlap for document indexing",
        min_value=0,
        max_value=256,
    ),
    ConfigParameter(
        name="conversation_enabled",
        category=ConfigCategory.MODEL,
        param_type=ParameterType.BOOLEAN,
        default=True,
        description="Enable conversation history",
    ),
    ConfigParameter(
        name="max_previous_turns",
        category=ConfigCategory.MODEL,
        param_type=ParameterType.INTEGER,
        default=2,
        description="Maximum previous turns to keep",
        min_value=0,
        max_value=10,
    ),
    ConfigParameter(
        name="history_token_budget",
        category=ConfigCategory.MODEL,
        param_type=ParameterType.INTEGER,
        default=384,
        description="Token budget for conversation history",
        min_value=0,
        max_value=2048,
    ),
    ConfigParameter(
        name="include_calculator_results",
        category=ConfigCategory.MODEL,
        param_type=ParameterType.BOOLEAN,
        default=False,
        description="Include calculator results in history",
    ),
    ConfigParameter(
        name="include_retrieved_evidence",
        category=ConfigCategory.MODEL,
        param_type=ParameterType.BOOLEAN,
        default=False,
        description="Include retrieved evidence in history",
    ),
]


def setting(name, category, kind, default, description, minimum=None, maximum=None,
            choices=None, experimental=False):
    return ConfigParameter(name, ConfigCategory(category), ParameterType(kind), default, description,
                           minimum, maximum, choices, is_experimental=experimental)


CONFIG_PARAMETERS.extend([
    setting("effective_context", "model", "integer", 2048, "Inference context ceiling", 128, 2048),
    setting("epsilon", "sampling", "float", 0.0, "Absolute probability cutoff", 0, 1),
    setting("logit_bias", "logits", "dict", {}, "Token IDs to additive logit biases"),
    setting("banned_tokens", "logits", "list", [], "Tokens unavailable for generation"),
    setting("allowed_tokens", "logits", "list", None, "Optional generation token allowlist"),
    setting("forced_first_token", "logits", "integer", None, "Externally selected first token", 1, 16383),
    setting("forced_token_ids", "logits", "list", [], "Externally selected continuation prefix"),
    setting("forced_answer_prefix", "logits", "string", "", "Externally selected textual continuation prefix"),
    setting("answer_options", "logits", "list", [], "Exact enumerated continuations including structured text", experimental=True),
    setting("repetition_guard", "repetition", "boolean", True, "Enable repetition-triggered stopping"),
    setting("sentence_repetition_threshold", "repetition", "integer", 0, "Repeated sentence stop count, zero disables", 0, 10),
    setting("adaptive_repetition", "repetition", "dict", {}, "Request-local adaptive repetition settings", experimental=True),
    setting("quality_retry", "generation", "boolean", False, "Allow one quality-triggered retry", experimental=True),
    setting("candidate_count", "generation", "integer", 1, "Number of generated candidates", 1, 4, experimental=True),
    setting("required_structure", "generation", "enum", "none", "Post-generation structure check",
            choices=["none", "json_object"], experimental=True),
    setting("time_limit", "stopping", "float", 60, "Cooperative request decode deadline, seconds", 0.001, 60),
    setting("few_shot_examples", "prompt", "list", [], "Question and answer pairs"),
    setting("assistant_prefix_final", "prompt", "string", "Assistant:", "Chat completion marker"),
    setting("diagnostic_steps", "diagnostics", "integer", 8, "Maximum captured sampling steps", 1, 16),
    setting("show_exact_rational", "generation", "boolean", True, "Display exact rational"),
    setting("show_decimal_approximation", "generation", "boolean", True, "Display rational approximation"),
    setting("decimal_places", "generation", "integer", 10, "Displayed decimal places", 0, 50),
    setting("use_scientific_notation", "generation", "boolean", False, "Display decimal in scientific notation"),
    setting("angle_unit", "generation", "enum", "radians", "Angle units for trigonometry", choices=["radians", "degrees"]),
    setting("show_parsed_expression", "generation", "boolean", True, "Display normalized expression"),
    setting("show_approximation_indicator", "generation", "boolean", True, "Display approximation marker"),
    setting("tools_only_mode", "generation", "boolean", False, "Reject free-form native generation"),
    setting("tool_references", "generation", "boolean", True, "Resolve bounded references to last calculator result"),
    setting("explicit_route_override", "generation", "enum", None, "Default route for unprefixed input",
            choices=["native", "lookup", "calculator"]),
    setting("include_user_messages", "prompt", "boolean", True, "Include previous user messages"),
    setting("include_assistant_messages", "prompt", "boolean", True, "Include previous native answers"),
    setting("history_selection", "prompt", "enum", "recent_turns", "History retention strategy",
            choices=["recent_turns", "token_budget", "all"]),
    setting("truncation_behavior", "prompt", "enum", "drop_oldest", "How whole history turns are removed",
            choices=["drop_oldest", "drop_newest", "error"]),
    setting("min_relevance_threshold", "generation", "float", 0, "Minimum retrieval score", 0, 100),
    setting("max_quoted_passages", "generation", "integer", 3, "Maximum returned exact excerpts", 1, 10),
    setting("max_evidence_tokens", "generation", "integer", 384, "Maximum evidence words", 1, 1024),
    setting("lookup_phrase_weight", "generation", "float", 0, "Exact query phrase bonus", 0, 10),
    setting("lookup_coverage_weight", "generation", "float", 0, "Query term coverage bonus", 0, 10),
    setting("lookup_title_weight", "generation", "float", 0, "Title term match bonus", 0, 10),
    setting("lookup_synonyms", "generation", "boolean", False, "Expand approved educational abbreviations"),
    setting("lookup_categories", "generation", "list", [], "Source category filter"),
    setting("show_scores", "generation", "boolean", True, "Display source scores in CLI output"),
    setting("show_source_offsets", "generation", "boolean", True, "Display source offsets in CLI output"),
    setting("show_citations", "generation", "boolean", True, "Display source IDs in CLI output"),
    setting("related_excerpt_mode", "generation", "boolean", True, "Return related excerpts after abstention"),
    setting("evidence_only_mode", "generation", "boolean", False, "Return excerpts without support classification"),
    setting("abstention_enabled", "generation", "boolean", True, "Mandatory abstention on uncertain evidence"),
])
CONFIG_PARAMETERS[-1] = ConfigParameter(**{**vars(CONFIG_PARAMETERS[-1]), "is_read_only": True})
PARAMETERS = {item.name: item for item in CONFIG_PARAMETERS}
TOKEN_LISTS = {"banned_tokens", "allowed_tokens", "forced_token_ids", "custom_stop_tokens"}
OPERATOR_SETTINGS = {"intra_op_threads", "inter_op_threads", "checkpoint", "precision", "quantization"}
INDEX_SETTINGS = {"lookup_chunk_size", "lookup_chunk_overlap"}
LOCAL_SETTINGS = {"collect_token_ids", "collect_probabilities", "collect_top_k", "collect_entropy", "diagnostic_steps"}
MODEL_SETTINGS = {"checkpoint", "precision", "quantization"}


def get_config_parameters() -> List[ConfigParameter]:
    return deepcopy(CONFIG_PARAMETERS)


def get_config_schema() -> Dict[str, Any]:
    return deepcopy({
        item.name: {"category": item.category.value, "type": item.param_type.value,
                    **{key: value for key, value in vars(item).items() if key not in ("name", "category", "param_type")}}
        for item in CONFIG_PARAMETERS
    })


def validate_config(config: Dict[str, Any]) -> Dict[str, Any]:
    if type(config) is not dict or any(type(key) is not str for key in config):
        raise ValueError("Configuration must be an object with string keys")
    unknown = config.keys() - PARAMETERS.keys()
    if unknown:
        raise ValueError(f"Unknown configuration keys: {', '.join(sorted(unknown))}")
    values = get_default_config()
    values.update(deepcopy(config))
    types = {ParameterType.INTEGER: (int,), ParameterType.FLOAT: (int, float), ParameterType.BOOLEAN: (bool,),
             ParameterType.LIST: (list,), ParameterType.DICT: (dict,),
             ParameterType.STRING: (str,), ParameterType.ENUM: (str,)}
    for key, value in values.items():
        item = PARAMETERS[key]
        if value is None and item.default is None:
            continue
        if type(value) not in types[item.param_type]:
            raise ValueError(f"{key} must have type {item.param_type.value}")
        if type(value) is float and not math.isfinite(value):
            raise ValueError(f"{key} must be finite")
        if item.allowed_values is not None and value not in item.allowed_values:
            raise ValueError(f"{key} must be one of {item.allowed_values}")
        if item.min_value is not None and value < item.min_value or item.max_value is not None and value > item.max_value:
            raise ValueError(f"{key} is outside [{item.min_value}, {item.max_value}]")
        if (item.is_read_only or not item.is_implemented) and value != item.default:
            raise ValueError(f"{key} is fixed or unavailable")
        if isinstance(value, str) and len(value) > 2048:
            raise ValueError(f"{key} exceeds text limit")

    def valid_id(token):
        return type(token) is int and 0 <= token < 16384

    for key in TOKEN_LISTS:
        tokens = values[key]
        if tokens is not None and (len(tokens) > 256 or any(not valid_id(token) for token in tokens)):
            raise ValueError(f"{key} must contain at most 256 valid token IDs")
    for key, count, chars in (("custom_stop_strings", 16, 128), ("answer_options", 12, 256), ("lookup_categories", 8, 64)):
        items = values[key]
        if len(items) > count or any(type(item) is not str or not item.strip() or len(item) > chars for item in items):
            raise ValueError(f"Invalid {key} entries")
    examples = values["few_shot_examples"]
    if len(examples) > 6 or any(type(pair) is not list or len(pair) != 2 or
                               any(type(x) is not str or not x.strip() or len(x) > 512 for x in pair)
                               for pair in examples):
        raise ValueError("few_shot_examples must contain up to six bounded string pairs")
    if len(values["logit_bias"]) > 256:
        raise ValueError("Too many logit biases")
    biases = {}
    for token, bias in values["logit_bias"].items():
        if isinstance(token, str) and token.isascii() and token.isdecimal() and len(token) <= 5:
            token = int(token)
        if not valid_id(token) or token in biases or type(bias) not in (int, float) or not -100 <= bias <= 100:
            raise ValueError("Invalid logit_bias entry")
        biases[token] = bias
    values["logit_bias"] = biases

    adaptive = values["adaptive_repetition"]
    if adaptive:
        limits = {"enabled": (bool, False, True), "base": (float, 1, 2), "maximum": (float, 1, 2),
                  "increment": (float, 0.001, 1), "window": (int, 8, 256), "threshold": (float, 0.001, 1),
                  "interval": (int, 1, 64), "relax": (bool, False, True)}
        for key, value in adaptive.items():
            if key not in limits:
                raise ValueError(f"Unknown adaptive repetition setting {key}")
            kind, low, high = limits[key]
            if type(value) not in ((float, int) if kind is float else (kind,)) or not low <= value <= high:
                raise ValueError(f"Invalid adaptive repetition {key}")
        if adaptive.get("base", 1.12) > adaptive.get("maximum", 1.45):
            raise ValueError("Adaptive repetition base exceeds maximum")

    maximum = values["max_new_tokens"]
    minimum = values["min_new_tokens"]
    context = values["effective_context"]
    if not 0 <= minimum <= maximum <= 256:
        raise ValueError("Output bounds must satisfy 0 <= min_new_tokens <= max_new_tokens <= 256")
    if max(maximum, values["output_reservation"]) >= context:
        raise ValueError("Output reservation leaves no room for a prompt")
    if values["lookup_chunk_overlap"] >= values["lookup_chunk_size"]:
        raise ValueError("lookup_chunk_overlap must be less than lookup_chunk_size")
    if values["top_k"] is not None and values["top_k"] > 16384:
        raise ValueError("top_k exceeds vocabulary size")
    if values["top_p"] == 0 or values["typical_p"] == 0:
        raise ValueError("top_p and typical_p must be positive")
    if 0 < values["temperature"] < 1.17549435e-38:
        raise ValueError("temperature is too small for FP32")
    dynamic_min = values["dynamic_temperature_min"]
    if dynamic_min is not None and not 1.17549435e-38 <= dynamic_min <= values["temperature"]:
        raise ValueError("dynamic_temperature_min must be positive and no greater than temperature")
    sampling_mode = "stochastic" if values["temperature"] else "greedy"
    if "sampling_mode" in config and values["sampling_mode"] != sampling_mode:
        raise ValueError("sampling_mode conflicts with temperature")
    values["sampling_mode"] = sampling_mode

    runtime_pair = ("int8_dynamic", "dynamic_int8")
    if "quantization" in config and "precision" in config:
        pair = values["precision"], values["quantization"]
        if pair not in (runtime_pair, ("fp32", "none")):
            raise ValueError("precision conflicts with quantization")
    elif values["precision"] == runtime_pair[0] or values["quantization"] == runtime_pair[1]:
        values["precision"], values["quantization"] = runtime_pair
    allowed = values["allowed_tokens"]
    banned = set(values["banned_tokens"])
    if allowed is not None and not set(allowed) - banned:
        raise ValueError("Token constraints leave no allowed tokens")
    forced = values["forced_token_ids"]
    first = values["forced_first_token"]
    if first is not None and forced and first != forced[0]:
        raise ValueError("forced_first_token conflicts with forced_token_ids")
    if first is not None and not forced:
        forced = [first]
    if len(forced) > maximum or any(i == 0 or i in banned or allowed is not None and i not in allowed for i in forced):
        raise ValueError("Forced tokens violate output constraints")
    if values["forced_answer_prefix"] and forced:
        raise ValueError("Choose either forced_answer_prefix or forced token IDs")
    if values["answer_options"] and (forced or values["forced_answer_prefix"] or not values["eos_stopping"]
        or values["custom_stop_strings"] or values["custom_stop_tokens"] or values["role_delimiter_stopping"]
        or values["soft_stop_tokens"] or 0 in banned or allowed is not None and 0 not in allowed):
        raise ValueError("answer_options require unmixed enumeration and reachable EOS")
    if values["soft_stop_tokens"] is not None and not minimum <= values["soft_stop_tokens"] < maximum:
        raise ValueError("soft_stop_tokens must be between minimum and maximum output")
    if values["candidate_count"] > 1 and values["quality_retry"]:
        raise ValueError("Choose best-of-N or one quality retry")
    if maximum * max(values["candidate_count"], 1 + values["quality_retry"]) > 512:
        raise ValueError("Combined generation budget exceeds 512 tokens")
    if values["prompt_mode"] == "few_shot" and not examples:
        raise ValueError("few_shot mode requires examples")
    if values["tools_only_mode"] and (values["native_only_mode"] or values["prompt_mode"] == "grounded"):
        raise ValueError("tools_only_mode conflicts with native-only or grounded mode")
    if values["sentence_repetition_threshold"] == 1:
        raise ValueError("Sentence repetition threshold must be 0 or at least 2")
    return values


def merge_configs(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    result = base | override
    if "temperature" in override and "sampling_mode" not in override:
        result.pop("sampling_mode", None)
    if "precision" in override and "quantization" not in override:
        result.pop("quantization", None)
    if "quantization" in override and "precision" not in override:
        result.pop("precision", None)
    return validate_config(result)


def get_default_config() -> Dict[str, Any]:
    return {param.name: deepcopy(param.default) for param in CONFIG_PARAMETERS}


SCHEMA_VERSION = 2
PRESETS = {
    "native_diagnostic": {"repetition_penalty": 1.0, "native_only_mode": True},
    "default_optimized": {},
    "extended_optimized": {"max_new_tokens": 160},
    "stochastic_exploration": {"temperature": 0.72, "top_p": 0.90},
    "repetition_resistant": {"no_repeat_ngram_size": 3},
    "deterministic_tools": {"tools_only_mode": True},
    "retrieval_assisted": {"lookup_synonyms": True, "lookup_phrase_weight": 1, "lookup_coverage_weight": 1},
    "experimental_int8": {"precision": "int8_dynamic"},
    "research_inspection": {"collect_token_ids": True, "collect_probabilities": True, "collect_top_k": 5},
}


def get_preset(name: str, **overrides) -> Dict[str, Any]:
    if name not in PRESETS:
        raise ValueError(f"Unknown preset {name!r}")
    return merge_configs(validate_config(PRESETS[name]), overrides)


def config_to_json(config: Dict[str, Any]) -> str:
    return json.dumps({"schema_version": SCHEMA_VERSION, "config": validate_config(config)}, indent=2, allow_nan=False)


def config_from_json(json_str: str) -> Dict[str, Any]:
    if not isinstance(json_str, str) or len(json_str) > 32768:
        raise ValueError("Configuration text exceeds limit")
    def unique_keys(pairs):
        values = {}
        for key, value in pairs:
            if key in values:
                raise ValueError(f"Duplicate configuration key {key!r}")
            values[key] = value
        return values

    config = json.loads(json_str, object_pairs_hook=unique_keys)
    if isinstance(config, dict) and "schema_version" in config:
        if set(config) != {"schema_version", "config"} or type(config["schema_version"]) is not int or config["schema_version"] != SCHEMA_VERSION:
            raise ValueError("Unsupported configuration envelope")
        config = config["config"]
    return validate_config(config)


def generate_config_inventory() -> Dict[str, Any]:
    parameters = get_config_schema()
    for name, item in parameters.items():
        item.update(availability=("unavailable" if not item["is_implemented"] else
                                  "fixed" if item["is_read_only"] else
                                  "derived" if name == "sampling_mode" else
                                  "operator_alias" if name == "quantization" else
                                  "operator" if name in OPERATOR_SETTINGS else
                                  "local" if name in LOCAL_SETTINGS or item["is_experimental"] else "bounded_backend"),
                    model_reload=name in MODEL_SETTINGS, index_rebuild=name in INDEX_SETTINGS,
                    request_cache_invalidation=False)
    return {
        "schema_version": SCHEMA_VERSION,
        "parameters": parameters,
        "fixed_architecture": {"vocab_size": 16384, "d_model": 640, "num_heads": 10, "head_dimension": 64,
                               "transformer_blocks": 16, "context_length": 2048, "eos_token_id": 0,
                               "parameter_count": 99631744, "position": "RoPE", "norm": "RMSNorm", "mlp": "SwiGLU"},
    }
