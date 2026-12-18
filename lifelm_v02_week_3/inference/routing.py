from dataclasses import dataclass
from enum import Enum
from typing import Optional
import re

from lifelm_v02_week_3.inference.calculator import (
    CalculatorConfig,
    Parser,
    normalize_expression,
    Tokenizer,
    TokenType,
    DEFAULT_CONFIG as CALC_DEFAULT_CONFIG,
    CalculationError,
)


class RouteType(Enum):
    NATIVE = "native"
    CALCULATOR = "calculator"
    LOOKUP = "lookup"
    MATH = "math"
    COMMAND = "command"
    ERROR = "error"


@dataclass(frozen=True)
class RoutingConfig:
    auto_routing_enabled: bool = True
    calculator_enabled: bool = True
    auto_calculator_detection: bool = True
    explicit_calculator_command: bool = True
    lookup_enabled: bool = True
    native_only_mode: bool = False
    explicit_route_override: Optional[str] = None
    show_routing_decision: bool = True


DEFAULT_ROUTING_CONFIG = RoutingConfig()


@dataclass(frozen=True)
class RoutingDecision:
    route: RouteType
    normalized_input: str
    original_input: str
    explanation: str
    error: Optional[str] = None
    error_code: Optional[str] = None
    explicit_route: Optional[str] = None

    def is_error(self) -> bool:
        return self.route == RouteType.ERROR

    def to_dict(self) -> dict:
        return {
            "route": self.route.value,
            "normalized_input": self.normalized_input,
            "original_input": self.original_input,
            "explanation": self.explanation,
            "error": self.error,
            "error_code": self.error_code,
            "explicit_route": self.explicit_route,
        }


APP_COMMANDS = {"/reset", "/help", "/quit", "/settings", "/config"}
ANCHORED_CALC_PATTERN = re.compile(r"^(?:calculate|compute|eval|what is)\s+(.+?)\s*\??$", re.I)
NUMBER = r"[+−-]?(?:[0-9]+(?:\.[0-9]+)?|\.[0-9]+)(?:/[0-9]+)?"
NATURAL_MATH = (
    (rf"({NUMBER})\s+(?:percent|per cent)\s+of\s+({NUMBER})", "{0}% of {1}"),
    (rf"(?:the\s+)?square root of\s+({NUMBER})", "sqrt({0})"),
    (rf"divide\s+({NUMBER})\s+by\s+({NUMBER})", "({0})/({1})"),
    (rf"multiply\s+({NUMBER})\s+by\s+({NUMBER})", "({0})*({1})"),
    (rf"subtract\s+({NUMBER})\s+from\s+({NUMBER})", "({1})-({0})"),
)


def natural_math_expression(text: str) -> Optional[str]:
    text = re.sub(r"^(?:what is|calculate|compute)\s+", "", text.strip(), flags=re.I)
    text = text.removesuffix("?").strip()
    for pattern, expression in NATURAL_MATH:
        match = re.fullmatch(pattern, text, re.I)
        if match:
            return expression.format(*match.groups())
    return None


def is_pure_math_expression(text: str, config: CalculatorConfig) -> bool:
    try:
        tokens = Tokenizer(normalize_expression(text), config).get_tokens()
        tree = Parser(tokens, config).parse()
        return tree[0] not in ("number", "constant") or tree[0] == "constant" and text.strip() == "pi"
    except CalculationError:
        return False


def route_input(user_input: str, config: Optional[RoutingConfig] = None,
                calc_config: Optional[CalculatorConfig] = None) -> RoutingDecision:
    config = config or DEFAULT_ROUTING_CONFIG
    calc_config = calc_config or CALC_DEFAULT_CONFIG
    text = user_input.strip()

    def error(code, message):
        return RoutingDecision(RouteType.ERROR, text, user_input, message, message, code)

    def decision(route, normalized, explanation, explicit=None):
        return RoutingDecision(route, normalized, user_input, explanation, explicit_route=explicit)

    if not text:
        return error("EMPTY_INPUT", "Empty input")
    if text.startswith("/"):
        parts = text.split(maxsplit=1)
        command = parts[0].casefold()
        argument = parts[1] if len(parts) == 2 else ""
        if command in APP_COMMANDS:
            if argument:
                return error("INVALID_COMMAND_ARGUMENT", f"{command} takes no arguments")
            return decision(RouteType.COMMAND, command, "Application command")
        if command == "/mode":
            if not argument or len(argument.split()) != 1:
                return error("INVALID_MODE", "Provide one prompt mode")
            return decision(RouteType.COMMAND, f"/mode {argument.casefold()}", "Prompt mode command")
        if command not in ("/calc", "/lookup", "/math"):
            return error("UNKNOWN_COMMAND", f"Unknown command {command}")
        if not argument:
            code = "EMPTY_LOOKUP" if command == "/lookup" else "EMPTY_EXPRESSION"
            return error(code, f"{command} requires an argument")
        if config.native_only_mode:
            return error("TOOL_DISABLED", "Tools are disabled in native-only mode")
        if command == "/lookup":
            if not config.lookup_enabled:
                return error("LOOKUP_DISABLED", "Lookup is disabled")
            return decision(RouteType.LOOKUP, argument, "Explicit lookup", "lookup")
        if not config.calculator_enabled or not config.explicit_calculator_command:
            return error("CALCULATOR_DISABLED", "Calculator command is disabled")
        route = RouteType.MATH if command == "/math" else RouteType.CALCULATOR
        return decision(route, natural_math_expression(argument) or argument, "Explicit math tool", route.value)

    override = config.explicit_route_override
    if config.native_only_mode and override in ("calculator", "lookup"):
        return error("TOOL_DISABLED", "Tools are disabled in native-only mode")
    if override and not config.native_only_mode:
        if override == "calculator" and not config.calculator_enabled:
            return error("CALCULATOR_DISABLED", "Calculator is disabled")
        if override == "lookup" and not config.lookup_enabled:
            return error("LOOKUP_DISABLED", "Lookup is disabled")
        return decision(RouteType(override), text, "Explicit route override", override)
    if not config.native_only_mode and config.auto_routing_enabled and config.auto_calculator_detection:
        natural = natural_math_expression(text)
        anchored = ANCHORED_CALC_PATTERN.fullmatch(text)
        expression = anchored.group(1) if anchored else text
        if natural or is_pure_math_expression(expression, calc_config) or (
            anchored and re.fullmatch(NUMBER, expression)
        ):
            if not config.calculator_enabled:
                return error("CALCULATOR_DISABLED", "Calculator is disabled")
            return decision(RouteType.CALCULATOR, natural or expression, "Recognized arithmetic")
    return decision(RouteType.NATIVE, text, "Native language model generation")


def get_help_text() -> str:
    return """LifeLM v0.2 — Available Commands:

/calc EXPRESSION     — Evaluate a mathematical expression
/lookup QUERY        — Search local knowledge sources
/reset               — Clear conversation history
/settings            — Show current settings
/mode MODE           — Set interaction mode (chat, qa, raw, native)
/help                — Show this help
/quit                — Exit the application

Calculator examples:
  /calc 2+3*4
  /calc sqrt(81)
  /calc 75% of 4200
  25*4 (auto-detected)
  calculate 3/4+5/6 (anchored)

Lookup examples:
  /lookup gradient descent
  /lookup RMSNorm

Natural conversation:
  What is backpropagation?
  Explain the 3 main types of machine learning
  Hello!"""


if __name__ == "__main__":
    test_cases = [
        ("25*4", RouteType.CALCULATOR),
        ("/calc 2+3", RouteType.CALCULATOR),
        ("/calc 1/0", RouteType.CALCULATOR),
        ("calculate 75% of 4200", RouteType.CALCULATOR),
        ("/lookup gradient descent", RouteType.LOOKUP),
        ("What is backpropagation?", RouteType.NATIVE),
        ("Explain the 3 main types of machine learning", RouteType.NATIVE),
        ("Hello!", RouteType.NATIVE),
        ("The number 42 is interesting", RouteType.NATIVE),
        ("/reset", RouteType.COMMAND),
        ("/help", RouteType.COMMAND),
        ("/unknown", RouteType.NATIVE),
        ("", RouteType.ERROR),
        ("  ", RouteType.ERROR),
    ]

    print("=== Routing Tests ===")
    for inp, expected in test_cases:
        decision = route_input(inp)
        status = "✓" if decision.route == expected else "✗"
        print(f"{status} '{inp}' -> {decision.route.value} (expected: {expected.value})")
        if decision.route != expected:
            print(f"  Explanation: {decision.explanation}")

    print("\n=== Config Tests ===")
    disabled_calc = RoutingConfig(calculator_enabled=False)
    decision = route_input("25*4", disabled_calc)
    print(f"Calculator disabled, '25*4' -> {decision.route.value} ({decision.error_code})")

    disabled_auto = RoutingConfig(auto_calculator_detection=False)
    decision = route_input("25*4", disabled_auto)
    print(f"Auto-detect disabled, '25*4' -> {decision.route.value}")

    native_only = RoutingConfig(native_only_mode=True)
    decision = route_input("25*4", native_only)
    print(f"Native-only mode, '25*4' -> {decision.route.value}")

    explicit = RoutingConfig(explicit_route_override="lookup")
    decision = route_input("25*4", explicit)
    print(f"Explicit override=lookup, '25*4' -> {decision.route.value}")

    print("\n=== Help Text ===")
    print(get_help_text())

    print("\n=== Routing tests complete ===")