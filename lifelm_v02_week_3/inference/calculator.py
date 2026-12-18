from dataclasses import dataclass
from decimal import Decimal, DecimalException, DivisionByZero, Overflow, localcontext, getcontext, ROUND_HALF_EVEN, ROUND_HALF_UP, ROUND_DOWN, ROUND_UP
from fractions import Fraction
from enum import Enum
import math
import re
from typing import Optional, Union, List, Tuple



MAX_EXPRESSION_LENGTH = 500
MAX_TOKEN_COUNT = 100
MAX_NUMBER_LENGTH = 50
MAX_PAREN_NESTING = 20
MAX_PARSE_DEPTH = 50
MAX_EXPONENT = 1000
MAX_NUMERATOR_DENOMINATOR_DIGITS = 1000
MAX_RESULT_DIGITS = 2000
MAX_TRANSCENDENTAL_OPS = 10


def _exact_integer_root(value: int, degree: int) -> Optional[int]:
    if value in (0, 1):
        return value
    if degree > value.bit_length():
        return None
    if degree == 2:
        root = math.isqrt(value)
        return root if root * root == value else None
    low, high = 1, 1 << ((value.bit_length() + degree - 1) // degree)
    while low <= high:
        middle = (low + high) // 2
        power = middle**degree
        if power == value:
            return middle
        if power < value:
            low = middle + 1
        else:
            high = middle - 1
    return None


class CalculationError(Exception):
    def __init__(self, message: str, code: str = "CALCULATION_ERROR"):
        self.message = message
        self.code = code
        super().__init__(message)


class Exactness(Enum):
    EXACT_INTEGER = "exact_integer"
    EXACT_RATIONAL = "exact_rational"
    EXACT_DECIMAL = "exact_decimal"
    APPROXIMATE = "approximate"


@dataclass(frozen=True)
class CalculatorConfig:
    enabled: bool = True
    decimal_precision: int = 34
    rounding_mode: str = "ROUND_HALF_EVEN"
    show_exact_rational: bool = True
    show_decimal_approximation: bool = True
    decimal_places: int = 10
    use_scientific_notation: bool = False
    angle_unit: str = "radians"
    show_parsed_expression: bool = True
    show_approximation_indicator: bool = True

    def apply(self):
        if self.decimal_precision != getcontext().prec:
            getcontext().prec = self.decimal_precision
        # Rounding modes are in the decimal module, not Decimal class
        rounding_map = {
            "ROUND_HALF_EVEN": ROUND_HALF_EVEN,
            "ROUND_HALF_UP": ROUND_HALF_UP,
            "ROUND_DOWN": ROUND_DOWN,
            "ROUND_UP": ROUND_UP,
        }
        if self.rounding_mode in rounding_map:
            getcontext().rounding = rounding_map[self.rounding_mode]


DEFAULT_CONFIG = CalculatorConfig()


@dataclass(frozen=True)
class CalculatorResult:
    normalized_expression: str
    value: Union[int, Fraction, Decimal]
    exactness: Exactness
    formatted_output: str
    error: Optional[str] = None
    error_code: Optional[str] = None

    def is_error(self) -> bool:
        return self.error is not None

    def to_dict(self) -> dict:
        result = {
            "normalized_expression": self.normalized_expression,
            "exactness": self.exactness.value,
            "formatted_output": self.formatted_output,
        }
        if self.is_error():
            result["error"] = self.error
            result["error_code"] = self.error_code
        else:
            if isinstance(self.value, int):
                result["value"] = str(self.value)
                result["value_type"] = "integer"
            elif isinstance(self.value, Fraction):
                result["value"] = f"{self.value.numerator}/{self.value.denominator}"
                result["value_type"] = "fraction"
                if self.exactness != Exactness.EXACT_RATIONAL:
                    result["decimal_approximation"] = str(float(self.value))
            elif isinstance(self.value, Decimal):
                result["value"] = str(self.value)
                result["value_type"] = "decimal"
        return result


class TokenType(Enum):
    NUMBER = "NUMBER"
    PLUS = "PLUS"
    MINUS = "MINUS"
    MULTIPLY = "MULTIPLY"
    DIVIDE = "DIVIDE"
    POWER = "POWER"
    MODULO = "MODULO"
    LPAREN = "LPAREN"
    RPAREN = "RPAREN"
    COMMA = "COMMA"
    EOF = "EOF"
    FUNCTION = "FUNCTION"
    PERCENT = "PERCENT"
    OF = "OF"


@dataclass
class Token:
    type: TokenType
    value: str
    position: int


KEYWORDS = {
    "sqrt": "sqrt",
    "ln": "ln",
    "log": "log10",
    "log10": "log10",
    "abs": "abs",
    "exp": "exp",
    "sin": "sin",
    "cos": "cos",
    "tan": "tan",
    "asin": "asin",
    "acos": "acos",
    "atan": "atan",
    "pi": "pi",
    "e": "e",
}

UNICODE_OPS = {
    "×": "*",
    "÷": "/",
    "−": "-",
    "·": "*",
}


class Tokenizer:
    def __init__(self, text: str, config: CalculatorConfig):
        self.text = text
        self.config = config
        self.pos = 0
        self.tokens: List[Token] = []
        self._tokenize()

    def _tokenize(self):
        if len(self.text) > MAX_EXPRESSION_LENGTH:
            raise CalculationError(
                f"Expression too long (max {MAX_EXPRESSION_LENGTH} characters)",
                "EXPRESSION_TOO_LONG"
            )

        while self.pos < len(self.text):
            ch = self.text[self.pos]

            if ch.isspace():
                self.pos += 1
                continue

            if ch in UNICODE_OPS:
                self._add_token(self._unicode_to_token(UNICODE_OPS[ch]), ch)
                self.pos += 1
                continue

            if ch.isdigit() or ch == ".":
                self._read_number()
                continue

            if ch.isalpha() or ch == "_":
                self._read_identifier()
                continue

            if ch == "+":
                self._add_token(TokenType.PLUS, ch)
                self.pos += 1
                continue

            if ch == "-":
                self._add_token(TokenType.MINUS, ch)
                self.pos += 1
                continue

            if ch == "*":
                if self.pos + 1 < len(self.text) and self.text[self.pos + 1] == "*":
                    self._add_token(TokenType.POWER, "**")
                    self.pos += 2
                else:
                    self._add_token(TokenType.MULTIPLY, ch)
                    self.pos += 1
                continue

            if ch == "/":
                self._add_token(TokenType.DIVIDE, ch)
                self.pos += 1
                continue

            if ch == "^":
                self._add_token(TokenType.POWER, ch)
                self.pos += 1
                continue

            if ch == "%":
                self._add_token(TokenType.PERCENT, ch)
                self.pos += 1
                continue

            if ch == "(":
                self._add_token(TokenType.LPAREN, ch)
                self.pos += 1
                continue

            if ch == ")":
                self._add_token(TokenType.RPAREN, ch)
                self.pos += 1
                continue

            if ch == ",":
                self._add_token(TokenType.COMMA, ch)
                self.pos += 1
                continue

            raise CalculationError(
                f"Unexpected character: '{ch}' at position {self.pos}",
                "INVALID_CHARACTER"
            )

        self._add_token(TokenType.EOF, "")

        if len(self.tokens) > MAX_TOKEN_COUNT:
            raise CalculationError(
                f"Too many tokens (max {MAX_TOKEN_COUNT})",
                "TOO_MANY_TOKENS"
            )

    def _unicode_to_token(self, op: str) -> TokenType:
        mapping = {
            "+": TokenType.PLUS,
            "-": TokenType.MINUS,
            "*": TokenType.MULTIPLY,
            "/": TokenType.DIVIDE,
        }
        return mapping.get(op, TokenType.EOF)

    def _read_number(self):
        start = self.pos
        has_dot = False

        while self.pos < len(self.text):
            ch = self.text[self.pos]
            if ch.isdigit():
                self.pos += 1
            elif ch == "." and not has_dot:
                has_dot = True
                self.pos += 1
            else:
                break

        num_str = self.text[start:self.pos]

        if len(num_str) > MAX_NUMBER_LENGTH:
            raise CalculationError(
                f"Number too long (max {MAX_NUMBER_LENGTH} digits)",
                "NUMBER_TOO_LONG"
            )

        if num_str == "." or num_str.endswith("."):
            raise CalculationError(
                "Invalid number format",
                "INVALID_NUMBER"
            )

        self._add_token(TokenType.NUMBER, num_str)

    def _read_identifier(self):
        start = self.pos
        while self.pos < len(self.text):
            ch = self.text[self.pos]
            if ch.isalnum() or ch == "_":
                self.pos += 1
            else:
                break

        ident = self.text[start:self.pos].lower()

        if ident == "of":
            self._add_token(TokenType.OF, "of")
        elif ident in KEYWORDS:
            self._add_token(TokenType.FUNCTION, ident)
        else:
            raise CalculationError(
                f"Unknown identifier: '{ident}'",
                "UNKNOWN_IDENTIFIER"
            )

    def _add_token(self, token_type: TokenType, value: str):
        self.tokens.append(Token(token_type, value, self.pos))

    def get_tokens(self) -> List[Token]:
        return self.tokens


class Parser:
    def __init__(self, tokens: List[Token], config: CalculatorConfig):
        self.tokens = tokens
        self.config = config
        self.pos = 0
        self.paren_depth = 0
        self.parse_depth = 0
        self.transcendental_count = 0

    def current(self) -> Token:
        return self.tokens[self.pos]

    def advance(self) -> Token:
        token = self.current()
        self.pos += 1
        return token

    def expect(self, token_type: TokenType) -> Token:
        if self.current().type != token_type:
            raise CalculationError(
                f"Expected {token_type.value}, got {self.current().type.value}",
                "PARSE_ERROR"
            )
        return self.advance()

    def parse(self):
        self.parse_depth = 0
        result = self.parse_expression()
        if self.current().type != TokenType.EOF:
            raise CalculationError(
                "Unexpected tokens after complete expression",
                "EXTRA_TOKENS"
            )
        if self.paren_depth != 0:
            raise CalculationError(
                "Unclosed parentheses",
                "UNCLOSED_PAREN"
            )
        return result

    def parse_expression(self):
        return self.parse_addition()

    def parse_addition(self):
        self._check_parse_depth()
        left = self.parse_multiplication()

        while self.current().type in (TokenType.PLUS, TokenType.MINUS):
            op = self.advance()
            right = self.parse_multiplication()
            left = ("binop", op.type, left, right)

        return left

    def parse_multiplication(self):
        self._check_parse_depth()
        left = self.parse_unary()

        while self.current().type in (TokenType.MULTIPLY, TokenType.DIVIDE, TokenType.OF):
            op = self.advance()
            right = self.parse_unary()
            left = ("binop", op.type, left, right)

        return left

    def parse_unary(self):
        self._check_parse_depth()
        if self.current().type in (TokenType.PLUS, TokenType.MINUS):
            op = self.advance()
            operand = self.parse_unary()
            return ("unary", op.type, operand)

        return self.parse_power()

    def parse_power(self):
        self._check_parse_depth()
        left = self.parse_postfix()

        if self.current().type == TokenType.POWER:
            op = self.advance()
            # Right side of power needs unary operators (e.g., 2^-3)
            right = self.parse_unary()
            return ("binop", TokenType.POWER, left, right)

        return left

    def parse_postfix(self):
        self._check_parse_depth()
        left = self.parse_primary()

        while self.current().type == TokenType.PERCENT:
            self.advance()
            left = ("postfix_percent", left)

        return left

    def parse_primary(self):
        self._check_parse_depth()
        token = self.current()

        if token.type == TokenType.NUMBER:
            self.advance()
            return ("number", token.value)

        if token.type == TokenType.FUNCTION:
            return self.parse_function()

        if token.type == TokenType.LPAREN:
            self.advance()
            self.paren_depth += 1
            if self.paren_depth > MAX_PAREN_NESTING:
                raise CalculationError(
                    f"Parentheses nesting too deep (max {MAX_PAREN_NESTING})",
                    "PAREN_NESTING_TOO_DEEP"
                )
            expr = self.parse_expression()
            self.expect(TokenType.RPAREN)
            self.paren_depth -= 1

            if self.current().type == TokenType.POWER:
                op = self.advance()
                # Right side of power needs unary operators (e.g., (2)^-3)
                right = self.parse_unary()
                return ("binop", TokenType.POWER, ("group", expr), right)

            return ("group", expr)

        raise CalculationError(
            f"Unexpected token: {token.type.value}",
            "PARSE_ERROR"
        )

    def parse_function(self):
        self._check_parse_depth()
        func_token = self.advance()
        func_name = func_token.value

        if func_name in ("pi", "e"):
            if func_name == "pi":
                return ("constant", "pi")
            return ("constant", "e")

        self.expect(TokenType.LPAREN)
        self.paren_depth += 1
        if self.paren_depth > MAX_PAREN_NESTING:
            raise CalculationError(
                f"Parentheses nesting too deep (max {MAX_PAREN_NESTING})",
                "PAREN_NESTING_TOO_DEEP"
            )

        args = []
        if self.current().type != TokenType.RPAREN:
            args.append(self.parse_expression())
            while self.current().type == TokenType.COMMA:
                self.advance()
                args.append(self.parse_expression())

        self.expect(TokenType.RPAREN)
        self.paren_depth -= 1

        if func_name in ("sqrt", "ln", "log10", "abs", "exp", "sin", "cos", "tan", "asin", "acos", "atan"):
            if len(args) != 1:
                raise CalculationError(
                    f"Function {func_name} requires exactly 1 argument",
                    "INVALID_ARG_COUNT"
                )
            self.transcendental_count += 1
            if self.transcendental_count > MAX_TRANSCENDENTAL_OPS:
                raise CalculationError(
                    f"Too many transcendental operations (max {MAX_TRANSCENDENTAL_OPS})",
                    "TOO_MANY_TRANSCENDENTAL"
                )
            return ("function", func_name, args[0])

        raise CalculationError(
            f"Unknown function: {func_name}",
            "UNKNOWN_FUNCTION"
        )

    def _check_parse_depth(self):
        self.parse_depth += 1
        if self.parse_depth > MAX_PARSE_DEPTH:
            raise CalculationError(
                f"Parse depth exceeded (max {MAX_PARSE_DEPTH})",
                "PARSE_DEPTH_EXCEEDED"
            )


class Evaluator:
    def __init__(self, config: CalculatorConfig):
        self.config = config
        self.approximate_mode = False

    def real_sqrt(self, value: Union[int, Fraction, Decimal]) -> Tuple[Union[int, Fraction, Decimal], Exactness]:
        """Square root for bounded callers that already hold a validated number."""
        return self._eval_function("sqrt", value, Exactness.EXACT_RATIONAL)

    def evaluate(self, ast) -> Tuple[Union[int, Fraction, Decimal], Exactness]:
        self.approximate_mode = False
        value, exactness = self._eval(ast)
        return value, exactness

    def _eval(self, node):
        value, exactness = self._evaluate_node(node)
        if isinstance(value, (int, Fraction)):
            rational = Fraction(value)
            limit = 10 ** MAX_NUMERATOR_DENOMINATOR_DIGITS
            if abs(rational.numerator) >= limit or rational.denominator >= limit:
                raise CalculationError("Intermediate rational exceeds digit limit", "RESULT_TOO_LARGE")
        elif not value.is_finite() or abs(value.adjusted()) >= MAX_RESULT_DIGITS:
            raise CalculationError("Intermediate decimal exceeds magnitude limit", "RESULT_TOO_LARGE")
        return value, exactness

    def _evaluate_node(self, node) -> Tuple[Union[int, Fraction, Decimal], Exactness]:
        node_type = node[0]

        if node_type == "number":
            return self._parse_number(node[1])

        if node_type == "constant":
            return self._eval_constant(node[1])

        if node_type == "group":
            return self._eval(node[1])

        if node_type == "unary":
            op_type = node[1]
            operand_val, operand_exact = self._eval(node[2])
            return self._eval_unary(op_type, operand_val, operand_exact)

        if node_type == "binop":
            op_type = node[1]
            left_val, left_exact = self._eval(node[2])
            right_val, right_exact = self._eval(node[3])
            return self._eval_binop(op_type, left_val, left_exact, right_val, right_exact)

        if node_type == "postfix_percent":
            val, exact = self._eval(node[1])
            return self._eval_postfix_percent(val, exact)

        if node_type == "function":
            func_name = node[1]
            arg_val, arg_exact = self._eval(node[2])
            return self._eval_function(func_name, arg_val, arg_exact)

        raise CalculationError(f"Unknown AST node type: {node_type}", "EVAL_ERROR")

    def _parse_number(self, num_str: str) -> Tuple[Union[int, Fraction, Decimal], Exactness]:
        if "." in num_str:
            try:
                frac = Fraction(num_str)
                if frac.denominator == 1:
                    return frac.numerator, Exactness.EXACT_INTEGER
                return frac, Exactness.EXACT_RATIONAL
            except ValueError:
                dec = Decimal(num_str)
                return dec, Exactness.EXACT_DECIMAL
        else:
            try:
                return int(num_str), Exactness.EXACT_INTEGER
            except ValueError:
                dec = Decimal(num_str)
                return dec, Exactness.EXACT_DECIMAL

    def _eval_constant(self, name: str) -> Tuple[Decimal, Exactness]:
        self.approximate_mode = True
        if name == "pi":
            return Decimal(str(math.pi)), Exactness.APPROXIMATE
        if name == "e":
            return Decimal(1).exp(), Exactness.APPROXIMATE
        raise CalculationError(f"Unknown constant: {name}", "UNKNOWN_CONSTANT")

    def _eval_unary(self, op_type: TokenType, val, exactness: Exactness):
        if op_type == TokenType.PLUS:
            return val, exactness
        if op_type == TokenType.MINUS:
            if isinstance(val, (int, Fraction)):
                return -val, exactness
            if isinstance(val, Decimal):
                return -val, exactness if not self.approximate_mode else Exactness.APPROXIMATE
        raise CalculationError(f"Invalid unary operator: {op_type}", "EVAL_ERROR")

    def _to_decimal(self, val) -> Decimal:
        if isinstance(val, int):
            return Decimal(val)
        if isinstance(val, Fraction):
            return Decimal(val.numerator) / Decimal(val.denominator)
        if isinstance(val, Decimal):
            return val
        raise CalculationError(f"Cannot convert to Decimal: {type(val)}", "EVAL_ERROR")

    def _to_fraction(self, val) -> Fraction:
        if isinstance(val, int):
            return Fraction(val)
        if isinstance(val, Fraction):
            return val
        if isinstance(val, Decimal):
            return Fraction(val).limit_denominator(10**MAX_NUMERATOR_DENOMINATOR_DIGITS)
        raise CalculationError(f"Cannot convert to Fraction: {type(val)}", "EVAL_ERROR")

    def _eval_binop(self, op_type: TokenType, left, left_exact, right, right_exact):
        combined_exact = left_exact
        if right_exact == Exactness.APPROXIMATE or self.approximate_mode:
            combined_exact = Exactness.APPROXIMATE
            self.approximate_mode = True

        if op_type == TokenType.PLUS:
            return self._add(left, right, combined_exact)
        if op_type == TokenType.MINUS:
            return self._sub(left, right, combined_exact)
        if op_type in (TokenType.MULTIPLY, TokenType.OF):
            return self._mul(left, right, combined_exact)
        if op_type == TokenType.DIVIDE:
            return self._div(left, right, combined_exact)
        if op_type == TokenType.POWER:
            return self._pow(left, left_exact, right, right_exact, combined_exact)
        if op_type == TokenType.MODULO:
            return self._mod(left, right, combined_exact)
        raise CalculationError(f"Invalid binary operator: {op_type}", "EVAL_ERROR")

    def _add(self, a, b, exactness):
        if isinstance(a, (int, Fraction)) and isinstance(b, (int, Fraction)):
            result = Fraction(a) + Fraction(b)
            if result.denominator == 1:
                return result.numerator, Exactness.EXACT_INTEGER
            return result, Exactness.EXACT_RATIONAL
        self.approximate_mode = True
        return self._to_decimal(a) + self._to_decimal(b), Exactness.APPROXIMATE

    def _sub(self, a, b, exactness):
        if isinstance(a, (int, Fraction)) and isinstance(b, (int, Fraction)):
            result = Fraction(a) - Fraction(b)
            if result.denominator == 1:
                return result.numerator, Exactness.EXACT_INTEGER
            return result, Exactness.EXACT_RATIONAL
        self.approximate_mode = True
        return self._to_decimal(a) - self._to_decimal(b), Exactness.APPROXIMATE

    def _mul(self, a, b, exactness):
        if isinstance(a, (int, Fraction)) and isinstance(b, (int, Fraction)):
            result = Fraction(a) * Fraction(b)
            if result.denominator == 1:
                return result.numerator, Exactness.EXACT_INTEGER
            return result, Exactness.EXACT_RATIONAL
        self.approximate_mode = True
        return self._to_decimal(a) * self._to_decimal(b), Exactness.APPROXIMATE

    def _div(self, a, b, exactness):
        if isinstance(b, (int, Fraction)) and b == 0:
            raise CalculationError("Division by zero", "DIVISION_BY_ZERO")
        if isinstance(b, Decimal) and b == 0:
            raise CalculationError("Division by zero", "DIVISION_BY_ZERO")

        if isinstance(a, (int, Fraction)) and isinstance(b, (int, Fraction)):
            result = Fraction(a) / Fraction(b)
            if result.denominator == 1:
                return result.numerator, Exactness.EXACT_INTEGER
            return result, Exactness.EXACT_RATIONAL
        self.approximate_mode = True
        return self._to_decimal(a) / self._to_decimal(b), Exactness.APPROXIMATE

    def _pow(self, base, base_exact, exp, exp_exact, exactness):
        if abs(exp) > MAX_EXPONENT:
            raise CalculationError(f"Exponent too large (max {MAX_EXPONENT})", "EXPONENT_TOO_LARGE")
        if base == 0 and exp < 0:
            raise CalculationError("Zero cannot be raised to a negative power", "INVALID_POWER")
        if isinstance(exp, int) and isinstance(base, (int, Fraction)):
            rational = Fraction(base)
            limit_bits = (10 ** MAX_NUMERATOR_DENOMINATOR_DIGITS).bit_length()
            if any((abs(part).bit_length() - 1) * abs(exp) >= limit_bits
                   for part in (rational.numerator, rational.denominator)):
                raise CalculationError("Power exceeds rational digit limit", "RESULT_TOO_LARGE")
            result = rational ** exp
            if result.denominator == 1:
                return result.numerator, Exactness.EXACT_INTEGER
            return result, Exactness.EXACT_RATIONAL
        if isinstance(exp, Fraction) and isinstance(base, (int, Fraction)):
            rational = Fraction(base)
            degree = exp.denominator
            if rational < 0 and degree % 2 == 0:
                raise CalculationError("Even root of a negative number", "INVALID_POWER")
            numerator_root = _exact_integer_root(abs(rational.numerator), degree)
            denominator_root = _exact_integer_root(rational.denominator, degree)
            sign = -1 if rational < 0 else 1
            if numerator_root is not None and denominator_root is not None:
                root = Fraction(sign * numerator_root, denominator_root)
                return self._pow(root, Exactness.EXACT_RATIONAL, exp.numerator, exp_exact, exactness)
            if rational < 0:
                self.approximate_mode = True
                result = self._to_decimal(-rational) ** self._to_decimal(exp)
                return -result if exp.numerator % 2 else result, Exactness.APPROXIMATE
        self.approximate_mode = True
        return self._to_decimal(base) ** self._to_decimal(exp), Exactness.APPROXIMATE

    def _mod(self, a, b, exactness):
        if isinstance(a, (int, Fraction)) and isinstance(b, (int, Fraction)):
            if b == 0:
                raise CalculationError("Modulo by zero", "DIVISION_BY_ZERO")
            result = Fraction(a) % Fraction(b)
            if result.denominator == 1:
                return result.numerator, Exactness.EXACT_INTEGER
            return result, Exactness.EXACT_RATIONAL
        self.approximate_mode = True
        return self._to_decimal(a) % self._to_decimal(b), Exactness.APPROXIMATE

    def _eval_postfix_percent(self, val, exactness):
        if isinstance(val, (int, Fraction)):
            result = Fraction(val) / Fraction(100)
            if result.denominator == 1:
                return result.numerator, Exactness.EXACT_INTEGER
            return result, Exactness.EXACT_RATIONAL
        self.approximate_mode = True
        return self._to_decimal(val) / Decimal(100), Exactness.APPROXIMATE

    def _eval_function(self, name: str, arg, arg_exact: Exactness):
        if name == "abs":
            if isinstance(arg, (int, Fraction)):
                return abs(arg), arg_exact
            if isinstance(arg, Decimal):
                return abs(arg), arg_exact if not self.approximate_mode else Exactness.APPROXIMATE

        if name == "sqrt":
            if isinstance(arg, (int, Fraction)):
                if arg < 0:
                    raise CalculationError("Square root of negative number", "INVALID_SQRT_DOMAIN")
                frac = Fraction(arg)
                num_sqrt = math.isqrt(frac.numerator)
                den_sqrt = math.isqrt(frac.denominator)
                if num_sqrt * num_sqrt == frac.numerator and den_sqrt * den_sqrt == frac.denominator:
                    result = Fraction(num_sqrt, den_sqrt)
                    if result.denominator == 1:
                        return result.numerator, Exactness.EXACT_INTEGER
                    return result, Exactness.EXACT_RATIONAL

            self.approximate_mode = True
            dec = self._to_decimal(arg)
            if dec < 0:
                raise CalculationError("Square root of negative number", "INVALID_SQRT_DOMAIN")
            return dec.sqrt(), Exactness.APPROXIMATE

        if name == "ln":
            self.approximate_mode = True
            dec = self._to_decimal(arg)
            if dec <= 0:
                raise CalculationError("Logarithm of non-positive number", "INVALID_LOG_DOMAIN")
            return (0, Exactness.EXACT_INTEGER) if arg == 1 else (dec.ln(), Exactness.APPROXIMATE)

        if name == "log10":
            self.approximate_mode = True
            dec = self._to_decimal(arg)
            if dec <= 0:
                raise CalculationError("Logarithm of non-positive number", "INVALID_LOG_DOMAIN")
            if isinstance(arg, (int, Fraction)):
                exponent = dec.adjusted()
                power = Fraction(10) ** exponent
                if power == arg:
                    return exponent, Exactness.EXACT_INTEGER
            return dec.log10(), Exactness.APPROXIMATE

        if name == "exp":
            self.approximate_mode = True
            dec = self._to_decimal(arg)
            if abs(dec) > MAX_EXPONENT:
                raise CalculationError("Exponential argument exceeds limit", "EXPONENT_TOO_LARGE")
            return (1, Exactness.EXACT_INTEGER) if arg == 0 else (dec.exp(), Exactness.APPROXIMATE)

        angle_unit = self.config.angle_unit
        if name in ("sin", "cos", "tan", "asin", "acos", "atan"):
            self.approximate_mode = True
            dec = self._to_decimal(arg)
            val = float(dec)
            if not math.isfinite(val):
                raise CalculationError("Angle exceeds binary64 range", "RESULT_TOO_LARGE")

            if name == "sin":
                if angle_unit == "degrees":
                    val = math.radians(val)
                return Decimal(str(math.sin(val))), Exactness.APPROXIMATE
            if name == "cos":
                if angle_unit == "degrees":
                    val = math.radians(val)
                return Decimal(str(math.cos(val))), Exactness.APPROXIMATE
            if name == "tan":
                if angle_unit == "degrees":
                    val = math.radians(val)
                return Decimal(str(math.tan(val))), Exactness.APPROXIMATE
            if name == "asin":
                if not -1 <= val <= 1:
                    raise CalculationError("arcsin domain error", "INVALID_ASIN_DOMAIN")
                result = math.asin(val)
                if angle_unit == "degrees":
                    result = math.degrees(result)
                return Decimal(str(result)), Exactness.APPROXIMATE
            if name == "acos":
                if not -1 <= val <= 1:
                    raise CalculationError("arccos domain error", "INVALID_ACOS_DOMAIN")
                result = math.acos(val)
                if angle_unit == "degrees":
                    result = math.degrees(result)
                return Decimal(str(result)), Exactness.APPROXIMATE
            if name == "atan":
                result = math.atan(val)
                if angle_unit == "degrees":
                    result = math.degrees(result)
                return Decimal(str(result)), Exactness.APPROXIMATE

        raise CalculationError(f"Unknown function: {name}", "UNKNOWN_FUNCTION")


def normalize_expression(text: str) -> str:
    text = text.strip()
    for unicode_op, ascii_op in UNICODE_OPS.items():
        text = text.replace(unicode_op, ascii_op)
    text = re.sub(r'\s+', ' ', text)
    return text


def format_result(result: CalculatorResult, config: CalculatorConfig) -> str:
    if result.is_error():
        return f"Error: {result.error}"

    value = result.value
    exactness = result.exactness

    parts = []

    if config.show_parsed_expression:
        parts.append(f"Expression: {result.normalized_expression}")

    if isinstance(value, int):
        parts.append(f"Result: {value}")
        if exactness == Exactness.EXACT_INTEGER:
            parts.append("[exact integer]")
    elif isinstance(value, Fraction):
        if config.show_exact_rational:
            parts.append(f"Exact: {value.numerator}/{value.denominator}")
        if config.show_decimal_approximation:
            dec = Decimal(value.numerator) / Decimal(value.denominator)
            dec_str = format_decimal(dec, config)
            parts.append(f"≈ {dec_str}")
    elif isinstance(value, Decimal):
        dec_str = format_decimal(value, config)
        parts.append(f"Result: {dec_str}")
        if exactness == Exactness.APPROXIMATE and config.show_approximation_indicator:
            parts.append("[approximate]")
            if re.search(r"\b(?:pi|sin|cos|tan|asin|acos|atan)\b", result.normalized_expression, re.I):
                parts.append("[contains binary64 approximation]")
        elif exactness == Exactness.EXACT_DECIMAL:
            parts.append("[exact decimal]")

    return "\n".join(parts)


def format_decimal(dec: Decimal, config: CalculatorConfig) -> str:
    if config.use_scientific_notation:
        return format(dec, f".{config.decimal_places}E")
    return format(dec, f".{config.decimal_places}f")


def evaluate_expression(expression: str, config: Optional[CalculatorConfig] = None) -> CalculatorResult:
    if config is None:
        config = DEFAULT_CONFIG

    with localcontext():
        config.apply()
        return _evaluate_expression(expression, config)


def _evaluate_expression(expression, config):

    if not config.enabled:
        return CalculatorResult(
            normalized_expression="",
            value=0,
            exactness=Exactness.EXACT_INTEGER,
            formatted_output="",
            error="Calculator is disabled",
            error_code="DISABLED"
        )

    if not expression or not expression.strip():
        return CalculatorResult(
            normalized_expression="",
            value=0,
            exactness=Exactness.EXACT_INTEGER,
            formatted_output="",
            error="Empty expression",
            error_code="EMPTY_EXPRESSION"
        )

    normalized = normalize_expression(expression)

    try:
        tokenizer = Tokenizer(normalized, config)
        parser = Parser(tokenizer.get_tokens(), config)
        ast = parser.parse()
        evaluator = Evaluator(config)
        value, exactness = evaluator.evaluate(ast)

        if isinstance(value, (int, Fraction, Decimal)):
            if isinstance(value, Fraction):
                num_digits = len(str(value.numerator)) + len(str(value.denominator))
            elif isinstance(value, Decimal):
                num_digits = len(str(value).replace(".", "").replace("-", "").replace("E", "").replace("+", ""))
            else:
                num_digits = len(str(value))

            if num_digits > MAX_RESULT_DIGITS:
                raise CalculationError(
                    f"Result too large (max {MAX_RESULT_DIGITS} digits)",
                    "RESULT_TOO_LARGE"
                )

        if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
            raise CalculationError("Result is not finite", "NONFINITE_RESULT")

        if isinstance(value, Decimal) and (value.is_nan() or value.is_infinite()):
            raise CalculationError("Result is not finite", "NONFINITE_RESULT")

        formatted = format_result(
            CalculatorResult(
                normalized_expression=normalized,
                value=value,
                exactness=exactness,
                formatted_output="",
            ),
            config
        )

        return CalculatorResult(
            normalized_expression=normalized,
            value=value,
            exactness=exactness,
            formatted_output=formatted,
        )

    except CalculationError as e:
        return CalculatorResult(
            normalized_expression=normalized,
            value=0,
            exactness=Exactness.EXACT_INTEGER,
            formatted_output="",
            error=e.message,
            error_code=e.code
        )
    except DecimalException as e:
        code = ("DIVISION_BY_ZERO" if isinstance(e, DivisionByZero) else
                "RESULT_TOO_LARGE" if isinstance(e, Overflow) else "INVALID_DOMAIN")
        return CalculatorResult(normalized, 0, Exactness.EXACT_INTEGER, "", str(e), code)
    except Exception as e:
        return CalculatorResult(
            normalized_expression=normalized,
            value=0,
            exactness=Exactness.EXACT_INTEGER,
            formatted_output="",
            error=f"Internal error: {str(e)}",
            error_code="INTERNAL_ERROR"
        )


def calculate(expression: str, config: Optional[CalculatorConfig] = None) -> CalculatorResult:
    return evaluate_expression(expression, config)


if __name__ == "__main__":
    test_cases = [
        ("2+3*4", "14"),
        ("(2+3)*4", "20"),
        ("-2^2", "-4"),
        ("(-2)^2", "4"),
        ("2^3^2", "512"),
        ("2**3", "8"),
        ("3/4+5/6", "19/12"),
        ("0.1+0.2", "3/10"),
        ("75% of 4200", "3150"),
        ("50%", "1/2"),
        ("(19-7)*(-5)", "-60"),
        ("sqrt(81)", "9"),
        ("sqrt(2)", "approximate"),
        ("ln(1)", "0"),
        ("log10(1000)", "3"),
        ("abs(-7)", "7"),
        ("exp(0)", "1"),
    ]

    print("=== Calculator Tests ===")
    for expr, expected in test_cases:
        result = calculate(expr)
        status = "✓" if not result.is_error() else "✗"
        print(f"{status} {expr} => {result.formatted_output.strip()}")
        if result.is_error():
            print(f"  Error: {result.error} ({result.error_code})")

    print("\n=== Error Tests ===")
    error_cases = [
        ("1/0", "DIVISION_BY_ZERO"),
        ("sqrt(-1)", "INVALID_SQRT_DOMAIN"),
        ("ln(0)", "INVALID_LOG_DOMAIN"),
        ("log10(-5)", "INVALID_LOG_DOMAIN"),
        ("2^10000", "EXPONENT_TOO_LARGE"),
        ("(2+3", "PARSE_ERROR"),  # Unclosed paren with content
        ("2+", "PARSE_ERROR"),
        ("unknown", "UNKNOWN_IDENTIFIER"),
        ("1..2", "INVALID_NUMBER"),
    ]

    for expr, expected_code in error_cases:
        result = calculate(expr)
        status = "✓" if result.is_error() and result.error_code == expected_code else "✗"
        print(f"{status} {expr} => {result.error} ({result.error_code})")

    print("\n=== Calculator tests complete ===")