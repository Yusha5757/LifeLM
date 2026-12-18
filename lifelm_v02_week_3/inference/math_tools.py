"""Bounded exact math operations for the explicit /math JSON interface."""
import json
import re
from collections import Counter
from decimal import Decimal, localcontext
from fractions import Fraction

from lifelm_v02_week_3.inference.calculator import CalculatorConfig, Evaluator


def rational(value):
    if type(value) not in (str, int) or len(str(value)) > 61:
        raise ValueError("Numbers must be integers or bounded decimal or fraction strings")
    if not re.fullmatch(r"[+-]?(?:[0-9]{1,24}(?:\.[0-9]{1,24})?|[0-9]{1,24}/[0-9]{1,24})", str(value)):
        raise ValueError("Invalid number")
    return Fraction(value)


def sqrt(value):
    config = CalculatorConfig()
    with localcontext():
        config.apply()
        result, _ = Evaluator(config).real_sqrt(value)
        return result


def polynomial(expression):
    if not isinstance(expression, str) or len(expression) > 160:
        raise ValueError("Polynomial exceeds text limit")
    expression = re.sub(r"\s+", "", expression).replace("²", "^2").replace("−", "-")
    terms = list(re.finditer(r"([+-])((?:[0-9]+(?:\.[0-9]+)?(?:/[0-9]+)?)?)(?:\*?(x)(?:\^([0-9]+))?)?",
                             expression if expression.startswith(("+", "-")) else "+" + expression))
    normalized = expression if expression.startswith(("+", "-")) else "+" + expression
    if not terms or "".join(t[0] for t in terms) != normalized or len(terms) > 12:
        raise ValueError("Invalid polynomial")
    coefficients = [Fraction(0) for _ in range(9)]
    for term in terms:
        sign, coefficient, variable, degree = term.groups()
        if not variable and not coefficient:
            raise ValueError("Empty polynomial term")
        exponent = int(degree or 1) if variable else 0
        if exponent > 8:
            raise ValueError("Polynomial degree exceeds 8")
        coefficients[exponent] += rational(sign + (coefficient or "1"))
    while len(coefficients) > 1 and not coefficients[-1]:
        coefficients.pop()
    return coefficients


def algebra(op, args):
    if op == "solve":
        equation = args["equation"]
        if type(equation) is not str or equation.count("=") != 1:
            raise ValueError("Provide one equation with an equals sign")
        left, right = map(polynomial, equation.split("="))
        terms = [a - b for a, b in zip(left + [0] * (9 - len(left)), right + [0] * (9 - len(right)))]
        if any(terms[3:]):
            raise ValueError("Solving is limited to quadratic or linear equations")
        c, b, a = terms[:3]
        if not a and not b:
            return {"status": "no_solution" if c else "infinite_solutions", "roots": []}
        if not a:
            return {"status": "unique", "roots": [-c / b]}
        discriminant = b * b - 4 * a * c
        if discriminant < 0:
            return {"status": "no_real_roots", "roots": []}
        if not discriminant:
            return {"status": "repeated_root", "roots": [-b / (2 * a)]}
        root = sqrt(discriminant)
        if isinstance(root, Decimal):
            with localcontext() as context:
                context.prec = 34
                base = Decimal(b.numerator) / Decimal(b.denominator)
                divisor = Decimal(2 * a.numerator) / Decimal(a.denominator)
                roots = [(-base - root) / divisor, (-base + root) / divisor]
        else:
            roots = [(-b - root) / (2 * a), (-b + root) / (2 * a)]
        return {"status": "two_roots", "roots": sorted(roots), "approximate": isinstance(root, Decimal)}
    coefficients = polynomial(args["polynomial"])
    if op == "differentiate":
        return {"coefficients_ascending": [i * value for i, value in enumerate(coefficients) if i] or [0]}
    x = rational(args["x"])
    total = Fraction(0)
    for value in reversed(coefficients):
        total = total * x + value
    return {"value": total}


def vector(values, maximum=64):
    if not isinstance(values, list) or not 1 <= len(values) <= maximum:
        raise ValueError(f"Expected a list of 1 to {maximum} numbers")
    return [rational(v) for v in values]


def statistics(values):
    data = sorted(vector(values))
    n = len(data)
    total = sum(data)
    mean = total / n
    median = (data[(n - 1) // 2] + data[n // 2]) / 2
    counts = Counter(data)
    frequency = max(counts.values())
    modes = sorted(v for v, count in counts.items() if count == frequency)
    squared = sum((x - mean)**2 for x in data)
    population = squared / n
    sample = squared / (n - 1) if n > 1 else None
    return {"count": n, "sum": total, "mean": mean, "median": median, "modes": modes,
            "minimum": data[0], "maximum": data[-1], "range": data[-1] - data[0],
            "population_variance": population, "sample_variance": sample,
            "population_stddev": sqrt(population), "sample_stddev": None if sample is None else sqrt(sample)}


UNITS = {
    "length": {"mm": "0.001", "cm": "0.01", "m": "1", "km": "1000", "in": "0.0254", "ft": "0.3048"},
    "mass": {"mg": "0.000001", "g": "0.001", "kg": "1", "lb": "0.45359237"},
    "time": {"ms": "0.001", "s": "1", "min": "60", "h": "3600", "day": "86400"},
    "area": {"mm2": "0.000001", "cm2": "0.0001", "m2": "1", "km2": "1000000", "ha": "10000"},
    "volume": {"mL": "0.001", "L": "1", "m3": "1000", "gal_us": "3.785411784"},
    "storage": {"B": "1", "kB": "1000", "MB": "1000000", "GB": "1000000000",
                "KiB": "1024", "MiB": "1048576", "GiB": "1073741824"},
}
TEMPERATURE = {"K": (Fraction(1), Fraction(0)), "C": (Fraction(1), Fraction("273.15")),
               "F": (Fraction(5, 9), Fraction("459.67") * Fraction(5, 9))}


def convert(value, source, destination):
    amount = rational(value)
    if source in TEMPERATURE and destination in TEMPERATURE:
        factor, offset = TEMPERATURE[source]
        kelvin = amount * factor + offset
        if kelvin < 0:
            raise ValueError("Temperature is below absolute zero")
        factor, offset = TEMPERATURE[destination]
        return (kelvin - offset) / factor
    for units in UNITS.values():
        if source in units and destination in units:
            return amount * Fraction(units[source]) / Fraction(units[destination])
    raise ValueError("Unknown or dimensionally incompatible units")


def dot(a, b):
    if len(a) != len(b):
        raise ValueError("Incompatible vector dimensions")
    return sum(x * y for x, y in zip(a, b))


def matrix(values):
    if type(values) is not list or not 1 <= len(values) <= 6:
        raise ValueError("Expected 1 to 6 matrix rows")
    rows = [vector(row, 6) for row in values]
    if any(len(row) != len(rows[0]) for row in rows):
        raise ValueError("Matrix rows must have equal width")
    return rows


def determinant(a):
    if len(a) != len(a[0]):
        raise ValueError("Determinant requires a square matrix")
    work = [row.copy() for row in a]
    result = Fraction(1)
    for col in range(len(work)):
        pivot = next((i for i in range(col, len(work)) if work[i][col]), None)
        if pivot is None:
            return Fraction(0)
        if pivot != col:
            work[col], work[pivot] = work[pivot], work[col]
            result = -result
        divisor = work[col][col]
        result *= divisor
        for i in range(col + 1, len(work)):
            factor = work[i][col] / divisor
            for j in range(col + 1, len(work)):
                work[i][j] -= factor * work[col][j]
    return result


def linear_algebra(op, args):
    if op.startswith("vector_") or op in {"dot", "magnitude", "cosine"}:
        a = vector(args["a"])
        if op == "magnitude":
            return sqrt(dot(a, a))
        b = vector(args["b"])
        product = dot(a, b)
        if op == "dot":
            return product
        if op == "cosine":
            norm_sq = dot(a, a) * dot(b, b)
            if not norm_sq:
                raise ValueError("Cosine requires nonzero vectors")
            norm = sqrt(norm_sq)
            if isinstance(norm, Decimal):
                with localcontext() as context:
                    context.prec = 34
                    return (Decimal(product.numerator) / Decimal(product.denominator)) / norm
            return product / norm
        sign = 1 if op == "vector_add" else -1
        return [x + sign * y for x, y in zip(a, b)]
    a = matrix(args["a"])
    if op == "transpose":
        return list(zip(*a))
    if op == "determinant":
        return determinant(a)
    b = matrix(args["b"])
    if op == "matrix_multiply":
        return [[dot(row, column) for column in zip(*b)] for row in a]
    if (len(a), len(a[0])) != (len(b), len(b[0])):
        raise ValueError("Incompatible matrix dimensions")
    sign = 1 if op == "matrix_add" else -1
    return [[x + sign * y for x, y in zip(row_a, row_b)] for row_a, row_b in zip(a, b)]


OPERATIONS = {
    "solve": {"equation"}, "evaluate_polynomial": {"polynomial", "x"}, "differentiate": {"polynomial"},
    "statistics": {"values"}, "convert": {"value", "from", "to"},
    **{op: {"a", "b"} for op in ("vector_add", "vector_subtract", "dot", "cosine",
                                 "matrix_add", "matrix_subtract", "matrix_multiply")},
    **{op: {"a"} for op in ("magnitude", "transpose", "determinant")},
}


def mathematical_tool(expression: str) -> dict:
    try:
        if len(expression) > 8192:
            raise ValueError("Math tool input exceeds limit")
        args = json.loads(expression)
        if type(args) is not dict or type(args.get("op")) is not str:
            raise ValueError("Expected one JSON object with an op field")
        op = args.pop("op")
        if op not in OPERATIONS or args.keys() != OPERATIONS[op]:
            raise ValueError("Unknown operation or invalid operation fields")
        if op in {"solve", "evaluate_polynomial", "differentiate"}:
            result = algebra(op, args)
        elif op == "statistics":
            result = statistics(args["values"])
        elif op == "convert":
            result = convert(args["value"], args["from"], args["to"])
        else:
            result = linear_algebra(op, args)
        return {"success": True, "operation": op, "value": json.loads(json.dumps(result, default=str))}
    except (ValueError, TypeError, KeyError, ZeroDivisionError, RecursionError) as error:
        return {"success": False, "error_code": "INVALID_MATH_REQUEST", "error": str(error)}
