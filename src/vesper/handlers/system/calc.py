"""Restricted AST arithmetic calculator (`calc.eval`) and unit converter (`units.convert`).

Layer:
    Handlers / System (built-in). Evaluates spoken or symbolic arithmetic via
    an explicit AST node allowlist (never `eval()`) and converts physical
    units lazily via `pint.UnitRegistry`.

Boundaries:
    - Model-facing `CalcArgs`, `UnitConvertArgs`, `calc_eval`, and
      `units_convert` docstrings are guarded by
      `tests/test_tool_descriptions_snapshot.py`; do not edit them.
    - Never invoke handlers directly; execute through `Dispatcher.call()`.

Feature flags:
    - None; always registered.

Concurrency:
    - Pure CPU / lazy-init helpers on the daemon's `asyncio` event loop.

Invariants:
    - `calc()` rejects expressions longer than 200 characters, powers with
      `|b| > 100` or `|a| > 1e6`, and any AST node outside the allowlist.
    - Both `calc.eval` (`calc`) and `units.convert` are `risk="safe"`,
      `read_only=True`.

Failure modes:
    - Syntax, domain, division-by-zero, or incompatible-unit errors return
      `Result.error_(...)`.

Side effects:
    - Lazily instantiates a module-level `pint.UnitRegistry` on first unit
      conversion.

References:
    - Phase 2 Guide v2.0.6 (§5.4).
"""

import ast
import math
import operator
import re
from typing import Any

from pydantic import BaseModel, Field

from ..ctx import HandlerContext
from ..registry import Handler, Registry
from ..result import Result

_BIN: dict[type[ast.operator], Any] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_FUN: dict[str, Any] = {
    "sqrt": math.sqrt,
    "abs": abs,
    "round": round,
}

_SQRT_RE = re.compile(r"\bsquare root of\s+([0-9]+(?:\.[0-9]+)?)\b")
_POWER_OF_RE = re.compile(r"\bto the power of\b")
_DIVIDED_BY_RE = re.compile(r"\bdivided by\b")
_MULTIPLIED_BY_RE = re.compile(r"\bmultiplied by\b")
_SQUARED_RE = re.compile(r"\bsquared\b")
_CUBED_RE = re.compile(r"\bcubed\b")
_X_BETWEEN_NUMS_RE = re.compile(r"(?<=\d)\s*x\s*(?=\d)")


def spoken_to_expr(text: str) -> str:
    """Convert normalized spoken arithmetic into a Python math expression."""
    s = text.strip().lower()
    if "percent of" in s:
        raise ValueError("percent of is not supported")
    s = _SQRT_RE.sub(r"sqrt(\1)", s)
    s = _POWER_OF_RE.sub("**", s)
    s = _DIVIDED_BY_RE.sub("/", s)
    s = _MULTIPLIED_BY_RE.sub("*", s)
    s = _SQUARED_RE.sub("**2", s)
    s = _CUBED_RE.sub("**3", s)
    s = re.sub(r"\btimes\b", "*", s)
    s = re.sub(r"\bplus\b", "+", s)
    s = re.sub(r"\bminus\b", "-", s)
    s = re.sub(r"\bover\b", "/", s)
    s = _X_BETWEEN_NUMS_RE.sub("*", s)
    return re.sub(r"\s+", "", s)


def calc(expr: str) -> float | int:
    """Evaluate a safe arithmetic expression via AST allowlist (never eval())."""
    if len(expr) > 200:
        raise ValueError("too long")

    def ev(n: ast.AST) -> float | int:
        if (
            isinstance(n, ast.Constant)
            and isinstance(n.value, (int, float))
            and not isinstance(n.value, bool)
        ):
            return n.value
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, (ast.UAdd, ast.USub)):
            val = ev(n.operand)
            return val if isinstance(n.op, ast.UAdd) else -val
        if isinstance(n, ast.BinOp) and type(n.op) in _BIN:
            a, b = ev(n.left), ev(n.right)
            if isinstance(n.op, ast.Pow) and (abs(b) > 100 or abs(a) > 1e6):
                raise ValueError("power too large")
            return _BIN[type(n.op)](a, b)
        if (
            isinstance(n, ast.Call)
            and isinstance(n.func, ast.Name)
            and n.func.id in _FUN
            and len(n.args) == 1
            and not n.keywords
        ):
            return _FUN[n.func.id](ev(n.args[0]))
        raise ValueError("not allowed")

    return ev(ast.parse(expr, mode="eval").body)


def format_number(val: float) -> str:
    """Format a numeric result without trailing `.0` for integers (6 sig figs for floats)."""
    if isinstance(val, float) and val.is_integer():
        return str(int(val))
    if isinstance(val, float):
        return f"{val:.6g}"
    return str(val)


class CalcArgs(BaseModel):  # noqa: D101  # model-facing: see docs/docstring-conventions.md
    expression: str = Field(
        description="Arithmetic expression such as '17*23' or 'sqrt(16)+2**3'."
    )


class UnitConvertArgs(BaseModel):  # noqa: D101  # model-facing: see docs/docstring-conventions.md
    value: float = Field(description="Numeric value to convert.")
    from_unit: str = Field(description="Source unit, e.g. 'km', 'miles', 'celsius'.")
    to_unit: str = Field(description="Target unit, e.g. 'miles', 'km', 'fahrenheit'.")


_UREG: Any = None


def _get_ureg() -> Any:
    global _UREG
    if _UREG is None:
        import pint

        _UREG = pint.UnitRegistry()
    return _UREG


def convert_units(value: float, from_unit: str, to_unit: str) -> tuple[float, str]:
    """Convert `value` from `from_unit` to `to_unit` using `pint`, returning `(magnitude, unit_str)`."""
    ureg = _get_ureg()
    qty = ureg.Quantity(value, from_unit.strip())
    converted = qty.to(to_unit.strip())
    return float(converted.magnitude), str(converted.units)


def register_calc_handlers(registry: Registry) -> None:
    """Register `calc.eval` (`calc`) and `units.convert` on `registry`."""

    async def calc_eval(ctx: HandlerContext, expression: str) -> Result:
        """Evaluate a basic arithmetic expression safely."""
        try:
            expr = spoken_to_expr(expression)
            val = calc(expr)
        except (SyntaxError, ValueError, ZeroDivisionError) as exc:
            return Result.error_(f"I couldn't calculate that ({exc}).")
        formatted = format_number(val)
        return Result(ok=True, summary=formatted, data=val)

    async def units_convert(
        ctx: HandlerContext, value: float, from_unit: str, to_unit: str
    ) -> Result:
        """Convert a numeric quantity between compatible units."""
        try:
            mag, unit_str = convert_units(value, from_unit, to_unit)
        except Exception as exc:  # noqa: BLE001
            return Result.error_(
                f"I couldn't convert {from_unit} to {to_unit} ({exc})."
            )
        val_s = format_number(value)
        mag_s = format_number(mag)
        return Result(
            ok=True,
            summary=f"{val_s} {from_unit} is {mag_s} {to_unit}.",
            data={"value": mag, "unit": unit_str},
        )

    registry.register(
        Handler(
            id="calc.eval",
            risk="safe",
            read_only=True,
            model_name="calc",
            args_model=CalcArgs,
            run=calc_eval,
        )
    )
    registry.register(
        Handler(
            id="units.convert",
            risk="safe",
            read_only=True,
            model_name="units_convert",
            args_model=UnitConvertArgs,
            run=units_convert,
        )
    )
