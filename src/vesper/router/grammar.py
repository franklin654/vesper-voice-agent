"""Intent template compiler converting YAML pattern syntax to anchored regexes.

Layer:
    Router / Grammar. Compiles human-readable templates containing `{slot}`
    captures, `[optional words]`, and `(a|b)` alternations into full-string
    regular expressions and computes literal specificity scores.

Boundaries:
    - Pure string/regex compiler; no I/O or slot resolution.

Feature flags:
    - None.

Concurrency:
    - Called synchronously once at daemon start-up while loading intents.

Invariants:
    - Compiled regexes are anchored (`^...$`) and lowercase.
    - `literal_len()` counts non-slot, non-optional literal characters so
      more specific templates win tie-breakers.

Failure modes:
    - Malformed templates (unclosed brackets, empty groups, invalid slot
      identifiers) raise `ValueError` at start-up.

Side effects:
    - None.

References:
    - Phase 2 Guide v2.0.6 (§3.2).
"""

import re

_SLOT_RE = re.compile(r"\{([a-zA-Z_][a-zA-Z0-9_]*)\}")


def _tokens(template: str) -> list[str]:
    toks: list[str] = []
    cur = ""
    close: str | None = None
    pairs = {"{": "}", "[": "]", "(": ")"}
    for c in template:
        if close:
            cur += c
            if c == close:
                close = None
        elif c in pairs:
            cur += c
            close = pairs[c]
        elif c.isspace():
            if cur:
                toks.append(cur)
                cur = ""
        else:
            cur += c
    if close is not None:
        raise ValueError(f"Unclosed {close!r} in template {template!r}")
    if cur:
        toks.append(cur)
    return toks


def _piece(tok: str) -> tuple[str, bool]:
    if tok[0] == "{":
        name = tok[1:-1].strip()
        if not name or not name.isidentifier():
            raise ValueError(f"Invalid slot name {tok!r}")
        return f"(?P<{name}>.+?)", False
    if tok[0] == "[":
        words = tok[1:-1].split()
        if not words:
            raise ValueError("Empty optional group [] in template")
        return r"\s+".join(re.escape(w) for w in words), True
    if tok[0] == "(":
        alts = [alt.strip() for alt in tok[1:-1].split("|")]
        if not alts or any(not a for a in alts):
            raise ValueError(f"Invalid choice group {tok!r}")
        return (
            "(?:"
            + "|".join(r"\s+".join(re.escape(w) for w in alt.split()) for alt in alts)
            + ")",
            False,
        )
    return re.escape(tok), False


def compile_template(template: str) -> re.Pattern[str]:
    """Compile an intent template with `{slot}`, `[opt]`, and `(a|b)` into an anchored regex.

    Raises:
        ValueError: If `template` is empty, has unclosed delimiters, or
            contains an invalid slot or choice group.
    """
    toks = _tokens(template.strip().lower())
    if not toks:
        raise ValueError("Empty intent template")
    out = ""
    for tok in toks:
        pat, optional = _piece(tok)
        if optional:
            out += rf"(?:\s+{pat})?" if out else rf"(?:{pat}\s+)?"
        else:
            out += pat if (not out or out.endswith(r"\s+)?")) else r"\s+" + pat
    return re.compile("^" + out + "$")


def literal_len(template: str) -> int:
    """Specificity score: more literal text wins."""
    return len(re.sub(r"\{[^}]*\}|\[[^\]]*\]", "", template).replace(" ", ""))


def template_slots(template: str) -> list[str]:
    """Return every `{slot}` name referenced in `template`."""
    return _SLOT_RE.findall(template)
