"""Intent YAML schema, start-up loader, and strict validator.

Layer:
    Router / Configuration. Loads `intents/*.yaml` (excluding `prompts.yaml`
    and files disabled by feature flags) and validates every intent against
    `Registry` and `SlotRegistry` at daemon start-up.

Boundaries:
    - Validation and compilation only; never routes live utterances.
    - `intents/*.yaml` files are runtime data.

Feature flags:
    - Callers pass `skip_files` built from `SYSTEM_HANDLER_INTENT_FILES`,
      `WINDOW_INTENT_FILES`, `FILE_INTENT_FILES`, `SCHEDULER_INTENT_FILES`,
      and `COMMAND_SESSION_INTENT_FILES` when the corresponding `[features]`
      flag is off.

Concurrency:
    - Runs synchronously once during daemon start-up.

Invariants:
    - Every intent must have a unique ID, valid risk matching its registered
      handler's risk, at least `MIN_EXAMPLES = 3` examples, known slot types,
      declared `{slot}` placeholders, and no duplicate examples across
      different intents.

Failure modes:
    - Any schema, handler, risk, slot, or duplicate-example violation raises
      `ValueError`, `TypeError`, or `FileNotFoundError` at start-up.

Side effects:
    - Reads `intents/*.yaml` files from disk.

References:
    - Phase 2 Guide v2.0.6 (§3.1).
"""

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field

from ..handlers.registry import VALID_RISKS, Registry
from .grammar import compile_template, literal_len, template_slots
from .normalize import normalize
from .slots import SlotRegistry, SlotSpec

DEFAULT_INTENTS_DIR = Path(__file__).resolve().parents[3] / "intents"
SKIP_FILES = frozenset({"prompts.yaml"})
SYSTEM_HANDLER_INTENT_FILES = frozenset(
    {
        "volume.yaml",
        "media.yaml",
        "apps.yaml",
        "web.yaml",
        "power.yaml",
        "net.yaml",
        "screen.yaml",
        "info.yaml",
    }
)
WINDOW_INTENT_FILES = frozenset({"windows.yaml"})
FILE_INTENT_FILES = frozenset({"files.yaml"})
SCHEDULER_INTENT_FILES = frozenset({"reminders.yaml"})
COMMAND_SESSION_INTENT_FILES = frozenset({"command_session.yaml"})
MIN_EXAMPLES = 3


class SlotConfig(BaseModel):
    """Pydantic schema for one slot entry in an intent YAML file."""

    model_config = ConfigDict(populate_by_name=True)

    type: str
    values: list[str] = Field(default_factory=list)
    optional: bool = False
    source: str | None = Field(default=None, alias="from")

    def to_spec(self) -> SlotSpec:
        """Convert this YAML slot configuration into a runtime `SlotSpec`."""
        return SlotSpec(
            type=self.type,
            values=list(self.values),
            optional=self.optional,
            source=self.source,
        )


class IntentDef(BaseModel):
    """Validated Pydantic representation of one intent entry in `intents/*.yaml`."""

    id: str
    handler: str
    risk: str
    examples: list[str]
    slots: dict[str, SlotConfig] = Field(default_factory=dict)
    semantic: bool = False
    guard: str | None = None


@dataclass
class CompiledExample:
    """Single compiled template pattern and its literal specificity length."""

    template: str
    pattern: re.Pattern[str]
    literal_len: int


@dataclass
class CompiledIntent:
    """Validated intent paired with its runtime `SlotSpec`s and compiled patterns."""

    definition: IntentDef
    slots: dict[str, SlotSpec]
    examples: list[CompiledExample]


def _normalize_example_key(example: str) -> str:
    """Canonical key for duplicate-example detection across intents."""
    s = example.strip().lower()
    if any(ch in s for ch in "{}[]()"):
        return re.sub(r"\s+", " ", s)
    return normalize(s)


def validate_intents(
    defs: list[IntentDef],
    registry: Registry,
    slot_registry: SlotRegistry,
) -> list[CompiledIntent]:
    """Validate intent definitions at startup so typos fail immediately, never mid-command."""
    compiled: list[CompiledIntent] = []
    seen_ids: set[str] = set()
    seen_examples: dict[str, str] = {}

    for item in defs:
        if item.id in seen_ids:
            raise ValueError(f"Duplicate intent id {item.id!r}")
        seen_ids.add(item.id)

        if item.risk not in VALID_RISKS:
            raise ValueError(f"Intent {item.id!r} has invalid risk {item.risk!r}")

        handler = registry.get(item.handler)
        if handler is None:
            raise ValueError(
                f"Intent {item.id!r} references unknown handler {item.handler!r}"
            )
        if item.risk != handler.risk:
            raise ValueError(
                f"Intent {item.id!r} risk {item.risk!r} does not match "
                f"handler {handler.id!r} risk {handler.risk!r}"
            )

        if len(item.examples) < MIN_EXAMPLES:
            raise ValueError(
                f"Intent {item.id!r} must have at least {MIN_EXAMPLES} examples "
                f"(got {len(item.examples)})"
            )

        specs: dict[str, SlotSpec] = {}
        for slot_name, slot_cfg in item.slots.items():
            if not slot_registry.has(slot_cfg.type):
                raise ValueError(
                    f"Intent {item.id!r} slot {slot_name!r} uses unknown type {slot_cfg.type!r}"
                )
            specs[slot_name] = slot_cfg.to_spec()

        ex_list: list[CompiledExample] = []
        for ex in item.examples:
            for slot_name in template_slots(ex):
                if slot_name not in specs:
                    raise ValueError(
                        f"Intent {item.id!r} example {ex!r} uses undeclared slot {{{slot_name}}}"
                    )
            pat = compile_template(ex)
            key = _normalize_example_key(ex)
            if key in seen_examples and seen_examples[key] != item.id:
                raise ValueError(
                    f"Duplicate example {ex!r} shared by intents "
                    f"{seen_examples[key]!r} and {item.id!r}"
                )
            seen_examples[key] = item.id
            ex_list.append(
                CompiledExample(template=ex, pattern=pat, literal_len=literal_len(ex))
            )

        compiled.append(CompiledIntent(definition=item, slots=specs, examples=ex_list))

    return compiled


def load_intents(
    intents_dir: Path | None,
    registry: Registry,
    slot_registry: SlotRegistry,
    *,
    skip_files: frozenset[str] = frozenset(),
) -> list[CompiledIntent]:
    """Load and validate all active `intents/*.yaml` files (excluding prompts.yaml)."""
    root = intents_dir or DEFAULT_INTENTS_DIR
    if not root.exists():
        raise FileNotFoundError(f"Intents directory not found: {root}")
    ignored = SKIP_FILES | skip_files
    defs: list[IntentDef] = []
    for path in sorted(root.glob("*.yaml")):
        if path.name in ignored:
            continue
        raw: Any = yaml.safe_load(path.read_text(encoding="utf-8"))
        if raw is None:
            continue
        if not isinstance(raw, list):
            raise TypeError(f"Intent file {path.name} must contain a YAML list")
        for entry in raw:
            defs.append(IntentDef(**entry))
    return validate_intents(defs, registry, slot_registry)
