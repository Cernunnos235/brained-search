"""Configurable business-metadata extractor.

Enriches each chunk with information specific to the business use case
(e.g. product, symptom, cause, diagnosis, solution...) and optionally
filters out noise using a relevance score.

Design rules:

* the **original text is never modified**: extracted values are stored in
  ``document.metadata[metadata_key]`` (default ``"business"``), clearly
  separated from ``document.text`` which keeps the raw chunk;
* the extractor is **configurable through a business schema**
  ``{field: {"type": ..., "description": ..., "required": bool,
  "enum": [...], "pattern": "<regex>"}}``;
* each extraction is **validated** against the schema (jsonschema when
  installed, built-in validation otherwise);
* an optional **relevance score** (0..1) is computed per chunk; chunks
  scoring below ``relevance_threshold`` are filtered out.

Without an LLM, fields that declare a ``pattern`` are extracted with regex
so the component still works in cheap/offline mode.
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any

from kotaemon.base import Document, Param

from .doc_parsers import BaseDocParser

logger = logging.getLogger(__name__)

_TYPE_MAP = {
    "str": str,
    "string": str,
    "int": int,
    "integer": int,
    "float": float,
    "number": (int, float),
    "bool": bool,
    "boolean": bool,
    "list": list,
    "array": list,
    "dict": dict,
    "object": dict,
    "any": object,
}

_DEFAULT_PROMPT = """Tu es un extracteur de métadonnées métier.

Voici le schéma métier à extraire du texte :
{schema_json}

Texte :
\"\"\"
{text}
\"\"\"

Réponds UNIQUEMENT avec un objet JSON valide de la forme :
{{"metadata": {{...champs du schéma...}}, "relevance_score": <float entre 0 et 1>}}
- "metadata" : objet contenant les champs du schéma que tu peux extraire du texte.
  Mets null pour un champ absent du texte.
- "relevance_score" : à quel point ce texte est pertinent pour le domaine métier
  décrit par le schéma (1 = très pertinent, 0 = bruit / hors sujet).
"""


def _coerce(value: Any, type_name: str) -> Any:
    """Best-effort coercion of an extracted value to the declared type."""
    py_type = _TYPE_MAP.get(str(type_name).lower(), object)
    if value is None:
        return None
    if py_type is object:
        return value
    if isinstance(value, py_type) and not (py_type is int and isinstance(value, bool)):
        return value
    try:
        if py_type is bool:
            if isinstance(value, str):
                return value.strip().lower() in ("true", "oui", "yes", "1")
            return bool(value)
        if py_type is str:
            return str(value)
        if py_type is int:
            return int(float(str(value).replace(",", ".")))
        if py_type is float:
            return float(str(value).replace(",", "."))
        if py_type is list:
            return value if isinstance(value, list) else [value]
        if py_type is dict:
            return value if isinstance(value, dict) else {"value": value}
    except (ValueError, TypeError):
        return value
    return value


def validate_against_schema(instance: dict, schema: dict) -> list[str]:
    """Validate an extracted metadata dict against the business schema.

    Uses jsonschema when available and when the schema looks like a JSON
    Schema; otherwise falls back to built-in validation. Returns a list of
    error messages (empty = valid).
    """
    if not schema:
        return []
    # JSON Schema passthrough
    if "properties" in schema or "$schema" in schema:
        try:
            import jsonschema

            validator_cls = jsonschema.validators.validator_for(schema)
            validator_cls.check_schema(schema)
            schema_errors = sorted(
                validator_cls(schema).iter_errors(instance), key=lambda e: e.path
            )
            return [f"{list(e.path)}: {e.message}" for e in schema_errors]
        except ImportError:
            pass
        except Exception as e:  # malformed schema -> fall back below
            logger.debug("jsonschema failed, fallback to built-in: %s", e)

    errors: list[str] = []
    fields = schema.get("fields", schema)
    for name, spec in fields.items():
        if not isinstance(spec, dict):
            continue
        required = spec.get("required", False)
        value = instance.get(name)
        if value is None or value == "":
            if required:
                errors.append(f"{name}: champ requis manquant")
            continue
        type_name = spec.get("type")
        if type_name:
            py_type = _TYPE_MAP.get(str(type_name).lower())
            if py_type is not None and py_type is not object:
                ok = isinstance(value, py_type) and not (
                    py_type is int and isinstance(value, bool)
                )
                if not ok:
                    errors.append(
                        f"{name}: type attendu '{type_name}', reçu "
                        f"'{type(value).__name__}' ({value!r})"
                    )
                    continue
        enum = spec.get("enum")
        if enum and value not in enum:
            errors.append(f"{name}: {value!r} not in enum {enum}")
        pattern = spec.get("pattern")
        if pattern and isinstance(value, str):
            try:
                if not re.search(pattern, value):
                    errors.append(f"{name}: {value!r} ne matche pas {pattern!r}")
            except re.error:
                pass
    return errors


class BusinessMetadataExtractor(BaseDocParser):
    """Extract business metadata from each chunk, validate it, optionally
    score relevance and filter out low-relevance chunks.

    Args:
        llm: kotaemon LLM used for semantic extraction. If None, only fields
            with a ``pattern`` in the schema are extracted (regex mode).
        schema: business schema, e.g.
            ``{"symptom": {"type": "string", "required": True},
               "severity": {"type": "string", "enum": ["low", "high"]}}``
            or a full JSON Schema document.
        metadata_key: key under which extracted metadata is stored in
            ``document.metadata`` (original text stays in ``document.text``).
        relevance_threshold: if set, chunks with relevance_score below this
            value are dropped from the output.
        max_chars: truncate chunk text to this many characters before sending
            it to the LLM (cost control).
        prompt_template: prompt template with {schema_json} and {text}.
    """

    llm: Any = Param(None, help="LLM for semantic extraction (optional)")
    schema: dict = Param(default_factory=dict, help="Business metadata schema")
    metadata_key: str = Param("business", help="metadata key for extracted data")
    relevance_threshold: float | None = Param(
        None, help="Drop chunks scoring below this relevance (0..1)"
    )
    max_chars: int = Param(6000, help="Max characters of chunk text sent to the LLM")
    prompt_template: str = Param(_DEFAULT_PROMPT, help="Extraction prompt template")

    def _extract_with_llm(self, text: str) -> tuple[dict, float | None]:
        if self.llm is None:
            return {}, None
        prompt = self.prompt_template.format(
            schema_json=json.dumps(self.schema, ensure_ascii=False, indent=2),
            text=text,
        )
        raw = self.llm(prompt).text
        return self._parse_llm_json(raw)

    @staticmethod
    def _parse_llm_json(raw: str) -> tuple[dict, float | None]:
        """Parse the LLM answer, tolerating markdown fences and extra text."""
        if not raw:
            return {}, None
        candidate = raw.strip()
        if candidate.startswith("```"):
            candidate = re.sub(r"^```(?:json)?", "", candidate).strip()
            candidate = re.sub(r"```$", "", candidate).strip()
        # extract the outermost JSON object
        start = candidate.find("{")
        end = candidate.rfind("}")
        if start == -1 or end == -1 or end <= start:
            return {}, None
        try:
            parsed = json.loads(candidate[start : end + 1])
        except json.JSONDecodeError:
            return {}, None
        metadata = parsed.get("metadata", {})
        if not isinstance(metadata, dict):
            metadata = {"value": metadata}
        score = parsed.get("relevance_score")
        try:
            score = float(score) if score is not None else None
        except (TypeError, ValueError):
            score = None
        return metadata, score

    def _regex_extract(self, text: str) -> dict:
        fields = self.schema.get("fields", self.schema)
        out: dict = {}
        for name, spec in fields.items():
            if not isinstance(spec, dict):
                continue
            pattern = spec.get("pattern")
            if not pattern:
                continue
            try:
                m = re.search(pattern, text, re.IGNORECASE | re.MULTILINE)
                if m:
                    out[name] = m.group(1) if m.groups() else m.group(0)
                    out[name] = _coerce(out[name].strip(), spec.get("type", "string"))
                else:
                    out[name] = None
            except re.error:
                out[name] = None
        return out

    def run(self, documents: list[Document], **kwargs) -> list[Document]:
        kept: list[Document] = []
        for doc in documents:
            text = (doc.text or "")[: self.max_chars]
            if not text.strip():
                kept.append(doc)
                continue

            if self.llm is not None:
                metadata, score = self._extract_with_llm(text)
            else:
                metadata, score = self._regex_extract(text), None

            # coerce declared types
            fields = self.schema.get("fields", self.schema)
            for name, spec in fields.items():
                if isinstance(spec, dict) and name in metadata:
                    metadata[name] = _coerce(metadata[name], spec.get("type", "any"))

            errors = validate_against_schema(metadata, self.schema)

            # store generated data separately from the original text
            doc.metadata[self.metadata_key] = metadata
            doc.metadata[f"{self.metadata_key}_generated"] = True
            doc.metadata[f"{self.metadata_key}_valid"] = not errors
            if errors:
                doc.metadata[f"{self.metadata_key}_errors"] = errors
            if score is not None:
                doc.metadata["relevance_score"] = score

            if (
                self.relevance_threshold is not None
                and score is not None
                and score < self.relevance_threshold
            ):
                logger.info(
                    "Filtered chunk %s (relevance %.2f < %.2f)",
                    doc.doc_id,
                    score,
                    self.relevance_threshold,
                )
                continue
            kept.append(doc)
        return kept
