"""Deterministic feature-name handling used before any fitted transform."""

from __future__ import annotations

import re
from typing import Optional


FORBIDDEN_CLINICAL_FEATURES = {
    "age",
    "age years",
    "age at sampling",
    "fecal.calprotectin",
    "fecal calprotectin",
    "fcp",
    "fecal calprotectin concentration",
    "diagnosis",
    "group",
    "label",
    "target",
    "participant id",
    "sample id",
    "participant",
    "antibiotic",
    "antibiotics",
    "steroid",
    "steroids",
    "medication",
    "drug",
    "immunosuppressant",
    "mesalamine",
    "sra metagenome name",
    "bmi",
    "sex",
    "gender",
    "crp",
    "smoking",
    "site",
    "site name",
    "country",
    "origin",
    "cohort",
}


def normalize_text(value: object) -> str:
    """Normalize punctuation and whitespace without assigning a biological ID."""
    text = str(value).strip().lower()
    text = text.replace("_", " ")
    text = re.sub(r"\s+", " ", text)
    return text


def canonical_taxon(value: object) -> Optional[str]:
    """Return a conservative species-level binomial label or None for non-species rows."""
    raw = str(value).strip()
    if not raw:
        return None
    if "|" in raw:
        species_parts = [part.strip() for part in raw.split("|") if part.strip().lower().startswith("s__")]
        if len(species_parts) != 1:
            return None
        raw = species_parts[0]
    lower_raw = raw.lower()
    if re.match(r"^[kpcofg]__", lower_raw):
        return None
    text = re.sub(r"^s__", "", lower_raw)
    text = normalize_text(text)
    tokens = text.split()
    if len(tokens) < 2 or "unclassified" in tokens:
        return None
    if not re.match(r"^\[?[a-z]", tokens[0]):
        return None
    if text in {"feature", "species", "metabolite"} or is_forbidden_feature(text):
        return None
    return text


def canonical_metabolite(value: object) -> Optional[str]:
    """Create an exact-name key; chemical crosswalks are intentionally separate."""
    text = normalize_text(value)
    if not text or text in {"feature", "metabolite"}:
        return None
    if is_forbidden_feature(text):
        return None
    return text


def is_forbidden_feature(value: object) -> bool:
    text = normalize_text(value)
    if text in FORBIDDEN_CLINICAL_FEATURES:
        return True
    # Match explicitly named clinical measurement aliases without changing the
    # taxonomic canonicalizer or rejecting arbitrary names containing the term.
    clinical_key = re.sub(r"[.\-_/()\[\]]+", " ", text)
    clinical_key = re.sub(r"\s+", " ", clinical_key).strip()
    return bool(re.fullmatch(
        r"(?:(?:fecal|faecal|stool) )?calprotectin"
        r"(?: (?:concentration|level))?(?: (?:mg kg|ug g|µg g|μg g))?",
        clinical_key,
    ))
