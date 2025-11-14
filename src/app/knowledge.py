"""Domain-specific helpers for extracting challenge data from source documents."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence

from . import config

_SECTION_ALIASES = {
    "core concept": "core_concept",
    "core requirements": "core_requirements",
    "core requirements (common for all roles)": "core_requirements",
    "expectations": "expectations",
    "stretch goals": "stretch_goals",
    "high marks": "high_marks",
}

_STOP_MARKERS = {
    "general deliverables",
    "overview",
}

_BULLET_PREFIXES = "-•*"


@dataclass(frozen=True)
class ChallengeInfo:
    """Structured view over a single challenge entry."""

    number: int
    title: str
    sections: Dict[str, List[str]]
    raw_text: str

    def to_payload(self) -> Dict[str, object]:
        """Return a JSON-serialisable payload for prompting."""
        return {
            "number": self.number,
            "title": self.title,
            "sections": {key: list(value) for key, value in self.sections.items() if value},
            "raw_text": self.raw_text,
        }

    def context_excerpt(self, max_items_per_section: int = 4) -> str:
        """Return a concise textual synopsis for use as a retrieval snippet."""
        parts: List[str] = [f"Challenge {self.number}: {self.title}"]
        for section_name in (
            "core_concept",
            "core_requirements",
            "expectations",
            "high_marks",
            "stretch_goals",
        ):
            values = self.sections.get(section_name)
            if not values:
                continue
            joined = _join_items(values, max_items_per_section)
            human_name = section_name.replace("_", " ").title()
            parts.append(f"{human_name}: {joined}")
        return " | ".join(parts)


def _join_items(items: Sequence[str], limit: int) -> str:
    if not items:
        return ""
    trimmed = [item for item in items if item]
    if len(trimmed) <= limit:
        return "; ".join(trimmed)
    visible = trimmed[:limit]
    remainder = len(trimmed) - limit
    visible.append(f"… (+{remainder} more)")
    return "; ".join(visible)


def _candidate_paths() -> List[Path]:
    candidates: List[Path] = []
    for name in ("challange.md", "challenge.md"):
        candidate = config.DOCUMENTS_DIR / name
        if candidate.exists():
            candidates.append(candidate)
    for path in sorted(config.DOCUMENTS_DIR.glob("**/*.md")):
        lower_name = path.name.lower()
        if "challange" in lower_name or "challenge" in lower_name:
            if path not in candidates:
                candidates.append(path)
    return candidates


@lru_cache(maxsize=1)
def _load_challenge_text() -> str:
    for path in _candidate_paths():
        try:
            return path.read_text(encoding="utf-8")
        except OSError:
            continue
    return ""


def _normalise_line(line: str) -> str:
    return line.strip().rstrip(":").lower()


def _clean_line(line: str) -> str:
    stripped = line.strip().rstrip("\\")
    while stripped and stripped[0] in _BULLET_PREFIXES:
        stripped = stripped[1:].lstrip()
    return stripped


def _parse_sections(lines: List[str]) -> Dict[str, List[str]]:
    sections: Dict[str, List[str]] = {}
    current_key: str | None = None
    for raw_line in lines:
        normalised = _normalise_line(raw_line)
        if not normalised:
            continue
        if normalised in _STOP_MARKERS:
            break
        section_key = _SECTION_ALIASES.get(normalised)
        if section_key:
            current_key = section_key
            sections.setdefault(current_key, [])
            continue
        cleaned = _clean_line(raw_line)
        if not cleaned:
            continue
        target_key = current_key or "details"
        sections.setdefault(target_key, []).append(cleaned)
    return sections


def _iter_challenges() -> List[ChallengeInfo]:
    text = _load_challenge_text()
    if not text:
        return []
    lines = text.splitlines()
    results: List[ChallengeInfo] = []
    idx = 0
    while idx < len(lines):
        line = lines[idx].strip()
        if line.lower().startswith("challenge "):
            parts = line.split(":", 1)
            number_part = parts[0].split()
            try:
                number = int(number_part[1])
            except (IndexError, ValueError):
                idx += 1
                continue
            idx += 1
            title = ""
            while idx < len(lines):
                candidate = lines[idx].strip()
                idx += 1
                if candidate:
                    title = candidate
                    break
            body_lines: List[str] = []
            while idx < len(lines):
                next_line = lines[idx]
                if next_line.strip().lower().startswith("challenge "):
                    break
                normalised = _normalise_line(next_line)
                if normalised in _STOP_MARKERS:
                    break
                body_lines.append(next_line)
                idx += 1
            sections = _parse_sections(body_lines)
            raw_text = "\n".join(body_lines).strip()
            results.append(
                ChallengeInfo(
                    number=number,
                    title=title or f"Challenge {number}",
                    sections=sections,
                    raw_text=raw_text,
                )
            )
        else:
            idx += 1
    return results


@lru_cache(maxsize=1)
def _challenge_index() -> Dict[int, ChallengeInfo]:
    return {info.number: info for info in _iter_challenges()}


def available_challenge_numbers() -> List[int]:
    """Return sorted challenge numbers parsed from the knowledge base."""
    return sorted(_challenge_index().keys())


def get_challenge_info(number: int) -> ChallengeInfo | None:
    """Return metadata for *number* if present."""
    return _challenge_index().get(number)


def get_challenge_infos(numbers: Iterable[int] | None = None) -> List[ChallengeInfo]:
    """Return infos for the requested *numbers*, preserving input order."""
    index = _challenge_index()
    if numbers is None:
        return [index[num] for num in available_challenge_numbers() if num in index]
    ordered: List[ChallengeInfo] = []
    seen: set[int] = set()
    for num in numbers:
        if num in index and num not in seen:
            ordered.append(index[num])
            seen.add(num)
    return ordered


def build_payload(numbers: Iterable[int] | None = None) -> List[Dict[str, object]]:
    """Return JSON payloads for the given *numbers* suitable for prompting."""
    return [info.to_payload() for info in get_challenge_infos(numbers)]


def build_context_snippets(
    numbers: Iterable[int] | None = None,
    *,
    max_items: int = 4,
) -> List[str]:
    """Return formatted synopsis strings for the specified challenges."""
    return [
        info.context_excerpt(max_items_per_section=max_items)
        for info in get_challenge_infos(numbers)
    ]


def _primary_focus(info: ChallengeInfo) -> str:
    """Return a short phrase that captures the main theme of *info*."""

    for key in ("core_concept", "details"):
        values = info.sections.get(key)
        if values:
            return values[0]
    if info.raw_text:
        for line in info.raw_text.splitlines():
            cleaned = line.strip()
            if cleaned:
                return cleaned
    return info.title


def build_comparison_payload(numbers: Iterable[int] | None = None) -> Dict[str, Any] | None:
    """Return structured comparison data for the requested challenges."""

    infos = get_challenge_infos(numbers)
    if len(infos) < 2:
        return None

    focus: Dict[int, Dict[str, object]] = {}
    summary_lines: List[str] = []
    for info in infos:
        highlight = _primary_focus(info)
        summary_lines.append(f"Challenge {info.number} – {info.title}: {highlight}")
        focus[info.number] = {
            "title": info.title,
            "core_concept": info.sections.get("core_concept", []),
            "core_requirements": info.sections.get("core_requirements", []),
            "expectations": info.sections.get("expectations", []),
            "stretch_goals": info.sections.get("stretch_goals", []),
            "highlight": highlight,
        }

    if len(infos) == 2:
        first, second = infos
        comparison_text = (
            f"Challenge {first.number} focuses on {focus[first.number]['highlight']} whereas "
            f"Challenge {second.number} emphasises {focus[second.number]['highlight']}."
        )
    else:
        comparison_text = " | ".join(summary_lines)

    return {
        "summary": summary_lines,
        "comparison": comparison_text,
        "by_challenge": focus,
    }


def build_comparison_snippet(numbers: Iterable[int] | None = None) -> str | None:
    """Return a short, human-readable comparison snippet for *numbers*."""

    payload = build_comparison_payload(numbers)
    if not payload:
        return None

    lines = [payload["comparison"]]
    for summary in payload["summary"]:
        if summary not in lines:
            lines.append(summary)
    return " | ".join(lines)


def build_graph_triplets(numbers: Iterable[int] | None = None) -> List[str]:
    """Return deterministic relationship strings for the requested challenges."""

    triplets: List[str] = []
    for info in get_challenge_infos(numbers):
        subject = f"Challenge {info.number}"
        triplets.append(f"{subject} | title | {info.title}")
        for section, values in sorted(info.sections.items()):
            if not values:
                continue
            relation = section.replace("_", " ")
            for value in values:
                cleaned = value.strip()
                if cleaned:
                    triplets.append(f"{subject} | {relation} | {cleaned}")
    return triplets


def build_graph_summary(numbers: Iterable[int] | None = None) -> str | None:
    """Return a concise knowledge summary for the requested challenges."""

    infos = get_challenge_infos(numbers)
    if not infos:
        return None

    lines: List[str] = []
    for info in infos:
        highlight = _primary_focus(info)
        lines.append(f"Challenge {info.number}: {highlight}")
        requirements = info.sections.get("core_requirements")
        if requirements:
            joined = _join_items(requirements, 5)
            lines.append(f"Core requirements: {joined}")
        expectations = info.sections.get("expectations")
        if expectations:
            lines.append(f"Expectations: {_join_items(expectations, 3)}")
        stretch = info.sections.get("stretch_goals")
        if stretch:
            lines.append(f"Stretch goals: {_join_items(stretch, 3)}")
    return " | ".join(lines)
