"""Load and deterministically chunk approved clinic Markdown documents."""

import hashlib
from dataclasses import dataclass
from pathlib import Path

MAX_CHUNK_CHARACTERS = 900
CHUNK_OVERLAP_CHARACTERS = 120


@dataclass(frozen=True)
class KnowledgeChunk:
    """A stable text chunk and its source citation metadata."""

    id: str
    title: str
    section: str
    source: str
    content: str
    handoff_required: bool

    def metadata(self) -> dict[str, str | bool]:
        """Return Chroma-compatible citation and routing metadata."""
        return {
            "title": self.title,
            "section": self.section,
            "source": self.source,
            "handoff_required": self.handoff_required,
        }


def load_knowledge_chunks(
    directory: Path,
    *,
    max_characters: int = MAX_CHUNK_CHARACTERS,
    overlap_characters: int = CHUNK_OVERLAP_CHARACTERS,
) -> list[KnowledgeChunk]:
    """Parse Markdown headings and produce stable, bounded chunks."""
    if max_characters < 1:
        raise ValueError("max_characters must be at least one")
    if not 0 <= overlap_characters < max_characters:
        raise ValueError("overlap_characters must be below max_characters")
    paths = sorted(directory.glob("*.md"))
    if not paths:
        raise RuntimeError(f"No clinic knowledge documents found in {directory}")

    chunks: list[KnowledgeChunk] = []
    for path in paths:
        title, sections, handoff_required = _read_sections(path)
        for section_index, (section, text) in enumerate(sections):
            for chunk_index, content in enumerate(
                _split_text(text, max_characters, overlap_characters)
            ):
                digest = hashlib.sha256(
                    f"{path.name}\0{section}\0{chunk_index}\0{content}".encode()
                ).hexdigest()[:16]
                chunks.append(
                    KnowledgeChunk(
                        id=f"{path.stem}-{section_index}-{chunk_index}-{digest}",
                        title=title,
                        section=section,
                        source=path.name,
                        content=content,
                        handoff_required=handoff_required,
                    )
                )
    if not chunks:
        raise RuntimeError(f"Clinic knowledge documents in {directory} are empty")
    return chunks


def _read_sections(path: Path) -> tuple[str, list[tuple[str, str]], bool]:
    title = ""
    section = "Overview"
    handoff_required = False
    lines: list[str] = []
    sections: list[tuple[str, str]] = []

    def flush() -> None:
        content = "\n".join(lines).strip()
        if content:
            sections.append((section, content))

    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip() == "<!-- handoff_required -->":
            handoff_required = True
        elif line.startswith("# "):
            if not title:
                title = line[2:].strip()
            else:
                lines.append(line)
        elif line.startswith("## "):
            flush()
            section = line[3:].strip()
            lines.clear()
        else:
            lines.append(line)
    flush()
    if not title:
        raise ValueError(f"Knowledge document {path} must have a title")
    return title, sections, handoff_required


def _split_text(text: str, max_characters: int, overlap_characters: int) -> list[str]:
    remaining = text.strip()
    chunks: list[str] = []
    while len(remaining) > max_characters:
        split_at = remaining.rfind(" ", 0, max_characters + 1)
        if split_at <= max_characters // 2:
            split_at = max_characters
        chunk = remaining[:split_at].strip()
        if chunk:
            chunks.append(chunk)
        next_start = max(0, split_at - overlap_characters)
        remaining = remaining[next_start:].strip()
    if remaining:
        chunks.append(remaining)
    return chunks
