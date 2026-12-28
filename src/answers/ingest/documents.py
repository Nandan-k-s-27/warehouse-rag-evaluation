"""Read the documents. A document without an owner, roles or dates is an error, not a warning."""

import re
from datetime import date
from pathlib import Path
from typing import Annotated, Self

import yaml
from pydantic import BaseModel, ConfigDict, StringConstraints, model_validator

from answers.domain import Document

Name = Annotated[str, StringConstraints(pattern=r"^[a-z0-9]+(-[a-z0-9]+)*$")]
Role = Annotated[str, StringConstraints(pattern=r"^[a-z][a-z_]*$")]
_DELIMITER = re.compile(r"---[ \t]*")


class DocumentError(Exception):
    """A document cannot be used as it is."""


class _Header(BaseModel):
    model_config = ConfigDict(extra="forbid")

    source_id: Name
    title: Annotated[str, StringConstraints(strip_whitespace=True, min_length=3)]
    owner: Annotated[str, StringConstraints(strip_whitespace=True, min_length=2)]
    allowed_roles: list[Role]
    valid_from: date
    valid_to: date | None = None

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        if not self.allowed_roles:
            raise ValueError("allowed_roles must name at least one role")
        if self.valid_to and self.valid_to <= self.valid_from:
            raise ValueError("valid_to must be after valid_from")
        return self


def parse_document(text: str, name: str) -> Document:
    normalized = text.removeprefix("\ufeff").replace("\r\n", "\n").replace("\r", "\n")
    lines = normalized.split("\n")
    if not _DELIMITER.fullmatch(lines[0]):
        raise DocumentError(f"{name}: the file must start with a header between two lines of ---")
    close = next((i for i in range(1, len(lines)) if _DELIMITER.fullmatch(lines[i])), None)
    if close is None:
        raise DocumentError(f"{name}: the file must start with a header between two lines of ---")
    raw_header = "\n".join(lines[1:close])
    body = "\n".join(lines[close + 1 :])
    try:
        header = _Header.model_validate(yaml.safe_load(raw_header))
    except (yaml.YAMLError, ValueError) as error:
        raise DocumentError(f"{name}: {error}") from error
    if header.source_id != name:
        raise DocumentError(f"{name}: source_id is {header.source_id}, but it must equal the file name")
    if not body.strip():
        raise DocumentError(f"{name}: the document is empty")
    return Document(
        source_id=header.source_id,
        title=header.title,
        owner=header.owner,
        allowed_roles=tuple(dict.fromkeys(header.allowed_roles)),
        valid_from=header.valid_from,
        valid_to=header.valid_to,
        body=body.strip(),
    )


def load_documents(folder: Path) -> list[Document]:
    root = folder.resolve()
    documents: list[Document] = []
    for path in sorted(folder.glob("*.md")):
        resolved = path.resolve()
        if not resolved.is_relative_to(root):
            raise DocumentError(f"{path.name}: symlink points outside {folder}")
        if not resolved.is_file():
            raise DocumentError(f"{path.name}: document path is not a readable file")
        try:
            text = resolved.read_text(encoding="utf-8")
        except UnicodeDecodeError as error:
            raise DocumentError(f"{path.name}: the file is not valid UTF-8") from error
        documents.append(parse_document(text, path.stem))
    if not documents:
        raise DocumentError(f"no documents in {folder}")
    return documents
