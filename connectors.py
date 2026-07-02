"""Source connectors: pull records from heterogeneous sources.

Each connector knows how to authenticate against and extract records from
one source system. Here we ship two file-backed connectors that stand in
for real integrations (Notion, Postgres, Slack, ...): a markdown folder and
a JSON "database" of CRM accounts. Adding a source means adding a connector,
not rebuilding the pipeline.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).parent


@dataclass
class Record:
    id: str
    title: str
    text: str
    source: str
    version: str


class Connector:
    name = "base"

    def fetch(self) -> list[Record]:  # pragma: no cover - interface
        raise NotImplementedError


class MarkdownFolderConnector(Connector):
    """Reads every .md file in a folder (stand-in for a wiki/Notion sync)."""

    name = "notes"

    def __init__(self, folder: Path | str = ROOT / "sample_data" / "notes"):
        self.folder = Path(folder)

    def fetch(self) -> list[Record]:
        records = []
        for path in sorted(self.folder.glob("*.md")):
            text = path.read_text(encoding="utf-8")
            title = text.splitlines()[0].lstrip("# ").strip() if text else path.stem
            records.append(Record(
                id=path.stem,
                title=title,
                text=text,
                source=self.name,
                version=str(path.stat().st_mtime_ns),
            ))
        return records


class JsonConnector(Connector):
    """Reads rows from a JSON file (stand-in for a database/CRM sync)."""

    name = "crm"

    def __init__(self, path: Path | str = ROOT / "sample_data" / "crm.json"):
        self.path = Path(path)

    def fetch(self) -> list[Record]:
        rows = json.loads(self.path.read_text(encoding="utf-8"))
        records = []
        for row in rows:
            text = (
                f"Account: {row['company']}\n"
                f"Industry: {row['industry']}\n"
                f"Notes: {row['notes']}"
            )
            records.append(Record(
                id=str(row["id"]),
                title=row["company"],
                text=text,
                source=self.name,
                version=str(row.get("updated_at", "1")),
            ))
        return records


def default_connectors() -> list[Connector]:
    return [MarkdownFolderConnector(), JsonConnector()]
