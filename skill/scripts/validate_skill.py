#!/usr/bin/env python3
"""Validate Agent Skill metadata, openai.yaml, local Markdown links, and routing."""

from __future__ import annotations

import argparse
import re
from pathlib import Path

NAME = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")
VERSION = re.compile(r"^[0-9]+\.[0-9]+\.[0-9]+$")
LINK = re.compile(r"\[[^\]]+\]\(([^)]+)\)")
FENCE = re.compile(r"^(```|~~~)")


def _extract_markdown_links(text: str) -> list[str]:
    links: list[str] = []
    in_fence = False
    for line in text.splitlines():
        if FENCE.match(line.strip()):
            in_fence = not in_fence
            continue
        if in_fence:
            continue
        links.extend(LINK.findall(line))
    return links


def validate_skill(skill_dir: Path) -> list[str]:
    errors: list[str] = []
    skill_dir = skill_dir.resolve()
    skill_file = skill_dir / "SKILL.md"
    if not skill_file.is_file():
        return [f"Missing skill entrypoint: {skill_file}"]

    text = skill_file.read_text(encoding="utf-8")
    if not text.startswith("---\n") or "\n---\n" not in text[4:]:
        return ["SKILL.md must begin with a closed YAML frontmatter block."]

    frontmatter = text.split("---\n", 2)[1]
    name_match = re.search(r"^name:\s*([a-z0-9-]+)\s*$", frontmatter, re.MULTILINE)
    description_match = re.search(r"^description:\s*(\S.*)$", frontmatter, re.MULTILINE)
    version_match = re.search(r'^  version:\s*"([^"]+)"\s*$', frontmatter, re.MULTILINE)

    if not name_match or not NAME.fullmatch(name_match.group(1)):
        errors.append("Frontmatter needs a valid lowercase hyphenated name.")
    elif name_match.group(1) != skill_dir.name:
        errors.append(
            f"Frontmatter name '{name_match.group(1)}' must match folder name '{skill_dir.name}'."
        )
    if not description_match:
        errors.append("Frontmatter needs a non-empty description.")
    if not version_match or not VERSION.fullmatch(version_match.group(1)):
        errors.append('metadata.version must use a numeric version such as "0.2.0".')

    md_files = [skill_file]
    refs_dir = skill_dir / "references"
    if refs_dir.is_dir():
        md_files.extend(sorted(refs_dir.rglob("*.md")))

    skill_linked_paths: set[Path] = set()
    for md_file in md_files:
        md_text = md_file.read_text(encoding="utf-8")
        for target in _extract_markdown_links(md_text):
            if "://" in target or target.startswith("#") or target.startswith("mailto:"):
                continue
            rel_path = target.split("#", 1)[0]
            if not rel_path:
                continue
            resolved = (md_file.parent / rel_path).resolve()
            if not resolved.exists():
                errors.append(
                    f"Broken local Markdown link in {md_file.relative_to(skill_dir)}: {target}"
                )
            elif md_file == skill_file:
                skill_linked_paths.add(resolved)

    if refs_dir.is_dir():
        for ref_file in sorted(refs_dir.glob("*.md")):
            if ref_file.resolve() not in skill_linked_paths:
                errors.append(
                    f"Reference file not linked from SKILL.md: {ref_file.relative_to(skill_dir)}"
                )

    ui_file = skill_dir / "agents" / "openai.yaml"
    if not ui_file.is_file():
        errors.append("Missing agents/openai.yaml.")
    else:
        ui_text = ui_file.read_text(encoding="utf-8")
        for key in (
            "display_name",
            "short_description",
            "default_prompt",
            "allow_implicit_invocation",
        ):
            if not re.search(rf"^\s+{key}:", ui_text, re.MULTILINE):
                errors.append(f"agents/openai.yaml is missing {key}.")
        short = re.search(r'^\s+short_description:\s*"([^"]*)"\s*$', ui_text, re.MULTILINE)
        if short and not 25 <= len(short.group(1)) <= 64:
            errors.append(
                f"short_description must contain 25 to 64 characters (got {len(short.group(1))})."
            )

    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("skill_dir", type=Path)
    args = parser.parse_args()
    errors = validate_skill(args.skill_dir)
    if errors:
        for error in errors:
            print(f"ERROR: {error}")
        return 1
    print(f"Skill validation passed: {args.skill_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
