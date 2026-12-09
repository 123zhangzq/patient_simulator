"""Read the released benchmark dataset using only its manifest and role texts."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

from core.config import safe_id

# The therapist is told where the conversation is cut off, in [Output & ending] of therapist.txt.
# That sentence is the round limit. max_rounds in the manifest only repeats it.
CUT_OFF = re.compile(r"The conversation is cut off after round (\d+)")


def load_instances(path: str | Path, *, allow_edited_prompts: bool = False) -> list[dict]:
    root = Path(path).expanduser().resolve()
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    if not isinstance(manifest, dict) or not isinstance(manifest.get("version"), str) or not manifest["version"].strip():
        raise ValueError("manifest.json requires a dataset version string.")
    entries = manifest.get("instances")
    if not isinstance(entries, list) or not entries:
        raise ValueError("manifest.json requires a nonempty instances list.")
    result = []
    seen = set()
    for entry in entries:
        if not isinstance(entry, dict) or not safe_id(entry.get("id")):
            raise ValueError("Invalid instance ID in manifest.json.")
        instance_id = entry["id"]
        if instance_id.casefold() in seen:
            raise ValueError(f"Duplicate instance ID: {instance_id}")
        seen.add(instance_id.casefold())
        listed = entry.get("max_rounds")
        if (entry.get("mode") not in ("continuation", "new_activity") or not safe_id(entry.get("category"))
                or (listed is not None and (type(listed) is not int or listed < 1))):
            raise ValueError(f"Invalid category, mode or max_rounds for {instance_id}.")
        instance = dict(entry, dataset_version=manifest["version"], modified=False)
        for role in ("therapist", "patient"):
            file = root / instance_id / f"{role}.txt"
            data = file.read_bytes()
            digest = hashlib.sha256(data).hexdigest()
            field = role + "_sha256"
            expected = entry.get(field)
            if not isinstance(expected, str) or len(expected) != 64 or any(c not in "0123456789abcdef" for c in expected):
                raise ValueError(f"Invalid {field} for {instance_id} in manifest.json.")
            if digest != expected:
                if not allow_edited_prompts:
                    raise ValueError(f"{file} differs from the dataset manifest. To run an edited copy, use --allow-edited-prompts.")
                instance["modified"] = True
            prompt = data.decode("utf-8")
            if not prompt.strip():
                raise ValueError(f"Empty prompt: {file}")
            instance[field] = digest
            instance[role] = prompt
        lines = instance["therapist"].splitlines()
        marker = "[Opening utterance]"
        if lines.count(marker) != 1:
            raise ValueError(f"{instance_id}/therapist.txt requires one {marker} section at the end.")
        opening = "\n".join(lines[lines.index(marker) + 1:]).strip()
        if not opening or "\n\n" in opening:
            raise ValueError(f"Expected a final opening paragraph in {instance_id}/therapist.txt.")
        instance["opening"] = opening
        stated = CUT_OFF.findall(instance["therapist"])
        if len(stated) > 1 or (stated and int(stated[0]) < 1):
            raise ValueError(f"{instance_id}/therapist.txt must state one positive round limit.")
        if stated:
            limit = int(stated[0])
            # An edited copy run with --allow-edited-prompts may carry a manifest that is out of date.
            if listed is not None and listed != limit and not instance["modified"]:
                raise ValueError(f"{instance_id}/therapist.txt tells the therapist that the conversation is cut off after round {limit}, "
                                 f"but manifest.json lists max_rounds {listed}. The text decides: set max_rounds to {limit} or leave it out.")
            instance["max_rounds"] = limit
        elif listed is None:
            raise ValueError(f"{instance_id}/therapist.txt states no round limit, so manifest.json needs max_rounds for it.")
        result.append(instance)
    return result
