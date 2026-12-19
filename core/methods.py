"""Apply a prompting method to the patient side of the instances for one run.

The instances that datasets/generate_instances.py writes are the benchmark's default setting, the direct prompt: scenario,
patient profile and one sentence of patient rules. A method from methods/ changes how the patient model is prompted in a
run and nothing else. The files in instances/ are not touched. The therapist side, the round limit and the texts the judge reads stay as they are, so
the results of different methods can be compared with each other and with the direct prompt.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

from core.config import PROJECT_DIR, safe_id

METHODS_DIR = PROJECT_DIR / "methods"
# Module 4 of the patient text. Its heading and the [General rules] label stay, with the blank line after the label if the text
# has one; the lines under the label are the rules. The [Patient Agenda] that may follow them is part of who the patient is, so
# it stays too.
PATIENT_RULES = re.compile(r"(?ms)^(# 4 Patient rules\n\n\[General rules\]\n\n?).*?(?=^\[Patient Agenda\]$|^# 5 Session$)")
TYPES = ("patient_rules",)
# The patient prompt without a method: the instances as they are. A run names the folders of each prompt's texts and sessions
# after the prompt (inputs/<prompt>/..., sessions/<patient model>/<prompt>/...), so no method may take this name.
DIRECT = "direct"


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def available_methods(directory: str | Path = METHODS_DIR) -> list[str]:
    directory = Path(directory)
    return sorted(file.parent.name for file in directory.glob("*/method.json")) if directory.is_dir() else []


def load_method(name: str, directory: str | Path = METHODS_DIR) -> dict:
    """Read methods/<name>/method.json and the text it names."""
    directory = Path(directory).expanduser().resolve()
    if name == DIRECT:
        raise ValueError(f"{DIRECT} is the patient prompt without a method, so no method in {directory} can have that name.")
    if not safe_id(name) or not (directory / name / "method.json").is_file():
        raise ValueError(f"Unknown method: {name}. Methods in {directory}: {', '.join(available_methods(directory)) or 'none'}.")
    folder = directory / name
    spec = json.loads((folder / "method.json").read_text(encoding="utf-8"))
    required, optional = {"name", "version", "type"}, {"label", "description", "rules_file"}
    if not isinstance(spec, dict) or not required <= spec.keys() <= required | optional:
        raise ValueError(f"Invalid fields in methods/{name}/method.json. Required: {sorted(required)}. Optional: {sorted(optional)}.")
    if spec["name"] != name:
        raise ValueError(f"methods/{name}/method.json must give the folder's name as its name, not {spec['name']!r}.")
    if not isinstance(spec["version"], str) or not spec["version"].strip():
        raise ValueError(f"methods/{name}/method.json requires a version string.")
    if spec["type"] not in TYPES:
        raise ValueError(f"methods/{name}: unknown method type {spec['type']!r}. Types this program can run: {', '.join(TYPES)}.")
    # The record is what the run's metadata keeps about the method. The text itself is saved with the run's inputs.
    record = {"name": name, "version": spec["version"], "type": spec["type"]}
    file = spec.get("rules_file")
    if not isinstance(file, str) or Path(file).name != file or not (folder / file).is_file():
        raise ValueError(f"methods/{name}/method.json must name a rules_file that lies in the method's folder.")
    data = (folder / file).read_bytes()
    rules = data.decode("utf-8").strip()
    if not rules:
        raise ValueError(f"Empty rules text: methods/{name}/{file}")
    if re.search(r"(?m)^#", rules):
        raise ValueError(f"methods/{name}/{file} must not contain a line that starts with '#': it would read as a heading of the patient text.")
    record["rules_sha256"] = _sha256(data)
    return {"record": record, "rules": rules}


def prompt_name(instance: dict) -> str:
    """The patient prompt an instance runs under: the name of the method applied to it, or DIRECT."""
    method = instance.get("method")
    return method["name"] if method else DIRECT


def apply_method(method: dict, instances: list[dict]) -> list[dict]:
    """Return the instances as the method runs them. The loaded instances themselves are left as they are.

    Each returned instance carries the patient text that is sent to the model (patient, patient_sha256), the text of
    the dataset it was made from (patient_before_method, patient_before_method_sha256) and the method's record.
    """
    record = method["record"]
    result = []
    for instance in instances:
        before = instance["patient"]
        # A function as the replacement keeps backslashes in the rules text from being read as escapes.
        after, found = PATIENT_RULES.subn(lambda match: match.group(1) + method["rules"] + "\n\n", before)
        if found != 1:
            raise ValueError(f"{instance['id']}/patient.txt needs one '# 4 Patient rules' module with a [General rules] label, "
                             f"followed by '# 5 Session'. The method {record['name']} replaces the rules under that label.")
        result.append(dict(instance, patient=after, patient_sha256=_sha256(after.encode("utf-8")),
                           patient_before_method=before, patient_before_method_sha256=instance["patient_sha256"],
                           method=record))
    return result
