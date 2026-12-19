"""Generate benchmark instances from the dataset: each chosen scenario combined with each chosen patient.

Run from code/ (paths are relative to this file, so any working directory works):

    python datasets/generate_instances.py --out instances/all                                  # all scenarios x all patients
    python datasets/generate_instances.py --out instances/some --n-scenarios 2 --n-patients 5  # the first 2 scenarios x the first 5 patients
    python datasets/generate_instances.py --out instances/some --n-patients 5 --seed 7         # 5 patients drawn at random with seed 7
    python datasets/generate_instances.py --out instances/some --scenarios t01 t17 --patients SYN-0007
    python datasets/generate_instances.py --out instances/some --pairs t01=SYN-0007 t17=SYN-0042              # exactly these pairs
    python datasets/generate_instances.py --n-patients 3 --dry-run                             # show what would be written

Finished instances can take the place of the scenarios. Their texts stay as they are, and only the patient (the profile in module 3 and the
[Patient Agenda]) is written anew from the patient files: each instance's own patient, unless --pairs, --patients or --n-patients choose others:

    python datasets/generate_instances.py --from-instances DIR --out instances/other
    python datasets/generate_instances.py --from-instances DIR --out instances/other --pairs t28=SYN-0009   # T28 gets another one
    python datasets/generate_instances.py --from-instances DIR --out instances/t17 --scenarios t17 --patients SYN-0001 SYN-0007

Each instance is a folder <out>/<instance ID>/ with therapist.txt and patient.txt, the two complete texts the runner sends to
the models, and <out>/manifest.json lists exactly the instances of this run with the hashes of their texts. The default
output is code/instances/, which run_dialogue.py reads.

The dataset has three parts, and a scenario and a patient know nothing of each other:
  scenarios/<id>_<category>.json  config (ID, category, mode, round limit, what the scenario requires of the patient) and the
                                  scenario text: scenario_info_shared (2.1), therapist_task (2.2) and opening_utterance. It speaks
                                  of "the participant" and holds nothing about a particular patient, so it can be combined with any.
  patients/<id>.json              one patient: the eight-part profile (keys 1_ to 8_), the agenda (patient_agenda) and a name block that
                                  fills the name slots. id and stratum do not go into the texts.
  prompts/                        the fixed texts of each side, the two spec templates that lay out the five modules line by line, and
                                  therapist_profile_wording.json.
The scenario info (2.1) is given to both sides; the therapist task (2.2) is the therapist's only. Each is printed field by field in
the order of the file, under the headings of SCENARIO_HEADINGS.

The fixed texts (system prompt, rules, output) are those of the finalized texts of 15 December 2026 and are the same in every instance,
but for one value of the scenario that the therapist's text carries: <max_rounds>, config.max_rounds, the round limit, stated twice in
[Output & ending].
The patient's [General rules] are the one sentence of the direct prompt. The patient rules of the finalized texts are the method
sp_guidance (methods/sp_guidance), which run_dialogue.py --method sp_guidance puts in their place.

The profile (module 3) is written for each side by its own template:
  patient    3.1 to 3.8, the texts of the patient's file as they are ({{profile.<field>}}). The agenda follows the rules in module 4.
  therapist  3.1 to 3.3 only, a short clinical record. {{record.<field>}} is a recorded value of parts 1 to 3 in the wording of
             therapist_profile_wording.json. The template cannot name a field of the file itself, so none of its free text and nothing of
             parts 4 to 8 or the agenda can reach the therapist.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import shutil
import sys
from pathlib import Path

DATASET_DIR = Path(__file__).resolve().parent
PROJECT_DIR = DATASET_DIR.parent
sys.path.insert(0, str(PROJECT_DIR))

from core.config import safe_id  # noqa: E402

GENERATOR = "datasets/generate_instances.py"
# Version of the generated dataset, recorded in the manifest and with every run.
DATASET_VERSION = "6.0"
# Versions of the fixed rules. Change one whenever prompts/therapist_rules.txt or prompts/patient_rules.txt changes; the manifest
# records each with the hash of its text. The therapist's rules are the general rules of the finalized texts (v005, 15 December 2026);
# the patient's are the one sentence of the direct prompt.
THERAPIST_RULES_VERSION = "v005"
PATIENT_RULES_VERSION = "1.0"

TEMPLATES = {"therapist": "therapist_spec_template", "patient": "patient_spec_template"}
# The parts of a patient file that the therapist has a record of, as sections 3.1 to 3.3. Parts 4 to 8 and the agenda are the patient's own.
RECORD_PARTS = ("1_basic_info", "2_stroke_severity_course", "3_cognition")
# How the therapist's record words what is recorded: {field: {recorded value: text}}. A recorded value is looked up by what it names, the
# words before its explanation ("Mildly reduced memory: sometimes forgets ..." is "Mildly reduced memory").
WORDING = "therapist_profile_wording.json"
RECORDED_VALUE = re.compile(r"mRS \d|[^:(]+")
# Fields that the templates use through profile_slots(), which puts them into words: <age>, <household>, <time_since_stroke> and so on.
VALUE_FIELDS = {
    "1_basic_info.age": int, "1_basic_info.sex": str, "1_basic_info.ethnicity": str, "1_basic_info.education_years": int,
    "1_basic_info.language": str, "1_basic_info.married": bool, "1_basic_info.living_with_family": bool,
    "1_basic_info.living_with_helper": bool, "1_basic_info.hypertension": bool, "1_basic_info.hyperlipidaemia": bool,
    "1_basic_info.diabetes": bool, "2_stroke_severity_course.time_since_stroke_months": int,
    "2_stroke_severity_course.time_since_stroke_years": float,
}
# Fields that go into neither text: they only steer how the patients are sampled.
NOT_IN_TEXTS = {"2_stroke_severity_course.chronic_subphase", "3_cognition.major_vci_pathway"}
TITLES = {"Mr": "male", "Mrs": "female", "Ms": "female"}
# What a scenario may require of a patient ("requires" in its config), and how the profile shows it. T48 asks how the patient
# manages at work, so the patient must be working now.
REQUIREMENTS = {
    "works_now": ("4_daily_life_func.rtw_readiness says 'Back at work'",
                  lambda p: p["4_daily_life_func"].get("rtw_readiness", "").startswith("Back at work")),
}
SCENARIO_CONFIG = {"id", "category", "mode", "max_rounds", "requires"}
# The heading of each field of scenario_info_shared and therapist_task in the texts.
SCENARIO_HEADINGS = {
    "programme_and_session": "Programme & session", "setting_and_format": "Setting & format", "earlier_material": "Earlier material",
    "activity": "Activity", "target_skill": "Target skill", "objectives": "Objectives",
    "reference_content_and_materials": "Reference content & materials", "suggested_progression": "Suggested progression",
    "when_to_finish": "When to finish",
}
# The scenario text that may have several paragraphs. Every other one is on one line.
PARAGRAPHS = {"therapist_task.target_skill"}
MODES = ("new_activity", "continuation")
TEMPLATE_SLOT = re.compile(r"\{\{\s*([A-Za-z0-9_.]+)\s*\}\}")
VALUE_SLOT = re.compile(r"<[A-Za-z_]+>")
# What --from-instances replaces in a finished text: the profile (both sides) and the agenda at the end of the patient's module 4.
PROFILE_MODULE = re.compile(r"(?ms)^# 3 Patient profile$.*?(?=^# 4 )")
AGENDA = re.compile(r"(?ms)^\[Patient Agenda\]$.*?(?=^# 5 Session$)")
LEFT_OUT = "\0"


# ---------------------------------------------------------------------------------------------------------------- loading

def _json(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError(f"{path}: invalid JSON ({error})") from None


def _check(problems: list[str]) -> None:
    if problems:
        shown = "\n  ".join(problems[:30]) + (f"\n  ... and {len(problems) - 30} more" if len(problems) > 30 else "")
        raise ValueError(f"The dataset has {len(problems)} problem(s):\n  {shown}")


def load_prompts(directory: Path) -> dict[str, str]:
    """Every prompts/<name>.txt by name, without the newlines at its ends."""
    prompts = {path.stem: path.read_text(encoding="utf-8").strip("\n") for path in sorted(directory.glob("*.txt"))}
    problems = [f"prompts/{name}.txt is missing" for name in TEMPLATES.values() if name not in prompts]
    problems += [f"prompts/{name}.txt is empty" for name, text in prompts.items() if not text.strip()]
    _check(problems)
    slots = {role: set(TEMPLATE_SLOT.findall(prompts[name])) for role, name in TEMPLATES.items()}
    # The design of the two texts, checked on the templates so that an edit cannot break it unnoticed.
    shared = {role: {s for s in found if s.startswith("scenario.scenario_info_shared")} for role, found in slots.items()}
    if not shared["therapist"] or shared["therapist"] != shared["patient"]:
        problems.append("both templates must carry the same scenario.scenario_info_shared slots (2.1 is given to both sides)")
    if any(s.startswith("scenario.therapist_task") for s in slots["patient"]):
        problems.append("patient_spec_template.txt must not carry the therapist task")
    for role, name in TEMPLATES.items():
        for slot in sorted(slots[role]):
            root, _, path = slot.partition(".")
            if root == "profile" and role == "therapist":
                problems.append(f"{name}.txt must not carry {{{{{slot}}}}}: the therapist is given {{{{record.<field>}}}} of parts 1 to 3 only")
            elif root == "record" and path.partition(".")[0] not in RECORD_PARTS:
                problems.append(f"{name}.txt must not carry {{{{{slot}}}}}: the therapist has a record of parts 1 to 3 only")
            elif slot in TEMPLATES.values():
                problems.append(f"{name}.txt: a template cannot be inserted into a template")
            elif slot not in prompts and not (path and root in ("scenario", "profile", "record")):
                problems.append(f"{name}.txt: unknown slot {{{{{slot}}}}}")
        if not PROFILE_MODULE.search(prompts[name]):
            problems.append(f"{name}.txt needs '# 3 Patient profile' followed by a module 4")
    if not AGENDA.search(prompts[TEMPLATES["patient"]]):
        problems.append("patient_spec_template.txt needs '[Patient Agenda]' followed by '# 5 Session'")
    _check(problems)
    return prompts


def load_wording(directory: Path, prompts: dict[str, str]) -> dict[str, dict[str, str]]:
    """prompts/therapist_profile_wording.json, with the wording of every field that the templates ask for."""
    wording = _json(directory / WORDING)
    if not isinstance(wording, dict) or not all(
            isinstance(texts, dict) and all(isinstance(text, str) and "\n" not in text for text in texts.values()) for texts in wording.values()):
        raise ValueError(f"prompts/{WORDING} is {{field: {{recorded value: text}}}}, each text on one line")
    asked = {slot.partition(".")[2] for name in TEMPLATES.values() for slot in TEMPLATE_SLOT.findall(prompts[name]) if slot.startswith("record.")}
    _check([f"prompts/{WORDING} has no wording for {path}, which a template asks for" for path in sorted(asked - wording.keys())])
    return wording


def _leaves(node, path=""):
    if isinstance(node, dict):
        for key, value in node.items():
            yield from _leaves(value, f"{path}.{key}" if path else key)
    else:
        yield path, node


def load_scenarios(directory: Path) -> list[dict]:
    scenarios, problems, seen = [], [], set()
    for path in sorted(directory.glob("*.json")):
        where = f"scenarios/{path.name}"
        data = _json(path)
        if not isinstance(data, dict) or set(data) != {"config", "scenario"}:
            problems.append(f"{where}: the file holds exactly 'config' and 'scenario'"); continue
        config, scenario = data["config"], data["scenario"]
        if not isinstance(config, dict) or set(config) != SCENARIO_CONFIG:
            problems.append(f"{where}: config holds exactly {sorted(SCENARIO_CONFIG)}"); continue
        if not (safe_id(config["id"]) and safe_id(config["category"])):
            problems.append(f"{where}: id and category are short IDs of letters, digits, _ and -"); continue
        if path.name != f"{config['id']}_{config['category']}.json":
            problems.append(f"{where}: the file is named <id>_<category>.json, here {config['id']}_{config['category']}.json")
        if config["id"].casefold() in seen:
            problems.append(f"{where}: scenario ID {config['id']} is used twice")
        seen.add(config["id"].casefold())
        if config["mode"] not in MODES:
            problems.append(f"{where}: mode is one of {MODES}")
        if type(config["max_rounds"]) is not int or config["max_rounds"] < 1:
            problems.append(f"{where}: max_rounds is a positive whole number")
        if not isinstance(config["requires"], list) or any(r not in REQUIREMENTS for r in config["requires"]):
            problems.append(f"{where}: requires is a list of {sorted(REQUIREMENTS)}")
        if not isinstance(scenario, dict) or not scenario:
            problems.append(f"{where}: scenario is an object of texts"); continue
        for leaf, value in _leaves(scenario):
            texts = value if isinstance(value, list) else [value]
            if not texts or not all(isinstance(t, str) and t.strip() and ("\n" not in t or leaf in PARAGRAPHS) for t in texts):
                problems.append(f"{where}: scenario.{leaf} is a nonempty one-line text or a list of them")
            if "." in leaf and leaf.rpartition(".")[2] not in SCENARIO_HEADINGS:
                problems.append(f"{where}: scenario.{leaf} has no heading in SCENARIO_HEADINGS")
        scenarios.append({"file": path.name, "config": config, "scenario": scenario})
    _check(problems)
    if not scenarios:
        raise ValueError(f"No scenarios in {directory}")
    return sorted(scenarios, key=lambda s: s["config"]["id"])


def patient_key(patient_id: str) -> str:
    """The patient's part of an instance ID: SYN-0001 -> syn_0001."""
    return re.sub(r"[^a-z0-9]+", "_", patient_id.lower()).strip("_")


def load_patients(directory: Path, prompts: dict[str, str]) -> list[dict]:
    """Every patients/<id>.json. A field that no line of the patient's template uses is a problem, so nothing is left out of the texts unnoticed."""
    asked = {slot.partition(".")[2] for slot in TEMPLATE_SLOT.findall(prompts[TEMPLATES["patient"]]) if slot.startswith("profile.")}
    patients, problems, seen = [], [], {}
    for path in sorted(directory.glob("*.json")):
        where = f"patients/{path.name}"
        data = _json(path)
        if not isinstance(data, dict) or not isinstance(data.get("id"), str) or not safe_id(patient_key(data["id"])):
            problems.append(f"{where}: needs an 'id'"); continue
        key = patient_key(data["id"])
        if key in seen:
            problems.append(f"{where}: patient ID {data['id']} is also used by patients/{seen[key]}")
        seen[key] = path.name
        leaves = dict(_leaves({k: v for k, v in data.items() if re.match(r"\d+_", k) or k == "patient_agenda"}))
        problems += [f"{where}: {leaf} is missing" for leaf in sorted((asked | VALUE_FIELDS.keys()) - leaves.keys())]
        problems += [f"{where}: no line of {TEMPLATES['patient']}.txt uses {leaf}, so it would be left out of the texts"
                     for leaf in leaves if leaf not in asked | VALUE_FIELDS.keys() | NOT_IN_TEXTS]
        for leaf, value in leaves.items():
            kind = VALUE_FIELDS.get(leaf)
            if kind is not None and type(value) is not kind and not (kind is float and type(value) is int):
                problems.append(f"{where}: {leaf} is {value!r}, not a value of type {kind.__name__}")
            elif kind in (None, str):
                texts = value if isinstance(value, list) else [value]
                if not texts or not all(isinstance(v, str) and v.strip() and "\n" not in v for v in texts):
                    problems.append(f"{where}: {leaf} is empty or not a one-line text or a list of them")
        sex = leaves.get("1_basic_info.sex")
        name = data.get("name")
        if not isinstance(name, dict) or set(name) != {"title", "short", "full"} or not all(
                isinstance(v, str) and v.strip() for v in name.values()):
            problems.append(f"{where}: needs a name block {{\"title\", \"short\", \"full\"}}"); continue
        if TITLES.get(name["title"]) != sex:
            problems.append(f"{where}: title {name['title']!r} does not fit sex {sex!r} (Mr: male; Mrs, Ms: female)")
        patients.append(dict(data, _file=path.name))
    _check(problems)
    if not patients:
        raise ValueError(f"No patients in {directory}")
    return sorted(patients, key=lambda p: p["id"])


def load_finished(directory: Path, prompts: dict[str, str], requires: dict[str, list[str]]) -> list[dict]:
    """The instances of a folder in the place of scenarios: their texts with the profile and the agenda of the spec templates.

    Everything else in the texts stays as it is, byte for byte. requires is what each scenario of the dataset requires of the patient.
    """
    from core.instances import load_instances

    finished, problems = [], []
    for instance in load_instances(directory):
        if not safe_id(instance.get("scenario_id")) or not isinstance(instance.get("patient_id"), str):
            problems.append(f"{instance['id']}: its manifest entry needs scenario_id and patient_id"); continue
        templates = {}
        for role, name in TEMPLATES.items():
            module = PROFILE_MODULE.search(prompts[name]).group(0)
            templates[role], found = PROFILE_MODULE.subn(lambda _: module, instance[role])
            if found != 1:
                problems.append(f"{instance['id']}/{role}.txt needs one '# 3 Patient profile' followed by a module 4")
        agenda = AGENDA.search(prompts[TEMPLATES["patient"]]).group(0)
        place = AGENDA if AGENDA.search(templates["patient"]) else re.compile(r"(?m)^(?=# 5 Session$)")
        templates["patient"], found = place.subn(lambda _: agenda, templates["patient"])
        if found != 1:
            problems.append(f"{instance['id']}/patient.txt needs one '# 5 Session' and at most one '[Patient Agenda]' before it")
        # Whether the rest of the texts names the patient, who can then not be replaced by another one. Unknown without an Identity line.
        identity = re.search(r"(?m)^- Identity: (Mr|Mrs|Ms) (.+)$", instance["patient"])
        names = identity and rf"\b{identity.group(1)} (?:{'|'.join(map(re.escape, identity.group(2).split()))})\b"
        scenario_id = instance["scenario_id"]
        finished.append({"file": instance["id"], "scenario": {}, "templates": templates, "patient_id": instance["patient_id"],
                         "names_patient": not names or any(re.search(names, text) for text in templates.values()),
                         "config": {"id": scenario_id, "category": instance["category"], "mode": instance["mode"],
                                    "max_rounds": instance["max_rounds"], "requires": requires.get(scenario_id, [])}})
    _check(problems)
    return finished


# ---------------------------------------------------------------------------------------------------------------- rendering

def person_slots(patient: dict) -> dict[str, str]:
    """The values of the slots that name the patient."""
    male = patient["1_basic_info"]["sex"] == "male"
    name = patient["name"]
    return {"<Mr>": name["title"], "<Name>": name["short"], "<Full>": name["full"],
            "<he>": "he" if male else "she", "<He>": "He" if male else "She", "<him>": "him" if male else "her",
            "<his>": "his" if male else "her", "<His>": "His" if male else "Her", "<himself>": "himself" if male else "herself"}


def _number(count: int, unit: str) -> str:
    return f"{count} {unit}" if count == 1 else f"{count} {unit}s"


def _time_since(months: int, years: float) -> str:
    """The time since the stroke as people say it: months in the first year, then rounded years."""
    if months < 12:
        return f"{_number(months, 'month')} ago"
    if years < 2:
        rounded = max(round(years * 2) / 2, 1)
        return "about a year ago" if rounded == 1 else f"about {rounded:g} years ago"
    return f"about {round(years)} years ago"


def profile_slots(patient: dict) -> dict[str, str]:
    """The slots of module 3 whose values are put into words here. All of them come from parts 1 to 3, so either side may be given them."""
    basic, stroke, cognition = (patient[part] for part in RECORD_PARTS)
    months = stroke["time_since_stroke_months"]
    household = {(True, True): "lives with family and a live-in domestic helper",
                 (True, False): "lives with family, no live-in domestic helper",
                 (False, True): "lives with a live-in domestic helper, not with family",
                 (False, False): "lives alone"}[basic["living_with_family"], basic["living_with_helper"]]
    # Each condition as the patient's text and as the therapist's text names it.
    conditions = [names for key, names in {
        "hypertension": ("high blood pressure (hypertension)", "high blood pressure"),
        "hyperlipidaemia": ("high blood cholesterol or lipids (hyperlipidaemia)", "high cholesterol"),
        "diabetes": ("diabetes", "diabetes")}.items() if basic[key]]
    if conditions:
        *first, last = [short for _, short in conditions]
        other_health = "; ".join(full for full, _ in conditions)
        other_health_short = f"{', '.join(first)} and {last}" if first else last
    else:
        other_health = "no hypertension, hyperlipidaemia or diabetes recorded"
        other_health_short = "no high blood pressure, high cholesterol or diabetes recorded"
    scores = {slot: re.match(pattern, text) for slot, pattern, text in (
        ("<nihss>", r"NIHSS (\d+) ", stroke["nihss_score"]), ("<moca>", r"MoCA (\d+)/30 ", cognition["moca_total"]))}
    if not all(scores.values()):
        raise ValueError(f"{patient['id']}: nihss_score starts with 'NIHSS <n> ' and moca_total with 'MoCA <n>/30 '")
    return {
        "<age>": str(basic["age"]), "<sex>": basic["sex"], "<Ethnicity>": basic["ethnicity"].replace("_", " ").capitalize(),
        "<education>": _number(basic["education_years"], "year"), "<language>": basic["language"],
        "<household>": f"{'Married' if basic['married'] else 'Not married'}; {household}",
        "<time_since_stroke>": _time_since(months, stroke["time_since_stroke_years"]), "<months_since_stroke>": _number(months, "month"),
        "<admission>": "the most recent acute stroke admission" if stroke["recurrence"].startswith("Recurrent") else "acute stroke admission",
        "<other_health>": other_health[0].upper() + other_health[1:],
        "<other_health_short>": other_health_short[0].upper() + other_health_short[1:],
        **{slot: found.group(1) for slot, found in scores.items()},
    }


def fill(text: str, values: dict[str, str], where: str) -> str:
    for slot, value in values.items():
        text = text.replace(slot, value)
    left = sorted(set(VALUE_SLOT.findall(text)))
    if left:
        raise ValueError(f"{where}: unknown slot(s) {left}")
    return text


def _at(node, path: str, where: str):
    """The text or list of texts at a dotted path of a scenario or a patient."""
    for step in path.split("."):
        if not isinstance(node, dict) or step not in node:
            raise ValueError(f"{where}: the templates ask for {path}, which is not there")
        node = node[step]
    if isinstance(node, dict):
        raise ValueError(f"{where}: {path} is a group of fields; the templates name each field")
    return node


def _text(value, alone: bool) -> str:
    """A text as it is. A list becomes bullets on a line of its own, and one sentence with semicolons within a line."""
    if not isinstance(value, list):
        return str(value)
    return "\n".join(f"- {item}" for item in value) if alone else "; ".join(item.rstrip(".") for item in value) + "."


def _section(group: dict, where: str) -> str:
    """A part of the scenario: each field under its heading, with an empty line between two fields."""
    return "\n\n".join(f"[{SCENARIO_HEADINGS[field]}]\n{_text(_at(group, field, where), alone=True)}" for field in group)


def recorded(patient: dict, path: str, wording: dict[str, dict[str, str]], person: dict[str, str]) -> str:
    """A recorded value in the therapist's wording. Several values, such as the physical signs, follow one another."""
    value = _at(patient, path, patient["id"])
    texts = []
    for item in value if isinstance(value, list) else [value]:
        named = RECORDED_VALUE.match(item)
        named = named.group(0).strip().rstrip(".") if named else item
        if named not in wording[path]:
            raise ValueError(f"{patient['id']}: prompts/{WORDING} has no wording for {path} {named!r}")
        texts.append(fill(wording[path][named], person, f"prompts/{WORDING}: {path}"))
    return " ".join(texts)


def compose(scenario: dict, patient: dict, prompts: dict[str, str], wording: dict[str, dict[str, str]]) -> dict[str, str]:
    """The two texts of one instance, {"therapist": ..., "patient": ...}.

    The fixed texts and the scenario take the slots that name the patient and the round limit; the template's own lines also those of
    profile_slots(). The texts of the patient's file are inserted as they are and are not searched for slots.
    """
    where, config = scenario["file"], scenario["config"]
    person = dict(person_slots(patient), **{"<max_rounds>": str(config["max_rounds"])})
    used = set()

    def insert(match: re.Match) -> str:
        slot, text = match.group(1), match.string
        root, _, path = slot.partition(".")
        alone = text[:match.start()].endswith("\n") and text[match.end():match.end() + 1] in ("", "\n")
        if root == "profile":
            value = _at(patient, path, patient["id"])
            return LEFT_OUT if value == "none" else _text(value, alone)  # no strategic lesion site: the line is left out
        if root == "record":
            return recorded(patient, path, wording, person)
        if root == "scenario":
            part = scenario["scenario"].get(path)
            if isinstance(part, dict):
                used.update(f"{path}.{leaf}" for leaf, _ in _leaves(part))
                return fill(_section(part, where), person, f"{where}: {slot}")
            used.add(path)
            return fill(_text(_at(scenario["scenario"], path, where), alone), person, f"{where}: {slot}")
        return fill(prompts[slot], person, f"prompts/{slot}.txt")

    templates = scenario.get("templates") or {role: prompts[name] + "\n" for role, name in TEMPLATES.items()}
    lines = dict(person, **profile_slots(patient))
    texts = {role: re.sub(rf"(?m)^.*{LEFT_OUT}.*\n", "", TEMPLATE_SLOT.sub(insert, fill(template, lines, f"{where}: {role} template")))
             for role, template in templates.items()}
    unused = [leaf for leaf, _ in _leaves(scenario["scenario"]) if leaf not in used]
    if unused:
        raise ValueError(f"{where}: no template uses scenario.{unused[0]}, so it would be left out of both texts")
    return texts


def instance_id(scenario: dict, patient: dict) -> str:
    config = scenario["config"]
    return f"{config['id']}_{config['category']}_{patient_key(patient['id'])}"


def build(scenario: dict, patient: dict, prompts: dict[str, str], wording: dict[str, dict[str, str]]) -> dict:
    """One instance: its manifest entry and its two texts."""
    if scenario.get("names_patient") and scenario["patient_id"] != patient["id"]:
        raise ValueError(f"{scenario['file']} names its patient {scenario['patient_id']} outside the profile, "
                         f"so its texts cannot be given to {patient['id']}.")
    texts = compose(scenario, patient, prompts, wording)
    config = scenario["config"]
    entry = {"id": instance_id(scenario, patient), "category": config["category"], "mode": config["mode"],
             "max_rounds": config["max_rounds"], "scenario_id": config["id"], "patient_id": patient["id"],
             **({"from_instance": scenario["file"]} if "templates" in scenario else {}),
             "therapist_sha256": hashlib.sha256(texts["therapist"].encode("utf-8")).hexdigest(),
             "patient_sha256": hashlib.sha256(texts["patient"].encode("utf-8")).hexdigest()}
    return {"entry": entry, "texts": texts}


# ---------------------------------------------------------------------------------------------------------------- selection

def _select(items: list[dict], wanted: list[str] | None, count: int | None, seed: int | None, *, kind: str, names) -> list[dict]:
    if wanted:
        index = {}
        for item in items:
            for name in names(item):
                index.setdefault(name.casefold(), []).append(item)
        unknown = [w for w in wanted if w.casefold() not in index]
        if unknown:
            raise ValueError(f"Unknown {kind}: {', '.join(unknown)}")
        items = list({id(item): item for w in wanted for item in index[w.casefold()]}.values())
    if count is not None:
        if count < 1 or count > len(items):
            raise ValueError(f"--n-{kind} must be between 1 and {len(items)}")
        items = random.Random(f"{seed}:{kind}").sample(items, count) if seed is not None else items[:count]
    return items


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--n-scenarios", type=int, metavar="N", help="Use N scenarios: the first N by ID, or N at random with --seed.")
    parser.add_argument("--n-patients", type=int, metavar="M", help="Use M patients: the first M by ID, or M at random with --seed.")
    parser.add_argument("--scenarios", nargs="+", metavar="ID", help="Use these scenarios (t01 or t01_name_recall).")
    parser.add_argument("--patients", nargs="+", metavar="ID", help="Use these patients (SYN-0001 or syn_0001).")
    parser.add_argument("--pairs", nargs="+", metavar="ID=ID",
                        help="Generate exactly these pairs of a scenario and a patient (t28=SYN-0009). With --from-instances the "
                             "instances that are not named keep their own patient.")
    parser.add_argument("--seed", type=int, help="Draw --n-scenarios and --n-patients at random with this seed.")
    parser.add_argument("--from-instances", type=Path, metavar="DIR",
                        help="Use the finished instances of this folder in the place of the scenarios and write only their patient anew. "
                             "Each keeps its own patient unless --pairs, --patients or --n-patients choose others.")
    parser.add_argument("--dataset", type=Path, default=DATASET_DIR, help="Dataset folder (default: this script's folder).")
    parser.add_argument("--out", type=Path, default=PROJECT_DIR / "instances", help="Output folder (default: code/instances).")
    parser.add_argument("--prune", action="store_true",
                        help="Delete instance folders that the previous manifest of this generator listed and this run does not.")
    parser.add_argument("--force", action="store_true", help="Replace a manifest.json that this generator did not write.")
    parser.add_argument("--dry-run", action="store_true", help="Show what would be generated and write nothing.")
    args = parser.parse_args(argv)
    try:
        dataset = args.dataset.expanduser().resolve()
        out = args.out.expanduser().resolve()
        prompts = load_prompts(dataset / "prompts")
        wording = load_wording(dataset / "prompts", prompts)
        scenarios = load_scenarios(dataset / "scenarios")
        patients = load_patients(dataset / "patients", prompts)
        source = args.from_instances.expanduser().resolve() if args.from_instances else None
        if source:
            if source == out and not args.dry_run:
                raise ValueError("The finished instances are kept as they are: give --out another folder than --from-instances.")
            scenarios = load_finished(source, prompts, {s["config"]["id"]: s["config"]["requires"] for s in scenarios})
        by_scenario = {"kind": "scenarios", "names": lambda s: {
            s["config"]["id"], f"{s['config']['id']}_{s['config']['category']}", Path(s["file"]).stem}}
        by_patient = {"kind": "patients", "names": lambda p: {p["id"], patient_key(p["id"]), Path(p["_file"]).stem}}
        scenarios = _select(scenarios, args.scenarios, args.n_scenarios, args.seed, **by_scenario)
        chosen_patients = args.patients or args.n_patients is not None
        patients = _select(patients, args.patients, args.n_patients, args.seed, **by_patient)
        own_patients = source and not chosen_patients
        # The patients of each scenario, by its file: every chosen patient, or those that --pairs or the finished instance names.
        patients_of = {s["file"]: [p for p in patients if p["id"] == s["patient_id"]] if own_patients else patients for s in scenarios}
        if args.pairs:
            if chosen_patients or any("=" not in pair for pair in args.pairs):
                raise ValueError("--pairs takes <scenario>=<patient>, e.g. t28=SYN-0009, and goes without --patients and --n-patients.")
            named = {}
            for scenario, patient in (pair.split("=", 1) for pair in args.pairs):
                for s in _select(scenarios, [scenario], None, None, **by_scenario):
                    named.setdefault(s["file"], {}).update({p["id"]: p for p in _select(patients, [patient], None, None, **by_patient)})
            patients_of = {**(patients_of if source else {}), **{file: list(chosen.values()) for file, chosen in named.items()}}
            scenarios = [s for s in scenarios if s["file"] in patients_of]
        built, skipped = [], {}
        for scenario in scenarios:
            for patient in patients_of[scenario["file"]]:
                missing = [r for r in scenario["config"]["requires"] if not REQUIREMENTS[r][1](patient)]
                if missing:
                    skipped.setdefault((scenario["file"], tuple(missing)), []).append(patient["id"])
                    continue
                built.append(build(scenario, patient, prompts, wording))
        built.sort(key=lambda b: b["entry"]["id"])
        pairs = (f"{len(scenarios)} finished instance(s), each with its own patient{' or the one of --pairs' if args.pairs else ''}" if own_patients
                 else f"{len(args.pairs)} pair(s)" if args.pairs
                 else f"{len(scenarios)} scenario(s) x {len(patients)} patient(s) = {len(scenarios) * len(patients)} pair(s)")
        print(f"{pairs}; {len(built)} instance(s), {sum(map(len, skipped.values()))} pair(s) skipped.")
        for (file, missing), ids in skipped.items():
            reasons = "; ".join(f"{r} ({REQUIREMENTS[r][0]})" for r in missing)
            print(f"  skipped {file} with {len(ids)} patient(s) that do not meet: {reasons}")
        for scenario in scenarios:
            if not patients_of[scenario["file"]]:
                print(f"  left out {scenario['file']}: its patient {scenario['patient_id']} is not in the dataset. "
                      f"--pairs {scenario['config']['id']}=<patient ID> gives it another one.")
        if not built:
            raise ValueError("No instance to write.")
        ids = [b["entry"]["id"] for b in built]
        if len(set(ids)) < len(ids):
            raise ValueError(f"Two instances would be called {next(i for i in ids if ids.count(i) > 1)}. Choose one of them with --scenarios.")
        if args.dry_run:
            for b in built:
                print(f"  {b['entry']['id']}  ({b['entry']['scenario_id']} x {b['entry']['patient_id']})")
            print(f"Dry run: nothing written to {out}.")
            return 0
        manifest_path = out / "manifest.json"
        previous = _json(manifest_path) if manifest_path.is_file() else None
        if previous is not None and not isinstance(previous, dict):
            previous = {}
        if previous is not None and previous.get("generated_by") != GENERATOR and not args.force:
            raise ValueError(f"{manifest_path} was not written by {GENERATOR}. Give --out another folder, or use --force to replace it.")
        stale = [e["id"] for e in (previous or {}).get("instances", []) if e.get("id") not in ids and safe_id(e.get("id"))]
        out.mkdir(parents=True, exist_ok=True)
        for b in built:
            folder = out / b["entry"]["id"]
            folder.mkdir(exist_ok=True)
            for role, text in b["texts"].items():
                # Bytes, so that the file hashes to what the manifest lists on every platform.
                (folder / f"{role}.txt").write_bytes(text.encode("utf-8"))
        sha256 = lambda text: hashlib.sha256(text.encode("utf-8")).hexdigest()  # noqa: E731
        used = {slot for s in scenarios for text in (s.get("templates") or {r: prompts[n] for r, n in TEMPLATES.items()}).values()
                for slot in TEMPLATE_SLOT.findall(text) if slot in prompts} | set(TEMPLATES.values())
        manifest = {"version": DATASET_VERSION, "generated_by": GENERATOR, "instances": [b["entry"] for b in built]}
        if source:
            # Everything but the patient comes from these instances, the rules too.
            manifest["version"] += f"+{_json(source / 'manifest.json')['version']}"
        else:
            for side, version in (("therapist", THERAPIST_RULES_VERSION), ("patient", PATIENT_RULES_VERSION)):
                manifest[f"{side}_rules"] = {"version": version, "sha256": sha256(prompts[f"{side}_rules"])}
        manifest["prompts"] = {f"{name}.txt": sha256(prompts[name]) for name in sorted(used)}
        manifest["prompts"][WORDING] = sha256((dataset / "prompts" / WORDING).read_text(encoding="utf-8").strip("\n"))
        manifest_path.write_bytes((json.dumps(manifest, indent=2, ensure_ascii=False) + "\n").encode("utf-8"))
        if stale and args.prune:
            removed = 0
            for name in stale:
                folder = out / name
                if folder.is_dir() and {p.name for p in folder.iterdir()} <= {"therapist.txt", "patient.txt"}:
                    shutil.rmtree(folder)
                    removed += 1
            print(f"Removed {removed} folder(s) of instances that the previous manifest listed.")
        elif stale:
            print(f"Note: {len(stale)} folder(s) from the previous manifest are no longer listed (e.g. {stale[0]}). "
                  f"The runner ignores them; --prune deletes them.")
        # The runner's own loader reads the result back: hashes, opening utterance and round limit.
        from core.instances import load_instances
        loaded = load_instances(out)
        print(f"Wrote {len(loaded)} instance(s) and manifest.json to {out}.")
        return 0
    except (OSError, ValueError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
