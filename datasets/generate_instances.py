"""Generate benchmark instances from the dataset: each chosen scenario combined with each chosen patient.

Run from code/ (paths are relative to this file, so any working directory works):

    python datasets/generate_instances.py                                    # all scenarios x all patients
    python datasets/generate_instances.py --n-scenarios 2 --n-patients 5     # the first 2 scenarios x the first 5 patients
    python datasets/generate_instances.py --n-patients 5 --seed 7            # 5 patients drawn at random with seed 7
    python datasets/generate_instances.py --scenarios t01 t17 --patients SYN-0007
    python datasets/generate_instances.py --n-patients 3 --dry-run           # show what would be written

Each instance is a folder <out>/<instance ID>/ with therapist.txt and patient.txt, the two complete texts the runner sends to
the models, and <out>/manifest.json lists exactly the instances of this run with the hashes of their texts. The default
output is code/instances/, which run_dialogue.py reads.

The dataset has three parts, and a scenario and a patient know nothing of each other:
  scenarios/<id>_<category>.json  config (ID, category, mode, round limit, what the scenario requires of the patient) and the
                                  scenario text. It names the patient only through the slots <Mr> <Name> <Full> <he> <He> <him>
                                  <his> <His> <himself>, so it can be combined with any patient.
  patients/<id>.json              one patient: the seven-part profile (keys 1_ to 7_) and a name block that fills the name slots.
                                  Only the seven parts go into the texts; id, stratum, provenance, validation and generation do not.
  prompts/*.txt                   the fixed texts of each side and the two spec templates that lay out the five modules.
Parts 1 to 3 of the profile are shared: both texts carry them word for word. Parts 4 to 7 are the patient's own and only the
patient's text carries them. The scenario info (2.1) is shared; the therapist task (2.2) is the therapist's only.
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
DATASET_VERSION = "3.0"
# Versions of the fixed rules. Raise one whenever prompts/therapist_rules.txt or prompts/patient_rules.txt changes; the manifest
# records each with the hash of its text.
THERAPIST_RULES_VERSION = "3.3"
PATIENT_RULES_VERSION = "1.0"

TEMPLATES = {"therapist": "therapist_spec_template", "patient": "patient_spec_template"}
# The seven parts of a patient profile with their headings. They become sections 3.1 to 3.7 of module 3 in this order, whatever the
# order or numbers of the keys in the patient files. The order follows the patient data, where communication is part 6; the
# instances made before the dataset (instances/old_v2) had the patient's own view as 3.6 and communication as 3.7.
PROFILE_PARTS = {
    "1_basic_info": "Basic information",
    "2_stroke_severity_course": "Stroke and course",
    "3_cognition": "Cognitive profile",
    "4_daily_life_func": "Impact on daily life",
    "5_emotion_associated": "Associated problems",
    "6_communication": "Communication",
    "7_self_perception": "The patient's own view",
}
# Parts 1 to 3 are what the programme team knows and are given to both sides; parts 4 to 7 only to the patient.
SHARED_PARTS = ("1_basic_info", "2_stroke_severity_course", "3_cognition")
assert list(PROFILE_PARTS)[:len(SHARED_PARTS)] == list(SHARED_PARTS), "the shared parts come first, as 3.1 to 3.3"
# A field's label is its key in words, with these abbreviations written as they are in the profiles' own text.
ABBREVIATIONS = {"nihss": "NIHSS", "mrs": "mRS", "vci": "VCI", "moca": "MoCA", "iadls": "IADLs", "rtw": "RTW"}
TITLES = {"Mr": "male", "Mrs": "female", "Ms": "female"}
# What a scenario may require of a patient ("requires" in its config), and how the profile shows it. T48 asks how the patient
# manages at work, so the patient must be working now.
REQUIREMENTS = {
    "works_now": ("4_daily_life_func.rtw_readiness says 'Back at work'",
                  lambda p: p["4_daily_life_func"].get("rtw_readiness", "").startswith("Back at work")),
}
SCENARIO_CONFIG = {"id", "category", "mode", "max_rounds", "requires"}
MODES = ("new_activity", "continuation")
TEMPLATE_SLOT = re.compile(r"\{\{\s*([A-Za-z0-9_.]+)(?:\s+\(([^)]*)\))?\s*\}\}")
VALUE_SLOT = re.compile(r"<[A-Za-z_]+>")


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
    slots = {role: {(m.group(1), m.group(2)) for m in TEMPLATE_SLOT.finditer(prompts[name])} for role, name in TEMPLATES.items()}
    names = {role: {slot for slot, _ in found} for role, found in slots.items()}
    # The design of the two texts, checked on the templates so that an edit cannot break it unnoticed.
    shared = {role: {s for s in found if s.startswith("scenario.scenario_info_shared.")} for role, found in names.items()}
    if not shared["therapist"] or shared["therapist"] != shared["patient"]:
        problems.append("both templates must carry the same scenario.scenario_info_shared slots (2.1 is given to both sides)")
    if any(s.startswith("scenario.therapist_task") for s in names["patient"]):
        problems.append("patient_spec_template.txt must not carry the therapist task")
    if "profile.own" in names["therapist"]:
        problems.append("therapist_spec_template.txt must not carry profile.own (parts 4 to 7 are the patient's own)")
    if "profile.shared" not in names["therapist"] or not {"profile.shared", "profile.own"} <= names["patient"]:
        problems.append("the therapist template needs {{profile.shared}}, the patient template {{profile.shared}} and {{profile.own}}")
    for role, found in slots.items():
        for slot, note in found:
            if note is not None and slot not in ("profile.shared", "profile.own"):
                problems.append(f"{TEMPLATES[role]}.txt: only a profile slot takes a note in brackets, not {slot}")
            elif not (slot in prompts or slot.startswith("scenario.") or slot in ("profile.shared", "profile.own")):
                problems.append(f"{TEMPLATES[role]}.txt: unknown slot {{{{{slot}}}}}")
            elif slot in TEMPLATES.values():
                problems.append(f"{TEMPLATES[role]}.txt: a template cannot be inserted into a template")
    _check(problems)
    return prompts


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
            if not texts or not all(isinstance(t, str) and t.strip() and "\n" not in t for t in texts):
                problems.append(f"{where}: scenario.{leaf} is a nonempty one-line text or a list of them")
        scenarios.append({"file": path.name, "config": config, "scenario": scenario})
    _check(problems)
    if not scenarios:
        raise ValueError(f"No scenarios in {directory}")
    return sorted(scenarios, key=lambda s: s["config"]["id"])


def patient_key(patient_id: str) -> str:
    """The patient's part of an instance ID: SYN-0001 -> syn_0001."""
    return re.sub(r"[^a-z0-9]+", "_", patient_id.lower()).strip("_")


def load_patients(directory: Path) -> list[dict]:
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
        parts = [k for k in data if re.match(r"\d+_", k)]
        if set(parts) != set(PROFILE_PARTS):
            problems.append(f"{where}: the profile parts are {list(PROFILE_PARTS)}, not {parts}"); continue
        if not all(isinstance(data[k], dict) for k in parts):
            problems.append(f"{where}: each profile part is an object"); continue
        sex = data["1_basic_info"].get("sex")
        name = data.get("name")
        if not isinstance(name, dict) or set(name) != {"title", "short", "full"} or not all(
                isinstance(v, str) and v.strip() for v in name.values()):
            problems.append(f"{where}: needs a name block {{\"title\", \"short\", \"full\"}}"); continue
        if TITLES.get(name["title"]) != sex:
            problems.append(f"{where}: title {name['title']!r} does not fit sex {sex!r} (Mr: male; Mrs, Ms: female)")
        for leaf, value in _leaves({k: data[k] for k in parts}):
            if isinstance(value, list):
                if not all(isinstance(v, (str, int, float)) and not isinstance(v, bool) for v in value):
                    problems.append(f"{where}: {leaf} is a list of texts or numbers")
            elif not isinstance(value, (str, int, float, bool)) and value is not None:
                problems.append(f"{where}: {leaf} has a value of type {type(value).__name__}")
            if any(isinstance(v, str) and "\n" in v for v in (value if isinstance(value, list) else [value])):
                problems.append(f"{where}: {leaf} has a line break")
        patients.append(dict(data, _file=path.name))
    _check(problems)
    if not patients:
        raise ValueError(f"No patients in {directory}")
    return sorted(patients, key=lambda p: p["id"])


# ---------------------------------------------------------------------------------------------------------------- rendering

def person_slots(patient: dict) -> dict[str, str]:
    """The values of the slots that name the patient."""
    male = patient["1_basic_info"]["sex"] == "male"
    name = patient["name"]
    return {"<Mr>": name["title"], "<Name>": name["short"], "<Full>": name["full"],
            "<he>": "he" if male else "she", "<He>": "He" if male else "She", "<him>": "him" if male else "her",
            "<his>": "his" if male else "her", "<His>": "His" if male else "Her", "<himself>": "himself" if male else "herself"}


def fill(text: str, values: dict[str, str], where: str) -> str:
    for slot, value in values.items():
        text = text.replace(slot, value)
    left = sorted(set(VALUE_SLOT.findall(text)))
    if left:
        raise ValueError(f"{where}: unknown slot(s) {left}")
    return text


def label(key: str) -> str:
    words = [ABBREVIATIONS.get(word, word) for word in key.split("_")]
    if words[0] not in ABBREVIATIONS.values():
        words[0] = words[0][:1].upper() + words[0][1:]
    return " ".join(words)


def _scalar(value) -> str:
    if isinstance(value, bool):
        return "yes" if value else "no"
    return str(value)


def _field(key: str, value, depth: int = 0) -> list[str]:
    """A field as bullet lines. Nested objects and lists become nested bullets; empty values are left out."""
    pad = "  " * depth
    if isinstance(value, dict):
        inner = [line for k, v in value.items() for line in _field(k, v, depth + 1)]
        return [f"{pad}- {label(key)}:", *inner] if inner else []
    if isinstance(value, list):
        items = [v for v in value if v is not None and v != ""]
        return [f"{pad}- {label(key)}:", *(f"{pad}  - {_scalar(v)}" for v in items)] if items else []
    if value is None or value == "":
        return []
    return [f"{pad}- {label(key)}: {_scalar(value)}"]


def render_profile(patient: dict) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    """The profile as (shared parts, the patient's own parts), each a list of (heading, body) for sections 3.1 to 3.7."""
    shared, own = [], []
    for number, (key, title) in enumerate(PROFILE_PARTS.items(), 1):
        lines = [line for k, v in patient[key].items() for line in _field(k, v)]
        (shared if key in SHARED_PARTS else own).append((f"3.{number} {title}", "\n".join(lines)))
    return shared, own


def _profile_text(parts: list[tuple[str, str]], note: str | None) -> str:
    return "\n\n".join(f"## {heading}{f' ({note})' if note else ''}" + (f"\n{body}" if body else "") for heading, body in parts)


def compose(scenario: dict, values: dict[str, str], shared: list[tuple[str, str]], own: list[tuple[str, str]],
            prompts: dict[str, str]) -> dict[str, str]:
    """The two texts of one instance, {"therapist": ..., "patient": ...}.

    values fills the slots of the prompts and the scenario (the patient's name and pronouns, the round limit). shared and own are
    the rendered profile parts; the profile is inserted as it is and its own text is not searched for slots.
    """
    where = scenario["file"]
    used = set()

    def insert(match: re.Match) -> str:
        slot, note = match.group(1), match.group(2)
        if slot == "profile.shared":
            return _profile_text(shared, note)
        if slot == "profile.own":
            return _profile_text(own, note)
        if slot.startswith("scenario."):
            node = scenario["scenario"]
            for step in slot.split(".")[1:]:
                if not isinstance(node, dict) or step not in node:
                    raise ValueError(f"{where}: the templates ask for {slot}, which the scenario does not have")
                node = node[step]
            if isinstance(node, dict):
                raise ValueError(f"{where}: {slot} is a group of fields; the templates name each field")
            used.add(slot[len("scenario."):])
            text = "\n".join(f"- {item}" for item in node) if isinstance(node, list) else node
            return fill(text, values, f"{where}: {slot}")
        return fill(prompts[slot], values, f"prompts/{slot}.txt")

    texts = {role: TEMPLATE_SLOT.sub(insert, prompts[name]) + "\n" for role, name in TEMPLATES.items()}
    unused = [leaf for leaf, _ in _leaves(scenario["scenario"]) if leaf not in used]
    if unused:
        raise ValueError(f"{where}: no template uses scenario.{unused[0]}, so it would be left out of both texts")
    return texts


def instance_id(scenario: dict, patient: dict) -> str:
    config = scenario["config"]
    return f"{config['id']}_{config['category']}_{patient_key(patient['id'])}"


def build(scenario: dict, patient: dict, prompts: dict[str, str]) -> dict:
    """One instance: its manifest entry and its two texts."""
    shared, own = render_profile(patient)
    values = dict(person_slots(patient), **{"<max_rounds>": str(scenario["config"]["max_rounds"])})
    texts = compose(scenario, values, shared, own, prompts)
    config = scenario["config"]
    entry = {"id": instance_id(scenario, patient), "category": config["category"], "mode": config["mode"],
             "max_rounds": config["max_rounds"], "scenario_id": config["id"], "patient_id": patient["id"],
             "therapist_sha256": hashlib.sha256(texts["therapist"].encode("utf-8")).hexdigest(),
             "patient_sha256": hashlib.sha256(texts["patient"].encode("utf-8")).hexdigest()}
    return {"entry": entry, "texts": texts}


# ---------------------------------------------------------------------------------------------------------------- selection

def _select(items: list[dict], wanted: list[str] | None, count: int | None, seed: int | None, *, kind: str, names) -> list[dict]:
    if wanted:
        index = {}
        for item in items:
            for name in names(item):
                index[name.casefold()] = item
        unknown = [w for w in wanted if w.casefold() not in index]
        if unknown:
            raise ValueError(f"Unknown {kind}: {', '.join(unknown)}")
        items = list({id(index[w.casefold()]): index[w.casefold()] for w in wanted}.values())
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
    parser.add_argument("--seed", type=int, help="Draw --n-scenarios and --n-patients at random with this seed.")
    parser.add_argument("--dataset", type=Path, default=DATASET_DIR, help="Dataset folder (default: this script's folder).")
    parser.add_argument("--out", type=Path, default=PROJECT_DIR / "instances", help="Output folder (default: code/instances).")
    parser.add_argument("--prune", action="store_true",
                        help="Delete instance folders that the previous manifest of this generator listed and this run does not.")
    parser.add_argument("--force", action="store_true", help="Replace a manifest.json that this generator did not write.")
    parser.add_argument("--dry-run", action="store_true", help="Show what would be generated and write nothing.")
    args = parser.parse_args(argv)
    try:
        dataset = args.dataset.expanduser().resolve()
        prompts = load_prompts(dataset / "prompts")
        scenarios = _select(load_scenarios(dataset / "scenarios"), args.scenarios, args.n_scenarios, args.seed, kind="scenarios",
                            names=lambda s: (s["config"]["id"], Path(s["file"]).stem))
        patients = _select(load_patients(dataset / "patients"), args.patients, args.n_patients, args.seed, kind="patients",
                           names=lambda p: (p["id"], patient_key(p["id"]), Path(p["_file"]).stem))
        built, skipped = [], {}
        for scenario in scenarios:
            for patient in patients:
                missing = [r for r in scenario["config"]["requires"] if not REQUIREMENTS[r][1](patient)]
                if missing:
                    skipped.setdefault((scenario["file"], tuple(missing)), []).append(patient["id"])
                    continue
                built.append(build(scenario, patient, prompts))
        built.sort(key=lambda b: b["entry"]["id"])
        print(f"{len(scenarios)} scenario(s) x {len(patients)} patient(s) = {len(scenarios) * len(patients)} pair(s); "
              f"{len(built)} instance(s), {sum(map(len, skipped.values()))} pair(s) skipped.")
        for (file, missing), ids in skipped.items():
            reasons = "; ".join(f"{r} ({REQUIREMENTS[r][0]})" for r in missing)
            print(f"  skipped {file} with {len(ids)} patient(s) that do not meet: {reasons}")
        if not built:
            raise ValueError("No instance to write.")
        out = args.out.expanduser().resolve()
        manifest_path = out / "manifest.json"
        previous = _json(manifest_path) if manifest_path.is_file() else None
        if previous is not None and not isinstance(previous, dict):
            previous = {}
        if previous is not None and previous.get("generated_by") != GENERATOR and not args.force:
            raise ValueError(f"{manifest_path} was not written by {GENERATOR}. Move that dataset elsewhere or use --force.")
        ids = {b["entry"]["id"] for b in built}
        stale = [e["id"] for e in (previous or {}).get("instances", []) if e.get("id") not in ids and safe_id(e.get("id"))]
        if args.dry_run:
            for b in built:
                print(f"  {b['entry']['id']}  ({b['entry']['scenario_id']} x {b['entry']['patient_id']})")
            print(f"Dry run: nothing written to {out}.")
            return 0
        out.mkdir(parents=True, exist_ok=True)
        for b in built:
            folder = out / b["entry"]["id"]
            folder.mkdir(exist_ok=True)
            for role, text in b["texts"].items():
                # Bytes, so that the file hashes to what the manifest lists on every platform.
                (folder / f"{role}.txt").write_bytes(text.encode("utf-8"))
        rules = {side: prompts[f"{side}_rules"] for side in ("therapist", "patient")}
        manifest = {
            "version": DATASET_VERSION,
            "generated_by": GENERATOR,
            "instances": [b["entry"] for b in built],
            "therapist_rules": {"version": THERAPIST_RULES_VERSION, "sha256": hashlib.sha256(rules["therapist"].encode("utf-8")).hexdigest()},
            "patient_rules": {"version": PATIENT_RULES_VERSION, "sha256": hashlib.sha256(rules["patient"].encode("utf-8")).hexdigest()},
            "prompts": {f"{name}.txt": hashlib.sha256(text.encode("utf-8")).hexdigest() for name, text in sorted(prompts.items())},
        }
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
