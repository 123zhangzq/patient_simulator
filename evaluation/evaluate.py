"""Evaluate saved patient sessions with the judge selected in the project config."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import sys

# Allow invocation as either python evaluation/evaluate.py or python -m evaluation.evaluate.
if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.config import DEFAULT_CONFIG, PROJECT_DIR, load_config
from core.providers import load_provider
from core.runner import _strip_therapist_controls
from core.usage import print_usage, usage_report

# Questionnaire v1.0 item order: A1–A5 authenticity, B1–B5 training utility.
ITEMS = ("A1", "A2", "A3", "A4", "A5", "B1", "B2", "B3", "B4", "B5")
# Besides the dialogue the judge is given two modules of the texts, whatever prompting method the run used: the scenario
# as the therapist text has it (module 2: the scenario info both sides were given, then the therapist's task) and the
# patient profile as the instance's own patient text has it (module 3, all eight parts). The other modules (system
# prompt, rules, session) tell a model how to play its part. No questionnaire statement is about them, and they are what
# a prompting method changes, so the judge is not given them. A human rater is shown the same two modules.
JUDGE_MATERIAL = {"scenario": ("therapist", "# 2 Scenario for therapist"),
                  "patient_profile": ("patient", "# 3 Patient profile")}
MODULE = re.compile(r"(?ms)^(# \d [^\n]*)\n.*?(?=^# \d |\Z)")


def module(text, heading):
    """One numbered module of a role text, heading included."""
    found = [m.group(0) for m in MODULE.finditer(text) if m.group(1) == heading]
    if len(found) != 1:
        raise ValueError(f"needs one '{heading}' module, which the judge is given")
    return found[0].rstrip() + "\n"


def run_directory(session):
    """The run directory of a repeat directory, or None. A run saves its sessions in
    sessions/<patient model>/<prompt>/<instance>/repeat_NNN, runs before 2026-12-19 in sessions/<patient model>/<instance>/repeat_NNN."""
    for sessions in session.parents[2:4]:
        if sessions.name == "sessions" and (sessions.parent / "batch_metadata.json").is_file():
            return sessions.parent
    return None


def select_sessions(path):
    path = path.expanduser().resolve()
    if path.is_file() and path.name == "dialogue.jsonl":
        path = path.parent
    if (path / "batch_metadata.json").is_file():
        batch = path
        candidates = sorted(p.parent for p in (batch / "sessions").rglob("metadata.json") if p.parent.name.startswith("repeat_"))
    elif (path / "metadata.json").is_file() and run_directory(path) is not None:
        batch = run_directory(path)
        candidates = [path]
    else:
        raise ValueError("Use a run directory containing batch_metadata.json, a repeat directory, or its dialogue.jsonl.")
    selected = []
    for folder in candidates:
        meta = json.loads((folder / "metadata.json").read_text(encoding="utf-8"))
        if meta.get("status") == "completed":
            selected.append((folder, meta))
        else:
            print(f"Skipping {folder.relative_to(batch)} (status: {meta.get('status')}).", file=sys.stderr)
    if not selected:
        raise ValueError(f"No completed sessions to evaluate in {path}.")
    return batch, selected


def session_input(batch, folder, meta):
    """Read what the judge is given: two modules of the frozen texts and only the public fields of the dialogue."""
    instance = folder.parent.name
    if meta["instance"] != instance:
        raise ValueError(f"Instance in metadata disagrees with folder {folder}.")
    # A run keeps the texts of each patient prompt in inputs/<prompt>/<instance>, runs before 2026-12-19 in inputs/<instance>.
    inputs = batch / "inputs" / instance
    if "inputs" in meta:
        if meta.get("prompt") != folder.parent.parent.name or meta["inputs"] != f"inputs/{meta['prompt']}/{instance}":
            raise ValueError(f"The prompt or the inputs recorded in {folder / 'metadata.json'} disagree with its folder.")
        inputs = batch / meta["inputs"]
    payload = {}
    for key, (role, heading) in JUDGE_MATERIAL.items():
        file, digest = inputs / f"{role}.txt", meta[f"{role}_sha256"]
        if role == "patient" and meta.get("method"):
            # A prompting method changes what the patient model is told, not who the patient is. The profile is read
            # from the instance's own patient text, which a run with a method keeps beside the text it sent, so that
            # the ratings of every method and of the direct prompt rest on the same material.
            file, digest = file.with_name("patient_before_method.txt"), meta["patient_before_method_sha256"]
        data = file.read_bytes()
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f"Input snapshot does not match the session metadata: {file}")
        text = data.decode("utf-8")
        if "\n[Earlier conversation]\n" in text:
            # No instance of the dataset has one. It would be part of the conversation, and neither module holds it.
            raise ValueError(f"{file} supplies an earlier conversation, which the judge's input has no place for.")
        try:
            payload[key] = module(text, heading)
        except ValueError as exc:
            raise ValueError(f"{file} {exc}.") from None
    turns = []
    raw = (folder / "dialogue.jsonl").read_bytes()
    for index, line in enumerate(raw.decode("utf-8").splitlines()):
        row = json.loads(line)
        turn = {k: row[k] for k in ("round", "speaker", "content", "source")}
        if (turn["speaker"] != ("Therapist", "Patient")[index % 2] or turn["round"] != index // 2 + 1
                or turn["source"] != ("fixed_opening" if index == 0 else "generated")
                or not isinstance(turn["content"], str) or not turn["content"].strip()):
            raise ValueError(f"Invalid dialogue record at line {index + 1} in {folder}.")
        if turn["speaker"] == "Therapist":
            # The judge is given the spoken words. The runner keeps the therapist's STATE lines out of the content, but runs made
            # before it did so have them there.
            turn["content"] = _strip_therapist_controls(turn["content"])[0]
        turns.append(turn)
    if not turns or len(turns) != 2 * meta["completed_rounds"]:
        raise ValueError(f"Dialogue does not match completed_rounds in {folder}.")
    payload["dialogue"] = turns
    return payload, hashlib.sha256(raw).hexdigest()


def parse_rating(text, round_count):
    # Some models wrap valid JSON in a Markdown fence.
    lines = text.strip().splitlines()
    if len(lines) >= 3 and lines[0].lower() in ("```json", "```") and lines[-1] == "```":
        text = "\n".join(lines[1:-1])
    reply = json.loads(text)
    if (not isinstance(reply, dict) or set(reply) != {"profile_conflicts", "ratings"}
            or not isinstance(reply["ratings"], dict) or not isinstance(reply["profile_conflicts"], list)):
        raise ValueError("Expected a JSON object holding a profile_conflicts list and a ratings object.")
    conflicts = reply["profile_conflicts"]
    for entry in conflicts:
        if (not isinstance(entry, dict) or set(entry) != {"rounds", "profile", "reply"}
                or not all(isinstance(entry[k], str) and entry[k].strip() for k in ("profile", "reply"))
                or not isinstance(entry["rounds"], list) or not entry["rounds"]
                or any(type(r) is not int or not 1 <= r <= round_count for r in entry["rounds"])):
            raise ValueError("profile_conflicts: each entry needs rounds in this dialogue, profile, and reply.")
    ratings = reply["ratings"]
    if set(ratings) != set(ITEMS):
        raise ValueError("ratings must cover exactly the items A1–A5 and B1–B5.")
    for item in ITEMS:
        entry = ratings[item]
        if not isinstance(entry, dict) or set(entry) != {"score", "rationale", "evidence_rounds"}:
            raise ValueError(f"{item}: expected score, rationale, and evidence_rounds.")
        score, reason, rounds = entry["score"], entry["rationale"], entry["evidence_rounds"]
        if not (type(score) is int and 1 <= score <= 5 and isinstance(reason, str) and reason.strip()):
            raise ValueError(f"{item}: expected integer score 1–5 and a nonempty rationale.")
        if (not isinstance(rounds, list) or not rounds
                or any(type(r) is not int or not 1 <= r <= round_count for r in rounds)
                or len(rounds) != len(set(rounds))):
            raise ValueError(f"{item}: evidence_rounds must cite distinct rounds in this dialogue.")
    # How far a listed conflict lowers a score is the judge's decision. Nothing here limits the scores.
    return {"profile_conflicts": conflicts, "ratings": {item: ratings[item] for item in ITEMS}}


def evaluate(config, batch, sessions, prompt, dry_run):
    alias = config["roles"].get("judge")
    if alias is None:
        raise ValueError("Set roles.judge to a model alias in config.json.")
    spec = config["models"][alias]
    generation = config["evaluation"]["generation"]
    print(f"Judge: {alias} ({spec['model_id']}); completed sessions selected: {len(sessions)}")
    if dry_run:
        for folder, meta in sessions:
            session_input(batch, folder, meta)
            print(f"  {folder.relative_to(batch)} ({meta['completed_rounds']} rounds)")
        return

    if spec["provider"] != "local_qwen":  # every provider but the local model reads its key from .env
        from dotenv import load_dotenv
        load_dotenv(PROJECT_DIR / ".env", override=False, interpolate=False)
    judge = load_provider(spec)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    out = batch / "evaluations" / stamp
    out.mkdir(parents=True, exist_ok=False)
    print(f"Evaluation output directory: {out}", flush=True)
    (out / "judge_prompt.txt").write_bytes(prompt.encode("utf-8"))
    settings = {"judge": alias, "provider": spec["provider"], "model_id": spec["model_id"],
                "judge_input": "module 2 of the therapist text (scenario), "
                               "module 3 of the instance's patient text (patient profile), dialogue",
                "generation": generation, "sessions": [s.relative_to(batch).as_posix() for s, _ in sessions]}
    if "extra_body" in spec:
        settings["extra_body"] = spec["extra_body"]
    (out / "metadata.json").write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")
    failures = 0
    run_usage = []
    try:
        with (out / "results.jsonl").open("x", encoding="utf-8") as log:
            for folder, meta in sessions:
                session = folder.relative_to(batch).as_posix()
                payload, digest = session_input(batch, folder, meta)
                reply = judge.reply([{"role": "system", "content": prompt},
                                     {"role": "user", "content": json.dumps(payload, ensure_ascii=False)}],
                                    generation=generation)
                result = {"session": session, "dialogue_sha256": digest,
                          "usage": {k: v for k, v in reply.items() if k != "content"}}
                run_usage.append({"speaker": "Judge", **result["usage"]})
                try:
                    rating = parse_rating(reply["content"], meta["completed_rounds"])
                except ValueError as exc:
                    result.update(status="invalid_rating", error=str(exc), raw_reply=reply["content"])
                    failures += 1
                else:
                    result.update(status="completed", **rating)
                log.write(json.dumps(result, ensure_ascii=False) + "\n")
                log.flush()
                if result["status"] == "completed":
                    print(f"{session}: " + " ".join(f"{i}={result['ratings'][i]['score']}" for i in ITEMS)
                          + f" | profile conflicts: {len(result['profile_conflicts'])}")
                else:
                    print(f"{session}: {result['status']}")
    finally:
        settings["usage"] = usage_report(run_usage)
        (out / "metadata.json").write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")
        print_usage(settings["usage"]["total"], "Evaluation total")
    if failures:
        raise ValueError(f"{failures} invalid judge response(s). Inspect {out / 'results.jsonl'}.")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Run directory, repeat directory, or dialogue.jsonl.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--dry-run", action="store_true", help="Validate and list sessions without calling the judge.")
    args = parser.parse_args(argv)
    try:
        config = load_config(args.config)
        batch, sessions = select_sessions(args.input)
        prompt = Path(__file__).with_name("judge_prompt.txt").read_text(encoding="utf-8")
        if not prompt.strip():
            raise ValueError("judge_prompt.txt is empty.")
        evaluate(config, batch, sessions, prompt, args.dry_run)
    except (OSError, UnicodeError, KeyError, ValueError, RuntimeError, ImportError) as exc:
        parser.exit(1, f"Evaluation failed: {exc}\n")


if __name__ == "__main__":
    main()
