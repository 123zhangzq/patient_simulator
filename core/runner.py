"""Run independent single-prompt patient sessions and save their public dialogue."""
from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path

from core.utils import DEFAULT_CLOSE_FOLLOWUPS, check_close_followups, close_decision
from core.providers import load_provider
from core.usage import print_usage, usage_report
from core.config import safe_id
from core.methods import prompt_name

# The tag a therapist text asks for on the line after the spoken words, such as [STATE: stage=2 | open=detail].
STATE_TAG_RE = re.compile(r"\s*\[STATE\b:?([^\]\n]*)\]?", re.IGNORECASE)


def _strip_therapist_controls(content):
    """Split a therapist reply into the spoken words, whether it closes the session ([END_SESSION] as the last line), and what its
    STATE tag says (None without one). A tag is taken out wherever the model put it, so that none is left in the words."""
    states = STATE_TAG_RE.findall(content)
    content = STATE_TAG_RE.sub("", content).strip()
    closing = content.splitlines()[-1:] == ["[END_SESSION]"]
    if closing:
        content = content[: -len("[END_SESSION]")].strip()
    return content, closing, states[-1].strip() if states else None


def _write_json(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def _messages(prompt, history, speaker, number):
    # A labeled transcript works for either participant, including the therapist
    # whose first line was fixed. Only newly spoken turns are appended here.
    request = {"conversation": history, "next_speaker": speaker}
    if speaker == "Therapist":
        # The therapist paces the activity against the cut-off stated in its text, so it is told the round it speaks in.
        # The patient is not: a real patient does not know how many rounds are left.
        request["current_round"] = number
    return [
        {"role": "system", "content": prompt},
        {"role": "user", "content": json.dumps(request, ensure_ascii=False)},
    ]


def _generate(model, prompt, history, speaker, generation, number):
    parameters = dict(generation)
    if "seed" in parameters:
        # Equivalent roles and turns get the same requested seed across model comparisons.
        parameters["seed"] = (parameters["seed"] + 2 * (number - 1) + int(speaker == "Patient")) % 2**32
    reply = model.reply(_messages(prompt, history, speaker, number), generation=parameters)
    content = reply["content"].strip()
    closing, state = False, None
    if speaker == "Therapist":
        content, closing, state = _strip_therapist_controls(content)
    if not content:
        raise ValueError(f"{speaker} returned no spoken text in round {number}.")
    usage = {k: reply[k] for k in ("input_tokens", "output_tokens", "total_tokens",
                                    "cached_input_tokens", "reasoning_tokens", "cost_usd",
                                    "cost_source", "is_byok", "finish_reason",
                                    "model", "revision", "request_id") if k in reply}
    if "seed" in parameters:
        usage["requested_seed"] = parameters["seed"]
    if state:
        usage["therapist_state"] = state
    return content, closing, usage


def _session(folder, instance, therapist, patient, generation, repeat, info, run_usage, *, show_state=False,
             close_followups=DEFAULT_CLOSE_FOLLOWUPS):
    folder.mkdir(parents=True, exist_ok=False)
    # The patient is sent the spoken words only. The therapist is sent the same turns with its own STATE lines left in.
    history, therapist_history = [], []
    session_usage = []
    early_history = instance["therapist"].partition("\n[Earlier conversation]\n")[2].split("\n\n", 1)[0].strip()
    info.update(status="running", repeat=repeat, completed_rounds=0, max_rounds=instance["max_rounds"],
                close_followups=close_followups, generation=generation, therapist_sha256=instance["therapist_sha256"],
                patient_sha256=instance["patient_sha256"], dataset_version=instance["dataset_version"],
                mode=instance["mode"], modified=instance.get("modified", False), method=instance.get("method"))
    if "patient_before_method_sha256" in instance:
        # patient_sha256 is the text sent to the model; this one is the dataset's text the method started from.
        info["patient_before_method_sha256"] = instance["patient_before_method_sha256"]
    meta_path = folder / "metadata.json"
    _write_json(meta_path, info)
    try:
        with (folder / "dialogue.jsonl").open("w", encoding="utf-8") as log, (
            folder / "dialogue.md"
        ).open("w", encoding="utf-8") as readable:
            readable.write(f"# {instance['id']}\n\n")
            if early_history:
                readable.write("## Supplied earlier conversation\n\n")
                readable.write(early_history.replace("\n", "\n\n") + "\n\n")
            readable.write("## New dialogue\n\n")
            # The round of the therapist's first [END_SESSION]. The session may go on after it (close_decision in core/utils.py).
            since = stop_reason = None
            for number in range(1, instance["max_rounds"] + 1):
                closing = False
                for speaker, model in (("Therapist", therapist), ("Patient", patient)):
                    supplied = speaker == "Therapist" and number == 1
                    usage = {}
                    if supplied:
                        content = instance["opening"]
                    else:
                        seen = therapist_history if speaker == "Therapist" else history
                        content, wants_close, usage = _generate(
                            model, instance[speaker.lower()], seen, speaker, generation, number)
                        closing = closing or wants_close
                    turn = {"speaker": speaker, "content": content}
                    history.append(turn)
                    state_line = f"[STATE: {usage['therapist_state']}]" if "therapist_state" in usage else ""
                    therapist_history.append(dict(turn, content=f"{content}\n{state_line}") if state_line else turn)
                    source = "fixed_opening" if supplied else "generated"
                    record = {"round": number, **turn, "source": source, **usage}
                    review = None
                    if speaker == "Therapist" and closing:
                        record["therapist_requested_close"] = True
                    if speaker == "Patient":
                        # Only now is it decided whether the session ends: the reply to [END_SESSION] may still need an answer.
                        stop_reason, review = close_decision(history, closing, number, instance["max_rounds"], close_followups, since)
                        if review is not None:
                            since = review["since"]
                            record["close_review"] = review
                            info.setdefault("close_reviews", []).append({"round": number, **review})
                    log.write(json.dumps(record, ensure_ascii=False) + "\n")
                    log.flush()
                    if not supplied:
                        accounted = {"speaker": speaker, **usage}
                        session_usage.append(accounted)
                        run_usage.append(accounted)
                    label = f"Round {number} · {speaker}" + (" (fixed opening)" if supplied else "")
                    readable.write(f"**{label}**\n\n{content}\n\n")
                    readable.flush()
                    print(f"[Round {number}] {speaker}: {content}", flush=True)
                    if show_state and state_line:
                        print(state_line, flush=True)
                    if review is not None:
                        print(f"[Round {number}] Close review: {review['signal']}, {review['decision']}", flush=True)
                info["completed_rounds"] = number
                if stop_reason is not None:
                    break
            info.update(status="completed", stop_reason=stop_reason)
    except (Exception, KeyboardInterrupt) as exc:
        info["status"] = "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed"
        info["error_type"] = type(exc).__name__
        raise
    finally:
        info["usage"] = usage_report(session_usage)
        _write_json(meta_path, info)


def run(config, instances, *, show_state=False, close_followups=DEFAULT_CLOSE_FOLLOWUPS):
    """Benchmark every selected patient model under every patient prompt against one fixed therapist.

    instances holds each selected instance once per patient prompt: as the dataset has it (the direct prompt) or as a method from
    methods/ runs it (core/methods.py). Every prompt covers the same instances. The run saves the texts of a prompt in
    inputs/<prompt>/<instance>/ and the sessions of a patient model under it in sessions/<patient model>/<prompt>/<instance>/, so that
    the folders say which patient model and which prompt a dialogue comes from. show_state prints the therapist's STATE lines as well.
    close_followups is how many rounds a session may go on after the therapist's [END_SESSION] (close_decision in core/utils.py)."""
    close_followups = check_close_followups(close_followups)
    models, roles, options = config["models"], config["roles"], config["run"]
    prompts = {}  # the instances by patient prompt, in the order given
    for instance in instances:
        prompts.setdefault(prompt_name(instance), []).append(instance)
    ids = [instance["id"] for instance in next(iter(prompts.values()), [])]
    if len(set(ids)) != len(ids):
        raise ValueError("Select each instance only once.")
    for name, group in prompts.items():
        if not safe_id(name):
            raise ValueError(f"The patient prompt {name!r} cannot name a folder.")
        if [instance["id"] for instance in group] != ids:
            raise ValueError(f"Every patient prompt of a run must cover the same instances in the same order; {name} does not.")
        if any(instance.get("method") != group[0].get("method") for instance in group):
            raise ValueError(f"The instances of the patient prompt {name} record different methods.")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    output = Path(options["output_dir"]) / stamp
    output.mkdir(parents=True, exist_ok=False)
    print(f"Experiment output directory: {output}", flush=True)
    # Only record public model settings, never credentials or request headers.
    public_fields = ("provider", "model_id", "revision", "dtype", "max_context_tokens", "extra_body")
    meta = {"status": "running", "roles": roles, "models": {
        alias: {k: models[alias][k] for k in public_fields if k in models[alias]}
        for alias in (roles["therapist"], *roles["patients"])},
        "instances": ids, "repeats": options["repeats"], "generation": options["generation"], "close_followups": close_followups,
        # The prompts name the folders. methods holds the record of each method among them (core/methods.py); direct has none.
        "prompts": list(prompts), "methods": [group[0]["method"] for group in prompts.values() if group[0].get("method")],
        "completed_sessions": 0}
    batch_path = output / "batch_metadata.json"
    run_usage = []
    _write_json(batch_path, meta)
    try:
        for name, group in prompts.items():
            for instance in group:
                directory = output / "inputs" / name / instance["id"]
                directory.mkdir(parents=True)
                for role in ("therapist", "patient"):
                    (directory / f"{role}.txt").write_bytes(instance[role].encode("utf-8"))
                if "patient_before_method" in instance:
                    # patient.txt holds what the patient model was sent. This file holds the instance's own text,
                    # which is what the judge reads whatever the method.
                    (directory / "patient_before_method.txt").write_bytes(instance["patient_before_method"].encode("utf-8"))
        therapist_spec = models[roles["therapist"]]
        therapist = load_provider(therapist_spec)
        for alias in roles["patients"]:
            patient = therapist if models[alias] == therapist_spec else load_provider(models[alias])
            for name, group in prompts.items():
                for instance in group:
                    for repeat in range(1, options["repeats"] + 1):
                        generation = dict(options["generation"])
                        if generation.get("seed") is not None:
                            generation["seed"] = (generation["seed"] + repeat - 1) % 2**32
                        folder = output / "sessions" / alias / name / instance["id"] / f"repeat_{repeat:03d}"
                        print(f"\n{alias} / {name} / {instance['id']} / repeat {repeat}", flush=True)
                        _session(folder, instance, therapist, patient, generation, repeat,
                                 {"instance": instance["id"], "therapist": roles["therapist"], "patient": alias, "prompt": name,
                                  "inputs": f"inputs/{name}/{instance['id']}"},
                                 run_usage, show_state=show_state, close_followups=close_followups)
                        meta["completed_sessions"] += 1
                        _write_json(batch_path, meta)
            del patient
        meta["status"] = "completed"
    except (Exception, KeyboardInterrupt) as exc:
        meta["status"] = "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed"
        meta["error_type"] = type(exc).__name__
        raise
    finally:
        meta["usage"] = usage_report(run_usage)
        _write_json(batch_path, meta)
        for role, usage in meta["usage"]["by_role"].items():
            print_usage(usage, f"Run usage: {role}")
        print_usage(meta["usage"]["total"], "Run total")
    return output
