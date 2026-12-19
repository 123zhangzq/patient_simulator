"""Run a standardized patient session with one prompt per role."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from core.utils import DEFAULT_CLOSE_FOLLOWUPS, MAX_CLOSE_FOLLOWUPS
from core.config import DEFAULT_CONFIG, PROJECT_DIR, load_config, validate_roles
from core.instances import load_instances
from core.methods import DIRECT, apply_method, load_method, prompt_name


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--instances-dir", type=Path, default=PROJECT_DIR / "instances")
    parser.add_argument("--instance", action="append", metavar="ID", help="Run this instance; repeat to select multiple.")
    parser.add_argument("--therapist", metavar="MODEL", help="Therapist model alias from config.json.")
    parser.add_argument("--patient", action="append", metavar="MODEL", help="Patient model alias; repeat to compare multiple.")
    parser.add_argument("--method", action="append", metavar="NAME",
                        help=f"Patient prompt: {DIRECT} (the instances as they are) or a prompting method from methods/. Repeat to "
                             "run several prompts in one run; each has its own folder in the run's inputs/ and, under each patient "
                             f"model, in sessions/. Default: {DIRECT} only.")
    parser.add_argument("--rounds", type=int, help="Override the maximum new rounds for this run.")
    parser.add_argument("--close-followups", type=int, default=DEFAULT_CLOSE_FOLLOWUPS, metavar="N",
                        help="After the therapist's [END_SESSION], go on for up to N more rounds while the patient's reply still "
                             f"needs an answer (0 to {MAX_CLOSE_FOLLOWUPS}, default {DEFAULT_CLOSE_FOLLOWUPS}). They count toward the round "
                             "limit. 0 ends the session after the patient's reply to [END_SESSION].")
    parser.add_argument("--seed", type=int, help="Override the sampling seed.")
    parser.add_argument("--allow-edited-prompts", action="store_true", help="Run locally modified prompt text and record its actual hash.")
    parser.add_argument("--show-state", action="store_true", help="Also print the therapist's [STATE: ...] lines on the terminal. "
                        "They are never sent to the patient or the judge, with or without this option.")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--list-instances", action="store_true", help="List instances without loading a model.")
    modes.add_argument("--dry-run", action="store_true", help="Show selected models, instances and prompts without calling a model.")
    args = parser.parse_args(argv)
    if not 0 <= args.close_followups <= MAX_CLOSE_FOLLOWUPS:
        parser.error(f"--close-followups must be from 0 to {MAX_CLOSE_FOLLOWUPS}.")
    prompts = args.method or [DIRECT]
    if len(set(prompts)) != len(prompts):
        parser.error("Select each patient prompt only once.")
    try:
        config = load_config(args.config)
        roles = config["roles"]
        if args.therapist is not None:
            roles["therapist"] = args.therapist
        if args.patient is not None:
            roles["patients"] = args.patient
        validate_roles(roles, config["models"])
        if args.seed is not None:
            if not 0 <= args.seed < 2**32:
                parser.error("--seed must be an integer from 0 to 2**32 - 1.")
            config["run"]["generation"]["seed"] = args.seed
        instances = load_instances(args.instances_dir, allow_edited_prompts=args.allow_edited_prompts)
        if args.instance:
            requested = set(args.instance)
            unknown = requested - {i["id"] for i in instances}
            if unknown:
                parser.error(f"Unknown instance IDs: {', '.join(sorted(unknown))}")
            instances = [i for i in instances if i["id"] in requested]
        if args.rounds is not None:
            if args.rounds < 1:
                parser.error("--rounds must be positive.")
            for i in instances:
                i["max_rounds"] = args.rounds
        # Each selected instance once per prompt. A method is applied after loading, so the dataset is still checked against its
        # manifest and is not changed.
        variants, methods = [], []
        for name in prompts:
            if name == DIRECT:
                variants += instances
            else:
                loaded = load_method(name)
                methods.append(loaded["record"])
                variants += apply_method(loaded, instances)
        if args.list_instances:
            for i in instances:
                print(f"{i['id']}\t{i['category']}\t{i['mode']}\tup to {i['max_rounds']} rounds")
            return
        if args.dry_run:
            # The patient text shown is the one that would be sent. The text a method started from is in the dataset.
            shown = [dict({k: v for k, v in i.items() if k != "patient_before_method"}, prompt=prompt_name(i)) for i in variants]
            print(json.dumps({"roles": roles, "run": dict(config["run"], close_followups=args.close_followups), "prompts": prompts,
                              "methods": methods, "instances": shown},
                             indent=2, ensure_ascii=False))
            return
        # Every provider but the local model reads its key from the environment, which .env fills in.
        if any(config["models"][alias]["provider"] != "local_qwen" for alias in [roles["therapist"], *roles["patients"]]):
            try:
                from dotenv import load_dotenv
            except ImportError:
                parser.error("Install API dependencies with: python -m pip install -r requirements.txt")
            load_dotenv(PROJECT_DIR / ".env", override=False, interpolate=False)
        from core.runner import run
        run(config, variants, show_state=args.show_state, close_followups=args.close_followups)
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
