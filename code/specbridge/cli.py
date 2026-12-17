"""Command-line interface.

Examples
--------
    python -m specbridge catalog
    python -m specbridge parse "Compare ItemKNN and EASE on ML-100k with nDCG@10, temporal split 10%"
    python -m specbridge check spec.json
    python -m specbridge compile spec.json --out runs/compiled
    python -m specbridge run spec.json            # shows the specification and asks before running
    python -m specbridge run --request "Compare ItemKNN and EASE on ML-100k with nDCG@10, temporal split 10%"
    python -m specbridge run spec.json --yes      # non-interactive: confirmation given in advance
    python -m specbridge replay runs/<run-id>/manifest.json
    python -m specbridge demo
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict

from .adapter import compile_spec
from .catalog import load_catalog, save_catalog
from .governance import governed
from .planner import describe, parse
from .runner import execute, replay
from .spec import ExperimentSpec, spec_from_dict

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ENV_ROOT = PROJECT_ROOT / ".venv"


def _load_spec(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _print(payload: Any) -> None:
    print(json.dumps(payload, indent=2, ensure_ascii=False))


def cmd_catalog(args: argparse.Namespace) -> int:
    catalog = load_catalog()
    if args.save:
        save_catalog(catalog, Path(args.save))
    _print(catalog.to_dict() if args.full else {
        "backend": catalog.backend,
        "version": catalog.version,
        "available": catalog.available,
        "n_models": len(catalog.models),
        "n_filters": len(catalog.filters),
        "n_metrics": len(catalog.metrics),
        "splitting_strategies": catalog.splitting_strategies,
        "error": catalog.error,
    })
    return 0 if catalog.available else 1


def cmd_parse(args: argparse.Namespace) -> int:
    catalog = load_catalog()
    proposal = parse(" ".join(args.utterance), catalog)
    _print(proposal.to_dict())
    return 0 if proposal.complete else 2


def cmd_check(args: argparse.Namespace) -> int:
    catalog = load_catalog()
    outcome = governed(_load_spec(Path(args.spec)), catalog)
    _print(outcome)
    return 0 if outcome["accepted"] else 2


def cmd_compile(args: argparse.Namespace) -> int:
    spec = spec_from_dict(_load_spec(Path(args.spec)))
    compilation = compile_spec(spec, args.out, project_root=PROJECT_ROOT)
    _print({
        "ok": compilation.ok,
        "backend_validated": compilation.backend_validated,
        "validation_error": compilation.validation_error,
        "config": compilation.config,
    })
    return 0 if compilation.ok else 2


def _ask(prompt: str) -> str:
    """Read one line from the user; an exhausted input counts as an empty answer."""
    try:
        return input(prompt).strip()
    except EOFError:
        return ""


REVISE = "Write the request again with the changes, or press Enter to stop: "


def cmd_run(args: argparse.Namespace) -> int:
    if bool(args.spec) == bool(args.request):
        print("run needs either a specification file or --request \"...\"", file=sys.stderr)
        return 2
    catalog = load_catalog()
    utterance = args.request
    raw, notes = (None, []) if utterance else (_load_spec(Path(args.spec)), [])
    while True:
        if utterance:
            proposal = parse(utterance, catalog)
            raw, notes = proposal.spec, proposal.notes
            if not proposal.complete:
                _print({"status": "question", "questions": proposal.questions})
                utterance = "" if args.yes else _ask(REVISE)
                if not utterance:
                    return 2
                continue
        outcome = governed(raw, catalog)
        if not outcome["accepted"]:
            _print({"status": "refused", "questions": outcome["questions"], "rounds": outcome["rounds"]})
            utterance = "" if args.yes else _ask(REVISE)
            if not utterance:
                return 2
            continue
        # Nothing runs before the user has seen what will run: a translation error the rules cannot see
        # (a valid but different experiment) is caught here, by the person who asked for the experiment.
        print("# the experiment that will run")
        print(describe(outcome["spec"], notes))
        # A warning is found again in every round of checks; list each finding once.
        findings = list({(finding["code"], finding["message"]): finding
                         for report in outcome["rounds"] for finding in report["findings"]}.values())
        for severity, title in (("repair", "# changed by the governance checks"), ("warn", "# warnings")):
            listed = [finding for finding in findings if finding["severity"] == severity]
            if listed:
                print(title)
                for finding in listed:
                    print(f"  {finding['code']}: {finding['message']}")
        if args.yes or _ask("Run this experiment? [y/N] ").lower() in ("y", "yes"):
            break
        # Declining starts the revision loop: the user restates the request and sees the new experiment.
        utterance = _ask(REVISE)
        if not utterance:
            _print({"status": "not confirmed"})
            return 3
    spec = spec_from_dict(outcome["spec"])
    result = execute(spec, PROJECT_ROOT, ENV_ROOT, backend=args.backend)
    _print({"status": "executed" if result.ok else "failed", "run_id": result.run_id,
            "exit_code": result.exit_code, "metrics": result.metrics,
            "manifest": str(result.run_dir / "manifest.json")})
    return 0 if result.ok else 1


def cmd_replay(args: argparse.Namespace) -> int:
    result = replay(Path(args.manifest), PROJECT_ROOT, ENV_ROOT)
    _print(result)
    return 0 if result["status"] == "identical" else 1


def cmd_demo(args: argparse.Namespace) -> int:
    """Walk the whole contract on one sentence, printing every decision."""

    catalog = load_catalog()
    utterance = args.utterance or (
        "Compare ItemKNN and EASE on MovieLens 100k, nDCG@10, temporal split 10%, two seeds"
    )
    proposal = parse(utterance, catalog)
    print(f"# utterance\n{utterance}\n")
    print(f"# proposal (complete={proposal.complete})")
    print(json.dumps(proposal.to_dict(), indent=2, ensure_ascii=False))
    print("\n# what the user is asked to confirm")
    print(describe(proposal.spec, proposal.notes))

    if not proposal.complete:
        print("\n# the harness stops and asks; it does not guess")
        for question in proposal.questions:
            print(f"  ? {question}")
        return 0

    refused = governed(
        {**proposal.spec, "dataset": {**proposal.spec["dataset"], "license": ""},
         "evaluation": {**proposal.spec["evaluation"], "top_k": [100]}},
        catalog,
    )
    print("\n# governance on a deliberately under-declared version")
    print(json.dumps(refused, indent=2, ensure_ascii=False))

    accepted = governed(proposal.spec, catalog)
    print("\n# governance on the declared version")
    print(json.dumps(accepted, indent=2, ensure_ascii=False))

    if accepted["accepted"]:
        spec = spec_from_dict(accepted["spec"])
        compilation = compile_spec(spec, "runs/demo-out", project_root=PROJECT_ROOT)
        print("\n# compiled backend configuration")
        print(json.dumps(compilation.config, indent=2, ensure_ascii=False))
        print(f"\nbackend validated: {compilation.backend_validated}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="specbridge", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    catalog_parser = sub.add_parser("catalog", help="show the backend vocabulary")
    catalog_parser.add_argument("--save", help="write the catalog snapshot to this path")
    catalog_parser.add_argument("--full", action="store_true", help="print every name")
    catalog_parser.set_defaults(func=cmd_catalog)

    parse_parser = sub.add_parser("parse", help="turn a sentence into a specification proposal")
    parse_parser.add_argument("utterance", nargs="+")
    parse_parser.set_defaults(func=cmd_parse)

    check_parser = sub.add_parser("check", help="run the governance rules on a specification")
    check_parser.add_argument("spec")
    check_parser.set_defaults(func=cmd_check)

    compile_parser = sub.add_parser("compile", help="compile to a backend configuration")
    compile_parser.add_argument("spec")
    compile_parser.add_argument("--out", default="runs/compiled")
    compile_parser.set_defaults(func=cmd_compile)

    run_parser = sub.add_parser("run", help="govern, compile and execute a specification or a request")
    run_parser.add_argument("spec", nargs="?", help="a specification file")
    run_parser.add_argument("--request", help="a request in natural language, instead of a specification file")
    run_parser.add_argument("--backend", default="polars", choices=["polars", "pandas"])
    run_parser.add_argument("--yes", action="store_true", help="confirm in advance (scripts); the specification is still printed")
    run_parser.set_defaults(func=cmd_run)

    replay_parser = sub.add_parser("replay", help="re-execute a manifest and compare results")
    replay_parser.add_argument("manifest")
    replay_parser.set_defaults(func=cmd_replay)

    demo_parser = sub.add_parser("demo", help="walk the contract end to end")
    demo_parser.add_argument("--utterance", default=None)
    demo_parser.set_defaults(func=cmd_demo)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
