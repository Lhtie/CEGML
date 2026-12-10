"""Plan or run all locally available benchmark settings without model imports."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
TASKS = ("cryptography", "list_functions", "instruction_induction", "scan", "ilp")
from tasks.benchmarks import default_benchmark_ids
SMOKE = {task: [ident] for task, ident in default_benchmark_ids().items()}


def settings(suite="all", selected=None):
    """Discover IDs from the data, checking paired train/test files exist."""
    selected = selected or TASKS
    if suite not in {"all", "smoke"}:
        raise ValueError(f"Unknown suite {suite!r}; choose all or smoke")
    if suite == "smoke":
        return [(task, ident) for task in TASKS if task in selected for ident in SMOKE[task]]
    from tasks.benchmarks import get_task_module
    return [(task, ident) for task in TASKS if task in selected
            for ident in get_task_module(task).setting_ids()]


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    extra = []
    if "--" in argv:
        index = argv.index("--")
        argv, extra = argv[:index], argv[index + 1:]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runner_positional", nargs="?", choices=("icl", "icl_gen", "both"),
                        help=argparse.SUPPRESS)
    parser.add_argument("--runner", choices=("icl", "icl_gen", "both"),
                        help="Experiment type (default: icl)")
    parser.add_argument("--suite", choices=("smoke", "all"), default="smoke",
                        help="smoke: one default per task; all: every active setting")
    parser.add_argument("--task", action="extend", nargs="+", choices=TASKS,
                        help="Restrict to one or more tasks; also repeatable")
    parser.add_argument("--mode", choices=("std", "ce", "both"), default="both")
    parser.add_argument("--mkey", default="gpt-oss")
    parser.add_argument("--outdir", default=os.environ.get("OUTDIR", "logs/benchmarks"))
    parser.add_argument("--python", default=os.environ.get("PYTHON_BIN", sys.executable))
    parser.add_argument("--manifest", help="Write selected setting IDs and difficulty metadata to this JSON path (also with --dry-run)")
    parser.add_argument("--dry-run", action="store_true", help="Print commands without running or writing logs")
    parser.add_argument("--keep-going", action="store_true", help="Continue after a failed job; exit nonzero if any failed")
    args = parser.parse_args(argv)
    if args.runner and args.runner_positional and args.runner != args.runner_positional:
        parser.error("Conflicting positional runner and --runner")
    args.runner = args.runner or args.runner_positional or "icl"
    if not args.dry_run:
        from .check import require_environment,catalog_issues
        try:
            require_environment(args.task or TASKS,args.mkey,args.runner)
            stale = catalog_issues()
        except (RuntimeError,OSError,ValueError) as exc:
            parser.error(str(exc))
        if stale:
            parser.error('; '.join(stale))
    reserved = {"--task_type", "--benchmark_id", "--mkey", "--outdir", "--use_ce", "--use_reg"}
    if any(arg.split("=", 1)[0] in reserved for arg in extra):
        parser.error("Task, benchmark ID, model, output directory, CE mode and regularization are controlled by the suite")
    try:
        instances = settings(args.suite, args.task)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    runners = ("icl", "icl_gen") if args.runner == "both" else (args.runner,)
    modes = ("std", "ce") if args.mode == "both" else (args.mode,)
    total = len(instances) * len(runners) * len(modes)
    counts = {task: sum(name == task for name, _ in instances) for task in TASKS}
    print(f"Suite={args.suite}; settings={len(instances)} {counts}; jobs={total}", flush=True)
    from benchmarks.difficulty import annotation, catalog, CATALOG
    plan={"difficulty_catalog_version":catalog()['version'],
          "difficulty_catalog_sha256":hashlib.sha256(CATALOG.read_bytes()).hexdigest(),"suite":args.suite,
          "runner":args.runner,"mode":args.mode,"mkey":args.mkey,
          "extra_args":extra,"jobs":total,
          "settings":[{"task":task,"id":ident,"difficulty":annotation(task,ident)} for task,ident in instances]}
    if args.manifest or not args.dry_run:
        plan_hash=hashlib.sha256(json.dumps(plan,sort_keys=True).encode()).hexdigest()[:12]
        manifest=Path(args.manifest) if args.manifest else Path(args.outdir)/f"suite_manifest_{args.suite}_{args.mode}_{plan_hash}.json"
        manifest.parent.mkdir(parents=True,exist_ok=True)
        manifest.write_text(json.dumps(plan,ensure_ascii=False,indent=2)+"\n")
        print(f"Selection manifest: {manifest}",flush=True)
    failed = []
    done = 0
    for runner in runners:
        for task, ident in instances:
            for mode in modes:
                command = [args.python, f"train_{runner}.py", "--task_type", task,
                           "--benchmark_id", ident, "--mkey", args.mkey, "--use_reg",
                           "--outdir", args.outdir]
                if runner == "icl_gen":
                    command += ["--rerun", "1"]
                if mode == "ce":
                    command += ["--use_ce", "--ce_batch_size", "8"]
                command += extra
                done += 1
                print(f"[{done}/{total}] {runner} / {task} / {ident} / {mode} / {annotation(task,ident)['tier']}", flush=True)
                print(shlex.join(command), flush=True)
                if args.dry_run:
                    continue
                result = subprocess.run(command, cwd=ROOT, check=False)
                if result.returncode:
                    failed.append((runner, task, ident, mode, result.returncode))
                    print(f"FAILED: {failed[-1]}", file=sys.stderr, flush=True)
                    if not args.keep_going:
                        return 1
    print(f"{'Planned' if args.dry_run else 'Finished'} {done} jobs; failures={len(failed)}", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
