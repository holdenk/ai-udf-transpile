# SPDX-License-Identifier: Apache-2.0
"""Walk the rewrites parked in ``awaiting_approval`` and ask a person about each.

  python -m ai_udf_transpile.approve --sqlite-path /tmp/ai_udf_transpile.sqlite
  python -m ai_udf_transpile.approve --sqlite-path ... --browse   # read-only, one at a time
  python -m ai_udf_transpile.approve --sqlite-path ... --list
  python -m ai_udf_transpile.approve --sqlite-path ... --approve 3fa2c1 --reviewer alice
  python -m ai_udf_transpile.approve --sqlite-path ... --reject 3fa2c1 --reason "drops the tz"
  python -m ai_udf_transpile.approve --sqlite-path ... --approve 3fa2c1 --digest 9c1e...   # from --list
  python -m ai_udf_transpile.approve --sqlite-path ... --annotate 3fa2c1 annotations.json
  python -m ai_udf_transpile.approve --sqlite-path ... --approve 3fa2c1 --scope code       # this rewrite only

Rows land here when ``spark.sql.experimental.aiUdfTranspile.requireApproval``
covers them (see ``ai_udf_transpile.approval``). By default a decision is on
the row's *tests* (``--scope tests``): approving them serves this rewrite and
any later rewrite that passes the same tests, in this project. ``--scope code``
approves or rejects only the exact rewrite shown. Approving serves the rewrite
(and, with a write-back table, re-publishes it carrying the sign-off on the
next flush); rejecting fails it with the reviewer's reason, keeping the
candidate for the record. A rejected UDF goes back through the backend after
the usual failCooldownSeconds, bounded by maxRetries.

``--annotate`` records what a string input holds (see ``ai_udf_transpile.review``);
the parked rewrite is re-verified against the new tests.

Keys may be given as any unique prefix of the full udf_key.
"""

from __future__ import annotations

import argparse
import getpass
import json
import os
import sys
import textwrap
from typing import Any, Callable, Optional, TextIO

from ai_udf_transpile.approval import approval_reasons, parse_triggers
from ai_udf_transpile.catalog import CacheRow, payload_digest
from ai_udf_transpile.review import (
    APPROVE,
    DEFAULT_PROJECT,
    REJECT,
    SCOPE_CODE,
    SCOPE_TESTS,
    signal,
    validate_annotations,
)

_SAMPLES_SHOWN = 3

NO_SAMPLES_WARNING = (
    "!! NO REAL INPUT ROWS SAMPLED: verified only on built-in and generated values.\n"
    "!! Rows are sampled only when a UDF has no catalog row yet, so rerunning it\n"
    "!! will not add any to this parked rewrite. To check it against real rows,\n"
    "!! reject it, delete its row from the catalog, set\n"
    "!! spark.sql.experimental.aiUdfTranspile.sampling=true and run the UDF again."
)


def sampleable(input_types: list[str]) -> bool:
    """Input types the sampler captures (mirrors transpiler._maybe_wrap_sampling)."""
    for t in input_types:
        t = (t or "").strip().lower()
        if t in {"string", "timestamp", "timestamp_ntz"} or t.startswith(("map<", "array<")):
            return True
    return False


def _unsampled(rows: list[CacheRow], catalog: Any) -> int:
    count = 0
    for row in rows:
        if not sampleable(row.input_types):
            continue
        try:
            if not catalog.samples_for(row.udf_key, limit=1):
                count += 1
        except Exception:
            count += 1
    return count


def _no_samples_banner(rows: list[CacheRow], catalog: Any, out: TextIO) -> None:
    missing = _unsampled(rows, catalog)
    if missing:
        print(
            f"warning: {missing} of {len(rows)} rewrite(s) have no sampled real inputs; "
            "real-row sampling is off by default "
            "(spark.sql.experimental.aiUdfTranspile.sampling=true turns it on)",
            file=out,
        )


def default_reviewer() -> str:
    for var in ("AI_UDF_TRANSPILE_REVIEWER", "USER", "USERNAME"):
        value = os.environ.get(var)
        if value:
            return value
    try:
        return getpass.getuser()
    except Exception:
        return "unknown"


def _indent(text: str) -> str:
    return textwrap.indent((text or "").rstrip() or "(empty)", "    ")


def risk_flags(row: CacheRow, triggers: Any = None) -> list[str]:
    """Why a row is risky under ``triggers`` (default "hard"), even if it was parked under =all."""
    triggers = parse_triggers("hard") if triggers is None else triggers
    return approval_reasons(
        input_types=row.input_types,
        return_type=row.return_type,
        source_text=row.source_text,
        captures=row.captures,
        origin=row.origin,
        triggers=triggers,
    )


def _spec_lines(row: CacheRow) -> list[str]:
    spec = row.test_spec
    if not spec:
        return []
    annotations = spec.get("annotations") or {}
    shown = json.dumps(annotations, indent=2, sort_keys=True) if annotations else "(no annotations)"
    return [
        "tests it was verified against:",
        _indent(shown),
        f"    tolerance {spec.get('tolerance', 0)}  partyOnStrings {spec.get('party_on_strings', False)}"
        f"  pinned examples {len(annotations.get('examples', []))}",
    ]


def _history_lines(row: CacheRow, catalog: Any, project: str) -> list[str]:
    records = catalog.approvals_for(row.code_digest)
    mine = [a for a in records if a.project == project]
    lines = [f"approvals in project {project}:"]
    for a in mine:
        what = (a.test_digest if a.scope == SCOPE_TESTS else a.payload_digest) or ""
        why = f" -- {a.reason}" if a.reason else ""
        lines.append(f"    {(a.created_at or '?')[:10]} {a.reviewer} {a.decision} {a.scope} {what[:16]}{why}")
    if not mine:
        lines[0] += " none"
    pdigest = payload_digest(row)
    for a in records:
        if a.project != project:
            verb = "approved" if a.decision == APPROVE else "rejected"
            lines.append(
                f"signal: {verb} in project {a.project} by {a.reviewer} {(a.created_at or '?')[:10]} "
                f"({signal(a, row.test_digest, pdigest)})"
            )
    return lines


def describe(
    row: CacheRow, catalog: Any = None, *, triggers: Any = None, project: str = DEFAULT_PROJECT
) -> str:
    """Human-readable summary of one parked rewrite."""
    params = ", ".join(f"{p}: {t}" for p, t in zip(row.param_names, row.input_types))
    tests = row.test_digest[:16] if row.test_digest else "none recorded (--scope code approves this rewrite)"
    lines = [
        f"udf_key   {row.udf_key}",
        f"digest    {payload_digest(row)[:16]}",
        f"code      {row.code_digest[:16]}",
        f"tests     {tests}",
        f"signature ({params}) -> {row.return_type}",
        f"origin    {row.origin or '?'}  backend {row.backend or '?'}  model {row.model or '?'}",
        f"attempts  {row.attempt_count}  verification retries {row.verification_retries}",
        f"tolerance {row.tolerance if row.tolerance is not None else 0}  verified-at {row.updated_at or '?'}",
    ]
    reasons = [r for r in risk_flags(row, triggers) if r != "requireApproval=all"]
    lines.append("flags     " + ("; ".join(reasons) if reasons else "none (requireApproval=all)"))
    if row.captures:
        lines.append(f"captures  {row.captures}")
    lines.extend(_spec_lines(row))
    lines.append("python:")
    lines.append(_indent(row.source_text))
    if row.target_kind == "java_udf":
        lines.append(f"rewrite (java_udf, class {row.impl_class or '?'}):")
        lines.append(_indent(row.impl_source or "(binary only, no source stored)"))
    elif row.target_kind == "rust":
        # Native code that runs in the driver and every executor: show all of it.
        lines.append("rewrite (rust row function, a Comet native UDF; runs only under Comet):")
        lines.append(_indent(row.impl_source or "(no source stored)"))
    else:
        lines.append("rewrite (catalyst sql; _udf_param_N is the Nth argument):")
        lines.append(_indent(row.catalyst_sql or ""))
    if catalog is not None:
        try:
            samples = catalog.samples_for(row.udf_key, limit=_SAMPLES_SHOWN)
        except Exception:
            samples = []
        if samples:
            lines.append(f"real inputs it was checked on (latest {len(samples)}):")
            lines.extend(f"    {s!r}" for s in samples)
        elif sampleable(row.input_types):
            lines.append(NO_SAMPLES_WARNING)
        lines.extend(_history_lines(row, catalog, project))
    return "\n".join(lines)


def resolve(rows: list[CacheRow], prefix: str, kind: str = "row awaiting approval") -> CacheRow:
    matches = [row for row in rows if row.udf_key.startswith(prefix)]
    if not matches:
        raise KeyError(f"no {kind} matches {prefix!r}")
    if len(matches) > 1:
        raise KeyError(f"{prefix!r} is ambiguous ({len(matches)} rows); give more of the key")
    return matches[0]


def decide(
    catalog: Any,
    udf_key: str,
    approved: bool,
    *,
    scope: str,
    reviewer: str,
    project: str,
    reason: str = "",
    tests: str = "",
    pinned: Optional[str] = None,
) -> bool:
    """Record a decision. Tests scope pins ``tests`` (test digest); ``pinned`` is a payload digest."""
    if scope == SCOPE_TESTS:
        return catalog.review_tests(
            udf_key,
            reviewer,
            APPROVE if approved else REJECT,
            project=project,
            expected_test_digest=tests,
            expected_digest=pinned,
            reason=reason,
        )
    if approved:
        return catalog.approve(udf_key, reviewer, expected_digest=pinned, project=project, reason=reason)
    return catalog.reject(udf_key, reviewer, reason, expected_digest=pinned, project=project)


def review(
    catalog: Any,
    *,
    reviewer: str,
    input_fn: Callable[[str], str] = input,
    out: TextIO = sys.stdout,
    triggers: Any = None,
    project: str = DEFAULT_PROJECT,
    scope: str = SCOPE_TESTS,
) -> dict[str, int]:
    """Interactive loop over every parked rewrite. Returns counts per decision.

    Each row prompts y (tests are sufficient) / n (reject, optional reason) /
    skip (also Enter); q stops early. a / r are accepted as aliases for y / n.
    ``scope`` code decides each exact rewrite; so does tests scope on a row with
    no recorded tests.
    """
    counts = {"approved": 0, "rejected": 0, "skipped": 0}
    rows = catalog.awaiting_approval()
    if not rows:
        print("nothing awaiting approval", file=out)
        return counts
    print(f"{len(rows)} rewrite(s) awaiting approval; reviewing as {reviewer}", file=out)
    _no_samples_banner(rows, catalog, out)
    for index, row in enumerate(rows, 1):
        print(f"\n=== [{index}/{len(rows)}] ===", file=out)
        print(describe(row, catalog, triggers=triggers, project=project), file=out)
        row_scope = SCOPE_TESTS if scope == SCOPE_TESTS and row.test_digest else SCOPE_CODE
        question = "are these tests sufficient?" if row_scope == SCOPE_TESTS else "approve this rewrite?"
        pinned = payload_digest(row)
        while True:
            try:
                answer = input_fn(f"{question} [y/n/skip] (q quits) ").strip().lower()
            except EOFError:
                answer = "q"
            if answer in {"a", "approve", "y", "yes"}:
                if decide(
                    catalog,
                    row.udf_key,
                    True,
                    scope=row_scope,
                    reviewer=reviewer,
                    project=project,
                    tests=row.test_digest or "",
                    pinned=pinned,
                ):
                    counts["approved"] += 1
                    print("approved", file=out)
                else:
                    print("not approved: row changed or is no longer awaiting approval", file=out)
                break
            if answer in {"r", "reject", "n", "no"}:
                try:
                    reason = input_fn("reason (optional): ").strip()
                except EOFError:
                    reason = ""
                if decide(
                    catalog,
                    row.udf_key,
                    False,
                    scope=row_scope,
                    reviewer=reviewer,
                    project=project,
                    reason=reason,
                    tests=row.test_digest or "",
                    pinned=pinned,
                ):
                    counts["rejected"] += 1
                    print("rejected", file=out)
                else:
                    print("not rejected: row changed or is no longer awaiting approval", file=out)
                break
            if answer in {"s", "skip", ""}:
                counts["skipped"] += 1
                break
            if answer in {"q", "quit", "exit"}:
                counts["skipped"] += len(rows) - index + 1
                _summary(counts, out)
                return counts
            print("please answer y, n, skip, or q", file=out)
    _summary(counts, out)
    return counts


def browse(
    catalog: Any,
    *,
    input_fn: Callable[[str], str] = input,
    out: TextIO = sys.stdout,
    triggers: Any = None,
    project: str = DEFAULT_PROJECT,
) -> int:
    """Read-only interactive view of parked rewrites: page through, change nothing.

    Enter/n next, p previous, a number jumps to that row, q quits.
    Returns how many distinct rows were shown.
    """
    rows = catalog.awaiting_approval()
    if not rows:
        print("nothing awaiting approval", file=out)
        return 0
    print(f"{len(rows)} rewrite(s) awaiting approval (read-only; nothing is changed)", file=out)
    _no_samples_banner(rows, catalog, out)
    seen: set[int] = set()
    index = 0
    show = True
    while True:
        if show:
            seen.add(index)
            print(f"\n=== [{index + 1}/{len(rows)}] ===", file=out)
            print(describe(rows[index], catalog, triggers=triggers, project=project), file=out)
        show = True
        try:
            answer = input_fn(f"[n]ext / [p]rev / 1-{len(rows)} / [q]uit? ").strip().lower()
        except EOFError:
            answer = "q"
        if answer in {"", "n", "next"}:
            if index + 1 >= len(rows):
                print("end of list", file=out)
                break
            index += 1
        elif answer in {"p", "prev", "previous"}:
            if index == 0:
                print("already at the first row", file=out)
                show = False
            else:
                index -= 1
        elif answer.isdigit() and 1 <= int(answer) <= len(rows):
            index = int(answer) - 1
        elif answer in {"q", "quit", "exit"}:
            break
        else:
            print(f"please answer n, p, a number from 1 to {len(rows)}, or q", file=out)
            show = False
    return len(seen)


def _summary(counts: dict[str, int], out: TextIO) -> None:
    print(
        f"\napproved {counts['approved']}, rejected {counts['rejected']}, skipped {counts['skipped']}",
        file=out,
    )


def _annotate(catalog: Any, prefix: str, path: str, *, reviewer: str, project: str, out: TextIO) -> int:
    try:
        row = resolve(catalog.list_rows(limit=sys.maxsize), prefix)
        with open(path) as f:
            data = json.load(f)
        annotations = validate_annotations(data, row.param_names, row.input_types)
    except (KeyError, OSError, ValueError) as exc:  # AnnotationError and JSONDecodeError are ValueErrors
        print(f"error: {exc.args[0] if isinstance(exc, KeyError) else exc}", file=out)
        return 1
    catalog.set_annotations(project, row.code_digest, annotations, reviewer)
    print(f"annotated {row.udf_key} (project {project}); parked rewrites of it will be re-verified", file=out)
    return 0


def main(argv: Optional[list[str]] = None, *, out: TextIO = sys.stdout) -> int:
    parser = argparse.ArgumentParser(
        description="Approve or reject AI UDF rewrites parked by requireApproval",
    )
    parser.add_argument("--sqlite-path", default=os.environ.get("AI_UDF_TRANSPILE_SQLITE"))
    parser.add_argument("--reviewer", default=None, help="name recorded on the row (default: $USER)")
    parser.add_argument(
        "--project",
        default=os.environ.get("AI_UDF_TRANSPILE_PROJECT") or DEFAULT_PROJECT,
        help="project the decision is for (default: $AI_UDF_TRANSPILE_PROJECT, else 'default')",
    )
    parser.add_argument(
        "--scope",
        choices=[SCOPE_TESTS, SCOPE_CODE],
        default=SCOPE_TESTS,
        help="tests: the tests are sufficient, any rewrite passing them is served; code: this rewrite only",
    )
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--list", action="store_true", help="print parked rewrites and exit")
    action.add_argument(
        "--browse",
        action="store_true",
        help="page through parked rewrites interactively without approving or rejecting",
    )
    action.add_argument("--approve", nargs="+", metavar="KEY", help="approve these keys (prefixes ok)")
    action.add_argument("--reject", nargs="+", metavar="KEY", help="reject these keys (prefixes ok)")
    action.add_argument(
        "--annotate",
        nargs=2,
        metavar=("KEY", "FILE"),
        help="record input annotations (JSON file) for this UDF and re-verify its parked rewrites",
    )
    parser.add_argument("--reason", default="", help="recorded with the decision (with --approve/--reject)")
    parser.add_argument(
        "--digest",
        default=None,
        help="digest shown by --list (tests scope: tests; code scope: digest); act only if the row "
        "still has it (one key, with --approve/--reject)",
    )
    parser.add_argument(
        "--flags",
        default="hard",
        help="which risk flags to show per row (requireApproval syntax; default: hard)",
    )
    args = parser.parse_args(argv)
    if not args.sqlite_path:
        parser.error("--sqlite-path (or $AI_UDF_TRANSPILE_SQLITE) is required")
    if args.reason and not (args.approve or args.reject):
        parser.error("--reason only applies with --approve or --reject")
    if args.digest is not None and len(args.approve or args.reject or []) != 1:
        parser.error("--digest needs exactly one key with --approve or --reject")
    if args.digest is not None and len(args.digest) < 16:
        parser.error("--digest must be the 16 characters --list prints")

    from ai_udf_transpile.catalog.sqlite import SqliteCatalog

    catalog = SqliteCatalog(args.sqlite_path)
    reviewer = args.reviewer or default_reviewer()
    triggers = parse_triggers(args.flags)
    project = args.project
    try:
        if args.browse:
            browse(catalog, out=out, triggers=triggers, project=project)
            return 0
        if args.annotate:
            key, path = args.annotate
            return _annotate(catalog, key, path, reviewer=reviewer, project=project, out=out)
        if args.list:
            rows = catalog.awaiting_approval()
            if not rows:
                print("nothing awaiting approval", file=out)
            else:
                _no_samples_banner(rows, catalog, out)
            for row in rows:
                print(describe(row, catalog, triggers=triggers, project=project), file=out)
                print(file=out)
            return 0
        if args.approve or args.reject:
            rows = catalog.awaiting_approval()
            status = 0
            for prefix in args.approve or args.reject:
                try:
                    row = resolve(rows, prefix)
                except KeyError as exc:
                    print(f"error: {exc.args[0]}", file=out)
                    status = 1
                    continue
                if args.scope == SCOPE_TESTS and not row.test_digest:
                    print(f"error: {row.udf_key} has no recorded tests; use --scope code", file=out)
                    status = 1
                    continue
                digest = payload_digest(row)
                shown = row.test_digest if args.scope == SCOPE_TESTS else digest
                if args.digest is not None and not (shown or "").startswith(args.digest.lower()):
                    print(
                        f"unchanged {row.udf_key}: digest differs from {args.digest}; re-run --list", file=out
                    )
                    status = 1
                    continue
                # Without --digest the operator named only the key: pin the row resolved here, so a
                # payload swapped since is still refused. Tests scope pins its own digest.
                pin = digest if args.scope == SCOPE_CODE else None
                ok = decide(
                    catalog,
                    row.udf_key,
                    bool(args.approve),
                    scope=args.scope,
                    reviewer=reviewer,
                    project=project,
                    reason=args.reason,
                    tests=row.test_digest or "",
                    pinned=pin,
                )
                verb = "approved" if args.approve else "rejected"
                print(f"{verb if ok else 'unchanged'} {row.udf_key}", file=out)
                status = status if ok else 1
            return status
        review(catalog, reviewer=reviewer, out=out, triggers=triggers, project=project, scope=args.scope)
        return 0
    finally:
        catalog.close()


if __name__ == "__main__":
    raise SystemExit(main())
