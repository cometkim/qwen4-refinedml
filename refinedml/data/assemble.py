"""`refinedml-data`: Declaratively validated immutable shard manager, assembler (full/delta/replay), and leakage verifier."""

from __future__ import annotations

import hashlib
import json
import random
from collections import Counter
from enum import StrEnum
from pathlib import Path
from typing import Annotated, Any, Literal

import typer
from pydantic import ValidationError

from refinedml.config import resolve_path
from refinedml.models.dataset import EvalTaskRow, PrefixExitRow, TrainingRow, parse_training_row
from refinedml.models.manifest import DatasetManifest, ShardRecord

CATEGORIES: tuple[str, ...] = (
    "core_translation",
    "euro6_multilingual",
    "transliteration_sfx",
    "multiturn_conversation",
    "tool_calling_batch",
    "loop_exit_antidotes",
    "capability_anchors",
)


def classify_row(row: TrainingRow) -> str:
    """Deterministically route a validated TrainingRow to its structural category."""
    rid = row.id
    grp = row.group
    part = row.part or ""

    if (
        isinstance(row, PrefixExitRow)
        or grp.startswith(("fastexit-", "toolexit-", "cotexit", "writexit-", "listexit-", "sfxpick-"))
        or part == "sft-cotclean"
    ):
        return "loop_exit_antidotes"

    if (
        row.tools
        or grp.startswith(("toolbatch-", "tooldirect-", "batch-"))
        or grp == "eurowrite-direct"
        or part == "sft-rpgbatch"
    ):
        return "tool_calling_batch"

    if (
        part == "sft-translit"
        or rid.startswith(("tl-tr-", "tl-in-", "tl-sfx-", "tl-sd-"))
        or grp.startswith(
            (
                "trans-sfx-",
                "trans-names",
                "trans-soundfx",
                "instr-soundfx",
                "instr-names-",
                "trans-game",
                "trans-novel",
                "trans-tech",
                "trans-japanese-",
                "trans-korean-",
                "trans-french-",
                "trans-german-",
            )
        )
    ):
        return "transliteration_sfx"

    if (
        rid.startswith("e6-")
        or grp == "euromt-switch"
        or grp in ("trans-nl", "trans-pl", "trans-cs", "trans-sv", "trans-el", "trans-uk")
    ):
        return "euro6_multilingual"

    if grp.startswith(("multi", "ansclean-multiturn")) or len(row.turns) > 2:
        return "multiturn_conversation"

    if grp.startswith(("anchor-", "general-", "ansclean-", "own-")):
        return "capability_anchors"

    return "core_translation"


def row_fingerprint(raw_dict: dict[str, Any]) -> str:
    canonical = json.dumps(raw_dict, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def shard_files(cat_dir: Path) -> list[Path]:
    return sorted(p for p in cat_dir.glob("*.jsonl") if p.is_file()) if cat_dir.is_dir() else []


def shard_revision(path: Path) -> str:
    return path.stem


def partition_dataset(
    src_jsonl: Path,
    data_dir: Path,
    *,
    shard_name: str = "00_base",
    base_jsonl: Path | None = None,
    clean_legacy_train: bool = True,
) -> dict[str, dict[str, int]]:
    base_counts: Counter[str] = Counter()
    if base_jsonl is not None:
        with base_jsonl.open("r", encoding="utf-8") as fh:
            for raw in fh:
                if raw.strip():
                    base_counts[row_fingerprint(json.loads(raw))] += 1

    buckets: dict[str, dict[str, list[str]]] = {c: {} for c in CATEGORIES}
    seen_base: Counter[str] = Counter()

    with src_jsonl.open("r", encoding="utf-8") as fh:
        for raw in fh:
            if not raw.strip():
                continue
            obj = json.loads(raw)
            row = parse_training_row(obj)  # Declarative Pydantic validation before partitioning
            cat = classify_row(row)
            fp = row_fingerprint(obj)
            if base_jsonl is not None:
                if seen_base[fp] < base_counts[fp]:
                    seen_base[fp] += 1
                    target_shard = "00_base"
                else:
                    target_shard = shard_name
            else:
                target_shard = shard_name
            buckets[cat].setdefault(target_shard, []).append(json.dumps(obj, ensure_ascii=False) + "\n")

    summary: dict[str, dict[str, int]] = {}
    for cat in CATEGORIES:
        cat_dir = data_dir / cat
        cat_dir.mkdir(parents=True, exist_ok=True)
        if clean_legacy_train:
            legacy = cat_dir / "train.jsonl"
            if legacy.is_file():
                legacy.unlink()
        summary[cat] = {}
        for sh_name, lines in sorted(buckets[cat].items()):
            out_file = cat_dir / f"{sh_name}.jsonl"
            out_file.write_text("".join(lines), encoding="utf-8", newline="\n")
            summary[cat][sh_name] = len(lines)

    manifest = {"total_rows": sum(v for d in summary.values() for v in d.values()), "categories": summary}
    (data_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n")
    return summary


def _row_matches_prefix(val: str, prefixes: tuple[str, ...]) -> bool:
    return any(val == p or val.startswith(p + "-") or val.startswith(p) for p in prefixes)


def assemble_dataset(
    data_dir: Path,
    out_jsonl: Path,
    *,
    mode: Literal["full", "delta", "replay"] = "full",
    since: str = "",
    replay_ratio: float = 0.20,
    new_upsample: int = 1,
    seed: int = 42,
    categories: list[str] | None = None,
    exclude_groups: list[str] | None = None,
    exclude_ids: list[str] | None = None,
    cap_groups: dict[str, int] | None = None,
) -> DatasetManifest:
    if mode in ("delta", "replay") and not since:
        raise ValueError(f"--since <shard_prefix> is required for --mode {mode} (e.g. --since 01_p4zh)")

    selected = categories or list(CATEGORIES)
    excl_grp = tuple(x.strip() for x in (exclude_groups or []) if x.strip())
    excl_id = tuple(x.strip() for x in (exclude_ids or []) if x.strip())
    cap_map = {k.strip(): int(v) for k, v in (cap_groups or {}).items() if k.strip() and int(v) >= 0}
    rng = random.Random(seed)
    out_lines: list[tuple[str, str]] = []
    shard_meta: dict[str, ShardRecord] = {}
    new_count = 0
    replay_count = 0
    capped_buckets: dict[str, list[tuple[str, str]]] = {k: [] for k in cap_map}

    for cat in selected:
        for sp in shard_files(data_dir / cat):
            rev = shard_revision(sp)
            rel = f"{cat}/{sp.name}"
            rows_raw = [line for line in sp.read_text(encoding="utf-8").splitlines() if line.strip()]
            is_new = (not since) or (rev >= since)

            if excl_grp or excl_id:
                filtered: list[str] = []
                for raw in rows_raw:
                    obj = json.loads(raw)
                    grp = str(obj.get("group") or "")
                    kind = str(obj.get("kind") or "")
                    rid = str(obj.get("id") or "")
                    if excl_grp and (_row_matches_prefix(grp, excl_grp) or _row_matches_prefix(kind, excl_grp)):
                        continue
                    if excl_id and any(rid.startswith(p) for p in excl_id):
                        continue
                    filtered.append(raw)
                rows_raw = filtered

            if mode == "full":
                chosen = rows_raw
            elif mode == "delta":
                chosen = rows_raw if is_new else []
            elif mode == "replay":
                if is_new:
                    chosen = rows_raw * max(1, new_upsample)
                    new_count += len(chosen)
                else:
                    eff_ratio = max(replay_ratio, 0.25) if cat == "capability_anchors" else replay_ratio
                    k = max(1, round(len(rows_raw) * eff_ratio)) if (rows_raw and eff_ratio > 0) else 0
                    idx = sorted(rng.sample(range(len(rows_raw)), min(k, len(rows_raw))))
                    chosen = [rows_raw[i] for i in idx]
                    replay_count += len(chosen)
            else:
                raise ValueError(f"Unknown assemble mode: {mode}")

            if chosen:
                kept_here = 0
                for raw in chosen:
                    obj = json.loads(raw)
                    grp = str(obj.get("group") or "")
                    cap_key = next((k for k in cap_map if _row_matches_prefix(grp, (k,))), None)
                    if cap_key is not None:
                        capped_buckets[cap_key].append((raw, row_fingerprint(obj)))
                    else:
                        out_lines.append((raw, row_fingerprint(obj)))
                        kept_here += 1
                shard_meta[rel] = ShardRecord(
                    revision=rev,
                    category=cat,
                    source_rows=len(rows_raw),
                    selected_rows=kept_here if cap_map else len(chosen),
                    is_increment=bool(since and rev >= since),
                    sha256=file_sha256(sp),
                )

    for cap_key, rows_k in capped_buckets.items():
        limit = cap_map[cap_key]
        if len(rows_k) > limit:
            pick = sorted(rng.sample(range(len(rows_k)), limit))
            out_lines.extend(rows_k[i] for i in pick)
        else:
            out_lines.extend(rows_k)

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with out_jsonl.open("w", encoding="utf-8", newline="\n") as fh:
        for raw, _ in out_lines:
            fh.write(raw + "\n")

    fps = sorted({fp for _, fp in out_lines})
    manifest = DatasetManifest(
        mode=mode,
        since=since or None,
        replay_ratio=replay_ratio if mode == "replay" else None,
        new_upsample=new_upsample if mode == "replay" else 1,
        seed=seed,
        total_rows=len(out_lines),
        unique_row_fingerprints=len(fps),
        increment_rows=new_count if mode == "replay" else (len(out_lines) if mode == "delta" else None),
        replay_rows=replay_count if mode == "replay" else None,
        train_jsonl_sha256=file_sha256(out_jsonl),
        shards=shard_meta,
        row_fingerprints=fps,
    )
    manifest_path = out_jsonl.with_suffix(out_jsonl.suffix + ".manifest.json")
    manifest_path.write_text(manifest.model_dump_json(indent=2) + "\n", encoding="utf-8", newline="\n")
    return manifest


def verify_data(data_dir: Path) -> tuple[bool, str]:
    """Validate EVERY train, validation, and eval JSONL row declaratively via Pydantic v2 + check leakage."""
    lines: list[str] = []
    ok = True
    total_train = 0
    total_schema_errs = 0
    by_rev: Counter[str] = Counter()
    train_ids: set[str] = set()
    train_prompts: set[str] = set()
    id_dups = 0
    err_samples: list[str] = []

    lines.append("=== Training Data Pydantic Schema & Shard Verification ===")
    for cat in CATEGORIES:
        cat_dir = data_dir / cat
        shards = shard_files(cat_dir)
        readme = cat_dir / "README.md"
        if not shards:
            lines.append(f"  [FAIL] {cat:24s}: no *.jsonl shards found")
            ok = False
            continue
        n = bad = tools_n = prefix_n = multi_n = 0
        shard_desc = []
        for sp in shards:
            sn = 0
            with sp.open("r", encoding="utf-8") as fh:
                for lineno, raw in enumerate(fh, 1):
                    if not raw.strip():
                        continue
                    try:
                        row = parse_training_row(json.loads(raw))
                    except (json.JSONDecodeError, ValidationError) as exc:
                        bad += 1
                        total_schema_errs += 1
                        if len(err_samples) < 5:
                            err_samples.append(f"{cat}/{sp.name}:{lineno}: {str(exc).splitlines()[0][:140]}")
                        continue
                    sn += 1
                    n += 1
                    if row.id in train_ids:
                        id_dups += 1
                    train_ids.add(row.id)
                    prompt = row.first_user_prompt()
                    if len(prompt) >= 40:
                        train_prompts.add(hashlib.sha1(prompt.encode("utf-8")).hexdigest())
                    if row.tools:
                        tools_n += 1
                    if isinstance(row, PrefixExitRow):
                        prefix_n += 1
                    if len(row.turns) > 2:
                        multi_n += 1
            by_rev[shard_revision(sp)] += sn
            shard_desc.append(f"{shard_revision(sp)}:{sn}")
        total_train += n
        status = "PASS" if (bad == 0 and readme.is_file()) else "FAIL"
        if status == "FAIL":
            ok = False
        lines.append(
            f"  [{status}] {cat:24s}: {n:4d} rows ({', '.join(shard_desc)}) | tools={tools_n:3d} prefix={prefix_n:3d} multi={multi_n:3d} | schema_err={bad} README={'ok' if readme.is_file() else 'MISSING'}"
        )

    # Validate validation splits with Pydantic too
    val_dir = data_dir / "validation"
    val_files = sorted(val_dir.glob("val*.jsonl")) if val_dir.is_dir() else []
    val_rows = val_bad = 0
    for vf in val_files:
        for lineno, raw in enumerate(vf.read_text(encoding="utf-8").splitlines(), 1):
            if not raw.strip():
                continue
            try:
                parse_training_row(json.loads(raw))
                val_rows += 1
            except (json.JSONDecodeError, ValidationError) as exc:
                val_bad += 1
                if len(err_samples) < 5:
                    err_samples.append(f"validation/{vf.name}:{lineno}: {str(exc).splitlines()[0][:140]}")
    if val_bad:
        ok = False

    # Validate held-out eval suites with EvalTaskRow + check leakage
    eval_dir = data_dir / "eval_suites"
    eval_ids: set[str] = set()
    eval_prompts: set[str] = set()
    eval_files = sorted(eval_dir.glob("*.jsonl")) if eval_dir.is_dir() else []
    eval_bad = 0
    for ef in eval_files:
        for lineno, raw in enumerate(ef.read_text(encoding="utf-8").splitlines(), 1):
            if not raw.strip():
                continue
            try:
                erow = EvalTaskRow.model_validate(json.loads(raw))
            except (json.JSONDecodeError, ValidationError) as exc:
                eval_bad += 1
                if len(err_samples) < 5:
                    err_samples.append(f"eval_suites/{ef.name}:{lineno}: {str(exc).splitlines()[0][:140]}")
                continue
            eval_ids.add(erow.id)
            pr = erow.first_user_prompt()
            if len(pr) >= 40:
                eval_prompts.add(hashlib.sha1(pr.encode("utf-8")).hexdigest())
    if eval_bad:
        ok = False

    id_overlap = len(train_ids & eval_ids)
    prompt_overlap = len(train_prompts & eval_prompts)
    leak_status = "PASS" if (id_overlap == 0 and prompt_overlap == 0) else "FAIL"
    if leak_status == "FAIL":
        ok = False

    lines.append("----------------------------------------------------------")
    lines.append(f"  Total train rows      : {total_train:,} (schema_err={total_schema_errs}, upsampled IDs={id_dups})")
    lines.append(f"  By shard revision     : {dict(sorted(by_rev.items()))}")
    lines.append(f"  Validation splits     : {len(val_files)} files ({val_rows:,} rows, schema_err={val_bad})")
    lines.append(f"  Held-out eval suites  : {len(eval_files)} files ({len(eval_ids):,} IDs, schema_err={eval_bad})")
    lines.append(f"  [{leak_status}] Held-out leakage : ID overlap={id_overlap}, prompt overlap={prompt_overlap}")
    for sample in err_samples:
        lines.append(f"  [ERR] {sample}")
    return ok, "\n".join(lines)


class AssembleMode(StrEnum):
    full = "full"
    delta = "delta"
    replay = "replay"


app = typer.Typer(
    add_completion=False,
    no_args_is_help=True,
    help="Manage immutable incremental shards, assemble train.jsonl, and validate via Pydantic v2.",
)


@app.command()
def partition(
    src: Annotated[Path, typer.Option("--src", help="Source unified train.jsonl path.")],
    base: Annotated[
        Path | None, typer.Option("--base", help="Previous base train.jsonl; delta rows go to --shard.")
    ] = None,
    shard: Annotated[str, typer.Option("--shard", help="Target shard name (e.g. 00_base or 01_p4zh).")] = "00_base",
    data_dir: Annotated[Path, typer.Option("--data-dir", help="Target data root directory.")] = Path("data"),
) -> None:
    """Partition JSONL into immutable category shards (`00_base.jsonl`, `01_<inc>.jsonl`)."""
    summary = partition_dataset(
        resolve_path(src),
        resolve_path(data_dir),
        shard_name=shard,
        base_jsonl=resolve_path(base) if base else None,
    )
    for cat, d in summary.items():
        typer.echo(f"  {cat:24s}: {d}")
    typer.echo(f"TOTAL partitioned: {sum(v for d in summary.values() for v in d.values()):,}")


@app.command()
def assemble(
    data_dir: Annotated[Path, typer.Option("--data-dir", help="Data root directory.")] = Path("data"),
    out: Annotated[Path, typer.Option("--out", help="Output unified train.jsonl path.")] = Path(
        "runs/assembled/train.jsonl"
    ),
    mode: Annotated[AssembleMode, typer.Option("--mode", help="Assembly strategy.")] = AssembleMode.full,
    since: Annotated[str, typer.Option("--since", help="Increment shard prefix for delta/replay (e.g. 01_p4zh).")] = "",
    replay_ratio: Annotated[
        float, typer.Option("--replay-ratio", min=0.0, max=1.0, help="Fraction of prior shards to replay.")
    ] = 0.20,
    new_upsample: Annotated[
        int, typer.Option("--new-upsample", min=1, help="Upsample factor for increment rows in replay mode.")
    ] = 1,
    seed: Annotated[int, typer.Option("--seed", help="Deterministic seed for replay sampling.")] = 42,
    categories: Annotated[str, typer.Option("--categories", help="Optional comma-separated category subset.")] = "",
    exclude_groups: Annotated[
        str,
        typer.Option(
            "--exclude-groups",
            help="Optional comma-separated group/kind prefixes to drop without mutating immutable shards (e.g. toolexit,fastexit,tooldirect,writexit,listexit,cotexit).",
        ),
    ] = "",
    exclude_ids: Annotated[
        str,
        typer.Option(
            "--exclude-ids",
            help="Optional comma-separated row ID prefixes to drop (e.g. r1-anc-sub-yield-).",
        ),
    ] = "",
    cap_groups: Annotated[
        str,
        typer.Option(
            "--cap-groups",
            help="Optional comma-separated group caps `prefix=N` (e.g. toolbatch=90) sampled deterministically by --seed.",
        ),
    ] = "",
) -> None:
    """Assemble data/*/*.jsonl shards into unified train.jsonl + Pydantic sidecar manifest."""
    cats = [c.strip() for c in categories.split(",") if c.strip()] or None
    excl_g = [x.strip() for x in exclude_groups.split(",") if x.strip()] or None
    excl_i = [x.strip() for x in exclude_ids.split(",") if x.strip()] or None
    cap_g: dict[str, int] = {}
    for item in cap_groups.split(","):
        if "=" in item:
            k, v = item.split("=", 1)
            if k.strip() and v.strip().isdigit():
                cap_g[k.strip()] = int(v.strip())
    mode_map: dict[AssembleMode, Literal["full", "delta", "replay"]] = {
        AssembleMode.full: "full",
        AssembleMode.delta: "delta",
        AssembleMode.replay: "replay",
    }
    m = assemble_dataset(
        resolve_path(data_dir),
        resolve_path(out),
        mode=mode_map[mode],
        since=since,
        replay_ratio=replay_ratio,
        new_upsample=new_upsample,
        seed=seed,
        categories=cats,
        exclude_groups=excl_g,
        exclude_ids=excl_i,
        cap_groups=cap_g or None,
    )
    typer.echo(
        f"Assembled [{m.mode}] {m.total_rows:,} rows ({len(m.shards)} shards) -> {resolve_path(out)}"
        + (f" (new={m.increment_rows}, replay={m.replay_rows})" if m.mode == "replay" else "")
    )


@app.command()
def verify(
    data_dir: Annotated[Path, typer.Option("--data-dir", help="Data root directory.")] = Path("data"),
) -> None:
    """Validate all train/val/eval schemas with Pydantic v2 and check held-out leakage."""
    ok, report = verify_data(resolve_path(data_dir))
    typer.echo(report)
    raise typer.Exit(code=0 if ok else 1)


def main() -> None:
    app()


if __name__ == "__main__":
    main()
