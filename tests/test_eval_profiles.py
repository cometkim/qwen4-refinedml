"""Unit tests for fast specialist eval sub-suites and profiles in `refinedml/eval/cli.py`."""

from __future__ import annotations

from refinedml.eval.cli import CORE_KIND_SUBSUITES, SCORE_PROFILES, SUITE_INFO, SUITE_PROFILES, expand_suite_list


def test_specialist_profiles_expand_cleanly_without_duplicates() -> None:
    assert expand_suite_list("t1-fast", SUITE_PROFILES) == [
        "core-trans",
        "translit",
        "euro6",
        "jaclean-pp0",
        "sandglass-a",
    ]
    assert expand_suite_list("t2-fast", SUITE_PROFILES) == [
        "core-long",
        "toolbatch",
        "rpgbatch",
        "cotstress",
        "insttrans-a",
    ]
    assert expand_suite_list("t1-fast,euro6,t2-fast", SUITE_PROFILES).count("euro6") == 1
    assert expand_suite_list("t1-fast", SCORE_PROFILES) == ["metricx-trans", "translit", "euro6", "jaclean", "ibench"]
    assert expand_suite_list("t2-fast", SCORE_PROFILES) == ["metricx-ldoc", "toolbatch", "rpgbatch", "cotstress", "ibench"]


def test_core_kind_subsuites_partition_eval_kinds_cleanly() -> None:
    seen: list[str] = []
    for kinds_csv in CORE_KIND_SUBSUITES.values():
        seen.extend(k.strip() for k in kinds_csv.split(",") if k.strip())
    assert len(seen) == len(set(seen)), "Core sub-suites must not overlap"
    assert set(seen) == {"trans", "instr", "ldoc", "batch", "multi", "general", "math", "hmath", "hcode", "logic"}
    for name in (*CORE_KIND_SUBSUITES, *SUITE_PROFILES):
        assert name in SUITE_INFO
