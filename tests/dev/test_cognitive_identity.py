"""Qualified cognitive identities and explicit analyzer coverage diagnostics."""

from types import SimpleNamespace

from pyrite.devtools import cognitive, complexity

PATH = "src/pyrite/sample.py"


def _routine(name, line, cc=1):
    return complexity.Routine(PATH, line, 0, name, cc)


def _function(name, start, end, score=0):
    return SimpleNamespace(name=name, line_start=start, line_end=end, complexity=score)


def test_qualified_names_prevent_wrong_class_match():
    routines = [_routine("A.run", 3), _routine("B.run", 8)]
    rows = cognitive._file_rows(PATH, [_function("B::run", 2, 10)], routines)
    assert rows[0]["radon_match"] == "B.run"
    assert rows[0]["identity"] == {"path": PATH, "name": "B.run"}
    assert rows[0]["identity_stability"] == "unique"
    assert rows[0]["match_candidates"] == ["B.run"]


def test_collisions_are_not_resolved_by_source_order():
    routines = [_routine("x", 3), _routine("x#2", 8)]
    functions = [_function("x", 2, 10), _function("x", 7, 10), _function("missing", 1, 10)]
    rows = cognitive._file_rows(PATH, functions, routines)
    assert [row["match_status"] for row in rows] == [
        "ambiguous_candidates",
        "duplicate_claim",
        "no_candidate",
    ]
    assert all(row["identity"] is None and row["cc"] is None for row in rows)
    coverage = cognitive._coverage({PATH: routines}, rows, set())
    assert coverage["unmatched_radon_counts"] == {"match_conflict": 2}
    assert rows[0]["match_candidates"] == ["x", "x#2"]


def test_duplicate_exact_analyzer_records_refuse_both_claims():
    routines = [_routine("x", 3)]
    function = _function("x", 2, 5)
    rows = cognitive._file_rows(PATH, [function, function], routines)
    assert [row["match_status"] for row in rows] == ["duplicate_claim"] * 2
    assert all(row["radon_match"] is None for row in rows)


def test_repeated_names_are_flagged_even_for_first_occurrence():
    routines = [_routine("A.x", 3), _routine("A.x#2", 8), _routine("A.x.inner", 10)]
    functions = [_function("A::x", 2, 5), _function("A::x", 7, 12)]
    rows = cognitive._file_rows(PATH, functions, routines)
    assert [row["radon_match"] for row in rows] == ["A.x", "A.x#2"]
    assert [row["identity_stability"] for row in rows] == ["ordinal", "ordinal"]
    coverage = cognitive._coverage({PATH: routines}, rows, set())
    assert coverage["unmatched_radon_details"] == [
        {
            "path": PATH,
            "name": "A.x.inner",
            "lineno": 10,
            "col": 0,
            "cc": 1,
            "reason": "nested_in_matched",
            "enclosing_radon_match": "A.x#2",
        }
    ]


def test_nested_coverage_requires_lexical_ancestry_and_range():
    routines = [
        _routine("outer", 2),
        _routine("outer.inner", 4),
        _routine("outer.inner.child", 6, 27),
        _routine("unrelated", 7),
        _routine("outer.outside", 20),
    ]
    functions = [_function("outer", 1, 12), _function("outer::inner", 3, 9)]
    rows = cognitive._file_rows(PATH, functions, routines)
    coverage = cognitive._coverage({PATH: routines}, rows, set())
    assert coverage["unmatched_radon_counts"] == {"nested_in_matched": 1, "unexplained": 2}
    nested = coverage["unmatched_radon_details"][0]
    assert nested["enclosing_radon_match"] == "outer.inner"
    assert nested["cc"] == 27
    assert "cognitive" not in nested
    failed = cognitive._coverage({PATH: routines}, [], {PATH})
    assert failed["unmatched_radon_counts"] == {"scan_failed": 5}


def test_unique_identity_survives_unrelated_line_insertions():
    first = cognitive._file_rows(PATH, [_function("A::run", 2, 5)], [_routine("A.run", 3)])
    second = cognitive._file_rows(PATH, [_function("A::run", 12, 15)], [_routine("A.run", 13)])
    assert first[0]["identity"] == second[0]["identity"]
    assert first[0]["line_start"] != second[0]["line_start"]


def test_analyzer_nested_classes_and_decorated_async_functions(tmp_path):
    path = tmp_path / PATH
    path.parent.mkdir(parents=True)
    path.write_text(
        "class A:\n"
        "    class B:\n"
        "        @staticmethod\n"
        "        async def run(x):\n"
        "            if x:\n"
        "                return x\n"
        "class C:\n"
        "    def run(self):\n"
        "        return 0\n"
        "@decorate\n"
        "async def outer(x):\n"
        "    async def inner():\n"
        "        if x:\n"
        "            return x\n"
        "    return inner\n"
    )
    scan = complexity.scan(tmp_path, maintainability=False)
    report = cognitive.build_cognitive_report(tmp_path, scan, top=20)
    assert not report["failures"]
    assert report["schema"] == 2
    matched = {row["radon_match"] for row in report["per_routine"]}
    assert {"C.run", "outer"} <= matched
    # Nested-class coverage depends on the analyzer's emitted qualification.
    # Never assign the nested class method to the unrelated C.run definition.
    nested_rows = [row for row in report["per_routine"] if row["line_start"] < 7]
    assert all(row["radon_match"] in (None, "A.B.run") for row in nested_rows)
    details = {row["name"]: row for row in report["coverage"]["unmatched_radon_details"]}
    assert details["outer.inner"]["reason"] == "nested_in_matched"
    if "A.B.run" not in matched:
        assert details["A.B.run"]["reason"] == "unexplained"


def test_duplicate_suggestion_records_are_not_silently_overwritten(tmp_path):
    path = tmp_path / PATH
    path.parent.mkdir(parents=True)
    path.write_text("def f():\n    pass\n")
    row = {"path": PATH, "name": "f", "line_start": 1, "line_end": 2}
    function = _function("f", 1, 2)

    def analyze(_source, **_kwargs):
        return SimpleNamespace(functions=[function, function])

    failures = cognitive._add_suggestions(tmp_path, [row], analyze)
    assert failures == [f"{PATH}:1: suggestion identity changed"]
    assert "suggestions" not in row
