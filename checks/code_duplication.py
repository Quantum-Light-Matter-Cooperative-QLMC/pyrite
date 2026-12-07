"""Find duplicated function bodies across tracked Python files.

Compares functions by AST after normalizing the function name, docstrings,
parameters and local variable names, so copies with renamed locals still match.
Globals, attributes and called names are kept, so functions doing the same
thing against different collaborators stay distinct.

Usage (from the repository root):
    pixi run python checks/code_duplication.py [ROOTS...] [--min-nodes N]
        [--include-marimo] [--include-tests]
    pixi run python checks/code_duplication.py --check-reuse

Defaults: ROOTS=src, min-nodes=40, marimo cells and lazy ``__getattr__``
shims skipped. Report-only engineering diagnostic (#1467): exits 0 with any
findings, 2 (explicit skip) outside a git checkout; no physics claim. For copied blocks inside functions, pair it with
``pixi exec --spec pylint symilar -d 12 -i --ignore-imports --ignore-signatures``
over ``git ls-files -z 'src/*.py'``.
``--check-reuse`` gates a few known copies in checks that import PyRITE.
"""

import argparse
import ast
import copy
import subprocess
import sys
import warnings
from collections import defaultdict
from pathlib import Path

SKIP_NAMES = {"__getattr__", "__dir__"}


def tracked_files(roots):
    try:
        out = subprocess.run(
            ["git", "ls-files", "-z", "--", *roots],
            check=True,
            capture_output=True,
        ).stdout.decode()
    except (OSError, subprocess.CalledProcessError) as exc:
        print(f"code_duplication: needs a git checkout ({exc})", file=sys.stderr)
        raise SystemExit(2) from None
    return [Path(p) for p in out.split("\0") if p.endswith(".py")]


def is_marimo_cell(node):
    for dec in node.decorator_list:
        target = dec.func if isinstance(dec, ast.Call) else dec
        if isinstance(target, ast.Attribute) and target.attr in {"cell", "function"}:
            if isinstance(target.value, ast.Name) and target.value.id == "app":
                return True
    return False


def strip_docstrings(tree):
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Module)):
            body = node.body
            if (
                body
                and isinstance(body[0], ast.Expr)
                and isinstance(body[0].value, ast.Constant)
                and isinstance(body[0].value.value, str)
            ):
                body.pop(0)


class LocalRenamer(ast.NodeTransformer):
    """Rename parameters and assigned locals to positional placeholders."""

    def __init__(self, local_names):
        self.mapping = {n: f"v{i}" for i, n in enumerate(local_names)}

    def visit_Name(self, node):
        if node.id in self.mapping:
            node.id = self.mapping[node.id]
        return node

    def visit_arg(self, node):
        if node.arg in self.mapping:
            node.arg = self.mapping[node.arg]
        node.annotation = None
        return node

    def _rename_def(self, node):
        if node.name in self.mapping:
            node.name = self.mapping[node.name]
        self.generic_visit(node)
        return node

    visit_FunctionDef = visit_AsyncFunctionDef = visit_ClassDef = _rename_def

    def visit_ExceptHandler(self, node):
        if node.name in self.mapping:
            node.name = self.mapping[node.name]
        self.generic_visit(node)
        return node

    def visit_alias(self, node):
        bound = node.asname or node.name.split(".")[0]
        if bound in self.mapping:
            node.asname = self.mapping[bound]
        return node


def local_names(func):
    names = [a.arg for a in ast.walk(func.args) if isinstance(a, ast.arg)]
    for node in ast.walk(func):
        if isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)):
            names.append(node.id)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if node is not func:
                names.append(node.name)
        elif isinstance(node, ast.ExceptHandler) and node.name:
            names.append(node.name)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            names.extend(a.asname or a.name.split(".")[0] for a in node.names)
    seen = {}
    for n in names:
        seen.setdefault(n, None)
    return list(seen)


def fingerprint(func):
    func = copy.deepcopy(func)
    func.name = "f"
    func.decorator_list = []
    func.returns = None
    strip_docstrings(func)
    func = LocalRenamer(local_names(func)).visit(func)
    return ast.dump(func, annotate_fields=False)


# Match only known, self-contained bodies; never gate the broad similarity report.
_REUSE_PATTERNS = (
    (
        "file-sha256",
        "from pyrite._util.hashing import file_sha256",
        """def f(path):
            return hashlib.sha256(path.read_bytes()).hexdigest()
        """,
    ),
    (
        "file-sha256",
        "from pyrite._util.hashing import file_sha256",
        """def f(path):
            with path.open("rb") as stream:
                return hashlib.file_digest(stream, "sha256").hexdigest()
        """,
    ),
    (
        "spectral-l1",
        "from pyrite.validation._spectral_error import relative_l1",
        """def f(candidate, reference):
            return float(np.sum(np.abs(candidate - reference)) / np.sum(np.abs(reference)))
        """,
    ),
    (
        "spectral-max-bin",
        "from pyrite.validation._spectral_error import relative_max_bin",
        """def f(candidate, reference):
            return float(np.max(np.abs(candidate - reference)) / np.max(np.abs(reference)))
        """,
    ),
)
_REUSE_FINGERPRINTS = {
    fingerprint(ast.parse(source).body[0]): (rule, replacement)
    for rule, replacement, source in _REUSE_PATTERNS
}


def imports_pyrite(tree):
    """Include scripts that already depend on the installed runtime."""
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and not node.level and node.module:
            if node.module.split(".")[0] == "pyrite":
                return True
        elif isinstance(node, ast.Import):
            if any(alias.name.split(".")[0] == "pyrite" for alias in node.names):
                return True
    return False


def reuse_findings(path, source, tree):
    """Report known function copies with the corresponding import."""
    if not imports_pyrite(tree):
        return

    lines = source.splitlines()
    for node in ast.walk(tree):
        if not isinstance(node, ast.FunctionDef) or node.decorator_list:
            continue
        match = _REUSE_FINGERPRINTS.get(fingerprint(node))
        if match is None:
            continue
        rule, replacement = match
        prefix = f"# check-reuse: allow {rule} - "
        previous = lines[node.lineno - 2].strip() if node.lineno > 1 else ""
        if previous.startswith(prefix) and previous[len(prefix) :].strip():
            continue
        yield f"{path}:{node.lineno}: {rule}: use `{replacement}`"


def read_source(path):
    source = path.read_text(encoding="utf-8")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SyntaxWarning)
        return source, ast.parse(source, filename=str(path))


def check_reuse():
    findings = []
    for path in tracked_files(["checks"]):
        if path.is_file():
            source, tree = read_source(path)
            findings.extend(reuse_findings(path, source, tree))
    for finding in findings:
        print(finding, file=sys.stderr)
    return int(bool(findings))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("roots", nargs="*", default=["src"])
    ap.add_argument("--min-nodes", type=int, default=40)
    ap.add_argument("--include-marimo", action="store_true")
    ap.add_argument("--include-tests", action="store_true")
    ap.add_argument("--check-reuse", action="store_true")
    args = ap.parse_args()
    if args.check_reuse:
        raise SystemExit(check_reuse())

    groups = defaultdict(list)
    for path in tracked_files(args.roots):
        if not args.include_tests and path.parts[0] == "tests":
            continue
        try:
            _, tree = read_source(path)
        except (FileNotFoundError, SyntaxError, UnicodeDecodeError):
            continue
        for node in ast.walk(tree):
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            if node.name in SKIP_NAMES:
                continue
            if not args.include_marimo and is_marimo_cell(node):
                continue
            size = sum(1 for _ in ast.walk(node))
            if size < args.min_nodes:
                continue
            groups[fingerprint(node)].append((size, f"{path}:{node.lineno} ({node.name})"))

    dups = [v for v in groups.values() if len(v) > 1]
    dups.sort(key=lambda v: -v[0][0] * (len(v) - 1))
    total = 0
    for locs in dups:
        size = locs[0][0]
        total += size * (len(locs) - 1)
        print(f"[{size} nodes x{len(locs)}]")
        for _, loc in locs:
            print(f"  - {loc}")
    print(f"\n{len(dups)} groups, ~{total} redundant AST nodes")


if __name__ == "__main__":
    main()
