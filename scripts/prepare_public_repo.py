#!/usr/bin/env python3
"""Export a pristine, zero-personal-email, zero-local-path public Git repository.

Usage:
    python3 scripts/prepare_public_repo.py --name causal-slab --out ../public-release-causal-slab

What it does (without modifying the source repository):
  1. Exports only tracked files from ``HEAD`` via ``git archive`` (zero untracked
     binaries, ``target/``, ``.venv/``, or worktree artifacts).
  2. Rebrands ``pyproject.toml``, ``Cargo.toml``, ``bindings/node/package.json``,
     and ``README.md`` clone/install snippets to ``--name`` (e.g. ``causal-slab``),
     and generates a zero-overhead Python alias package (e.g. ``import causal_slab``)
     while keeping ``import ecs`` and ``import context_mmu`` 100% functional.
  3. Initializes a fresh ``main`` branch with a single squashed initial commit using
     a public ``users.noreply.github.com`` author identity (zero private emails,
     zero AI ``Co-Authored-By`` trailers, zero internal WIP commit messages).
  4. Audits 100% of exported files + git commit metadata for local paths, private
     IPs, emails, and secrets, then runs ``contracts/lock.py``, Python unit tests,
     and Node SDK unit tests on the exported tree.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tarfile

ROOT = Path(__file__).resolve().parents[1]
CONTRACT_PIN = "01ce0631e2408205935fcec9d37256d45dadcdf107292c93b7cb5056858ec4be"
DEFAULT_AUTHOR_NAME = "itsHabib"
DEFAULT_AUTHOR_EMAIL = "29766451+itsHabib@users.noreply.github.com"

# Constructed dynamically so this file itself contains zero literal local-machine paths or private identifiers.
FORBIDDEN_FILE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("local-macos-home", re.compile(r"/" + r"Users/[A-Za-z0-9._-]+")),
    ("local-macos-volume", re.compile(r"/" + r"Volumes/[A-Za-z0-9._ -]+")),
    ("local-linux-home", re.compile(r"/" + r"home/[A-Za-z0-9._-]+")),
    ("private-lan-192", re.compile(r"\b192\.168\.\d{1,3}\.\d{1,3}\b")),
    (
        "secret-key-prefix",
        re.compile(
            r"\b(?:sk-[A-Za-z0-9]{20,}|ghp_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|AIza[0-9A-Za-z_-]{30,}|AKIA[0-9A-Z]{16})\b"
        ),
    ),
)

# 16-hex-char SHA-256 prefixes of lowercased internal workspace/device tokens (zero plaintext disclosure).
FORBIDDEN_TOKEN_SHA256_16 = frozenset({
    "d6a4397f1c3976e5",
    "edaa81031a163980",
    "15a0f0ae99d5c15c",
    "0869aab8aa2097d6",
    "461f9a66184a1326",
    "a830cbfa5bd8e768",
    "f46c0b2d65f61365",
    "418b81ea1aaaf9fa",
    "ddea47438ab6c26e",
    "f6671ce106a7805f",
})
TOKEN_SCAN_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{4,40}")

ALLOWED_EMAIL_DOMAINS = frozenset({
    "users.noreply.github.com",
    "example.com",
    "example.org",
})
EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@([A-Za-z0-9.-]+\.[A-Za-z]{2,})\b")


def _validate_repo_name(raw: str) -> str:
    name = raw.strip().lower()
    if not re.fullmatch(r"[a-z][a-z0-9-]{1,48}[a-z0-9]", name):
        raise ValueError(f"Invalid repository/package name {raw!r}; expected lowercase letters, digits, hyphens.")
    return name


def _py_module_slug(repo_name: str) -> str:
    return repo_name.replace("-", "_")


def _export_head_tree(out_dir: Path) -> None:
    archive = subprocess.check_output(["git", "archive", "--format=tar", "HEAD"], cwd=ROOT)
    out_dir.mkdir(parents=True, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(archive), mode="r:") as tf:
        tf.extractall(out_dir, filter="data")


def _rebrand_tree(
    out_dir: Path,
    *,
    repo_name: str,
    github_owner: str,
    npm_name: str,
    exclude_cloud: bool,
) -> dict[str, object]:
    repo_url = f"https://github.com/{github_owner}/{repo_name}"
    old_url = "https://github.com/itsHabib/context-mmu"
    py_slug = _py_module_slug(repo_name)

    if exclude_cloud:
        for rel in (
            "ecs/service.py",
            "docs/ECS-COMMERCIAL-SERVICE.md",
            "lab/ecs/commercial.html",
            "lab/ecs/commercial_preview_fixture.json",
            "lab/ecs/engine-client.js",
            "tests/test_ecs_native_and_service.py",
        ):
            target = out_dir / rel
            if target.exists():
                target.unlink()

    # 1. pyproject.toml
    pyproject_path = out_dir / "pyproject.toml"
    py_text = pyproject_path.read_text(encoding="utf-8")
    py_text = re.sub(r'(?m)^name\s*=\s*"[^"]+"', f'name = "{repo_name}"', py_text, count=1)
    py_text = py_text.replace(old_url, repo_url)

    alias_created = False
    if py_slug not in {"ecs", "context_mmu"} and not (out_dir / py_slug).exists():
        alias_dir = out_dir / py_slug
        alias_dir.mkdir(parents=True, exist_ok=True)
        (alias_dir / "__init__.py").write_text(
            f'"""Public package alias ``{py_slug}`` re-exporting ``ecs`` (Epistemic Causal Slab)."""\n\n'
            "from ecs import *\n"
            "from ecs import __all__, __version__\n",
            encoding="utf-8",
        )
        (alias_dir / "__main__.py").write_text(
            f'"""``python3 -m {py_slug}`` CLI entrypoint (forwards to ``ecs.__main__``)."""\n\n'
            "import sys\n"
            "from ecs.__main__ import main\n\n"
            'if __name__ == "__main__":\n'
            "    sys.exit(main())\n",
            encoding="utf-8",
        )
        py_text = py_text.replace(
            'packages = ["ecs", "context_mmu"]',
            f'packages = ["ecs", "context_mmu", "{py_slug}"]',
        )
        py_text = py_text.replace(
            'python-packages = ["ecs"]',
            f'python-packages = ["ecs", "{py_slug}"]',
        )
        if repo_name not in {"ecs", "context-mmu"}:
            py_text = py_text.replace(
                'ecs = "ecs.__main__:main"\n',
                f'{repo_name} = "ecs.__main__:main"\necs = "ecs.__main__:main"\n',
            )
        alias_created = True
    pyproject_path.write_text(py_text, encoding="utf-8")

    # 2. Cargo.toml
    cargo_path = out_dir / "Cargo.toml"
    if cargo_path.is_file():
        cargo_path.write_text(cargo_path.read_text(encoding="utf-8").replace(old_url, repo_url), encoding="utf-8")

    # 3. bindings/node/package.json
    pkg_json_path = out_dir / "bindings" / "node" / "package.json"
    if pkg_json_path.is_file():
        pkg_data = json.loads(pkg_json_path.read_text(encoding="utf-8"))
        pkg_data["name"] = npm_name
        pkg_data["repository"] = {
            "type": "git",
            "url": f"git+{repo_url}.git",
            "directory": "bindings/node",
        }
        pkg_data["homepage"] = f"{repo_url}#readme"
        pkg_data["bugs"] = {"url": f"{repo_url}/issues"}
        pkg_json_path.write_text(json.dumps(pkg_data, indent=2) + "\n", encoding="utf-8")

    # 4. README.md clone URLs & dual-import hint
    readme_path = out_dir / "README.md"
    if readme_path.is_file():
        rm = readme_path.read_text(encoding="utf-8")
        rm = rm.replace(old_url, repo_url)
        rm = rm.replace("cd context-mmu", f"cd {repo_name}")
        if alias_created:
            rm = rm.replace(
                "`import ecs` and `import context_mmu` both work out of the box",
                f"`pip install {repo_name}` exposes `import {py_slug}`, `import ecs`, and `import context_mmu` out of the box",
            )
        readme_path.write_text(rm, encoding="utf-8")

    return {
        "repo_name": repo_name,
        "repo_url": repo_url,
        "python_package": repo_name,
        "python_imports": ([py_slug] if alias_created else []) + ["ecs", "context_mmu"],
        "npm_package": npm_name,
        "alias_package_created": alias_created,
        "exclude_cloud": exclude_cloud,
    }


def _init_squashed_git_repo(
    out_dir: Path,
    *,
    repo_name: str,
    author_name: str,
    author_email: str,
) -> str:
    env = {
        **os.environ,
        "GIT_AUTHOR_NAME": author_name,
        "GIT_AUTHOR_EMAIL": author_email,
        "GIT_COMMITTER_NAME": author_name,
        "GIT_COMMITTER_EMAIL": author_email,
        "GIT_CONFIG_NOSYSTEM": "1",
    }
    subprocess.run(["git", "init", "-q", "-b", "main"], cwd=out_dir, env=env, check=True)
    subprocess.run(["git", "config", "user.name", author_name], cwd=out_dir, env=env, check=True)
    subprocess.run(["git", "config", "user.email", author_email], cwd=out_dir, env=env, check=True)
    subprocess.run(["git", "add", "-A"], cwd=out_dir, env=env, check=True)
    msg = (
        f"Initial public release of {repo_name} (v1.0.0)\n\n"
        "Epistemic Causal Slab (ECS) & ContextMMU open-source SDK:\n"
        "- PrefixStableSlab, EpistemicGraph, and HandoverCapsule virtual memory\n"
        "- Native C11 bitset stale-cone & SIMD KV-block SHA-256 kernel with pure-Python fallback\n"
        "- Zero-dependency Python & TypeScript/Node.js SDKs and Rust structural engine"
    )
    subprocess.run(["git", "commit", "-q", "-m", msg], cwd=out_dir, env=env, check=True)
    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=out_dir, text=True).strip()
    return sha


def _audit_exported_repo(out_dir: Path, *, allowed_author_email: str) -> dict[str, object]:
    tracked = subprocess.check_output(["git", "ls-files"], cwd=out_dir, text=True).splitlines()
    findings: list[str] = []

    for rel in tracked:
        fpath = out_dir / rel
        if fpath.suffix.lower() in {".png", ".jpg", ".jpeg", ".gif", ".ico", ".woff", ".woff2"}:
            continue
        raw = fpath.read_bytes()
        if b"\x00" in raw:
            findings.append(f"{rel}: unexpected binary file tracked in git")
            continue
        text = raw.decode("utf-8", errors="replace")
        for label, pattern in FORBIDDEN_FILE_PATTERNS:
            for m in pattern.finditer(text):
                findings.append(f"{rel}: forbidden {label} match {m.group(0)!r}")
        for tok in {m.group(0).lower() for m in TOKEN_SCAN_RE.finditer(text)}:
            if hashlib.sha256(tok.encode("utf-8")).hexdigest()[:16] in FORBIDDEN_TOKEN_SHA256_16:
                findings.append(f"{rel}: forbidden internal token {tok!r}")
        for em in EMAIL_RE.finditer(text):
            full_email = em.group(0)
            domain = em.group(1).lower()
            if full_email != allowed_author_email and domain not in ALLOWED_EMAIL_DOMAINS:
                findings.append(f"{rel}: unexpected email address {full_email!r}")

    log_dump = subprocess.check_output(
        ["git", "log", "--format=%H | %an <%ae> | %cn <%ce>%n%B"],
        cwd=out_dir,
        text=True,
    )
    if "Co-Authored-By" in log_dump:
        findings.append("git log: contains Co-Authored-By trailer")
    for label, pattern in FORBIDDEN_FILE_PATTERNS:
        if m := pattern.search(log_dump):
            findings.append(f"git log: forbidden {label} match {m.group(0)!r}")
    for tok in {m.group(0).lower() for m in TOKEN_SCAN_RE.finditer(log_dump)}:
        if hashlib.sha256(tok.encode("utf-8")).hexdigest()[:16] in FORBIDDEN_TOKEN_SHA256_16:
            findings.append(f"git log: forbidden internal token {tok!r}")
    for em in EMAIL_RE.finditer(log_dump):
        if em.group(0) != allowed_author_email and em.group(1).lower() not in ALLOWED_EMAIL_DOMAINS:
            findings.append(f"git log: unexpected commit email {em.group(0)!r}")

    for required in ("LICENSE", "README.md", "CONTRIBUTING.md", "pyproject.toml", ".github/workflows/ci.yml"):
        if not (out_dir / required).is_file():
            findings.append(f"missing required open-source file: {required}")

    if findings:
        raise RuntimeError("Public hygiene audit FAILED:\n  - " + "\n  - ".join(findings))

    return {"tracked_files": len(tracked), "hygiene_findings": 0}


def _verify_exported_repo(out_dir: Path, *, py_imports: list[str]) -> dict[str, object]:
    py = sys.executable

    # 1. Sealed behavioral contract
    ctx_files = [
        str(p.relative_to(out_dir))
        for p in sorted((out_dir / "context_mmu").glob("*.py"))
        if p.name not in {"__init__.py", "arena.py"}
    ]
    subprocess.run(
        [py, "contracts/lock.py", "verify", "contracts/contract.py", "context_mmu/arena.py", *ctx_files, "--pin", CONTRACT_PIN],
        cwd=out_dir,
        check=True,
        stdout=subprocess.DEVNULL,
    )

    # 2. Import check across all exposed Python package names
    import_stmt = "; ".join(f"import {mod}" for mod in py_imports) + "; assert ecs.ECS().step_prompt(query='ok').kv.total_blocks >= 1"
    subprocess.run([py, "-B", "-c", import_stmt], cwd=out_dir, check=True)

    # 3. Full Python unittest suite (compiles libecs_native into out_dir/ecs/ automatically, then clean up untracked binary)
    py_proc = subprocess.run(
        [py, "-B", "-m", "unittest", "discover", "-s", "tests"],
        cwd=out_dir,
        capture_output=True,
        text=True,
        check=True,
    )
    for lib in (out_dir / "ecs").glob("libecs_native.*"):
        lib.unlink()

    # 4. Zero-dependency Node ECS SDK tests
    node_tests_ran = False
    if shutil.which("node") and (out_dir / "bindings/node/test_ecs.mjs").is_file():
        subprocess.run(
            ["node", "--test", "bindings/node/test_ecs.mjs"],
            cwd=out_dir,
            check=True,
            stdout=subprocess.DEVNULL,
        )
        node_tests_ran = True

    # Ensure working tree is still 100% clean after verification
    dirty = subprocess.check_output(["git", "status", "--porcelain"], cwd=out_dir, text=True).strip()
    if dirty:
        raise RuntimeError(f"Exported git working tree dirty after verification:\n{dirty}")

    m = re.search(r"Ran (\d+) tests", py_proc.stderr)
    return {
        "contract_lock_verified": True,
        "python_tests_passed": int(m.group(1)) if m else True,
        "node_ecs_sdk_tests_passed": node_tests_ran,
        "working_tree_clean": True,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True, help="Chosen public repo & PyPI package name (e.g. causal-slab)")
    ap.add_argument("--out", required=True, type=Path, help="Destination folder outside this checkout")
    ap.add_argument("--github-owner", default="itsHabib", help="Target GitHub user or org (default: itsHabib)")
    ap.add_argument("--npm-name", default=None, help="npm package name (default: same as --name)")
    ap.add_argument("--author-name", default=DEFAULT_AUTHOR_NAME, help="Public git commit author name")
    ap.add_argument("--author-email", default=DEFAULT_AUTHOR_EMAIL, help="Public git commit author email")
    ap.add_argument("--allow-custom-email", action="store_true", help="Allow a non-noreply public domain email")
    ap.add_argument("--exclude-cloud", action="store_true", help="Omit optional ecs/service.py & commercial console")
    ap.add_argument("--skip-verify", action="store_true", help="Skip running unittest/contract suite on exported repo")
    ap.add_argument("--force", action="store_true", help="Replace --out if it already exists")
    args = ap.parse_args(argv)

    repo_name = _validate_repo_name(args.name)
    npm_name = args.npm_name or repo_name

    if not args.allow_custom_email and not args.author_email.endswith("@users.noreply.github.com"):
        raise SystemExit(
            f"Refusing non-noreply author email {args.author_email!r} (pass --allow-custom-email for an intentional public domain email)."
        )

    out_dir = args.out.expanduser().resolve()
    if out_dir == ROOT or ROOT in out_dir.parents or out_dir in ROOT.parents:
        raise SystemExit(f"--out ({out_dir}) must be outside the source repository ({ROOT}).")

    if out_dir.exists():
        if not args.force:
            raise SystemExit(f"Destination {out_dir} already exists (pass --force to replace).")
        shutil.rmtree(out_dir)

    _export_head_tree(out_dir)
    rebrand_meta = _rebrand_tree(
        out_dir,
        repo_name=repo_name,
        github_owner=args.github_owner,
        npm_name=npm_name,
        exclude_cloud=args.exclude_cloud,
    )
    commit_sha = _init_squashed_git_repo(
        out_dir,
        repo_name=repo_name,
        author_name=args.author_name,
        author_email=args.author_email,
    )
    audit_meta = _audit_exported_repo(out_dir, allowed_author_email=args.author_email)
    verify_meta = (
        {"skipped": True}
        if args.skip_verify
        else _verify_exported_repo(out_dir, py_imports=list(rebrand_meta["python_imports"]))  # type: ignore[arg-type]
    )

    summary = {
        "status": "READY_FOR_PUBLIC_RELEASE",
        "output_dir": str(out_dir),
        "initial_commit_sha": commit_sha,
        "author": f"{args.author_name} <{args.author_email}>",
        **rebrand_meta,
        **audit_meta,
        "verification": verify_meta,
        "publish_commands_when_approved": [
            f"cd {out_dir}",
            f"gh repo create {args.github_owner}/{repo_name} --public --source=. --remote=origin --push",
        ],
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
