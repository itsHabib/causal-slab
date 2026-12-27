#!/usr/bin/env python3
"""Install ContextMMU in this checkout, verify MCP, optionally register one client."""

import argparse
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import venv

ROOT = Path(__file__).resolve().parent
SAMPLE = ROOT / "examples/dispatch/pkg"


def run(command, **kwargs):
    return subprocess.run(command, check=True, text=True, **kwargs)


def environment(backend):
    location = ROOT / "target" / f"mcp-{backend}"
    if location.resolve() != location:
        raise ValueError(f"refusing a symlinked installation path: {location}")
    marker = location / ".context-mmu"
    identity = f"{location}\n{sys.version_info.major}.{sys.version_info.minor}\n"
    if location.exists():
        if not marker.is_file() or marker.read_text(encoding="utf-8") != identity:
            raise ValueError(f"unrecognized environment or changed Python at {location}. "
                             "Move it aside and retry.")
    else:
        location.mkdir(parents=True)
        marker.write_text(identity, encoding="utf-8")
    python = location / "bin/python"
    # Re-run the standard bootstrap in the owned environment. An interrupted
    # ensurepip can leave both bin/python and pyvenv.cfg but no usable pip.
    venv.EnvBuilder(with_pip=True, symlinks=True).create(location)
    return python


def install(backend):
    import tomllib

    python = environment(backend)
    metadata = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    extras = metadata["project"]["optional-dependencies"]
    wheels = [*extras["mcp"], *extras["compiler"], *extras["bpe"]]
    if backend == "rust":
        wheels.append("maturin==1.16.0")
    pip = [python, "-I", "-m", "pip", "--disable-pip-version-check", "install", "--quiet"]
    run([*pip, "--only-binary=:all:", *wheels], cwd=ROOT)
    if backend == "rust":
        with TemporaryDirectory(dir=ROOT / "target") as dist:
            run([python.with_name("maturin"), "build", "--locked", "--release",
                 "--interpreter", python, "--out", dist, "-j", "1"],
                cwd=ROOT, env={**os.environ, "CARGO_BUILD_JOBS": "1"})
            wheel, = Path(dist).glob("context_mmu-*.whl")
            run([*pip, "--no-deps", "--force-reinstall", wheel], cwd=ROOT)
    else:
        # The normal wheel includes PyO3. Copy only source into this private
        # environment so an existing development extension cannot shadow it.
        site = run([python, "-I", "-c", "import sysconfig; print(sysconfig.get_path('purelib'))"],
                   stdout=subprocess.PIPE).stdout.strip()
        package = Path(site) / "context_mmu"
        if not package.resolve().is_relative_to(python.parent.parent):
            raise ValueError("expected site-packages inside the managed environment")
        package.mkdir(exist_ok=True)
        for path in (ROOT / "context_mmu").glob("*.py"):
            shutil.copyfile(path, package / path.name)
        shutil.copyfile(ROOT / "THIRD_PARTY_NOTICES.txt", package / "THIRD_PARTY_NOTICES.txt")
    run([python, "-I", "-m", "pip", "--disable-pip-version-check", "check"])
    return python


def register(client, name, command, root):
    if client == "codex":
        listed = run(["codex", "mcp", "list", "--json"], cwd=ROOT, stdout=subprocess.PIPE)
        entries = json.loads(listed.stdout)
        for entry in entries:
            if entry["name"] != name:
                continue
            transport = entry["transport"]
            if (entry["enabled"] and transport["type"] == "stdio" and
                    [transport["command"], *transport["args"]] == command):
                print(f"Codex already has {name} with the requested command.")
                return
            raise ValueError(f"Codex already has a different entry named {name}. Choose --name.")
        run(["codex", "mcp", "add", name, "--", *command], cwd=ROOT)
        return
    if client == "claude":
        # Claude refuses duplicate local names. Do not health-check or start
        # an unknown existing server to inspect it.
        run(["claude", "mcp", "add", "--transport", "stdio", "--scope", "local",
             name, "--", *command], cwd=root)
        return
    print("Client settings unchanged. Start this stdio server from an MCP client with")
    print(shlex.join(command))


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--client", choices=("none", "codex", "claude"), default="none",
                        help="Codex user settings or Claude Code local project settings (default neither)")
    parser.add_argument("--root", type=Path, default=SAMPLE, help="fixed source directory (default sample)")
    parser.add_argument("--name", default="context-mmu", help="client server name")
    parser.add_argument("--backend", choices=("auto", "rust", "python"), default="auto",
                        help="auto builds Rust when Cargo is available")
    parser.add_argument("--encoding", choices=("byte", "cl100k_base", "o200k_base"), default="byte")
    parser.add_argument("--ranks-path", type=Path, help="local model encoding ranks")
    args = parser.parse_args()
    if sys.version_info < (3, 11) or os.name != "posix":
        parser.error("MCP installation needs Python 3.11+ on macOS or Linux")
    if not args.root.is_dir():
        parser.error("--root must be an existing directory")
    root = args.root.resolve(strict=True)
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", args.name):
        parser.error("choose a 1–64 character server name using letters, numbers, _ or -")
    if args.client != "none" and not shutil.which(args.client):
        parser.error(f"{args.client} is missing from PATH. Omit --client for manual setup.")
    if args.backend == "auto":
        args.backend = "rust" if shutil.which("cargo") else "python"
    if args.backend == "rust" and not shutil.which("cargo"):
        parser.error("Rust needs Cargo. Install Rust or use --backend python.")
    options = []
    if args.encoding != "byte":
        if not args.ranks_path or not args.ranks_path.is_file():
            parser.error("a model encoding requires a local --ranks-path file")
        options = ["--encoding", args.encoding, "--ranks-path", str(args.ranks_path.resolve(strict=True))]
    elif args.ranks_path:
        parser.error("--ranks-path requires a model encoding")
    print(f"Installing {args.backend} in this checkout. Source root is {root}", flush=True)
    python = install(args.backend)
    run([python, "-I", "-B", ROOT / "bindings/mcp/smoke.py", args.backend, "--root", root, *options])
    command = [str(python), "-I", "-B", "-m", "context_mmu.mcp_server", "--root", str(root), *options]
    register(args.client, args.name, command, root)
    if args.client != "none":
        print(f"Restart {args.client} to discover {args.name}.")
    if root == SAMPLE and not options:
        print("Try asking your agent to call select_context with query ERR_EMPTY_BATCH, "
              "budget 512 and include_source true. Why did the request fail?")


if __name__ == "__main__":
    main()
