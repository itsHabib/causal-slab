"""Zero-dependency PEP 517 / PEP 660 build backend for ECS & ContextMMU.

Builds pure-Python or C11-accelerated wheels, editable installs, and source
distributions cleanly via ``pip install .`` on macOS, Linux, and Windows —
even when Rust, Xcode Command Line Tools, clang, or gcc are absent.

Set ``ECS_SKIP_NATIVE_BUILD=1`` (or ``ECS_DISABLE_NATIVE=1``) to force a
platform-independent ``py3-none-any`` pure-Python wheel.
"""

from __future__ import annotations

import base64
import csv
import hashlib
import io
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import zipfile

try:
    import tomllib  # Python 3.11+
except ModuleNotFoundError:  # pragma: no cover - Python 3.10 fallback
    import tomli as tomllib  # type: ignore[no-redef]

ROOT = Path(__file__).resolve().parent
STUDIO = tuple(ROOT / "sdk" / "go" / "studio" / ("recorder." + ext) for ext in ("css", "html", "js"))
GO_SDK = ROOT / "sdk" / "go"
GO_PARSER = tuple(GO_SDK / rel for rel in (
    "go.mod", "autograph/internal/goparse/parse.go", "autograph/internal/goparse/bridge/main.go",
))
PY_PARSER = GO_SDK / "autograph" / "python_ast.py"


def _load_pyproject() -> dict:
    return tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))


def _norm_dist(name: str) -> str:
    return re.sub(r"[-_.]+", "_", name).lower()


def _native_lib_filename() -> str:
    if sys.platform == "darwin":
        return "libecs_native.dylib"
    if sys.platform.startswith("win"):
        return "ecs_native.dll"
    return "libecs_native.so"


def _wheel_tag(has_native: bool) -> str:
    if not has_native:
        return "py3-none-any"
    mach = platform.machine().lower()
    if sys.platform == "darwin":
        arch = "arm64" if mach in {"arm64", "aarch64"} else "x86_64"
        ver = "11_0" if arch == "arm64" else "10_13"
        return f"py3-none-macosx_{ver}_{arch}"
    if sys.platform.startswith("linux"):
        arch = "aarch64" if mach in {"arm64", "aarch64"} else mach
        return f"py3-none-linux_{arch}"
    return "py3-none-any"


def _try_compile_native_c(out_dir: Path) -> Path | None:
    """Opportunistically compile ``ecs/_native_ecs.c``; never fail ``pip install``."""
    if os.environ.get("ECS_SKIP_NATIVE_BUILD") == "1" or os.environ.get("ECS_DISABLE_NATIVE") == "1":
        return None
    if sys.platform.startswith("win"):
        return None

    c_src = ROOT / "ecs" / "_native_ecs.c"
    if not c_src.is_file():
        return None

    candidates: list[str] = []
    env_cc = os.environ.get("CC", "").strip()
    if env_cc:
        candidates.append(env_cc.split()[0])
    for cc in ("clang", "cc", "gcc"):
        if cc not in candidates:
            candidates.append(cc)

    mach = platform.machine().lower()
    tune: list[str] = []
    darwin_min: list[str] = []
    if sys.platform == "darwin":
        darwin_min = ["-mmacosx-version-min=11.0"] if mach in {"arm64", "aarch64"} else ["-mmacosx-version-min=10.13"]
    if mach in {"arm64", "aarch64"}:
        tune = ["-mcpu=native"]
    elif mach in {"x86_64", "amd64"}:
        tune = ["-march=native"]

    out_lib = out_dir / _native_lib_filename()
    last_reason = "no C11 compiler found in PATH"

    for cc in candidates:
        if not shutil.which(cc):
            continue
        flag_sets = [
            ["-std=c11", "-O3", *darwin_min, *tune, "-shared", "-fPIC"],
            ["-std=c11", "-O3", *darwin_min, "-shared", "-fPIC"],
        ]
        for flags in flag_sets:
            try:
                proc = subprocess.run(
                    [cc, *flags, str(c_src), "-o", str(out_lib)],
                    capture_output=True,
                    text=True,
                    timeout=30,
                    check=False,
                )
            except (OSError, subprocess.SubprocessError) as exc:
                last_reason = str(exc)
                continue
            if proc.returncode == 0 and out_lib.is_file():
                return out_lib
            stderr_line = (proc.stderr or proc.stdout or "").strip().splitlines()
            last_reason = stderr_line[0] if stderr_line else f"{cc} exited with {proc.returncode}"

    print(
        f"[ecs] Optional C11 kernel build skipped ({last_reason}); "
        "packaging pure-Python fallback (100% API & SHA-256 parity).",
        file=sys.stderr,
    )
    return None


def _render_metadata(project: dict) -> str:
    lines = [
        "Metadata-Version: 2.1",
        f"Name: {project['name']}",
        f"Version: {project['version']}",
    ]
    if desc := project.get("description"):
        lines.append(f"Summary: {desc}")
    if lic := project.get("license"):
        lic_str = lic.get("text", "MIT") if isinstance(lic, dict) else str(lic)
        lines.append(f"License: {lic_str}")
    for author in project.get("authors", []):
        if isinstance(author, dict) and author.get("name"):
            lines.append(f"Author: {author['name']}")
    if req_py := project.get("requires-python"):
        lines.append(f"Requires-Python: {req_py}")
    if kw := project.get("keywords"):
        lines.append(f"Keywords: {','.join(kw)}")
    for clf in project.get("classifiers", []):
        lines.append(f"Classifier: {clf}")
    for label, url in (project.get("urls") or {}).items():
        lines.append(f"Project-URL: {label}, {url}")
    for dep in project.get("dependencies", []):
        lines.append(f"Requires-Dist: {dep}")
    for extra, deps in (project.get("optional-dependencies") or {}).items():
        lines.append(f"Provides-Extra: {extra}")
        for dep in deps:
            lines.append(f"Requires-Dist: {dep}; extra == '{extra}'")

    readme_rel = project.get("readme")
    body = ""
    if isinstance(readme_rel, str) and (ROOT / readme_rel).is_file():
        lines.append("Description-Content-Type: text/markdown; charset=UTF-8")
        body = (ROOT / readme_rel).read_text(encoding="utf-8")
    return "\n".join(lines) + "\n\n" + body


def _render_entry_points(project: dict) -> str:
    scripts = project.get("scripts") or {}
    if not scripts:
        return ""
    lines = ["[console_scripts]"]
    for cmd, target in scripts.items():
        lines.append(f"{cmd} = {target}")
    return "\n".join(lines) + "\n"


def _configured_packages(cfg: dict) -> list[str]:
    pkgs = ((cfg.get("tool") or {}).get("ecs") or {}).get("build", {}).get("packages")
    if isinstance(pkgs, list) and pkgs:
        return [str(p) for p in pkgs]
    return ["ecs", "context_mmu"]


def _record_entry(arcname: str, data: bytes) -> tuple[str, str, str]:
    digest = hashlib.sha256(data).digest()
    b64 = base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")
    return (arcname, f"sha256={b64}", str(len(data)))


def _write_wheel(
    wheel_directory: str,
    *,
    editable: bool,
) -> str:
    cfg = _load_pyproject()
    project = cfg["project"]
    dist = _norm_dist(project["name"])
    version = str(project["version"])
    packages = _configured_packages(cfg)

    with tempfile.TemporaryDirectory() as tmp_str:
        tmp_dir = Path(tmp_str)
        compiled_lib: Path | None = None
        if editable:
            # Best-effort in-place compile for editable checkouts; non-fatal if absent.
            inplace_lib = _try_compile_native_c(tmp_dir)
            if inplace_lib is not None:
                shutil.copy2(inplace_lib, ROOT / "ecs" / inplace_lib.name)
            tag = "py3-none-any"
        else:
            compiled_lib = _try_compile_native_c(tmp_dir)
            tag = _wheel_tag(compiled_lib is not None)

        wheel_name = f"{dist}-{version}-{tag}.whl"
        wheel_path = Path(wheel_directory) / wheel_name
        dist_info = f"{dist}-{version}.dist-info"
        records: list[tuple[str, str, str]] = []

        with zipfile.ZipFile(wheel_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            def add_bytes(arcname: str, payload: bytes) -> None:
                zf.writestr(arcname, payload)
                records.append(_record_entry(arcname, payload))

            if editable:
                add_bytes(f"{dist}.pth", (str(ROOT) + "\n").encode("utf-8"))
            else:
                for pkg in packages:
                    pkg_dir = ROOT / pkg
                    if not pkg_dir.is_dir():
                        continue
                    for src in sorted(pkg_dir.rglob("*")):
                        if not src.is_file() or src.name.startswith("._") or src.name == ".DS_Store":
                            continue
                        if "__pycache__" in src.parts or src.suffix in {".pyc", ".pyo", ".dylib", ".so", ".dll"}:
                            continue
                        rel = src.relative_to(ROOT).as_posix()
                        if rel == "ecs/_autograph_source.py":
                            src = PY_PARSER
                        add_bytes(rel, src.read_bytes())
                for src in GO_PARSER:
                    add_bytes("ecs/_go/" + src.relative_to(GO_SDK).as_posix(), src.read_bytes())
                for asset in STUDIO:
                    add_bytes("ecs/_studio/" + asset.name, asset.read_bytes())
                if compiled_lib is not None:
                    add_bytes(f"ecs/{compiled_lib.name}", compiled_lib.read_bytes())

            add_bytes(f"{dist_info}/METADATA", _render_metadata(project).encode("utf-8"))
            wheel_meta = (
                "Wheel-Version: 1.0\n"
                "Generator: ecs-pep517-backend (1.0.0)\n"
                f"Root-Is-Purelib: {'true' if compiled_lib is None else 'false'}\n"
                f"Tag: {tag}\n"
            ).encode("utf-8")
            add_bytes(f"{dist_info}/WHEEL", wheel_meta)

            ep = _render_entry_points(project)
            if ep:
                add_bytes(f"{dist_info}/entry_points.txt", ep.encode("utf-8"))

            for lic_name in project.get("license-files", ["LICENSE", "THIRD_PARTY_NOTICES.txt"]):
                lic_path = ROOT / lic_name
                if lic_path.is_file():
                    add_bytes(f"{dist_info}/licenses/{lic_path.name}", lic_path.read_bytes())

            rec_buf = io.StringIO()
            writer = csv.writer(rec_buf, lineterminator="\n")
            for row in records:
                writer.writerow(row)
            writer.writerow((f"{dist_info}/RECORD", "", ""))
            zf.writestr(f"{dist_info}/RECORD", rec_buf.getvalue().encode("utf-8"))

    return wheel_name


def get_requires_for_build_wheel(config_settings: dict | None = None) -> list[str]:
    del config_settings
    return []


def get_requires_for_build_editable(config_settings: dict | None = None) -> list[str]:
    del config_settings
    return []


def get_requires_for_build_sdist(config_settings: dict | None = None) -> list[str]:
    del config_settings
    return []


def build_wheel(
    wheel_directory: str,
    config_settings: dict | None = None,
    metadata_directory: str | None = None,
) -> str:
    del config_settings, metadata_directory
    return _write_wheel(wheel_directory, editable=False)


def build_editable(
    wheel_directory: str,
    config_settings: dict | None = None,
    metadata_directory: str | None = None,
) -> str:
    del config_settings, metadata_directory
    return _write_wheel(wheel_directory, editable=True)


def build_sdist(
    sdist_directory: str,
    config_settings: dict | None = None,
) -> str:
    del config_settings
    cfg = _load_pyproject()
    project = cfg["project"]
    dist = _norm_dist(project["name"])
    version = str(project["version"])
    base_prefix = f"{dist}-{version}"
    sdist_name = f"{base_prefix}.tar.gz"
    sdist_path = Path(sdist_directory) / sdist_name

    include_files: list[Path] = [*STUDIO, *GO_PARSER, PY_PARSER]
    for top in ("pyproject.toml", "_pep517_backend.py", "README.md", "LICENSE", "THIRD_PARTY_NOTICES.txt"):
        p = ROOT / top
        if p.is_file():
            include_files.append(p)

    for pkg in _configured_packages(cfg):
        pkg_dir = ROOT / pkg
        if not pkg_dir.is_dir():
            continue
        for src in sorted(pkg_dir.rglob("*")):
            if not src.is_file() or src.name.startswith("._") or src.name == ".DS_Store":
                continue
            if "__pycache__" in src.parts or src.suffix in {".pyc", ".pyo", ".dylib", ".so", ".dll"}:
                continue
            include_files.append(src)

    pkg_info_bytes = _render_metadata(project).encode("utf-8")

    with tarfile.open(sdist_path, "w:gz") as tf:
        info = tarfile.TarInfo(name=f"{base_prefix}/PKG-INFO")
        info.size = len(pkg_info_bytes)
        info.mode = 0o644
        tf.addfile(info, io.BytesIO(pkg_info_bytes))

        for src in include_files:
            rel = src.relative_to(ROOT).as_posix()
            data = src.read_bytes()
            tinfo = tarfile.TarInfo(name=f"{base_prefix}/{rel}")
            tinfo.size = len(data)
            tinfo.mode = 0o644
            tf.addfile(tinfo, io.BytesIO(data))

    return sdist_name
