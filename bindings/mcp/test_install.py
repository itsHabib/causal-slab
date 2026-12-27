"""Installer decisions with no network, real client settings or native build."""
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import venv

import install


class InstallTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name) / "visible source"
        self.root.mkdir()
        self.command = ["/a folder/python", "-I", "-B", "-m", "context_mmu.mcp_server", "--root", str(self.root)]

    @patch("install.run")
    def test_no_client_means_no_write(self, run):
        with patch("builtins.print") as show:
            install.register("none", "context-mmu", self.command, self.root)
        run.assert_not_called()
        self.assertIn("'/a folder/python'", show.call_args.args[0])

    @patch("install.run")
    def test_codex_idempotent_but_never_clobbers_a_name(self, run):
        server = dict(name="test", enabled=True,
                      transport=dict(type="stdio", command=self.command[0], args=self.command[1:]))
        run.return_value.stdout = json.dumps([server])
        install.register("codex", "test", self.command, self.root)
        run.assert_called_once()
        for different in (dict(server, enabled=False), dict(server, transport=dict(type="http"))):
            run.reset_mock()
            run.return_value.stdout = json.dumps([different])
            with self.assertRaises(ValueError):
                install.register("codex", "test", self.command, self.root)
            run.assert_called_once()
        run.reset_mock()
        run.return_value.stdout = "[]"
        install.register("codex", "test", self.command, self.root)
        run.assert_called_with(["codex", "mcp", "add", "test", "--", *self.command], cwd=install.ROOT)

    @patch("install.run")
    def test_claude_is_local_to_the_selected_project(self, run):
        install.register("claude", "a", self.command, self.root)
        run.assert_called_once_with(["claude", "mcp", "add", "--transport", "stdio", "--scope", "local",
                                     "a", "--", *self.command], cwd=self.root)

    def test_unowned_environment_or_link_is_rejected(self):
        with patch.object(install, "ROOT", self.root.resolve()):
            target = install.ROOT / "target"
            target.mkdir()
            (target / "mcp-python").mkdir()
            (target / "mcp-rust").symlink_to(self.root, target_is_directory=True)
            for kind in ("python", "rust"):
                with self.assertRaises(ValueError):
                    install.environment(kind)

    def test_interrupted_bootstrap_recovers_before_package_install(self):
        with patch.object(install, "ROOT", self.root.resolve()):
            path = install.ROOT / "target/mcp-python"
            path.mkdir(parents=True)
            marker = f"{path}\n{sys.version_info.major}.{sys.version_info.minor}\n"
            (path / ".context-mmu").write_text(marker)
            venv.EnvBuilder(with_pip=False, symlinks=True).create(path)
            before = subprocess.run([path / "bin/python", "-I", "-m", "pip", "--version"],
                                    capture_output=True)
            self.assertNotEqual(before.returncode, 0)
            python = install.environment("python")
            result = subprocess.run([python, "-I", "-m", "pip", "--version"], capture_output=True)
            self.assertEqual(result.returncode, 0, result.stderr)

    @patch("install.register")
    @patch("install.run", side_effect=OSError("bad probe"))
    @patch("install.install", return_value=Path("/sample/bin/python"))
    def test_smoke_failure_prevents_registration(self, build, run, register):
        with patch("sys.argv", ["install.py", "--root", str(self.root), "--backend", "python"]):
            with self.assertRaisesRegex(OSError, "bad probe"):
                install.main()
        build.assert_called_once()
        run.assert_called_once()
        register.assert_not_called()
