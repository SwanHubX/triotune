"""Release metadata and source-distribution boundary checks."""

import unittest
from pathlib import Path

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10 uses the declared backport.
    import tomli as tomllib


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]


class DistributionMetadataTests(unittest.TestCase):
    def test_release_uses_triotune_name_and_root_readme(self) -> None:
        config = tomllib.loads(
            (REPOSITORY_ROOT / "pyproject.toml").read_text(encoding="utf-8")
        )
        project = config["project"]

        self.assertEqual(project["name"], "triotune")
        # 发布 workflow 会递增版本，测试不应绑定到某一个已发布版本。
        self.assertRegex(
            project["version"],
            r"\A(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\Z",
        )
        self.assertEqual(project["readme"], "README.md")
        self.assertEqual(project["requires-python"], ">=3.10")
        self.assertTrue(
            {
                "numpy==2.2.6; python_version < '3.11'",
                "numpy==2.4.2; python_version == '3.11'",
                "numpy==2.5.3; python_version >= '3.12'",
            }.issubset(project["dependencies"])
        )
        self.assertIn("pytrio>=0.2.9,<0.3", project["dependencies"])
        self.assertEqual(
            project["scripts"]["triotune"],
            "triotune.cli.main:cli_main",
        )
        self.assertIn("triotune.cli", config["tool"]["setuptools"]["packages"])

    def test_lockfile_matches_project_version(self) -> None:
        config = tomllib.loads(
            (REPOSITORY_ROOT / "pyproject.toml").read_text(encoding="utf-8")
        )
        lock = tomllib.loads(
            (REPOSITORY_ROOT / "uv.lock").read_text(encoding="utf-8")
        )
        project = config["project"]
        locked_project = next(
            package for package in lock["package"]
            if package["name"] == project["name"]
        )

        self.assertEqual(locked_project["version"], project["version"])
        self.assertEqual(locked_project["source"], {"editable": "."})

    def test_source_distribution_excludes_repository_only_content(self) -> None:
        manifest = (REPOSITORY_ROOT / "MANIFEST.in").read_text(encoding="utf-8")

        self.assertIn("include README.md", manifest)
        self.assertIn("prune docs", manifest)
        self.assertIn("prune tests", manifest)


if __name__ == "__main__":
    unittest.main()
