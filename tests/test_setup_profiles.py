from pathlib import Path
import shutil
import subprocess

import pytest

import export_voice


def test_missing_or_outdated_profile_explains_recovery(tmp_path, monkeypatch):
    monkeypatch.setattr(export_voice, "__file__", str(tmp_path / "export_voice.py"))
    with pytest.raises(ValueError, match="bash setup_profiles.sh"):
        export_voice.canon_profile()
    (tmp_path / "canon_profile.json").write_text('{"version": 1}')
    with pytest.raises(ValueError, match="bash setup_profiles.sh"):
        export_voice.canon_profile()


def test_local_cli_profiles_are_used_together(tmp_path):
    script = Path(__file__).resolve().parents[1] / "setup_profiles.sh"
    shutil.copy(script, tmp_path)
    source = tmp_path / "CLI checkout"
    source.mkdir()
    dest = tmp_path / "src"
    dest.mkdir()
    command = ["bash", "setup_profiles.sh", source]
    for name in ("canon_profile.json", "world_profile.json"):
        (source / name).write_text('{"version": 1}')
    revision = "a" * 40 + "\n"
    (source / "canon_revision.txt").write_text(revision)
    subprocess.run(command, cwd=tmp_path, check=True)
    (source / "canon_profile.json").write_text('{"version": 2}')
    (source / "canon_revision.txt").write_text("main\n")
    assert subprocess.run(command, cwd=tmp_path).returncode != 0
    (source / "canon_revision.txt").write_text("b" * 40 + "\n")
    (source / "world_profile.json").unlink()
    assert subprocess.run(command, cwd=tmp_path).returncode != 0
    assert (dest / "canon_revision.txt").read_text() == revision
    for name in ("canon_profile.json", "world_profile.json"):
        assert (dest / name).read_text() == '{"version": 1}'
