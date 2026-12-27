"""Execute release gates against disposable Git repositories, never origin online."""

import os
import runpy
from pathlib import Path
import shutil
import subprocess
import sys

from distlib.scripts import ScriptMaker
import pytest
import yaml


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = "Build-BuzzMeeting-Installer-V4.cmd"


def isolated_git_environment():
    env = os.environ.copy()
    for name in tuple(env):
        if name.startswith("GIT_"):
            env.pop(name)
    env["GIT_CONFIG_NOSYSTEM"] = "1"
    env["GIT_CONFIG_GLOBAL"] = os.devnull
    return env


def git(root, *args):
    return subprocess.check_output(
        ["git", "-C", str(root), *args],
        text=True,
        stderr=subprocess.STDOUT,
        env=isolated_git_environment(),
    ).strip()


def controlled_environment(*, tools=None):
    env = isolated_git_environment()
    git_executable = Path(shutil.which("git")).resolve()
    git_exec_path = Path(
        subprocess.check_output(
            [str(git_executable), "--exec-path"],
            text=True,
            env=env,
        ).strip()
    ).resolve()
    git_runtime_path = git_exec_path.parents[2] / "usr" / "bin"
    assert (git_exec_path / "git-submodule").is_file()
    assert (git_runtime_path / "sh.exe").is_file()

    system = Path(os.environ["SystemRoot"]) / "System32"
    path = [
        *([str(tools)] if tools is not None else []),
        str(git_executable.parent),
        str(git_exec_path),
        str(git_runtime_path),
        str(system),
        str(system / "WindowsPowerShell" / "v1.0"),
    ]
    env["PATH"] = os.pathsep.join(path)
    return env


@pytest.fixture
def release_repo(tmp_path):
    remote = tmp_path / "remote.git"
    subprocess.run(
        ["git", "init", "--bare", str(remote)],
        check=True,
        capture_output=True,
        env=isolated_git_environment(),
    )
    seed = tmp_path / "seed"
    subprocess.run(
        ["git", "init", "-b", "main", str(seed)],
        check=True,
        capture_output=True,
        env=isolated_git_environment(),
    )
    git(seed, "config", "user.email", "test@example.invalid")
    git(seed, "config", "user.name", "Release gate fixture")
    shutil.copy2(ROOT / SCRIPT, seed / SCRIPT)
    (seed / "tracked.txt").write_text("baseline", encoding="utf-8")
    git(seed, "add", ".")
    git(seed, "commit", "-m", "synthetic release fixture")
    git(seed, "remote", "add", "origin", str(remote))
    git(seed, "push", "origin", "main")
    checkout = tmp_path / "portable release checkout"
    # A separate clone gives this checkout its own local main; .git is a file
    # in the linked worktree tested below.
    clone = tmp_path / "clone"
    subprocess.run(
        ["git", "clone", "-b", "main", str(remote), str(clone)],
        check=True,
        capture_output=True,
        env=isolated_git_environment(),
    )
    git(clone, "branch", "-m", "holding")
    git(clone, "worktree", "add", "-b", "main", str(checkout), "origin/main")
    assert (checkout / ".git").is_file()
    return seed, checkout, git(seed, "rev-parse", "HEAD")


def invoke(checkout, sha=None, *, tools=None):
    env = controlled_environment(tools=tools)
    # Keep actual Git/CMD/PowerShell. Deliberately omit build tools so even the
    # successful validation branch cannot build/install from this test fixture.
    system = Path(os.environ["SystemRoot"]) / "System32"
    if sha is None:
        env.pop("BUZZ_VALIDATED_SHA", None)
    else:
        env["BUZZ_VALIDATED_SHA"] = sha
    command = f'""{checkout / SCRIPT}""'
    return subprocess.run(
        f'"{system / "cmd.exe"}" /d /s /c {command}',
        cwd=checkout.parent,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )


@pytest.mark.skipif(os.name != "nt", reason="Executes the Windows CMD entrypoint")
@pytest.mark.parametrize(
    "case",
    [
        "missing",
        "malformed",
        "extra",
        "remote-mismatch",
        "branch",
        "tracked",
        "staged",
        "staged-gitlink",
        "diverged",
        "validated",
        "fast-forward",
        "head-changed-during-update",
        "fetch-failed",
    ],
)
def test_validated_sha_gate(release_repo, case):
    seed, checkout, sha = release_repo
    requested_sha = sha
    expected = "uv is not available"
    if case == "missing":
        requested_sha, expected = None, "Set BUZZ_VALIDATED_SHA"
    elif case == "malformed":
        requested_sha, expected = "main", "Set BUZZ_VALIDATED_SHA"
    elif case == "extra":
        requested_sha, expected = f"{sha} extra", "Set BUZZ_VALIDATED_SHA"
    elif case == "remote-mismatch":
        requested_sha, expected = "0" * 40, "origin/main is no longer"
    elif case == "branch":
        git(checkout, "switch", "-c", "wrong-branch")
        expected = "not on branch main"
    elif case in {"tracked", "staged"}:
        (checkout / "tracked.txt").write_text("dirty", encoding="utf-8")
        if case == "staged":
            git(checkout, "add", "tracked.txt")
        expected = "Staged root" if case == "staged" else "local modifications"
    elif case == "diverged":
        git(checkout, "config", "user.email", "test@example.invalid")
        git(checkout, "config", "user.name", "Release gate fixture")
        git(checkout, "commit", "--allow-empty", "-m", "local-only")
        expected = "not a simple ancestor"
    elif case == "staged-gitlink":
        subprocess.run(
            ["git", "clone", "--shared", str(seed), str(checkout / "dependency")],
            check=True,
            capture_output=True,
        )
        git(
            checkout, "update-index", "--add", "--cacheinfo", f"160000,{sha},dependency"
        )
        expected = "Staged root"
    elif case in {"fast-forward", "head-changed-during-update"}:
        git(seed, "commit", "--allow-empty", "-m", "validated successor")
        git(seed, "push", "origin", "main")
        sha = git(seed, "rev-parse", "HEAD")
        requested_sha = sha
        remote = Path(git(seed, "remote", "get-url", "origin"))
        assert git(remote, "rev-parse", "refs/heads/main") == sha
        git(
            checkout,
            "fetch",
            "origin",
            "refs/heads/main:refs/remotes/origin/main",
        )
        assert git(checkout, "rev-parse", "origin/main") == sha
        git(checkout, "merge-base", "--is-ancestor", "HEAD", "origin/main")
        if case == "head-changed-during-update":
            hooks = Path(
                git(
                    checkout,
                    "rev-parse",
                    "--path-format=absolute",
                    "--git-path",
                    "hooks",
                )
            )
            hooks.mkdir(parents=True, exist_ok=True)
            hook_source = checkout.parent / "post_merge_hook.py"
            hook_source.write_text(
                "#!python\n"
                "import subprocess\n"
                "subprocess.run(\n"
                "    [\n"
                "        'git', '-c', 'user.name=fixture',\n"
                "        '-c', 'user.email=test@example.invalid',\n"
                "        'commit', '--allow-empty', '--no-verify',\n"
                "        '-m', 'unvalidated',\n"
                "    ],\n"
                "    check=True,\n"
                ")\n",
                encoding="utf-8",
                newline="\n",
            )
            maker = ScriptMaker(str(checkout.parent), str(hooks))
            maker.executable = str(Path(sys.executable).resolve())
            maker.variants = {""}
            [launcher] = maker.make(hook_source.name)
            post_merge_hook = hooks / "post-merge"
            Path(launcher).replace(post_merge_hook)
            assert post_merge_hook.read_bytes().startswith(b"MZ")
            expected = "Local HEAD did not reach validated target"
    elif case == "fetch-failed":
        fetch_probe = checkout.parent / "fetch-failure-observed.txt"
        helper_source = checkout.parent / "git_remote_fixturefail.py"
        helper_source.write_text(
            "#!python\n"
            "from pathlib import Path\n"
            f"Path({str(fetch_probe)!r}).write_text('fetch attempted', encoding='utf-8')\n"
            "raise SystemExit(97)\n",
            encoding="utf-8",
            newline="\n",
        )
        tools = checkout.parent / "controlled fetch tools"
        tools.mkdir()
        maker = ScriptMaker(str(checkout.parent), str(tools))
        maker.executable = str(Path(sys.executable).resolve())
        maker.variants = {""}
        [launcher] = maker.make(helper_source.name)
        Path(launcher).replace(tools / "git-remote-fixturefail.exe")
        git(checkout, "remote", "set-url", "origin", "fixturefail::controlled")
        expected = "update/build process failed"
    before = git(checkout, "rev-parse", "HEAD")
    dirt = git(checkout, "status", "--porcelain")
    result = invoke(
        checkout,
        requested_sha,
        tools=tools if case == "fetch-failed" else None,
    )
    output = result.stdout + result.stderr
    assert result.returncode == 1, output
    assert expected in output, output
    assert "[7/8]" not in output, "Build reached without validation/tool prerequisites"
    if case == "fetch-failed":
        assert fetch_probe.read_text(encoding="utf-8") == "fetch attempted"
        assert "uv is not available on PATH" not in output
    head = git(checkout, "rev-parse", "HEAD")
    if case == "head-changed-during-update":
        assert "uv is not available on PATH" not in output
        assert head not in {before, sha}  # The synthetic hook really ran.
        assert git(checkout, "rev-parse", "HEAD^") == sha
        assert git(checkout, "log", "-1", "--pretty=%s") == "unvalidated"
    else:
        assert head == (sha if case == "fast-forward" else before)
    assert git(checkout, "status", "--porcelain") == dirt


@pytest.mark.skipif(os.name != "nt", reason="Executes the Windows CMD entrypoint")
@pytest.mark.parametrize(
    "value",
    [
        "",
        "a" * 39,
        "a" * 41,
        "g" + "a" * 39,
        " " + "a" * 40,
        "a" * 40 + " ",
        '"' + "a" * 40 + '"',
    ],
)
def test_rejects_noncanonical_environment_sha_before_fetch(release_repo, value):
    _, checkout, _ = release_repo
    result = invoke(checkout, value)
    output = result.stdout + result.stderr
    assert result.returncode != 0
    assert "Set BUZZ_VALIDATED_SHA" in output
    assert "[1/8]" not in output


INJECTION_VALUES = (
    'abc" & echo INJECTION_SENTINEL & rem "',
    "abc&echo INJECTION_SENTINEL",
    "abc|echo INJECTION_SENTINEL",
    "abc>injection-sentinel.txt",
    "abc%PATH%",
    "abc!PATH!",
)


@pytest.mark.skipif(os.name != "nt", reason="Executes the Windows CMD entrypoint")
@pytest.mark.parametrize("value", INJECTION_VALUES)
def test_sha_environment_is_opaque_before_validation(release_repo, value):
    _, checkout, _ = release_repo
    sentinel = checkout.parent / "injection-sentinel.txt"
    result = invoke(checkout, value)
    output = result.stdout + result.stderr
    assert result.returncode != 0
    assert "INJECTION_SENTINEL" not in output
    assert not sentinel.exists()
    assert "[1/8]" not in output
    assert "git merge" not in output
    assert "[3/8]" not in output
    assert "[7/8]" not in output


@pytest.mark.skipif(os.name != "nt", reason="Executes the Windows CMD entrypoint")
def test_injection_oracle_kills_unsafe_prevalidation_expansion(release_repo):
    _, checkout, _ = release_repo
    script = checkout / SCRIPT
    text = script.read_text(encoding="utf-8")
    boundary = "powershell.exe -NoProfile -NonInteractive -Command"
    text = text.replace(
        boundary, 'set "UNSAFE_SHA=%BUZZ_VALIDATED_SHA%"\n' + boundary, 1
    )
    script.write_text(text, encoding="utf-8")
    result = invoke(checkout, INJECTION_VALUES[0])
    assert "INJECTION_SENTINEL" in result.stdout + result.stderr


def _write_tool_stubs(root):
    root.mkdir()
    harmless = Path(os.environ["SystemRoot"]) / "System32" / "where.exe"
    for name in ("uv", "make", "cmake", "iscc", "sync"):
        shutil.copy2(harmless, root / f"{name}.exe")
    for name in ("uv", "make", "cmake"):
        (root / name).write_text("#!/usr/bin/env bash\nexit 0\n", encoding="utf-8")
    (root / "uv").write_text(
        "#!/usr/bin/env bash\n"
        'test "$*" = "run make bundle_windows" || exit 91\n'
        "pwd -W > observed-build-cwd.txt\n",
        encoding="utf-8",
    )


@pytest.mark.skipif(os.name != "nt", reason="Executes the Windows CMD entrypoint")
def test_valid_sha_build_runs_in_resolved_worktree(release_repo):
    _, checkout, sha = release_repo
    tools = checkout.parent / "controlled build tools"
    _write_tool_stubs(tools)
    dist = checkout / "dist"
    dist.mkdir()
    shutil.copy2(
        Path(os.environ["SystemRoot"]) / "System32" / "where.exe",
        dist / "Buzz-1.4.7-windows.exe",
    )
    controlled_path = controlled_environment(tools=tools)["PATH"]
    for name in ("uv", "make", "cmake", "iscc"):
        assert Path(shutil.which(name, path=controlled_path)).parent == tools
    result = invoke(checkout, sha, tools=tools)
    output = result.stdout + result.stderr
    assert result.returncode == 0, output
    assert "[2/8] Initializing repository submodules" in output
    assert "[7/8]" in output
    observed = Path((checkout / "observed-build-cwd.txt").read_text().strip())
    assert observed.resolve() == checkout.resolve()
    assert observed.resolve() != checkout.parent.resolve()


def test_release_script_keeps_canonical_pipeline_and_targeted_ctc_safety():
    text = (ROOT / SCRIPT).read_text(encoding="utf-8")
    assert "C:\\Projects\\buzz-meeting" not in text
    assert "/c/Projects/buzz-meeting" not in text
    assert 'set "REPO=%~dp0."' in text
    assert "%~1" not in text and "%1" not in text and "%*" not in text
    validation = text.index("GetEnvironmentVariable('BUZZ_VALIDATED_SHA', 'Process')")
    expansion = text.index('set "EXPECTED_SHA=%BUZZ_VALIDATED_SHA%"')
    assert validation < expansion
    assert '"%GIT_BASH%" -c "uv run make bundle_windows"' in text
    assert text.index('cd /d "%REPO%"') < text.index('"%GIT_BASH%" -c')
    assert text.index("Local HEAD did not reach validated target") < text.index(
        "uv sync"
    )
    assert "git merge --ff-only origin/main" in text
    assert "git -C ctc_forced_aligner ls-files .ruff_cache" in text
    assert 'rmdir /s /q "%CTC_RUFF_CACHE%"' in text
    assert 'set "CTC_RUFF_CACHE=ctc_forced_aligner\\.ruff_cache"' in text
    commands = [line.strip().lower() for line in text.splitlines()]
    assert not any(
        line.startswith(("git reset", "git clean", "git stash")) for line in commands
    )
    assert sum(line.startswith("rmdir ") for line in commands) == 1


def test_ci_dispatch_and_meeting_tag_publish_boundary():
    workflow = yaml.safe_load(
        (ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8")
    )
    triggers = workflow.get("on", workflow.get(True))  # YAML 1.1 boolean key
    assert "workflow_dispatch" in triggers
    assert "pull_request" in triggers and "main" in triggers["push"]["branches"]
    assert "*" in triggers["push"]["tags"]
    assert workflow["jobs"]["publish_pypi"]["if"] == (
        "startsWith(github.ref, 'refs/tags/') && !startsWith(github.ref, 'refs/tags/meeting-v')"
    )
    assert workflow["jobs"]["release"]["if"] == workflow["jobs"]["publish_pypi"]["if"]
    assert "!meeting-v**" in triggers["push"]["tags"]
    snap = yaml.safe_load((ROOT / ".github/workflows/snapcraft.yml").read_text())
    assert "!meeting-v**" in snap.get("on", snap.get(True))["push"]["tags"]


def test_windows_release_permissions_and_dependencies():
    workflow = yaml.safe_load(
        (ROOT / ".github/workflows/windows-release.yml").read_text()
    )
    events = workflow.get("on", workflow.get(True))
    assert events["push"] == {"branches": ["main"], "tags": ["meeting-v*"]}
    assert not events["workflow_dispatch"]["inputs"]["release_tag"]["required"]
    assert workflow["permissions"] == {"contents": "read"}
    jobs = workflow["jobs"]
    assert jobs["install"]["needs"] == "build"
    assert "permissions" not in jobs["build"] and "permissions" not in jobs["install"]
    publish = jobs["publish"]
    assert publish["permissions"] == {"contents": "write"}
    assert publish["needs"] == ["build", "install"]
    assert "github.event_name == 'push'" in publish["if"]
    assert "github.event_name == 'workflow_dispatch'" in publish["if"]
    assert "pull_request" not in publish["if"]
    assert not any("checkout" in step.get("uses", "") for step in publish["steps"])


def test_windows_build_only_and_release():
    release_tag = runpy.run_path(str(ROOT / "scripts/windows_release.py"))[
        "release_tag"
    ]

    main = "refs/heads/main"
    rc = "meeting-v1.4.7-rc.1"
    stable = "meeting-v1.4.7"
    assert release_tag("1.4.7", "pull_request", "refs/pull/1/merge", stable) == ""
    assert release_tag("1.4.7", "push", main, stable) == ""
    assert release_tag("1.4.7", "workflow_dispatch", main, "") == ""
    for tag in (stable, rc):
        assert release_tag("1.4.7", "workflow_dispatch", main, tag) == tag
        assert release_tag("1.4.7", "push", "refs/tags/" + tag, "") == tag
    with pytest.raises(ValueError):
        release_tag("1.4.7", "workflow_dispatch", "refs/heads/feature", stable)


@pytest.mark.parametrize(
    "tag",
    [
        "meeting-v1.4.8",
        "meeting-v1x4x7",
        "meeting-v1.4.7-rc.0",
        "meeting-v1.4.7-rc.01",
        "meeting-v1.4.7-20261001",
        "v1.4.7",
        "meeting-v1.4.7\ntag=wrong",
        "meeting-v1.4.7; echo bad",
    ],
)
def test_invalid_windows_publish_tag(tag):
    release_tag = runpy.run_path(str(ROOT / "scripts/windows_release.py"))[
        "release_tag"
    ]

    with pytest.raises(ValueError):
        release_tag("1.4.7", "workflow_dispatch", "refs/heads/main", tag)
    with pytest.raises(ValueError):
        release_tag("1.4.7", "push", "refs/tags/" + tag, "")


def test_windows_release_files(tmp_path):
    import hashlib

    package = runpy.run_path(str(ROOT / "scripts/windows_release.py"))["package"]

    exe = tmp_path / "Buzz-1.4.7-windows.exe"
    with pytest.raises(FileNotFoundError):
        package(tmp_path, "1.4.7", "", "sha", "url")
    exe.write_bytes(b"installer")
    package(tmp_path, "1.4.7", "meeting-v1.4.7-rc.1", "abc123", "run-url")
    digest = hashlib.sha256(exe.read_bytes()).hexdigest()
    assert (
        tmp_path / "SHA256SUMS.txt"
    ).read_bytes() == f"{digest}  {exe.name}\n".encode()
    notes = (tmp_path / "RELEASE_NOTES.md").read_text(encoding="utf-8")
    assert "abc123" in notes and "run-url" in notes and "meeting-v1.4.7-rc.1" in notes
    (tmp_path / "Buzz-1.4.7-windows-1.bin").touch()
    with pytest.raises(ValueError, match="Split"):
        package(tmp_path, "1.4.7", "", "abc123", "run-url")
