"""Prepare the Windows artifact without credentials or GitHub write access."""

import hashlib
import os
import re
import tomllib
from pathlib import Path


def release_tag(version, event, ref, requested):
    if not re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+", version):
        raise ValueError("Expected a numeric project version")
    if event == "workflow_dispatch":
        if ref != "refs/heads/main":
            raise ValueError("Run Windows Build from main")
        tag = requested
    elif event == "push" and ref.startswith("refs/tags/"):
        tag = ref.removeprefix("refs/tags/")
        if not tag:
            raise ValueError("Missing tag")
    elif event == "pull_request" or (event == "push" and ref == "refs/heads/main"):
        return ""
    else:
        raise ValueError("Unexpected Windows build trigger")
    if tag and not re.fullmatch(
        r"meeting-v" + re.escape(version) + r"(-rc\.[1-9][0-9]*)?", tag
    ):
        raise ValueError(f"Expected meeting-v{version} or meeting-v{version}-rc.N")
    return tag


def package(directory, version, tag, sha, run_url):
    installer = directory / f"Buzz-{version}-windows.exe"
    if any(directory.glob("Buzz-*-windows*.bin")):
        raise ValueError("Split Windows installers are unsupported")
    with installer.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    (directory / "SHA256SUMS.txt").write_bytes(f"{digest}  {installer.name}\n".encode())
    stage = "候选版" if "-rc." in tag else "正式版" if tag else "测试构建"
    (directory / "RELEASE_NOTES.md").write_text(
        f"# Buzz Meeting Windows x64 · {tag or version}（{stage}）\n\n"
        f"下载并运行 {installer.name}，无需另装 Python 或 Git。"
        "首次转写需要下载模型。默认支持 CPU，NVIDIA 加速组件可选。\n\n"
        f"使用 PowerShell 核对安装包与 SHA256SUMS.txt 中的校验值：\n\n"
        f"    Get-FileHash .\\{installer.name} -Algorithm SHA256\n\n"
        f"源码提交 `{sha}` · [构建记录]({run_url})\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    env = os.environ
    version = tomllib.loads(Path("pyproject.toml").read_text("utf-8"))["project"][
        "version"
    ]
    tag = release_tag(
        version,
        env["GITHUB_EVENT_NAME"],
        env["GITHUB_REF"],
        env.get("REQUESTED_TAG", ""),
    )
    with open(env["GITHUB_OUTPUT"], "a", encoding="utf-8") as output:
        print(f"version={version}\ntag={tag}", file=output)
    if env.get("PACKAGE_ARTIFACT") == "1":
        url = f"{env['GITHUB_SERVER_URL']}/{env['GITHUB_REPOSITORY']}/actions/runs/{env['GITHUB_RUN_ID']}"
        package(Path("dist"), version, tag, env["GITHUB_SHA"], url)
