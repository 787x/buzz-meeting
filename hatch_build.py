"""Custom build hook for hatchling to build whisper.cpp binaries."""

import glob
import platform
import re
import subprocess
import sys
from pathlib import Path

from hatchling.builders.hooks.plugin.interface import BuildHookInterface


def required_glibc_minor(paths) -> int:
    """The highest glibc 2.x symbol version any of the ELF files in `paths` needs.

    Binaries need the glibc of the machine they were compiled on, not the one
    we would like to support, so this is what the wheel tag has to promise.
    """
    highest = 0
    for path in paths:
        with open(path, "rb") as f:
            if f.read(4) != b"\x7fELF":
                continue
            data = f.read()
        for match in re.finditer(rb"GLIBC_2\.(\d+)", data):
            highest = max(highest, int(match.group(1)))
    return highest


def platform_tag(included_files) -> str:
    system = platform.system().lower()
    machine = platform.machine().lower()

    if system == "linux":
        if machine not in ("x86_64", "amd64"):
            raise ValueError(f"Unsupported Linux architecture: {machine}. Only x86_64 is supported.")
        glibc_minor = required_glibc_minor(included_files)
        if glibc_minor == 0:
            # No binaries to inspect: fall back to the glibc we are building with.
            glibc_minor = int(platform.libc_ver()[1].split(".")[1])
        return f"py3-none-manylinux_2_{max(glibc_minor, 17)}_x86_64"
    if system == "darwin":
        if machine in ("x86_64", "amd64"):
            return "py3-none-macosx_10_9_x86_64"
        if machine in ("arm64", "aarch64"):
            return "py3-none-macosx_11_0_arm64"
        raise ValueError(f"Unsupported macOS architecture: {machine}")
    if system == "windows":
        if machine in ("x86_64", "amd64"):
            return "py3-none-win_amd64"
        raise ValueError(f"Unsupported Windows architecture: {machine}. Only x86_64 is supported.")
    raise ValueError(f"Unsupported operating system: {system}")


class CustomBuildHook(BuildHookInterface):
    """Build hook to compile native dependencies before building."""

    def initialize(self, version, build_data):
        """Prepare native binaries before building package."""

        project_root = Path(self.root)

        try:
            # ------------------------------------------------------------
            # Build the Windows system-audio helper for Windows wheels
            # ------------------------------------------------------------

            windows_audio_helper = (
                project_root
                / "buzz"
                / "native"
                / "windows"
                / "buzz-windows-audio-capture.exe"
            )

            if sys.platform == "win32" and self.target_name == "wheel":
                if not windows_audio_helper.exists():
                    result = subprocess.run(
                        [
                            sys.executable,
                            str(
                                project_root
                                / "scripts"
                                / "build_windows_audio_helper.py"
                            ),
                        ],
                        cwd=project_root,
                        check=True,
                        capture_output=True,
                        text=True,
                    )
                    print(result.stdout)
                    if result.stderr:
                        print(result.stderr, file=sys.stderr)

                if not windows_audio_helper.is_file():
                    raise FileNotFoundError(
                        "Windows system-audio helper is missing after build"
                    )

                helper_relative_path = windows_audio_helper.relative_to(project_root)
                build_data.setdefault("force_include", {})[
                    str(helper_relative_path)
                ] = str(helper_relative_path)

            # ------------------------------------------------------------
            # Build whisper.cpp only when missing
            # ------------------------------------------------------------

            if sys.platform == "win32":
                whisper_binary_name = "whisper-cli.exe"
            else:
                whisper_binary_name = "whisper-cli"

            whisper_binary = (
                project_root
                / "buzz"
                / "whisper_cpp"
                / whisper_binary_name
            )

            if whisper_binary.exists():
                print(
                    f"Found existing whisper binary: {whisper_binary}"
                )
                print(
                    "Skipping whisper.cpp build."
                )

            else:
                print(
                    "whisper-cli not found. Building whisper.cpp..."
                )

                result = subprocess.run(
                    [
                        "make",
                        "buzz/whisper_cpp",
                    ],
                    cwd=project_root,
                    check=True,
                    capture_output=True,
                    text=True,
                )

                print(result.stdout)

                if result.stderr:
                    print(
                        result.stderr,
                        file=sys.stderr,
                    )

                print(
                    "Successfully built whisper.cpp binaries"
                )


            # ------------------------------------------------------------
            # Compile translation files only if needed
            # ------------------------------------------------------------

            locale_dir = project_root / "buzz" / "locale"

            mo_files = []

            if locale_dir.exists():
                mo_files = list(
                    locale_dir.glob(
                        "**/*.mo"
                    )
                )

            if mo_files:
                print(
                    f"Found {len(mo_files)} translation files."
                )
                print(
                    "Skipping translation build."
                )

            else:
                print(
                    "Translation files missing. Building..."
                )

                result = subprocess.run(
                    [
                        "make",
                        "translation_mo",
                    ],
                    cwd=project_root,
                    check=True,
                    capture_output=True,
                    text=True,
                )

                print(result.stdout)

                if result.stderr:
                    print(
                        result.stderr,
                        file=sys.stderr,
                    )

                print(
                    "Successfully compiled translation files"
                )


            # ------------------------------------------------------------
            # Build CTC forced aligner extension
            # ------------------------------------------------------------

            result = subprocess.run(
                [
                    sys.executable,
                    str(
                        project_root
                        / "scripts"
                        / "build_ctc_forced_aligner.py"
                    ),
                    "--force",
                ],
                cwd=project_root,
                check=True,
                capture_output=True,
                text=True,
            )

            print(result.stdout)

            if result.stderr:
                print(
                    result.stderr,
                    file=sys.stderr,
                )


            # ------------------------------------------------------------
            # Include whisper_cpp binaries
            # ------------------------------------------------------------

            whisper_cpp_dir = (
                project_root
                / "buzz"
                / "whisper_cpp"
            )

            if whisper_cpp_dir.exists():

                whisper_files = glob.glob(
                    str(
                        whisper_cpp_dir
                        / "**"
                        / "*"
                    ),
                    recursive=True,
                )

                whisper_files = [
                    f
                    for f in whisper_files
                    if Path(f).is_file()
                ]

                build_data.setdefault(
                    "force_include",
                    {}
                )

                for file_path in whisper_files:

                    rel_path = (
                        Path(file_path)
                        .relative_to(project_root)
                    )

                    build_data[
                        "force_include"
                    ][str(rel_path)] = str(rel_path)

                print(
                    f"Force including {len(whisper_files)} files from whisper_cpp/"
                )


            # ------------------------------------------------------------
            locale_dir = project_root / "buzz" / "locale"
            if locale_dir.exists():

                locale_files = glob.glob(
                    str(
                        locale_dir
                        / "**"
                        / "*.mo"
                    ),
                    recursive=True,
                )

                build_data.setdefault(
                    "force_include",
                    {}
                )

                for file_path in locale_files:

                    rel_path = (
                        Path(file_path)
                        .relative_to(project_root)
                    )

                    build_data[
                        "force_include"
                    ][str(rel_path)] = str(rel_path)

                print(
                    f"Force including {len(locale_files)} locale files"
                )


            # ------------------------------------------------------------
            # Include CTC extensions
            # ------------------------------------------------------------

            ctc_dir = (
                project_root
                / "ctc_forced_aligner"
                / "ctc_forced_aligner"
            )

            if ctc_dir.exists():

                extension_files = []

                for pattern in [
                    "*.so",
                    "*.pyd",
                    "*.dll",
                ]:
                    extension_files.extend(
                        glob.glob(
                            str(
                                ctc_dir
                                / pattern
                            )
                        )
                    )

                build_data.setdefault(
                    "force_include",
                    {}
                )

                for file_path in extension_files:

                    rel_path = (
                        Path(file_path)
                        .relative_to(project_root)
                    )

                    build_data[
                        "force_include"
                    ][str(rel_path)] = str(rel_path)

                print(
                    f"Force including {len(extension_files)} CTC extensions"
                )


            # Mark wheel as platform-specific since we're including compiled binaries,
            # tagged py3-none since the binaries do not depend on the Python version.
            if version == "standard":  # Only for wheel builds
                build_data["pure_python"] = False
                included = [project_root / p for p in build_data.get("force_include", {})]
                build_data["tag"] = platform_tag(included)
                print(f"Building wheel with tag: {build_data['tag']}")

        except subprocess.CalledProcessError as e:

            print(
                f"Build failed: {e}",
                file=sys.stderr,
            )

            print(
                e.stdout,
                file=sys.stderr,
            )

            print(
                e.stderr,
                file=sys.stderr,
            )

            sys.exit(1)


        except FileNotFoundError:

            print(
                "Required build tool not found.",
                file=sys.stderr,
            )

            sys.exit(1)
