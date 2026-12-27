"""Build standalone executables for CML Studio (Linux ELF + .pyz + Windows .bat)."""

from __future__ import annotations

from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import zipapp

ROOT = Path(__file__).resolve().parent.parent
DIST = ROOT / "dist"


def build() -> None:
    DIST.mkdir(parents=True, exist_ok=True)

    # 1. Build single-file zipapp: dist/cml-studio.pyz
    with tempfile.TemporaryDirectory() as tmp:
        stage = Path(tmp) / "stage"
        stage.mkdir()
        shutil.copytree(ROOT / "cml", stage / "cml")
        shutil.copy2(ROOT / "cml_app.py", stage / "cml_app.py")

        pyz_path = DIST / "cml-studio.pyz"
        zipapp.create_archive(
            source=stage,
            target=pyz_path,
            interpreter="/usr/bin/env python3",
            main="cml_app:main",
            compressed=True,
        )
        pyz_path.chmod(0o755)
        print(f"Built zipapp: {pyz_path}")

    # 2. Compile native Linux ELF launcher: dist/cml-studio
    c_src = DIST / "_launcher.c"
    elf_path = DIST / "cml-studio"
    c_code = r'''
#include <libgen.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

int main(int argc, char *argv[]) {
    char exe_path[PATH_MAX];
    ssize_t len = readlink("/proc/self/exe", exe_path, sizeof(exe_path) - 1);
    if (len < 0) {
        perror("readlink");
        return 1;
    }
    exe_path[len] = '\0';
    char *dir = dirname(exe_path);

    char pyz_path[PATH_MAX];
    snprintf(pyz_path, sizeof(pyz_path), "%s/cml-studio.pyz", dir);

    char **new_argv = malloc((size_t)(argc + 2) * sizeof(char *));
    if (!new_argv) return 1;
    new_argv[0] = "python3";
    new_argv[1] = pyz_path;
    for (int i = 1; i < argc; i++) {
        new_argv[i + 1] = argv[i];
    }
    new_argv[argc + 1] = NULL;

    execvp("python3", new_argv);
    perror("execvp python3");
    return 1;
}
'''
    c_src.write_text(c_code, encoding="utf-8")
    subprocess.run(["gcc", "-O2", str(c_src), "-o", str(elf_path)], check=True)
    c_src.unlink()
    elf_path.chmod(0o755)
    print(f"Built native Linux executable: {elf_path}")

    # 3. Write Windows .exe build script (for PyInstaller on Windows)
    bat_path = ROOT / "build_windows_exe.bat"
    bat_path.write_text(
        "@echo off\r\n"
        "pip install pyinstaller\r\n"
        "pyinstaller --onefile --windowed --name cml-studio cml_app.py\r\n"
        "echo Built dist\\cml-studio.exe\r\n",
        encoding="utf-8",
    )
    print(f"Wrote Windows .exe build script: {bat_path}")


if __name__ == "__main__":
    build()

