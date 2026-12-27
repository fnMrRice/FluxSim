"""Build the FluxSim Windows extension (Python 3.11+, Blender 5.3 x64, MSVC)."""
import argparse
import hashlib
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import time
import tomllib
import zipfile

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "fluxsim"
MANIFEST = "blender_manifest.toml"
NATIVE = "bin/flux_cpu.dll"
# Exact upstream wheel bytes, including transitive dependencies. Never install
# anything into the user's Python or Blender while packaging.
WHEELS = {
    "warp_lang-1.20.1-py3-none-win_amd64.whl":
        "685b615e5b2c484042fe0f803c98dbe92bea2cac1f3d600af227009cdbc37a22",
    "wgpu-0.33.0-py3-none-win_amd64.whl":
        "8f17bd24115d74657234eacd5410d7cc1e6b6366ef9ff515e99d7463e17e8895",
    "cffi-2.1.1-cp313-cp313-win_amd64.whl":
        "1aa5645c30469b09530c4ebca77ebf8f17618293c58f8549cb1a543a50236e7d",
    "pycparser-3.12-py3-none-any.whl":
        "a076f3f489b39b43ed13563a1dafe42447445bec2e294154ec5c57fcdda4c85e",
    "rendercanvas-3.1.2-py3-none-any.whl":
        "085388dc508a394fe517c1571e5fbccee4280724b19830a30a2248382b0dc329",
}


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def run(*args, env=None):
    subprocess.run(args, cwd=ROOT, check=True, env=env)


def dependencies(python, offline):
    dest = SRC / "wheels"
    missing = []
    for name, digest in WHEELS.items():
        wheel = dest / name
        if not wheel.is_file():
            missing.append(name)
        elif sha(wheel) != digest:
            raise ValueError("SHA-256 mismatch: " + str(wheel))
    if missing:
        if offline:
            raise ValueError("Missing wheels: " + ", ".join(missing))
        dest.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory() as tmp:
            requirements = Path(tmp) / "requirements.txt"
            with requirements.open("w", encoding="ascii") as f:
                for wheel in missing:
                    name, version, _ = wheel.split("-", 2)
                    print(f"{name}=={version} --hash=sha256:{WHEELS[wheel]}", file=f)
            run(python, "-B", "-I", "-m", "pip", "download", "--no-deps",
                "--only-binary=:all:", "--require-hashes", "--disable-pip-version-check",
                "--dest", dest, "-r", requirements)
        dependencies(python, offline=True)


def check_dll(path):
    # Check the PE signature, architecture and DLL flag without executing it.
    with path.open("rb") as f:
        if f.read(2) == b"MZ":
            f.seek(60)
            f.seek(int.from_bytes(f.read(4), "little"))
            header = f.read(24)
            if (len(header) == 24 and header.startswith(b"PE\0\0\x64\x86")
                    and header[23] & 0x20):
                return
    raise ValueError(f"Expected a Windows x64 DLL: {path}")


def package(blender, version, paths):
    dest = ROOT / "releases"
    dest.mkdir(exist_ok=True)
    output = dest / f"FluxSim-{version}-win64.zip"
    # The staging directory is a strict allowlist, never the whole work tree.
    # Normalize mtimes so checkouts made on different dates zip identically.
    stamp = time.mktime((2000, 1, 1, 0, 0, 0, 0, 0, -1))
    with tempfile.TemporaryDirectory(dir=dest) as tmp:
        stage = Path(tmp) / "fluxsim"
        for name in paths:
            p = stage / name
            p.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(SRC / name, p)
            os.utime(p, (stamp, stamp))
        archive = Path(tmp) / output.name
        run(*blender, "build", "--source-dir", stage, "--output-filepath", archive)
        run(*blender, "validate", archive)
        with zipfile.ZipFile(archive) as z:
            if sorted(z.namelist()) != sorted(paths):
                raise ValueError("Unexpected extension archive contents")
            for name in paths:
                with z.open(name) as f:
                    actual = hashlib.file_digest(f, "sha256").hexdigest()
                expected = WHEELS.get(Path(name).name) or sha(SRC / name)
                if actual != expected:
                    raise ValueError("Packaged file mismatch: " + name)
        archive.replace(output)
    print(f"PACKAGE_OK {output}\nSHA256 {sha(output)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--blender", type=Path, required=True, help="Path to Blender 5.3 blender.exe")
    parser.add_argument("--skip-native", action="store_true", help="Reuse the existing x64 DLL")
    parser.add_argument("--check-only", action="store_true",
                        help="Check local DLL, wheels, sources and manifest; no build or downloads")
    args = parser.parse_args()
    exe = args.blender.resolve(strict=True)
    python = (exe.parent / "5.3" / "python" / "bin" / "python.exe").resolve(strict=True)
    blender = [exe, "-b", "--factory-startup", "--offline-mode", "--command", "extension"]
    meta = tomllib.loads((SRC / MANIFEST).read_text(encoding="utf-8"))
    version = meta["version"]
    if not re.fullmatch(r"\d+\.\d+\.\d+(?:[-+][a-zA-Z0-9.+-]+)?", version):
        raise ValueError("Invalid manifest version")
    if sorted(meta["wheels"]) != sorted("./wheels/" + name for name in WHEELS):
        raise ValueError("Manifest and packaging wheel pins disagree")
    scripts = sorted(p.name for p in SRC.glob("*.py"))
    if "__init__.py" not in scripts:
        raise ValueError("Missing extension entry point")
    run(python, "-B", "-I", "-c",
        "import struct,sys,pathlib\n"
        "if sys.version_info[:2] != (3,13) or struct.calcsize('P') != 8: "
        "raise SystemExit('Expected Blender Python 3.13 x64')\n"
        "for p in pathlib.Path('fluxsim').glob('*.py'): compile(p.read_bytes(),str(p),'exec')")
    if not (args.check_only or args.skip_native):
        env = os.environ.copy()
        env["LINK"] = env.get("LINK", "") + " /Brepro"
        run("cmd.exe", "/d", "/c", r"native\build.cmd", env=env)
    check_dll(SRC / NATIVE)
    dependencies(python, args.check_only)
    if args.check_only:
        run(*blender, "validate", SRC)
        print(f"CHECK_OK FluxSim {version}: x64 DLL, {len(WHEELS)} wheels, {len(scripts)} scripts")
    else:
        package(blender, version, [MANIFEST, *scripts, NATIVE, *("wheels/" + w for w in WHEELS)])


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, zipfile.BadZipFile, subprocess.CalledProcessError) as exc:
        raise SystemExit(f"Packaging failed: {exc}") from exc
