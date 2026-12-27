"""Build the native Windows extension, or add Warp with --full (Python 3.11+, Blender 5.3 x64, MSVC)."""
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
PTX = "bin/flux.ptx"
WARP_MODULES = {"warp_backend.py", "fem.py", "surface_contacts.py"}
WARP_WHEEL = "warp_lang-1.20.1-py3-none-win_amd64.whl"
# Exact upstream wheel bytes, including transitive dependencies. Never install
# anything into the user's Python or Blender while packaging.
WHEELS = {
    WARP_WHEEL:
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


def dependencies(python, wheels, offline):
    dest = SRC / "wheels"
    missing = []
    for name in wheels:
        wheel = dest / name
        if not wheel.is_file():
            missing.append(name)
        elif sha(wheel) != WHEELS[name]:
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
        dependencies(python, wheels, offline=True)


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


def release_manifest(full, wheels):
    # The checked-in manifest always describes the complete dependency set.
    # Do not rewrite it while building the lean edition or checking its files.
    data = (SRC / MANIFEST).read_bytes()
    meta = tomllib.loads(data.decode("utf-8"))
    if sorted(meta["wheels"]) != sorted("./wheels/" + name for name in WHEELS):
        raise ValueError("Manifest and packaging wheel pins disagree")
    if not full:
        row = f'"./wheels/{WARP_WHEEL}",'.encode("ascii")
        data = b"".join(line for line in data.splitlines(keepends=True) if line.strip() != row)
        if sorted(tomllib.loads(data.decode("utf-8"))["wheels"]) != sorted(
                "./wheels/" + name for name in wheels):
            raise ValueError("Expected a separate Warp wheel line in the manifest")
    version = meta["version"]
    if not re.fullmatch(r"\d+\.\d+\.\d+(?:[-+][a-zA-Z0-9.+-]+)?", version):
        raise ValueError("Invalid manifest version")
    return version, data


def package(blender, version, paths, manifest, full, check_only):
    dest = ROOT / "releases"
    if not check_only:
        dest.mkdir(exist_ok=True)
    suffix = "-warp" if full else ""
    output = dest / f"FluxSim-{version}-win64{suffix}.zip"
    # The staging directory is a strict allowlist, never the whole work tree.
    # Normalize mtimes so checkouts made on different dates zip identically.
    stamp = time.mktime((2000, 1, 1, 0, 0, 0, 0, 0, -1))
    with tempfile.TemporaryDirectory(dir=None if check_only else dest) as tmp:
        stage = Path(tmp) / "fluxsim"
        for name in paths:
            p = stage / name
            p.parent.mkdir(parents=True, exist_ok=True)
            if name == MANIFEST:
                p.write_bytes(manifest)
            else:
                shutil.copyfile(SRC / name, p)
            os.utime(p, (stamp, stamp))
        run(*blender, "validate", stage)
        if check_only:
            return
        archive = Path(tmp) / output.name
        run(*blender, "build", "--source-dir", stage, "--output-filepath", archive)
        run(*blender, "validate", archive)
        with zipfile.ZipFile(archive) as z:
            if sorted(z.namelist()) != sorted(paths):
                raise ValueError("Unexpected extension archive contents")
            for name in paths:
                with z.open(name) as f:
                    actual = hashlib.file_digest(f, "sha256").hexdigest()
                if name == MANIFEST:
                    expected = hashlib.sha256(manifest).hexdigest()
                else:
                    expected = WHEELS.get(Path(name).name) or sha(SRC / name)
                if actual != expected:
                    raise ValueError("Packaged file mismatch: " + name)
        archive.replace(output)
    print(f"PACKAGE_OK {output}\nSHA256 {sha(output)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--blender", type=Path, required=True, help="Path to Blender 5.3 blender.exe")
    parser.add_argument("--full", action="store_true", help="Include optional Warp modules and wheel")
    parser.add_argument("--nvrtc", type=Path, help="NVRTC DLL for PTX generation (defaults to CUDA_PATH)")
    parser.add_argument("--skip-native", action="store_true", help="Reuse the existing x64 DLL and CUDA PTX")
    parser.add_argument("--check-only", action="store_true",
                        help="Check local DLL, PTX, wheels, sources and staged manifest; no build or downloads")
    args = parser.parse_args()
    exe = args.blender.resolve(strict=True)
    python = (exe.parent / "5.3" / "python" / "bin" / "python.exe").resolve(strict=True)
    blender = [exe, "-b", "--factory-startup", "--offline-mode", "--command", "extension"]
    wheels = [w for w in WHEELS if args.full or w != WARP_WHEEL]
    version, manifest = release_manifest(args.full, wheels)
    scripts = sorted(p.name for p in SRC.glob("*.py") if args.full or p.name not in WARP_MODULES)
    required = {"__init__.py", "native_fem.py", "native_contacts.py", "compute.py"}
    if args.full:
        required.update(WARP_MODULES)
    if missing := required.difference(scripts):
        raise ValueError("Missing extension modules: " + ", ".join(sorted(missing)))
    run(python, "-B", "-I", "-c",
        "import struct,sys,pathlib\n"
        "if sys.version_info[:2] != (3,13) or struct.calcsize('P') != 8: "
        "raise SystemExit('Expected Blender Python 3.13 x64')\n"
        "for name in sys.argv[1:]:\n"
        "    p = pathlib.Path('fluxsim') / name\n"
        "    compile(p.read_bytes(), str(p), 'exec')", *scripts)
    if not (args.check_only or args.skip_native):
        env = os.environ.copy()
        env["LINK"] = env.get("LINK", "") + " /Brepro"
        run("cmd.exe", "/d", "/c", r"native\build.cmd", env=env)
        nvrtc = [args.nvrtc.resolve(strict=True)] if args.nvrtc else []
        run(python, "-B", "-I", ROOT / "tools" / "compile_ptx.py", *nvrtc)
    check_dll(SRC / NATIVE)
    ptx = (SRC / PTX).read_bytes()
    if not all(re.search(rb"\." + field + rb"\s", ptx) for field in (b"version", b"target", b"entry")):
        raise ValueError(f"Expected compiled CUDA PTX: {SRC / PTX}")
    dependencies(python, wheels, args.check_only)
    paths = [MANIFEST, *scripts, NATIVE, PTX, *("wheels/" + w for w in wheels)]
    package(blender, version, paths, manifest, args.full, args.check_only)
    if args.check_only:
        print(f"CHECK_OK FluxSim {version}: x64 DLL, CUDA PTX, {len(wheels)} wheels, {len(scripts)} scripts")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, zipfile.BadZipFile, subprocess.CalledProcessError) as exc:
        raise SystemExit(f"Packaging failed: {exc}") from exc
