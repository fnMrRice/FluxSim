"""Build and validate the Windows x64 FluxSim extension (Python 3.11+, MSVC)."""
import argparse
import hashlib
from pathlib import Path
import re
import subprocess
import tempfile
import tomllib
import zipfile

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = "blender_manifest.toml"
KERNEL = "tissue_xpbd.dll"
FILES = ("__init__.py", MANIFEST, "physics.py", "rounding.py", "ui.py",
         "skin.py", "controls.py", "effectors.py", "dynamics.py", "tissue.py", "tissue_cache.py",
         "cache_ui.py", "tissue_ui.py", "live.py", KERNEL)


def source_file(name):
    return ROOT / ("build" if name == KERNEL else "fluxsim") / name


def check_archive(path):
    with zipfile.ZipFile(path) as archive:
        if sorted(archive.namelist()) != sorted(FILES):
            raise ValueError("Unexpected or duplicate extension files")
        for name in FILES:
            if archive.read(name) != source_file(name).read_bytes():
                raise ValueError(f"Archive differs from source: {name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--blender", required=True, type=Path, help="Path to the Blender executable")
    exe = parser.parse_args().blender.resolve(strict=True)
    source = ROOT / "fluxsim"
    meta = tomllib.loads((source / MANIFEST).read_text(encoding="utf-8"))
    if meta["id"] != "fluxsim" or meta.get("wheels"):
        raise ValueError("Expected the native FluxSim manifest without wheels")
    version = meta["version"]
    if not re.fullmatch(r"\d+\.\d+\.\d+(?:[-+][a-zA-Z0-9.+-]+)?", version):
        raise ValueError("Invalid extension version")
    output = ROOT / "releases" / f"FluxSim-{version}.zip"
    output.parent.mkdir(exist_ok=True)
    subprocess.run([str(ROOT / "native" / "build.cmd")], cwd=ROOT, check=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        path = Path(temp) / output.name
        with zipfile.ZipFile(path, "w") as archive:
            for name in FILES:
                data = source_file(name).read_bytes()
                if name.endswith(".py"):
                    compile(data, name, "exec")
                # Normalize timestamps, OS and mode independently of the checkout.
                entry = zipfile.ZipInfo(name, (2000, 1, 1, 0, 0, 0))
                entry.create_system = 3
                entry.external_attr = 0o100644 << 16
                archive.writestr(entry, data, compress_type=zipfile.ZIP_DEFLATED, compresslevel=9)
        check_archive(path)
        subprocess.run([exe, "-b", "--factory-startup", "--offline-mode",
                        "--command", "extension", "validate", path], check=True, cwd=ROOT)
        path.replace(output)
    print(f"PACKAGE_OK {output}\nSHA256 {hashlib.sha256(output.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    main()
