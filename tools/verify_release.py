"""Install, exercise and uninstall a release in an isolated Blender profile."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
MODULE = "bl_ext.user_default.fluxsim"


def inside_blender():
    import bpy

    phase, temp, archive = sys.argv[sys.argv.index("--") + 1:]
    profile = Path(temp).resolve()
    repo = next(r for r in bpy.context.preferences.extensions.repos if r.module == "user_default")
    folder = Path(repo.directory).resolve()
    if (profile.parent != ROOT / "build" or not profile.name.startswith("release-test-")
            or folder != profile / "ext" / "user_default"):
        raise RuntimeError("Refusing to modify a non-test extension repository")
    target = folder / "fluxsim"
    assert not hasattr(bpy.types.Object, "fluxsim")
    if phase == "install":
        assert not target.exists() and not hasattr(bpy.types, "FLUXSIM_PT_main")
        print("BASELINE_OK")
        result = bpy.ops.extensions.package_install_files(
            filepath=archive, repo="user_default", enable_on_install=True)
    elif phase == "remove":
        assert target.is_dir() and target.resolve().parent == folder
        result = bpy.ops.preferences.addon_enable(module=MODULE)
    else:
        raise ValueError(phase)
    assert result == {"FINISHED"} and hasattr(bpy.types, "FLUXSIM_PT_main")
    assert Path(sys.modules[MODULE].__file__).resolve() == target / "__init__.py"
    assert not hasattr(bpy.types.Object, "fluxsim")
    if phase == "install":
        print("INSTALL_OK", MODULE)
        return

    obj = bpy.context.active_object
    assert bpy.ops.fluxsim.add_physics(kind="CLOTH") == {"FINISHED"}
    cloth = next(m for m in obj.modifiers if m.type == "CLOTH")
    assert bpy.ops.preferences.addon_disable(module=MODULE) == {"FINISHED"}
    assert not hasattr(bpy.types, "FLUXSIM_PT_main") and cloth in obj.modifiers[:]
    result = bpy.ops.extensions.package_uninstall(repo_directory=str(folder), pkg_id="fluxsim")
    assert result == {"FINISHED"} and not target.exists() and cloth in obj.modifiers[:]
    print("RESTORE_OK native cloth preserved")


def verify(exe, archive):
    from package import check_archive

    check_archive(archive)
    build = ROOT / "build"
    build.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=build, prefix="release-test-") as tmp:
        env = {k: v for k, v in os.environ.items() if not k.startswith("BLENDER_USER_")}
        env.update(BLENDER_USER_RESOURCES=tmp, BLENDER_USER_EXTENSIONS=str(Path(tmp) / "ext"),
                   PYTHONDONTWRITEBYTECODE="1", PYTHONUTF8="1")

        def run(script, *args):
            subprocess.run([exe, "-b", "--factory-startup", "--offline-mode", "--python-exit-code",
                            "1", "-P", script, "--", *args], env=env, cwd=ROOT, check=True)

        run(Path(__file__).resolve(), "install", tmp, archive)
        run(ROOT / "tests" / "check_blender_native.py", "--installed")
        run(ROOT / "tests" / "check_round_surface.py", "--installed")
        run(ROOT / "tests" / "check_skin_fem.py", "--installed")
        run(ROOT / "tests" / "check_native_loop.py", "--installed")
        run(ROOT / "tests" / "check_live_contact.py", "--installed")
        run(ROOT / "tests" / "check_playback_modes.py", "--installed")
        run(ROOT / "tests" / "check_preview_ui.py", "--installed")
        run(ROOT / "tests" / "check_tissue_cache.py", "--installed")
        run(ROOT / "tests" / "check_tissue_controls.py", "--installed")
        run(ROOT / "tests" / "check_effectors.py", "--installed")
        run(Path(__file__).resolve(), "remove", tmp, archive)
    print("RELEASE_OK", archive.name)


if __name__ == "__main__":
    if "bpy" in sys.modules or "--factory-startup" in sys.argv:
        inside_blender()
    elif len(sys.argv) == 3:
        verify(Path(sys.argv[1]).resolve(strict=True), Path(sys.argv[2]).resolve(strict=True))
    else:
        raise SystemExit("Usage: python tools/verify_release.py <blender> <archive.zip>")
