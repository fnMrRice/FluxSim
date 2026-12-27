"""Isolated acceptance checks for a packaged extension, never the user's Blender profile."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT/'build'


def inside():
    import bpy
    mode, profile, filename = sys.argv[-3:]
    archive = Path(filename)
    profile = Path(profile).resolve()
    prefs = bpy.context.preferences
    repo = next(r for r in prefs.extensions.repos if r.module == 'user_default')
    folder = Path(repo.directory).resolve()
    assert profile.parent == BUILD.resolve() and profile.name.startswith('release-test-')
    assert folder == profile/'ext'/'user_default'
    extension = folder/'fluxsim'
    assert not hasattr(bpy.types.Object,'fluxsim')
    if mode=='baseline':
        assert not extension.exists()
        print('BASELINE_OK')
    elif mode=='install':
        assert not extension.exists()
        result = bpy.ops.extensions.package_install_files(
            filepath=str(archive),repo='user_default',enable_on_install=True)
        assert result == {'FINISHED'} and hasattr(bpy.types.Object,'fluxsim')
        from bl_ext.user_default.fluxsim import settings
        assert settings.HAS_WARP == archive.name.endswith('-warp.zip')
        print('INSTALL_OK',archive.name,'warp=',settings.HAS_WARP)
    elif mode=='remove':
        assert extension.is_dir() and extension.resolve().parent == folder
        assert bpy.ops.preferences.addon_enable(module='bl_ext.user_default.fluxsim') == {'FINISHED'}
        api = bpy.ops.fluxsim
        assert api.demo(kind='SKIN')=={'FINISHED'}
        source = bpy.context.active_object
        assert api.start()=={'FINISHED'} and source.hide_get()
        assert api.control(action='STEP')=={'FINISHED'}
        assert bpy.ops.extensions.package_uninstall(repo_directory=str(folder),pkg_id='fluxsim')=={'FINISHED'}
        assert not hasattr(bpy.types.Object,'fluxsim') and not extension.exists() and not source.hide_get()
        assert not any(o.get('_flux_preview') for o in bpy.data.objects)
        print('RESTORE_OK')
    else:
        raise ValueError(mode)


def verify(exe, archive):
    assert archive.is_file()
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
        names = z.namelist()
        assert 'bin/flux.ptx' in names and 'bin/flux_cpu.dll' in names
        assert any('warp_lang-' in n for n in names)==archive.name.endswith('-warp.zip')
    BUILD.mkdir(exist_ok=True)
    assert BUILD.resolve().parent == ROOT
    with tempfile.TemporaryDirectory(dir=BUILD, prefix='release-test-') as tmp:
        profile = Path(tmp)
        env = os.environ.copy()
        env.update(BLENDER_USER_RESOURCES=str(profile), BLENDER_USER_EXTENSIONS=str(profile/'ext'),
                   WARP_CACHE_PATH=str(BUILD/'warp_cache'), PYTHONDONTWRITEBYTECODE='1', PYTHONUTF8='1')
        def call(script, *args):
            subprocess.run([exe,'-b','--factory-startup','--offline-mode','--python-exit-code','1','-P',
                            script,'--',*args],env=env,cwd=ROOT,check=True)
        def fixture(mode):
            call(Path(__file__).resolve(), mode, profile, archive)
        fixture('baseline')
        fixture('install')
        for check in ['panel','installed','algorithms','volume','coupled','tear','bake_library']:
            call(f'tests/check_{check}.py','--installed')
        fixture('remove')
        fixture('baseline')
    print('RELEASE_OK',archive.name)


if __name__ == '__main__':
    if 'bpy' in sys.modules or '--factory-startup' in sys.argv:
        inside()
    else:
        if len(sys.argv) != 3:
            raise SystemExit('Usage: python tools/verify_release.py path/to/blender.exe releases/FluxSim-version-win64.zip')
        verify(Path(sys.argv[1]).resolve(strict=True), Path(sys.argv[2]).resolve(strict=True))
