"""Build the compiled numerical kernels. Required: a failed build is an error.

The app and generated scripts reconstruct with it; without it the NumPy
reference path is correct but too slow for whole actinides, and a silent
fallback is how a package ships without it. ``KIKA_BUILD_NATIVE=0`` skips the
build explicitly (pure-Python development only).

On Windows three compilers are tried in order: ``clang-cl``, which links with
Visual Studio (the DLLs of an MSVC build, with the vector and AVX2 kernels that
MSVC cannot compile); ``msvc``; and MinGW ``gcc`` on PATH (``mingw32``).
``KIKA_NATIVE_COMPILER`` names the only one to use, as the wheels do.
"""
import os
import shutil
import subprocess
import sys
from pathlib import Path
from setuptools import Distribution, Extension
from setuptools.command.build_ext import build_ext
from setuptools.errors import CCompilerError, PlatformError

def _find_clang_cl():
    found=shutil.which('clang-cl') or shutil.which('clang-cl',path=os.path.join(
        os.environ.get('ProgramFiles',''),'LLVM','bin'))
    if not found:raise PlatformError('clang-cl is neither on PATH nor in Program Files/LLVM')
    return found

CLANG_TARGETS={'win-amd64':'x86_64-pc-windows-msvc','win-arm64':'aarch64-pc-windows-msvc'}

def _clang_builtins(clang):
    """compiler-rt's static library: __builtin_cpu_supports needs it and link.exe does not add it."""
    resources=Path(subprocess.check_output([clang,'/clang:-print-resource-dir'],text=True).strip())
    for name in ('windows/clang_rt.builtins-x86_64.lib','x86_64-pc-windows-msvc/clang_rt.builtins.lib'):
        if (resources/'lib'/name).is_file():return str(resources/'lib'/name)
    raise PlatformError(f'no compiler-rt builtins library for x86_64 under {resources}')

class StrictBuild(build_ext):
    clang_cl=False

    def build_extensions(self):
        msvc=self.compiler.compiler_type=='msvc'
        flags=['/O2','/fp:strict'] if msvc else ['-O3','-fno-fast-math','-ffp-contract=off']
        if self.clang_cl:
            flags=self._use_clang_cl()
        for extension in self.extensions:
            extension.extra_compile_args=flags
            if self.compiler.compiler_type=='mingw32':extension.extra_link_args=['-static-libgcc']
            if sys.platform!='win32':extension.libraries=['m']
        super().build_extensions()

    def _use_clang_cl(self):
        compiler=self.compiler
        if not compiler.initialized:compiler.initialize(self.plat_name)
        compiler.cc=_find_clang_cl()
        compiler.compile_options=[option for option in compiler.compile_options if option!='/GL']
        if self.plat_name=='win-amd64':
            for extension in self.extensions:extension.extra_objects=[_clang_builtins(compiler.cc)]
        # /fp:strict would keep clang from vectorizing; its default already forbids reassociation.
        return [f'--target={CLANG_TARGETS[self.plat_name]}','/clang:-O3','/clang:-ffp-contract=off']

def _run(compiler=None,force=False):
    distribution=Distribution({'ext_modules':[Extension(
        'kika.processing.resonances._rm_native',
        ['kika/processing/resonances/_rm_native.c'],depends=['kika/processing/resonances/_rm_kernel.h',
         'kika/processing/resonances/_urr_kernel.h','kika/processing/resonances/_derivative_kernel.h']), Extension(
        'kika.processing.resonances._coulomb_native',
        ['kika/processing/resonances/_coulomb_native.c']), Extension(
        'kika.processing.doppler._doppler_native',
        ['kika/processing/doppler/_doppler_native.c']), Extension(
        'kika.processing._thermal_native',
        ['kika/processing/_thermal_native.c']), Extension(
        'kika.processing._heating_native',
        ['kika/processing/_heating_native.c']), Extension(
        'kika.processing.tabulation._boosted_native',
        ['kika/processing/tabulation/_boosted_native.c']), Extension(
        'kika.algebra._polynomial_native',
        ['kika/algebra/_polynomial_native.c']), Extension(
        'kika.algebra._thin_native',
        ['kika/algebra/_thin_native.c']), Extension(
        'kika._records_native',
        ['kika/_records_native.c'])]})
    command=StrictBuild(distribution)
    command.inplace=True
    command.clang_cl=compiler=='clang-cl'
    # Binaries of another compiler look up to date to build_ext.
    command.force=force
    if compiler:command.compiler='msvc' if command.clang_cl else compiler
    command.ensure_finalized()
    command.run()

def _add_vswhere_to_path():
    """Without it vcvarsall.bat prints an error that, on a non-English Windows, hides Visual Studio from setuptools."""
    installer=os.path.join(os.environ.get('ProgramFiles(x86)',''),'Microsoft Visual Studio','Installer')
    if os.path.isdir(installer):os.environ['PATH']+=os.pathsep+installer

def build():
    if os.environ.get('KIKA_BUILD_NATIVE')=='0':return
    forced=os.environ.get('KIKA_NATIVE_COMPILER')
    compilers=[forced]
    if sys.platform=='win32':
        _add_vswhere_to_path()
        if not forced:compilers=['clang-cl','msvc']+['mingw32']*bool(shutil.which('gcc'))
    failures=[]
    for compiler in compilers:
        try:
            return _run(compiler,force=bool(forced))
        except (FileNotFoundError,PlatformError,CCompilerError) as error:
            failures.append(f'{compiler or "default compiler"}: {error}')
            print(f'kika: the compiled kernels did not build with {failures[-1]}',file=sys.stderr)
    raise RuntimeError('kika requires its compiled numerical kernels and they did not build: '
        f'{"; ".join(failures)}. Install a C compiler (on Windows, Visual Studio Build Tools, '
        'better with LLVM; elsewhere gcc or clang), or set KIKA_BUILD_NATIVE=0 to skip it knowingly.')

if __name__=='__main__':build()
