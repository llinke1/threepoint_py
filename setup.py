import os
import shutil
import sys
import tempfile

from setuptools import setup, Extension
from setuptools.command.build_ext import build_ext
from setuptools.errors import CompileError


class build_ext_portable(build_ext):
    """Builds with clang on macOS and without the compiler flags that the compiler rejects."""

    def build_extensions(self):
        # A conda python on macOS may name a compiler that is not installed
        clang = shutil.which('clang')
        if sys.platform == 'darwin' and clang:
            self.compiler.compiler_so[0] = clang
            self.compiler.linker_so[0] = clang
        for ext in self.extensions:
            ext.extra_compile_args = [flag for flag in ext.extra_compile_args if self._accepts(flag)]
        super().build_extensions()

    def _accepts(self, flag):
        with tempfile.TemporaryDirectory() as tmp:
            src = os.path.join(tmp, 'probe.c')
            with open(src, 'w') as f:
                f.write('int main(void){ return 0; }\n')
            try:
                self.compiler.compile([src], output_dir=tmp, extra_postargs=[flag])
            except CompileError:
                print('The compiler rejects %s, building without it.' % flag)
                return False
        return True


setup(
    name='threepoint_py',
    version='0.5.0',
    description=' Code for modelling 3pt statistics',
    url='',
    author='Laila Linke',
    author_email='laila.linke@uibk.ac.at',
    packages=['threepoint_py'],
    # glibc only provides its vectorised exp and log with -ffast-math. It must not reach the linker,
    # where it would flush denormals to zero in the whole python process.
    ext_modules=[Extension('threepoint_py.bihalofit_clib',
                           sources=['threepoint_py/src/bihalofit.c'],
                           extra_compile_args=['-O3', '-std=c99', '-ffast-math', '-fopenmp-simd', '-Wall', '-Wextra'],
                           extra_link_args=['-lm'])],
    cmdclass={'build_ext': build_ext_portable},
    install_requires=['numpy',
                      'jax',
                      'interpax',
                      'cloelib[camb]>=0.11',
                      'cubature'],
    license='GPL-3.0-or-later',
    classifiers=[
        'Development Status :: 3 - Alpha',
        'Intended Audience :: Science/Research',
        'Operating System :: POSIX :: Linux',
        'Operating System :: MacOS',
        'Programming Language :: Python :: 3',
        'Topic :: Scientific/Engineering :: Astronomy',
    ],
)
