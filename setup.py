from setuptools import setup, Extension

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
        'Programming Language :: Python :: 3',
        'Topic :: Scientific/Engineering :: Astronomy',
    ],
)