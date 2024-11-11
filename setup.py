from setuptools import setup

setup(
    name='threepoint_py',
    version='0.5.0',
    description=' Code for modelling 3pt statistics',
    url='',
    author='Laila Linke',
    author_email='laila.linke@uibk.ac.at',
    packages=['threepoint_py'],
    install_requires=['numpy',
                      'scipy',
                      'numba',
                      'tensorflow',
                      'tqdm',
                      'tf_keras',
                      'baccoemu'],
    classifiers=[
        'Development Status :: 3 - Alpha',
        'Environment :: GPU :: NVIDIA CUDA :: 12 :: 12.1'
        'Intended Audience :: Science/Research',
        'License :: OSI Approved :: GNU General Public License v3 or later (GPLv3+)',  
        'Operating System :: POSIX :: Linux',        
        'Programming Language :: Python :: 3',
        'Topic :: Scientific/Engineering :: Astronomy',
    ],
)