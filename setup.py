#!/usr/bin/env python

from setuptools import setup, find_packages

setup(
    name='nasodinn',
    version=0.1,
    description='Deep learning technique for exoplanet imaging.',
    license='MIT',
    author='Carles Cantero Mitjans',
    author_email='carles.canteromitjans@unige.ch',
    url='https://github.com/kanti92/NA-SODINN',
    packages=find_packages(),
    zip_safe=False,
    classifiers=['Intended Audience :: Science/Research',
                 'License :: MIT License',
                 'Operating System :: MacOS :: MacOS X',
                 'Operating System :: POSIX :: Linux',
                 'Natural Language :: English',
                 'Programming Language :: Python :: 3.9',
                 'Programming Language :: Python :: 3.10',
                 'Programming Language :: Python :: 3.11',
                 'Topic :: Scientific/Engineering :: Astronomy'
                 ]
)
