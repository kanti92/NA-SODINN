#!/usr/bin/env python

import os
import re
from setuptools import setup
try:
    # pip >=20
    from pip._internal.network.session import PipSession
    from pip._internal.req import parse_requirements
except ImportError:
    try:
        # 10.0.0 <= pip <= 19.3.1
        from pip._internal.download import PipSession
        from pip._internal.req import parse_requirements
    except ImportError:
        # pip <= 9.0.3
        from pip.download import PipSession
        from pip.req import parse_requirements
from setuptools.command.install import install
from setuptools.command.develop import develop


# Hackishly override of the install method
class InstallReqs(install):
    def run(self):
        print("Installing NA-SODINN ...")
        os.system('pip install -r requirements.txt')
        install.run(self)


class InstallDevReqs(develop):
    def run(self):
        print("Installing NA-SODINN (dev) ...")
        os.system('pip install -r requirements-dev.txt')
        develop.run(self)


def resource(*args):
    return os.path.join(os.path.abspath(os.path.join(__file__, os.pardir)),
                        *args)


# parse_requirements() returns generator of pip.req.InstallRequirement objects
reqs = parse_requirements(resource('requirements.txt'), session=PipSession)
try:
    requirements = [str(ir.requirement) for ir in reqs]
except:
    requirements = [str(ir.req) for ir in reqs]

'''
reqs_dev = parse_requirements(resource('requirements-dev.txt'), 
                              session=PipSession)
try:
    requirements_dev = [str(ir.requirement) for ir in reqs_dev]
except:
    requirements_dev = [str(ir.req) for ir in reqs_dev]
'''

with open(resource('README.rst')) as readme_file:
    README = readme_file.read()

with open(resource('nasodinn', '__init__.py')) as version_file:
    version_file = version_file.read()
    VERSION = re.search(r"""^__version__ = ['"]([^'"]*)['"]""",
                        version_file, re.M)
    VERSION = VERSION.group(1)


PACKAGES = ['nasodinn']

setup(
    name='nasodinn',
    version=VERSION,
    description='Deep learning technique for exoplanet imaging.',
    long_description=README,
    license='MIT',
    author='Carles Cantero Mitjans',
    author_email='carles.canteromitjans@unige.ch',
    url='https://github.com/kanti92/NA-SODINN',
    cmdclass={'install': InstallReqs},
    packages=PACKAGES,
    install_requires=requirements,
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
