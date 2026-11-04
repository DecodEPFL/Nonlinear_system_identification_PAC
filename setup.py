try:
    from setuptools import setup
except ImportError:
    from distutils.core import setup


setup(
    name='nonlinear-system-identification-pac',
    version='1.0.0',
    url='https://github.com/DecodEPFL/Nonlinear_system_identification_PAC',
    license='CC-BY-4.0 License',
    author='Laura Meroi',
    author_email='laura.meroi@epfl.ch',
    description='Internal Controller Identification: closed-loop identification of nonlinear systems with stability and generalization guarantees',
    install_requires=['torch>=2.3',
                      'numpy>=1.24.4',
                      'scipy>=1.13.1',
                      'matplotlib==3.8.4'],
    classifiers=[
        "Programming Language :: Python :: 3",
        "License :: OSI Approved :: MIT License",
    ],
    python_requires='>=3.10.12',
)
