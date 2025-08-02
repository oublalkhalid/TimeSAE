from setuptools import setup, find_packages
import pathlib
here = pathlib.Path(__file__).parent.resolve()
long_description = (here / 'README.md').read_text(encoding='utf-8')

setup(
    name='timesae',
    version='1.1.0',
    description='Explainable AI for black-box models using Sparse Autoencoders',
    long_description=long_description,
    long_description_content_type='text/markdown',
    author='TimeSAE Team',
    url='https://github.com/timesae/timesae', 
    project_urls={
        'Documentation': 'https://github.com/timesae/timesae#readme',
        'Source': 'https://github.com/timesae/timesae',
        'Tracker': 'https://github.com/timesae/timesae/issues',
    },
    packages=find_packages(exclude=['tests', 'docs', 'examples']),
    include_package_data=True,
    python_requires='>=3.7',
    install_requires=[
        'numpy>=1.21',
        'scipy>=1.7',
        'torch>=1.9',
        'scikit-learn>=0.24',
        'pandas>=1.3'
    ],
    extras_require={
        'xai': ['shap>=0.41', 'lime>=0.2.0.1'],
        'dev': ['pytest', 'black', 'flake8']
    },
    classifiers=[
        'Development Status :: 4 - Beta',
        'Intended Audience :: Developers',
        'Intended Audience :: Science/Research',
        'Topic :: Scientific/Engineering :: Artificial Intelligence',
        'Topic :: Software Development :: Libraries :: Python Modules',
        'Topic :: Scientific/Engineering :: Explainable AI',
        'License :: OSI Approved :: MIT License',
        'Programming Language :: Python :: 3',
        'Programming Language :: Python :: 3.7',
        'Programming Language :: Python :: 3.8',
        'Programming Language :: Python :: 3.9',
        'Programming Language :: Python :: 3.10',
    ],
    license='MIT',
    zip_safe=False,
)
