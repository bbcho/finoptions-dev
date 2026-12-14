import setuptools

with open("README.md", encoding="utf-8") as fh:
    long_description = fh.read()

setuptools.setup(
    name="finoptions",
    version="0.1.6",
    author="Ben Cho",
    license="MIT",
    author_email="ben.cho@gmail.com",
    description="Energy derivatives (futures, options etc...)",
    long_description=long_description,
    long_description_content_type="text/markdown",
    packages=setuptools.find_packages("src"),
    package_dir={"": "src"},
    package_data={"": ["*.csv", "*.json", "*.geojson"]},
    keywords=[
        "Energy",
        "Risk",
        "Crude",
        "Trading",
        "Petroleum",
        "Oil",
        "Refinery",
        "Refined Products",
        "Products",
    ],
    url="https://github.com/bbcho/finoptions-dev",
    install_requires=[
        "numpy>=2.0; python_version >= '3.10'",
        "scipy>=1.13; python_version >= '3.10'",
        "numdifftools>=0.11.2; python_version >= '3.10'",
        "matplotlib>=3.9; python_version >= '3.10'",
        "numpy>=1.21.6; python_version < '3.10'",
        "scipy>=1.7.3; python_version < '3.10'",
        "numdifftools>=0.9.41; python_version < '3.10'",
        "matplotlib>=3.5.3; python_version < '3.10'",
    ],
    extras_require={"test": ["pytest>=7", "pandas>=1.3.5"]},
    include_package_data=True,
    classifiers=[
        "Development Status :: 3 - Alpha",
        "Programming Language :: Python :: 3",
        "Operating System :: OS Independent",
        "Intended Audience :: Financial and Insurance Industry",
    ],
    python_requires=">=3.7",
)
