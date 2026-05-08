from setuptools import setup, find_packages

setup(
    name="mira",
    version="0.1.0",
    description="MIRA: Multi-Image Reasoning Agent for visual analysis on HPC clusters",
    author="Raghuvir Duvvuri",
    author_email="dvenkataraghuvir@gmail.com",
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    python_requires=">=3.10",
    install_requires=[
        "torch>=2.2.0",
        "torchvision>=0.17.0",
        "transformers>=4.40.0",
        "ultralytics>=8.2.0",
        "langchain>=0.2.0",
        "sentence-transformers>=3.0.0",
        "gradio>=4.36.0",
        "opencv-python-headless>=4.10.0",
        "Pillow>=10.3.0",
        "numpy>=1.26.0",
        "pandas>=2.2.0",
        "pydantic>=2.7.0",
        "python-dotenv>=1.0.0",
        "tqdm>=4.66.0",
    ],
)
