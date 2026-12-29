"""Platform-specific wheels contain the Rust library, including on deploy hosts."""
from pathlib import Path
import subprocess

from setuptools import Distribution, setup
from setuptools.command.build_py import build_py

ROOT = Path(__file__).resolve().parent


class BinaryDistribution(Distribution):
    def has_ext_modules(self):
        # The library is loaded via ctypes, so setuptools cannot detect it.
        return True


class BuildPython(build_py):
    def run(self):
        build = ROOT / "native/build.sh"
        if build.exists():
            subprocess.run([str(build)], check=True)
        elif not (ROOT / "src/blockcoach/engine/_rollout.so").is_file():
            raise RuntimeError("Missing Rust sources and prebuilt rollout library")
        super().run()


setup(distclass=BinaryDistribution, cmdclass={"build_py": BuildPython})
