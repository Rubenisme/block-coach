"""Build the Rust library before collection imports the engine and loads it."""
import subprocess
from pathlib import Path


def pytest_sessionstart(session):
    subprocess.run([str(Path(__file__).resolve().parents[1] / "native/build.sh")], check=True)
