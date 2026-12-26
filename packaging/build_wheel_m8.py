"""Build the Qwen4-Mars-X203 aarch64 (metax-8) infinistack wheel.

Run inside the hpcc-x201-pytorch hc2.32.0.3 image with:
  ./source            clean pinned InfiniLM `python/` + `pyproject.toml`
                      (InfiniLM @ 29c94235cc243016f8c99498af1049b4c1e8d08b)
  /work/InfiniLM      the built and installed InfiniLM tree (native artifacts)
"""
import hashlib
import sysconfig
from pathlib import Path
from zipfile import ZipFile

from packaging.utils import parse_wheel_filename
from setuptools import Distribution, find_namespace_packages, setup
from setuptools.command.build_py import build_py

try:
    import tomllib
except ModuleNotFoundError:
    import tomli as tomllib

source = Path("source")
project = tomllib.loads((source / "pyproject.toml").read_text())["project"]
artifacts = Path("/work/InfiniLM")
extension = "_infinilm" + sysconfig.get_config_var("EXT_SUFFIX")
native = {}
for line in Path("native.sha256").read_text().splitlines():
    digest, name = line.split()
    path = artifacts / name
    assert hashlib.sha256(path.read_bytes()).hexdigest() == digest, name
    dest = path.name if path.name == extension else "infinilm/_lib/" + path.name
    native[dest] = (path, digest)
assert len(native) == 5 and extension in native

class Binary(Distribution):
    def has_ext_modules(self):
        return True

class Stage(build_py):
    def run(self):
        super().run()
        for dest, (path, _) in native.items():
            target = Path(self.build_lib) / dest
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil_copy2(path, target)

def shutil_copy2(src, dst):
    import shutil
    shutil.copy2(src, dst)

VERSION = "0.0.1a0+qwen4.marsx203.aarch64.29c9423"
setup(
    name="infinistack",
    version=VERSION,
    description="InfiniLM 29c9423 with Qwen4-35B-A3B Mars X203 TP4 support (aarch64, hpcc 2.32 era)",
    long_description=(source / "README_WHEEL.md").read_text(),
    long_description_content_type="text/markdown",
    url="https://github.com/Ceng23333/InfiniTensorWorktree/tree/v2026.12.26-qwen4-35b-a3b-mars-x203-metax8",
    python_requires=">=3.10,<3.11",
    install_requires=project["dependencies"] + ["torch"],
    extras_require=project.get("optional-dependencies", {}),
    package_dir={"": "source/python"},
    packages=find_namespace_packages(where="source/python", exclude=["infinilm.licenses*"]),
    package_data={"infinilm": ["licenses/*", "licenses/**/*"]},
    distclass=Binary, cmdclass={"build_py": Stage}, zip_safe=False,
    script_args=["bdist_wheel"],
)
whl, = Path("dist").glob("*.whl")
name, version, _, tags = parse_wheel_filename(whl.name)
assert name == "infinistack" and str(version) == VERSION
assert set(map(str, tags)) == {"cp310-cp310-linux_aarch64"}, tags
with ZipFile(whl) as z:
    assert z.testzip() is None
    root = source / "python/infinilm"
    for p in root.rglob("*"):
        if p.is_file():
            assert z.read(str(p.relative_to(root.parent))) == p.read_bytes(), p
    for dest, (_, digest) in native.items():
        assert hashlib.sha256(z.read(dest)).hexdigest() == digest, dest
    print("Checked sources, licenses, native binaries and ABI", whl)
