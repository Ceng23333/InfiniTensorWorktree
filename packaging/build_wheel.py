"""Run in image 434bf325000a with ./source from the pinned InfiniLM checkout."""
import hashlib
import os
import shutil
import sysconfig
import tomllib
from pathlib import Path
from zipfile import ZipFile

from packaging.utils import parse_wheel_filename
from setuptools import Distribution, find_namespace_packages, setup
from setuptools.command.build_py import build_py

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
assert len(native) == 6 and extension in native
class Binary(Distribution):
    def has_ext_modules(self):
        return True

class Stage(build_py):
    def run(self):
        super().run()
        for dest, (path, _) in native.items():
            target = Path(self.build_lib) / dest
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, target)

setup(
    name="infinistack",
    version="0.0.1a0+qy.c610.4.3.0",
    description="InfiniLM 0a1277f with QY paged batching for c610",
    long_description=(source / "backends/qy/README.md").read_text(),
    long_description_content_type="text/markdown",
    url="https://github.com/Ceng23333/InfiniTensorWorktree/tree/v2026.12.23-minicpm5-16a3-qy-main-paged-c610",
    python_requires=">=3.12,<3.13",
    install_requires=project["dependencies"] + ["torch","flash-attn","vllm"],
    extras_require=project["optional-dependencies"],
    package_dir={"": "source/python"},
    packages=find_namespace_packages(where="source/python", exclude=["infinilm.licenses*"]),
    package_data={"infinilm":["licenses/*","licenses/**/*"]},
    distclass=Binary, cmdclass={"build_py":Stage}, zip_safe=False,
    script_args=["bdist_wheel"],
)
whl, = Path("dist").glob("*.whl")
name, version, _, tags = parse_wheel_filename(whl.name)
assert name == "infinistack" and str(version) == "0.0.1a0+qy.c610.4.3.0"
assert set(map(str,tags)) == {"cp312-cp312-linux_x86_64"}
with ZipFile(whl) as z:
    assert z.testzip() is None
    root = source / "python/infinilm"
    for p in root.rglob("*"):
        if p.is_file():
            assert z.read(str(p.relative_to(root.parent))) == p.read_bytes(), p
    for dest, (_, digest) in native.items():
        assert hashlib.sha256(z.read(dest)).hexdigest() == digest, dest
    print("Checked sources, licenses, native binaries and ABI", whl)
