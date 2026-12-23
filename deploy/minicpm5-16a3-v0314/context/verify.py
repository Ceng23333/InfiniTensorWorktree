"""Validate the image's pinned packages, wheel files and (at runtime) dynamic linkage."""
import hashlib
import importlib.metadata as meta
import json
import sys
from pathlib import Path
from packaging.requirements import Requirement

root = Path(__file__).resolve().parent
assert sys.version_info[:2] == (3, 12)
assert json.loads(Path('/usr/local/dlgpu/sdk/version.json').read_text())['version'] == '4.3.0'
versions = dict(infinistack='0.0.1a0+qy.c610.4.3.0', xxhash='4.1.0',
                vllm='0.21.0+cu117.dl19.sdk202606161052', torch='2.9.1+dl22.sdk202603121743')
versions['flash-attn'] = '2.8.4+dl14.torch291.sdk202603121743'
for package, expected in versions.items():
    actual = meta.version(package)
    print(package, actual)
    assert actual == expected, package
dist = meta.distribution("infinistack")
for dep in dist.requires or ():
    r = Requirement(dep)
    if r.marker is None or r.marker.evaluate({'extra': 'server'}):
        assert meta.version(r.name) in r.specifier, dep
expected = {Path(line.split()[1]).name: line.split()[0]
            for line in (root/'native.sha256').read_text().splitlines()}
paths = {Path(dist.locate_file(p)).resolve() for p in dist.files if p.name in expected}
assert len(paths) == len(expected) == 6
for p in sorted(paths):
    assert hashlib.sha256(p.read_bytes()).hexdigest() == expected[p.name], p
    print('verified', p)
if '--metadata' not in sys.argv:
    import infinilm
    import _infinilm
    from infinilm.llm.model_runner.qy_ops import load_ops
    load_ops()
    maps = {Path(line.split()[-1]).resolve() for line in Path('/proc/self/maps').read_text().splitlines()
            if '/libinfini' in line or '/_infinilm.' in line}
    assert maps == paths, maps ^ paths
    print('All six libraries loaded from the installed wheel', infinilm.__file__)
