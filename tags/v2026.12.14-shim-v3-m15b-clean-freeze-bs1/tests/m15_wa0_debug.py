"""M15 WA.0 debug — where do cache_type/tp/model_backend drop between the
server and EngineConfig? (no devices touched; InferenceServer.__init__ and
EngineConfig only)"""
import inspect

from infinilm.server.inference_server import InferenceServer

s = InferenceServer(
    model_path="/tmp/nonexistent",
    model_backend="shim",
    cache_type="paged",
    tensor_parallel_size=4,
    skip_load=True,
)
print("server.cache_type =", s.cache_type)
print("server.tensor_parallel_size =", s.tensor_parallel_size)
print("server.model_backend =", s.model_backend)

src = inspect.getsource(type(s).__init__)
for line in src.splitlines():
    if "model_backend" in line or "self.cache_type =" in line \
            or "self.tensor_parallel_size =" in line:
        print("SRC:", line.strip())

from infinilm.config.engine_config import EngineConfig  # noqa: E402

c = EngineConfig(
    model_backend="shim",
    model_path="/tmp/nonexistent",
    cache_type="paged",
    tensor_parallel_size=4,
)
print("EngineConfig.cache_type =", c.cache_type)
print("EngineConfig.tensor_parallel_size =", c.tensor_parallel_size)
print("EngineConfig.model_backend =", getattr(c, "model_backend", "MISSING"))
