"""perseus: Python orchestration over the Rust + CUDA core (`perseus._pc`).

Model code describes computations with the `impl` layer; GPU-free capture (fake) produces the op graph,
`plan` places bootstraps, and the Rust core compiles graph + plan into a replayable program.
"""
__version__ = "0.1.0"

import importlib.machinery as _machinery
import sys as _sys

# modules of earlier versions that no file provides any more: perseus.compat has what they held
_GONE = frozenset("""
examples.bert.planned examples.defaults examples.gpt2.block examples.gpt2.ref examples.gpt2.slotcache
examples.llama.block examples.resnet.batch examples.resnet.even_relu examples.resnet.impl
examples.resnet.model examples.resnet.mux examples.resnet18.impl examples.resnet18.model
examples.sana.fold examples.sana.kernels examples.sana.mirror_run examples.sana.nl examples.vit.planned
examples.vit.prefill impl.bconv impl.conv impl.mconv examples.llama""".split())


class _Earlier:
    """Last on sys.meta_path. Finding imports nothing: Python holds its import lock meanwhile."""

    @staticmethod
    def find_spec(name, path=None, target=None):
        if name.startswith("perseus.") and name[8:] in _GONE:
            return _machinery.ModuleSpec(name, _Earlier, is_package=name == "perseus.examples.llama")
        return None

    @staticmethod
    def create_module(spec):
        return None

    @staticmethod
    def exec_module(module):
        from .compat import Loader
        Loader().exec_module(module)

    @staticmethod
    def get_code(name):
        from .compat import Loader
        return Loader().get_code(name)


if not any(getattr(f, "__qualname__", "") == "_Earlier" for f in _sys.meta_path):
    _sys.meta_path.append(_Earlier)
