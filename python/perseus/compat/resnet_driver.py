"""The earlier names of examples/resnet/impl.py and examples/resnet18/impl.py on convnet.driver (apart from resnet.py:
this import reads the driver's switches)."""
from __future__ import annotations

import numpy as np

from perseus.convnet import driver
from perseus.settings import switch


class ResnetPlanned(driver.ResnetPlanned):
    def onehot(self, regs):
        return self.model.net.onehot([np.real(v) for v in self.decrypt(regs)])


class Resnet18Impl(driver.ResnetImpl):
    """`input_level` set on the class or its subclass, as well as by argument."""
    input_level = None

    def __init__(self, inf, net, **kw):
        super().__init__(inf, net, **{"input_level": type(self).input_level, **kw})


class Resnet18Planned(ResnetPlanned):
    model_name = "resnet18"
    tag_cache = property(lambda self: switch("R18_TAG_CACHE"))
