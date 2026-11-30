"""Backward-compatible alias for :mod:`crewai_core.security.ssrf_adapter`.

The module moved to crewai-core. Aliasing the module object, rather than
re-exporting names, keeps ``mock.patch`` on this path working.
"""

import sys

from crewai_core.security import ssrf_adapter as _module


sys.modules[__name__] = _module
