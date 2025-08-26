# /app/sitecustomize.py
import numpy as _np
# 補回 NumPy 1.24 移除的常見別名
if not hasattr(_np, "int"):     _np.int     = int
if not hasattr(_np, "float"):   _np.float   = float
if not hasattr(_np, "bool"):    _np.bool    = bool
if not hasattr(_np, "object"):  _np.object  = object
if not hasattr(_np, "complex"): _np.complex = complex
if not hasattr(_np, "long"):    _np.long    = int
if not hasattr(_np, "str"):     _np.str     = str
if not hasattr(_np, "unicode"): _np.unicode = str