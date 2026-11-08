"""Switch the standing prior on for every FIND model a Python process builds, without editing the frozen fitting code.

Put this folder first on PYTHONPATH and set the environment; Python imports `sitecustomize` at start-up, and child processes inherit both:

    FTR_SHAPE_PRIOR          path of the prior (.npz from scripts/prior_a/build_standing_prior.py)      required to switch it on
    FTR_SHAPE_PRIOR_BALANCE  gradient balance at the first backward (e.g. 0.3)                           one of the two
    FTR_SHAPE_PRIOR_WEIGHT   fixed weight instead of the balance
    FTR_SHAPE_PRIOR_ONLY_IN  only when the script name (sys.argv[0]) contains this text (e.g. "refit"); empty: every process
    FTR_SHAPE_PRIOR_LOG      folder for one JSON record per process (weight, number of hook calls, prior energy at exit)

When the module `...FOUND.model` is imported (as `FOCUS.utils.FOUND.FOUND.model` or as `FOUND.model`), its class `FIND` gets a wrapped
`__init__` that attaches the prior (reconstruction/shape_prior/standing_prior.py) to the new model. Nothing else changes; without
FTR_SHAPE_PRIOR this file does nothing.
"""
import os
import sys

_PATH = os.environ.get('FTR_SHAPE_PRIOR', '')
_ONLY = os.environ.get('FTR_SHAPE_PRIOR_ONLY_IN', '')

if _PATH and (not _ONLY or _ONLY in os.path.basename(sys.argv[0] if sys.argv and sys.argv[0] else '')):
    import atexit
    import importlib.abc
    import importlib.util
    import json
    import time

    _HERE = os.path.dirname(os.path.abspath(__file__))
    sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(_HERE))))       # .../project, for `reconstruction.shape_prior`
    _HOOKS = []
    _STATE = {}

    def _patch(module):
        cls = getattr(module, 'FIND', None)
        if cls is None or getattr(cls, '_ftr_shape_prior', False):
            return
        from reconstruction.shape_prior.standing_prior import StandingPrior, attach, file_sha256
        if 'prior' not in _STATE:
            _STATE['prior'] = StandingPrior.load(_PATH)
            _STATE['sha256'] = file_sha256(_PATH)
        original = cls.__init__

        def __init__(self, *a, **k):
            original(self, *a, **k)
            hook = attach(self, _STATE['prior'], weight=float(os.environ.get('FTR_SHAPE_PRIOR_WEIGHT', 0) or 0),
                          balance=float(os.environ.get('FTR_SHAPE_PRIOR_BALANCE', 0) or 0), log=lambda s: print(s, flush=True))
            _HOOKS.append(hook)
            print(f'shape prior attached to FIND ({module.__name__}), prior {_PATH} sha256 {_STATE["sha256"][:12]}', flush=True)

        cls.__init__ = __init__
        cls._ftr_shape_prior = True

    class _Finder(importlib.abc.MetaPathFinder):
        def find_spec(self, name, path, target=None):
            if not (name == 'FOUND.model' or name.endswith('.FOUND.model')):
                return None
            for finder in sys.meta_path:
                if finder is self or not hasattr(finder, 'find_spec'):
                    continue
                spec = finder.find_spec(name, path, target)
                if spec is not None and spec.loader is not None:
                    loader = spec.loader
                    exec_module = loader.exec_module

                    def exec_and_patch(module, _exec=exec_module):
                        _exec(module)
                        _patch(module)
                    loader.exec_module = exec_and_patch
                    return spec
            return None

    sys.meta_path.insert(0, _Finder())

    def _record():
        folder = os.environ.get('FTR_SHAPE_PRIOR_LOG', '')
        if not folder or not _HOOKS:
            return
        os.makedirs(folder, exist_ok=True)
        rec = dict(argv=sys.argv, prior=_PATH, prior_sha256=_STATE.get('sha256'), models=[h.state() for h in _HOOKS], time=time.time())
        with open(os.path.join(folder, f'shape_prior_{os.getpid()}_{int(time.time())}.json'), 'w', encoding='utf-8') as f:
            json.dump(rec, f, indent=1, ensure_ascii=False)

    atexit.register(_record)
