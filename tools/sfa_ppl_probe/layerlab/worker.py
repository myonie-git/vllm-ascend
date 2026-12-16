"""Loaded by vllm serve --worker-cls, never imported by the CPU-only client."""

from copy import copy
from pathlib import Path

import sfa_case

from vllm_ascend.attention import sfa_v1
from vllm_ascend.worker.worker import NPUWorker

from .audit import inspect_layers, require
from .policy import PACKED_PROFILES, TQ
from .runtime import digest, write_json

RUNTIME = Path(sfa_case.__file__).resolve().parent


class AuditedWorker(NPUWorker):
    def load_model(self, *args, **kwargs):
        if sfa_case.PROFILE in PACKED_PROFILES:
            # INT8 bootstrap runs the C8 checks. Validate the other native format too.
            from vllm_ascend.quantization.methods.kv_cache.turboquant.config import validate_turboquant

            config = copy(self.vllm_config)
            config.cache_config = copy(config.cache_config)
            config.cache_config.cache_dtype = TQ
            validate_turboquant(config)
        return super().load_model(*args, **kwargs)

    def initialize_from_config(self, *args, **kwargs):
        result = super().initialize_from_config(*args, **kwargs)
        actual = Path(sfa_v1.__file__).resolve()
        require(
            actual == RUNTIME / "vllm_ascend/attention/sfa_v1.py" and digest(actual.read_bytes()) == sfa_case.SFA_SHA,
            f"wrong Python overlay: {actual}",
        )
        layers = inspect_layers(
            self.vllm_config.compilation_config.static_forward_context,
            sfa_v1.AscendSFAImpl,
            sfa_case.PROFILE,
        )
        audit = dict(profile=sfa_case.PROFILE, rank=self.rank, step="bound", layers=layers, sfa_sha=sfa_case.SFA_SHA)
        write_json(RUNTIME.parent / "audit" / f"bound-{self.rank}.json", audit)
        print(
            f"SFA_AUDIT_BOUND rank={self.rank} profile={sfa_case.PROFILE} layers={len(layers)} LI8=69",
            flush=True,
        )
        return result
