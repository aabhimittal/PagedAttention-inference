"""PagedAttention inference engine — a dependency-light, CPU-runnable mini-vLLM.

Public API:

    from pagedattn import LLMEngine, EngineConfig, SamplingParams

The implementation models the parts of a production LLM server that make
PagedAttention valuable: a paged, reference-counted KV cache; copy-on-write
prefix sharing; automatic prefix caching; and a continuous-batching scheduler
with preemption (recompute / swap).
"""
from .attention import dense_attention, paged_attention
from .block_allocator import BlockAllocator, OutOfMemoryError
from .block_manager import AllocStatus, BlockSpaceManager
from .config import CacheConfig, EngineConfig, ModelConfig, SchedulerConfig
from .engine import LLMEngine, RequestOutput
from .kv_cache import KVCachePool
from .model import GPT
from .sampler import SamplingParams, sample
from .scheduler import Scheduler, SchedulerOutputs
from .sequence import Sequence, SequenceGroup, SequenceStatus
from .tokenizer import ByteTokenizer

__version__ = "0.1.0"

__all__ = [
    "LLMEngine", "RequestOutput", "EngineConfig", "ModelConfig", "CacheConfig",
    "SchedulerConfig", "GPT", "SamplingParams", "sample", "Scheduler",
    "SchedulerOutputs", "BlockSpaceManager", "AllocStatus", "BlockAllocator",
    "OutOfMemoryError", "KVCachePool", "Sequence", "SequenceGroup",
    "SequenceStatus", "ByteTokenizer", "paged_attention", "dense_attention",
]
