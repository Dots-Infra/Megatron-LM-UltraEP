"""Per-layer expert bindings backed by one shared UltraEP Manager per EP group."""

import torch

try:
    import ultra_ep
    from ultra_ep import Placement

    HAVE_EPLB = True
except ImportError:
    Placement = None
    HAVE_EPLB = False


# Layers in an EP group share the replica buffers and communication streams.
_eplb_manager_registry = {}


class EPLBManager:
    """Bind one layer's master pointers to the shared UltraEP runtime.

    Each in-flight microbatch saves its own maps in autograd, so PP/VPP
    backward uses the placement from the matching forward.
    """

    def __init__(self, config, ep_group):
        spec = dict(
            num_local_master_experts=config.num_moe_experts // ep_group.size(),
            num_local_redundant_experts=config.moe_num_redundant_experts_per_rank,
            expert_fc1_numel=(2 if config.gated_linear_unit else 1)
            * config.hidden_size
            * config.moe_ffn_hidden_size,
            expert_fc2_numel=config.hidden_size * config.moe_ffn_hidden_size,
            weight_data_dtype=config.params_dtype,
        )
        if ep_group not in _eplb_manager_registry:
            _eplb_manager_registry[ep_group] = ultra_ep.Manager(group=ep_group, **spec)
        self.runtime = _eplb_manager_registry[ep_group]
        if any(getattr(self.runtime, name) != value for name, value in spec.items()):
            raise ValueError(
                "MoE layers sharing an EP manager must have the same expert layout"
            )
        self.comm_stream = self.runtime.get_comm_stream()
        self.weight_ptrs = self.grad_ptrs = None

    def bind_experts(self, fc1_weights, fc2_weights, fc1_grads, fc2_grads):
        self.weight_ptrs = self.runtime.make_weight_ptrs(fc1_weights, fc2_weights)
        self.grad_ptrs = self.runtime.make_grad_ptrs(fc1_grads, fc2_grads)

    def weight_sync(self, placement, async_finish=False):
        return self.runtime.weight_sync(
            placement, *self.weight_ptrs, async_finish=async_finish
        )

    def grad_reduce(self, placement):
        return self.runtime.grad_reduce(placement, *self.grad_ptrs, async_finish=True)

    def finish_grad_reduce(self):
        # Joining submitted communication needs no per-microbatch event slot.
        torch.cuda.current_stream().wait_stream(self.comm_stream)


def clear_eplb_manager_registry():
    """Drop shared owners after all model/graph users have been released."""
    _eplb_manager_registry.clear()
