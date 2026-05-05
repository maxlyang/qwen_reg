"""
Local gradient-flow test for FlexibleSKAModule.

Tests three things WITHOUT loading Qwen:
  1. Does eta receive a gradient?
  2. Does ssn_gamma receive a gradient (rlax mode)?
  3. Are eta and ssn_gamma still in the optimizer's parameter list after the
     fp32 promotion that mimics what flexible_model.load_runtime does?

The SKA module on its own is small enough to run on CPU in < 1s.

Usage:
    cd /mnt/d/Stanford/CS197/ska-distill-reg
    python qwen_ska_reg/scripts/test_grad_flow.py
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT))

import torch
from qwen_ska_reg.ska_flexible import FlexibleSKAModule


# Tiny dims so this runs in milliseconds on CPU.
D_MODEL = 64
N_HEADS = 4
RANK    = 16
HEAD_DIM = 16
CHUNK   = 8
B, T = 2, 32


def build(norm_mode: str) -> FlexibleSKAModule:
    m = FlexibleSKAModule(
        d_model=D_MODEL,
        n_heads=N_HEADS,
        rank=RANK,
        head_dim=HEAD_DIM,
        chunk_size=CHUNK,
        norm_mode=norm_mode,
        gamma_min=0.25,
        gamma_max=1.0,
        sigma_floor=0.75,
        power_norm_iters=6,
    )
    # SKAModule.__init__ zero-inits out_proj.weight so the branch starts as
    # a no-op. That makes our 1-shot test produce loss=0 and gradients=0
    # everywhere, which tells us nothing. Randomize so the forward computes
    # something nontrivial (this mirrors what training looks like after the
    # first AdamW step has nudged out_proj away from zero).
    with torch.no_grad():
        torch.nn.init.normal_(m.out_proj.weight, std=0.1)
    return m


def fp32_patch(module: torch.nn.Module) -> None:
    """Mimic the load_runtime patch: promote ssn_gamma and eta to fp32."""
    for sub in module.modules():
        for pname in ("ssn_gamma", "eta"):
            p = getattr(sub, pname, None)
            if isinstance(p, torch.nn.Parameter) and p.dtype != torch.float32:
                setattr(
                    sub, pname,
                    torch.nn.Parameter(p.data.float(),
                                       requires_grad=p.requires_grad),
                )


def show_param_state(m: torch.nn.Module, label: str) -> None:
    print(f"\n--- {label} ---")

    # 1. Are eta / ssn_gamma in named_parameters() and trainable?
    seen = {n: p for n, p in m.named_parameters()}
    for key in ("eta", "ssn_gamma"):
        if key not in seen:
            print(f"  {key:>10}: NOT in named_parameters()  (registration broken)")
            continue
        p = seen[key]
        print(f"  {key:>10}: dtype={p.dtype}  requires_grad={p.requires_grad}  "
              f"value={p.item():+.5f}")


def show_grads(m: torch.nn.Module, label: str) -> None:
    print(f"\n--- {label}: gradient inspection ---")
    seen = {n: p for n, p in m.named_parameters()}

    def fmt(p: torch.Tensor) -> str:
        if p.grad is None:
            return "GRAD = None  (no gradient flowed in)"
        if p.grad.numel() == 1:
            return f"grad = {p.grad.item():+.4e}"
        return f"||grad|| = {p.grad.float().norm().item():.4e}  shape={tuple(p.grad.shape)}"

    for key in ("ssn_gamma", "eta", "key_proj.weight",
                "query_proj.weight", "value_proj.weight", "out_proj.weight"):
        if key not in seen:
            print(f"  {key:>22}: NOT FOUND")
            continue
        print(f"  {key:>22}: {fmt(seen[key])}")


def run_one_test(norm_mode: str) -> None:
    print(f"\n{'=' * 70}\nTEST: norm_mode = {norm_mode!r}\n{'=' * 70}")

    torch.manual_seed(0)
    m = build(norm_mode=norm_mode)
    fp32_patch(m)
    show_param_state(m, "after build + fp32_patch")

    # Forward + backward on a random input.
    x = torch.randn(B, T, D_MODEL)
    y = m(x)
    print(f"\n  forward output shape: {tuple(y.shape)}")
    loss = y.pow(2).mean()           # scalar; gradient should be nontrivial
    print(f"  loss = {loss.item():.4f}")
    loss.backward()

    show_grads(m, f"after loss.backward() with norm_mode={norm_mode!r}")


def main() -> int:
    print("FlexibleSKAModule gradient-flow test (no Qwen, no GPU required)")

    # rlax exercises both ssn_gamma and eta paths
    run_one_test("rlax")

    # std exercises only eta (ssn_gamma is unused in std mode)
    run_one_test("std")

    # none also exercises only eta
    run_one_test("none")

    print("\n" + "=" * 70)
    print("Interpretation guide")
    print("=" * 70)
    print("""
  ssn_gamma grad = None in rlax mode:
    → confirmed: BlockCausalSKAFunction.backward returns None for alpha.
      ssn_gamma can never receive gradient through this autograd function.
      Fix: extend backward in ska_implicit.py to compute grad_alpha.

  eta grad = None in any mode:
    → eta is multiplied OUTSIDE the custom autograd function. If grad is None,
      the .to() cast or parameter registration is broken. Need to inspect.

  eta grad = small finite number:
    → gradient flow works end-to-end. Then eta not moving in training likely
      means the gradient magnitude is too small for AdamW to nudge it visibly
      at lr=2e-4 over the lifetime of the run.
""")
    return 0


if __name__ == "__main__":
    sys.exit(main())
