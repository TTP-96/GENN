"""
Tests for U(1) gauge theory components: samplers, gauge invariance, out-of-distribution checks on beta.

Example usage:

From folder GENN/tests/ you can rum (having already trained a model and saved a checkpoint):

python ../run_tests.py --ckpt runs/u1lcnn/ckpt.pt 
"""



import math
import torch
import torch.nn.functional as F
import os

from main import (
    U1MCConfig,
    U1SiteNet2D,

    heatbath_u1_2d_checkerboard,
    metropolis_u1_2d_staple,

    plaquette_u1,
    action_density_plaq_cos,
    gauge_transform_links_u1,

    c_real,
    c_exp_i,
    shift_xy,
    c_mul,
    c_conj

)





# -----------------------------
# Helpers for diagnostics
# -----------------------------

@torch.no_grad()
def avg_re_plaquette(U: torch.Tensor) -> float:
    """
    Returns <Re P> averaged over batch and lattice sites.
    U: [B,2,Nx,Ny,2]
    """
    P = plaquette_u1(U)  # [B,Nx,Ny,2]
    return c_real(P).mean().item()

@torch.no_grad()
def avg_action_density(U: torch.Tensor) -> float:
    """
    Returns <1 - Re P> averaged over batch and lattice sites.
    """
    y = action_density_plaq_cos(U)  # [B,1,Nx,Ny]
    return y.mean().item()

def random_gauge_u1(B: int, Nx: int, Ny: int, device=None) -> torch.Tensor:
    """
    Random site gauge transformation g(x) in U(1).
    Returns g: [B,Nx,Ny,2]
    """
    theta = (2 * math.pi) * (torch.rand(B, Nx, Ny, device=device) - 0.5)
    return c_exp_i(theta)  # unit modulus already

@torch.no_grad()
def gauge_invariance_test_targets(U: torch.Tensor, n_trials: int = 5) -> dict:
    """
    Check that y(U) == y(g.U) for random gauge transforms.
    Returns summary stats.
    """
    device = U.device
    B, _, Nx, Ny, _ = U.shape
    y0 = action_density_plaq_cos(U)
    diffs = []
    for _ in range(n_trials):
        g = random_gauge_u1(B, Nx, Ny, device=device)
        Ut = gauge_transform_links_u1(U, g)
        y1 = action_density_plaq_cos(Ut)
        diffs.append((y1 - y0).abs().max().item())
    return {
        "target_max_abs_diff_over_trials": max(diffs) if diffs else 0.0,
        "target_mean_abs_diff_over_trials": float(sum(diffs)/len(diffs)) if diffs else 0.0,
    }

@torch.no_grad()
def gauge_invariance_test_model(model, U: torch.Tensor, n_trials: int = 5) -> dict:
    """
    Check that pred(U) == pred(g.U) for random gauge transforms.
    Returns summary stats.
    """
    model.eval()
    device = U.device
    B, _, Nx, Ny, _ = U.shape
    p0 = model(U)
    diffs = []
    for _ in range(n_trials):
        g = random_gauge_u1(B, Nx, Ny, device=device)
        Ut = gauge_transform_links_u1(U, g)
        p1 = model(Ut)
        diffs.append((p1 - p0).abs().max().item())
    return {
        "pred_max_abs_diff_over_trials": max(diffs) if diffs else 0.0,
        "pred_mean_abs_diff_over_trials": float(sum(diffs)/len(diffs)) if diffs else 0.0,
    }

@torch.no_grad()
def gauge_equivariance_test_link_features(conv_module, U: torch.Tensor, V: torch.Tensor, n_trials: int = 3) -> dict:
    """
    Test that conv_module(U,V) transforms covariantly under gauge transforms of U and V.
    U: [B,2,Nx,Ny,2] gauge links
    V: [B,C,2,Nx,Ny,2] link features
    conv_module: function taking (U,V) and returning transformed link features of same shape as
    """
    device = U.device
    B, _, Nx, Ny, _ = U.shape

    def gauge_transform_link_feature_u1(Vin: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
        # Vin: [B,C,2,Nx,Ny,2], g: [B,Nx,Ny,2]
        gx = g
        g_xp = shift_xy(g, sx=+1, sy=0)
        g_yp = shift_xy(g, sx=0, sy=+1)

        Vx = Vin[:, :, 0]
        Vy = Vin[:, :, 1]
        Vx_t = c_mul(c_mul(gx.unsqueeze(1), Vx), c_conj(g_xp.unsqueeze(1)))
        Vy_t = c_mul(c_mul(gx.unsqueeze(1), Vy), c_conj(g_yp.unsqueeze(1)))
        return torch.stack([Vx_t, Vy_t], dim=2)

    out0 = conv_module(U, V)
    diffs = []
    for _ in range(n_trials):
        g = random_gauge_u1(B, Nx, Ny, device=device)
        Ut = gauge_transform_links_u1(U, g)
        Vt = gauge_transform_link_feature_u1(V, g)

        out1 = conv_module(Ut, Vt)
        out0_t = gauge_transform_link_feature_u1(out0, g)

        diffs.append((out1 - out0_t).abs().max().item())

    return {
        "link_feature_equiv_max_abs_diff": max(diffs) if diffs else 0.0,
        "link_feature_equiv_mean_abs_diff": float(sum(diffs)/len(diffs)) if diffs else 0.0,
    }

# -----------------------------
# Test 1: Sampler sanity check
# -----------------------------

def test_samplers(cfg: U1MCConfig, batch: int, n_batches: int, device: torch.device):
    """
    Compare staple sampler vs HB sampler by estimating <Re P> and <1-ReP>.
    """
    reP_staple = []
    reP_HB = []
    act_staple = []
    act_HB = []

    for _ in range(n_batches):
        U1 = metropolis_u1_2d_staple(cfg, batch=batch, device=device)
        U2 = heatbath_u1_2d_checkerboard(cfg, batch=batch, device=device)

        reP_staple.append(avg_re_plaquette(U1))
        reP_HB.append(avg_re_plaquette(U2))
        act_staple.append(avg_action_density(U1))
        act_HB.append(avg_action_density(U2))
    def mean_std(xs):
        t = torch.tensor(xs, dtype=torch.float64)
        return t.mean().item(), t.std(unbiased=True).item() if len(xs) > 1 else 0.0

    m1, s1 = mean_std(reP_staple)
    m2, s2 = mean_std(reP_HB)
    a1, as1 = mean_std(act_staple)
    a2, as2 = mean_std(act_HB)

    a_analytic = analytic_action_density(cfg.beta).item()
    m_analytic = 1.0 - a_analytic

    print("=== Sampler comparison ===")
    print(f"beta={cfg.beta} L=({cfg.nx},{cfg.ny}) n_sweeps={cfg.n_sweeps} step={cfg.step_size}")
    print(f"<Re P> staple : {m1:.6f} ± {s1:.6f}   (over {n_batches} batches)")
    print(f"<Re P> HB : {m2:.6f} ± {s2:.6f}")
    print(f"Analytic <Re P>: {m_analytic:.6f}")
    print()
    
    print(f"<1-ReP> staple: {a1:.6f} ± {as1:.6f}")
    print(f"<1-ReP> HB: {a2:.6f} ± {as2:.6f}")
    print(f"Analytic <1-ReP>: {a_analytic:.6f}")
    print()

    print(f"abs diff <ReP> : {abs(m1-m2):.6e}")
    print(f"abs diff <1-ReP>: {abs(a1-a2):.6e}")
    print()

# -----------------------------
# Test 2: Gauge invariance checks
# -----------------------------

def test_gauge_invariance(cfg: U1MCConfig, batch: int, device: torch.device, model=None, n_trials: int = 5):
    """
    Generate one batch U and test invariance of target and (optionally) model prediction.
    """
    U = metropolis_u1_2d_staple(cfg, batch=batch, device=device)

    tstats = gauge_invariance_test_targets(U, n_trials=n_trials)
    print("=== Gauge invariance: target y(U) ===")
    print(f"max |y(g.U)-y(U)| over {n_trials} trials:  {tstats['target_max_abs_diff_over_trials']:.6e}")
    print(f"mean max-diff over trials:               {tstats['target_mean_abs_diff_over_trials']:.6e}")
    print()

    if model is not None:
        mstats = gauge_invariance_test_model(model, U, n_trials=n_trials)
        print("=== Gauge invariance: model pred(U) ===")
        print(f"max |pred(g.U)-pred(U)| over {n_trials} trials: {mstats['pred_max_abs_diff_over_trials']:.6e}")
        print(f"mean max-diff over trials:                {mstats['pred_mean_abs_diff_over_trials']:.6e}")
        print()

def analytic_action_density(beta: float) -> float:
    """
    Analytic infinite-volume action density for U(1) in 2D.
    """
    I0 = torch.i0(torch.tensor(beta))
    I1 = torch.special.i1(torch.tensor(beta))
    return 1.0 - I1 / I0

# -----------------------------
# Example CLI runner
# -----------------------------
if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--device", type=str, default="cpu")
    p.add_argument("--beta", type=float, default=0.5)
    p.add_argument("--nx", type=int, default=16)
    p.add_argument("--ny", type=int, default=16)
    p.add_argument("--n_sweeps", type=int, default=50)
    p.add_argument("--step_size", type=float, default=0.35)

    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--n_batches", type=int, default=10)

    p.add_argument("--gauge_trials", type=int, default=5)

    p.add_argument("--ckpt", type=str, default="", help="Optional: path to ckpt.pt to test model gauge invariance")
    args = p.parse_args()

    dev = torch.device(args.device)
    # If a checkpoint is supplied and contains saved hyperparameters, prefer them
    # over the CLI args. This makes the tests use the same sampling/training
    # parameters the model was trained with.
    if args.ckpt and os.path.exists(args.ckpt):
        try:
            ckpt_tmp = torch.load(args.ckpt, map_location="cpu")
            hp = ckpt_tmp.get("hyperparameters", {}) or {}
            overridden = []
            # Map hyperparameter keys in ckpt to local arg names
            key_map = {
                "beta": "beta",
                "nx": "nx",
                "ny": "ny",
                "n_sweeps": "n_sweeps",
                "step_size": "step_size",
                "batch": "batch",
                "device": "device",
                "steps": "n_batches",
            }
            for hk, argname in key_map.items():
                if hk in hp:
                    val = hp[hk]
                    # cast to appropriate type when possible
                    if isinstance(getattr(args, argname, None), bool):
                        val = bool(val)
                    elif isinstance(getattr(args, argname, None), int):
                        val = int(val)
                    elif isinstance(getattr(args, argname, None), float):
                        val = float(val)
                    setattr(args, argname, val)
                    overridden.append(argname)
            if overridden:
                print(f"[ckpt] overriding CLI args from {args.ckpt}: {', '.join(sorted(set(overridden)))}")
        except Exception as e:
            print(f"[warn] could not read hyperparameters from ckpt: {e}")

    cfg = U1MCConfig(beta=args.beta, nx=args.nx, ny=args.ny, n_sweeps=args.n_sweeps, step_size=args.step_size)
    
    
    # 1) sampler sanity. Uncomment to test samplers against each other.
    #test_samplers(cfg, batch=args.batch, n_batches=args.n_batches, device=dev)

    # 2) gauge invariance on targets; optionally model
    model = None
    
    ckpt = torch.load(args.ckpt, map_location="cpu")
    # print("ckpt keys:", list(ckpt.keys()))
    # print("model_kwargs:", ckpt.get("model_kwargs"))
    sd = ckpt["model_state_dict"]
    
    if args.ckpt:
        ckpt = torch.load(args.ckpt, map_location=dev)
        mk = ckpt.get("model_kwargs", {})
        model = U1SiteNet2D(**mk).to(dev)
        model.load_state_dict(ckpt["model_state_dict"])
        model.eval()

    test_gauge_invariance(cfg, batch=args.batch, device=dev, model=model, n_trials=args.gauge_trials)

    # OOD test on beta. Check predicted action at different beta values.
    beta_facs = [1.0, 0.25, 2.0, 4.0]
    if model is not None:
        print("=== OOD beta test ===")
        # get original args from ckpt
        beta0 = cfg.beta

        for fac in beta_facs:
            cfg_ood = U1MCConfig(beta=beta0 * fac, nx=args.nx, ny=args.ny, n_sweeps=args.n_sweeps, step_size=args.step_size)
            U_ood = metropolis_u1_2d_staple(cfg_ood, batch=args.batch, device=dev)
            with torch.no_grad():
                pred_ood = model(U_ood).mean().item()
            analytic_ood = analytic_action_density(cfg_ood.beta).item()
            print(f"beta={cfg_ood.beta:.3f} (factor {fac:.2f})  model pred y: {pred_ood:.6f}   analytic y: {analytic_ood:.6f}   abs diff: {abs(pred_ood - analytic_ood):.6e}")
        print()        

