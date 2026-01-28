"""
A U(1) 2D lattice-gauge equivariant CNN (inspired by the L-CNN architecture introduced by Favoni et al. in 10.1103/PhysRevLett.128.032003).

Conventions:
- 2D square lattice with periodic BCs, axes mu=0 (x), mu=1 (y)
- U_mu(x) is a U(1) link variable on link (x -> x+mu). In the code, U has shape [B, 2, Nx, Ny, 2] and 
so stores links in both directions mu=0,1 for each site x=(x,y).
- Represent complex numbers as (re, im) pairs in float tensors.

Training data is generated from Monte Carlo samples of compact U(1) lattice gauge theory. This produces 
field configurations distributed according to the Wilson action. Thus the network can be trained to predict local observables such as the local action density from the link configuration.

The loss function is MSE between predicted and true values of the local action density (1 - Re(P)) at each site. Hence, values are in [0,2].


# Example usage:


To train a U(1) the model, it is preferred to use a config yaml file, e.g., config_u1lcnn.yaml in this directory.
python ../main.py --config config_u1lcnn.yaml    
It is also possible to run with command line arguments, e.g.,
python ../main.py --L 16 --beta 0.5 --n_steps 5000 --batch_size 16 --model_outpath runs/u1lcnn/ckpt.pt
    
To test a trained model:
python ../main.py --config config_u1lcnn.yaml --test --model_outpath runs/u1lcnn/ckpt.pt

This will save plots of training loss and predictions vs true values of the action density to the same output directory as the model checkpoint.
"""

from __future__ import annotations
from dataclasses import dataclass
import math
import os
import csv

import torch
import torch.nn as nn
import torch.nn.functional as F

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import argparse


# Complex helpers (re, im)

def c_make(re: torch.Tensor, im: torch.Tensor) -> torch.Tensor:
    """Stack real+imag into last dim=2."""
    return torch.stack([re, im], dim=-1)

def c_re(z: torch.Tensor) -> torch.Tensor:
    return z[..., 0]

def c_im(z: torch.Tensor) -> torch.Tensor:
    return z[..., 1]

def c_conj(z: torch.Tensor) -> torch.Tensor:
    return c_make(c_re(z), -c_im(z))

def c_mul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """(a_re + i*a_im) times (b_re + i b_im)"""
    ar, ai = c_re(a), c_im(a)
    br, bi = c_re(b), c_im(b)
    return c_make(ar * br - ai * bi, ar * bi + ai * br)

def c_unit(shape, device=None, dtype=torch.float32) -> torch.Tensor:
    """Complex 1."""
    return c_make(torch.ones(shape, device=device, dtype=dtype),
                  torch.zeros(shape, device=device, dtype=dtype))

def c_exp_i(theta: torch.Tensor) -> torch.Tensor:
    """exp(i theta) as (cos, sin)."""
    return c_make(torch.cos(theta), torch.sin(theta))

def c_abs2(z: torch.Tensor) -> torch.Tensor:
    return c_re(z) ** 2 + c_im(z) ** 2

def c_normalize_unit(z: torch.Tensor, eps=1e-12) -> torch.Tensor:
    """Project complex numbers to unit modulus ."""
    r2 = c_abs2(z).clamp_min(eps)
    inv = torch.rsqrt(r2)
    return c_make(c_re(z) * inv, c_im(z) * inv)

def c_real(z: torch.Tensor) -> torch.Tensor:
    return c_re(z)

# Lattice utilities (2D)


def roll2(z: torch.Tensor, shift: int, dim: int) -> torch.Tensor:
    """torch.roll wrapper."""
    return torch.roll(z, shifts=shift, dims=dim)

def shift_xy(z: torch.Tensor, sx: int, sy: int) -> torch.Tensor:
    """
    Shift by (sx, sy) with periodic BCs.
    Expect z shape: [B, ..., Nx, Ny, ...]
    Spatial dims are -3 (Nx) and -2 (Ny) if last dim is complex(2).
    """
    z = roll2(z, sx, dim=-3)
    z = roll2(z, sy, dim=-2)
    return z

def gauge_transform_links_u1(U: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
    """
    Gauge transform U_mu(x) (where U is a link variable lying between sites x and x+mu) -> g(x) U_mu(x) g*(x+mu)

    U: [B, 2, Nx, Ny, 2]  (mu axis length=2)
    g: [B, Nx, Ny, 2]     site phases
    """
    assert U.ndim == 5 and g.ndim == 4
    B, two, Nx, Ny, _ = U.shape
    assert two == 2 # mu axis length. Assertion for U(1) in 2D

    gx = g
    Ux = U[:, 0]
    Uy = U[:, 1]

    g_xp = shift_xy(g, sx=+1, sy=0)
    g_yp = shift_xy(g, sx=0, sy=+1)

    Ux_t = c_mul(c_mul(gx, Ux), c_conj(g_xp))
    Uy_t = c_mul(c_mul(gx, Uy), c_conj(g_yp))

    return torch.stack([Ux_t, Uy_t], dim=1)

def plaquette_u1(U: torch.Tensor) -> torch.Tensor:
    """
    Plaquette P(x) = Ux(x) Uy(x+xhat) Ux*(x+yhat) Uy*(x)

    Args:
    U: [B, 2, Nx, Ny, 2] (the link variables on the entire lattice)
    Returns:
    P: [B, Nx, Ny, 2] (the plaquette at each site) Note that in 2D, 
    
            """
    Ux = U[:, 0]
    Uy = U[:, 1]
    Uy_xp = shift_xy(Uy, sx=+1, sy=0)
    Ux_yp = shift_xy(Ux, sx=0, sy=+1)

    P = c_mul(Ux, Uy_xp)
    P = c_mul(P, c_conj(Ux_yp))
    P = c_mul(P, c_conj(Uy))

    return P 

def wilson_rect_u1(U: torch.Tensor, m: int, n: int) -> torch.Tensor:
    """
    Rectangular loop m (x-direction) by n (y-direction), base at x.
    Returns [B,Nx,Ny,2]
    """
    Ux = U[:, 0]
    Uy = U[:, 1]

    B, Nx, Ny, _ = Ux.shape
    device = Ux.device
    dtype = c_re(Ux).dtype

    W1 = c_unit((B, Nx, Ny), device=device, dtype=dtype)
    for k in range(m):
        W1 = c_mul(W1, shift_xy(Ux, sx=k, sy=0))

    W2 = c_unit((B, Nx, Ny), device=device, dtype=dtype)
    for l in range(n):
        W2 = c_mul(W2, shift_xy(Uy, sx=m, sy=l))

    W3 = c_unit((B, Nx, Ny), device=device, dtype=dtype)
    for k in range(m):
        W3 = c_mul(W3, c_conj(shift_xy(Ux, sx=(m - 1 - k), sy=n)))

    W4 = c_unit((B, Nx, Ny), device=device, dtype=dtype)
    for l in range(n):
        W4 = c_mul(W4, c_conj(shift_xy(Uy, sx=0, sy=(n - 1 - l))))

    W = c_mul(c_mul(c_mul(W1, W2), W3), W4)
    return W





class SiteBlockU1_2D(nn.Module):
    """
    Site features are gauge-covariant real numbers at each site (this is only true in 2D U(1)). They can either be initialized from plaquette values or learned constants per channel.

    Inputs:
      U : [B,2,Nx,Ny,2]   complex links (used only to form invariant geometry features)
      W : [B,C,Nx,Ny]     real site features 

    Output:
      W': [B,C,Nx,Ny]     real site features 

    The block gathers neighbor site features and invariant local geometry (plaquette Re/Im, action density),
    then applies a pointwise MLP. Optional residual for stability.
    """
    def __init__(self, c: int, hidden: int | None = None, residual: bool = True):
        super().__init__()
        self.c = c
        self.residual = residual

    # concatenate:
        #   W center: C
        #   W neighbors (xp,xm,yp,ym): 4C
        #   geom invariants: 2  (Re P, Im P)
        in_dim = 5 * c + 2

        if hidden is None:
            hidden = max(64, 2 * in_dim)

        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, c),
        )
  
        # Initialize last layer small so block starts near identity (helps training because of residual)
        last = self.mlp[-1]
        assert isinstance(last, nn.Linear)
        nn.init.zeros_(last.weight)
        nn.init.zeros_(last.bias)

    def forward(self, U: torch.Tensor, W: torch.Tensor) -> torch.Tensor:
        B, C, Nx, Ny = W.shape
        assert C == self.c

        # Neighbor site features (all gauge invariant)
        W_xp = shift_xy(W, sx=+1, sy=0)
        W_xm = shift_xy(W, sx=-1, sy=0)
        W_yp = shift_xy(W, sx=0, sy=+1)
        W_ym = shift_xy(W, sx=0, sy=-1)

        # Local gauge-invariant geometry from U: plaquette (complex unit)
        P = plaquette_u1(U)               # [B,Nx,Ny,2]
        Pre = P[..., 0].unsqueeze(1)      # [B,1,Nx,Ny]
        Pim = P[..., 1].unsqueeze(1)      # [B,1,Nx,Ny]
        
        # Concatenate sitewise features: [B, 5C+2, Nx, Ny]
        feat = torch.cat([W, W_xp, W_xm, W_yp, W_ym, Pre, Pim], dim=1)

        # Pointwise MLP
        feat = feat.permute(0, 2, 3, 1).contiguous()   # [B,Nx,Ny,5C+2]
        out  = self.mlp(feat)                          # [B,Nx,Ny,C]
        out  = out.permute(0, 3, 1, 2).contiguous()    # [B,C,Nx,Ny]

        if self.residual:
            out = out + W

        return out


class U1SiteNet2D(nn.Module):
    """
    U(1) gauge-equivariant CNN on 2D lattice with site features 

    Input:
      U : [B,2,Nx,Ny,2]  (complex links)
    Internal:
      W : [B,C,Nx,Ny]    (real site features)
    Output:
      y : [B,1,Nx,Ny]    (real site scalar map)
    """
    def __init__(self, c: int = 32, depth: int = 6, hidden_mult: float = 2.0, residual: bool = True,
                 init_from_plaquette: bool = True):
        super().__init__()
        self.c = c
        self.depth = depth
        self.init_from_plaquette = init_from_plaquette

        # Optional learned constant embedding if not init_from_plaquette
        self.w0 = nn.Parameter(torch.zeros(c))

        blocks = []
        for _ in range(depth):
            # hidden size can be tuned; this default is usually fine
            blocks.append(SiteBlockU1_2D(c=c, hidden=None, residual=residual))
        self.blocks = nn.ModuleList(blocks)

        # Head: 1x1 convs on site features
        self.head = nn.Sequential(
            nn.Conv2d(c, c, kernel_size=1),
            nn.SiLU(),
            nn.Conv2d(c, 1, kernel_size=1),
        )

    def forward(self, U: torch.Tensor) -> torch.Tensor:
        B, two, Nx, Ny, _ = U.shape
        assert two == 2

        if self.init_from_plaquette:
            # Start W from local geometry 
            P = plaquette_u1(U)                # [B,Nx,Ny,2]
            Pre = P[..., 0].unsqueeze(1)       # [B,1,Nx,Ny]
            # replicate into C channels
            W = Pre.expand(B, self.c, Nx, Ny).contiguous()
        else:
            # Start from learned constant per-channel
            W = self.w0.view(1, self.c, 1, 1).expand(B, self.c, Nx, Ny).contiguous()

        for blk in self.blocks:
            W = blk(U, W)

        y = self.head(W)  # [B,1,Nx,Ny]
        return y


# L-CNN-like layers for U(1), 2D

class LConvU1_2D(nn.Module):
    """
    Gauge-equivariant convolution on link-like features.
    Parallel transport is restricted to a single axis at a time in order to avoid issues of path dependence (although this is not a problem for U(1), it would be for non-Abelian groups).

    
    """
    def __init__(self, cin: int, cout: int, K: int, include_neg: bool = True):
        super().__init__()
        self.cin = cin
        self.cout = cout
        self.K = K # max path length for transport 
        self.include_neg = include_neg

        ks = list(range(-K, K + 1)) if include_neg else list(range(0, K + 1))
        self.ks = ks 
        Nk = len(ks)

        w_re = torch.zeros(cout, cin, 2, Nk)
        w_im = torch.zeros_like(w_re)
        nn.init.normal_(w_re, mean=0.0, std=0.02)
        nn.init.normal_(w_im, mean=0.0, std=0.02)
        self.w = nn.Parameter(c_make(w_re, w_im))  # [Cout,Cin,2,Nk,2]

    def _path_u_along_axis(self, U: torch.Tensor, mu: int, k: int) -> torch.Tensor:
        """
        Transporter T(x;k) along mu axis for k steps:
          T(x;k) = U_mu(x) * U_mu(x+mu) * ... * U_mu(x+(k-1)mu)   for k>0
                   1                                               for k=0
                   U_mu*(x-mu) * U_mu*(x-2mu) * ... * U_mu*(x-k mu) for k<0
        U: [B,2,Nx,Ny,2]
        Returns: [B,Nx,Ny,2]
        """
        Umu = U[:, mu]
        B, Nx, Ny, _ = Umu.shape
        device = Umu.device
        dtype = c_re(Umu).dtype

        T = c_unit((B, Nx, Ny), device=device, dtype=dtype)
        if k == 0:
            return T

        if k > 0:
            for t in range(k):
                step = shift_xy(Umu, sx=t, sy=0) if mu == 0 else shift_xy(Umu, sx=0, sy=t)
                T = c_mul(T, step)
            return T
        # k < 0
        kk = -k
        for t in range(1, kk + 1):
            step = c_conj(shift_xy(Umu, sx=-t, sy=0)) if mu == 0 else c_conj(shift_xy(Umu, sx=0, sy=-t))
            T = c_mul(T, step)
        return T

    def _transport_link_feature(self, U: torch.Tensor, Vmu: torch.Tensor, mu: int, k: int) -> torch.Tensor:
        """
        Transport V_mu from x+k*mu back to x:
          V'(x;k) = T(x;k) * V(x+k mu) * T*(x+mu;k)
        Vmu: [B, Cin, Nx, Ny, 2]
        Returns: [B, Cin, Nx, Ny, 2]
        """
        T0 = self._path_u_along_axis(U, mu=mu, k=k)  # [B,Nx,Ny,2]
        T1 = shift_xy(T0, sx=+1, sy=0) if mu == 0 else shift_xy(T0, sx=0, sy=+1)

        Vk = shift_xy(Vmu, sx=k, sy=0) if mu == 0 else shift_xy(Vmu, sx=0, sy=k)

        T0c = T0.unsqueeze(1)  # [B,1,Nx,Ny,2]
        T1c = T1.unsqueeze(1)
        return c_mul(c_mul(T0c, Vk), c_conj(T1c))

    def forward(self, U: torch.Tensor, V: torch.Tensor) -> torch.Tensor:
        """
        Forward pass of the gauge-equivariant convolution.
        Steps:
        1) For each mu=0,1 and each k in ks, transport V_mu along mu by k steps back to x.
        2) Multiply transported V_mu by weight w and sum over k and input channels Cin.
        3) Return output Vout with Cout channels.

        U: [B,2,Nx,Ny,2]
        V: [B,Cin,2,Nx,Ny,2]
        Returns:
        Vout: [B,Cout,2,Nx,Ny,2] 
        """
        B, Cin, two, Nx, Ny, _ = V.shape
        assert Cin == self.cin and two == 2

        out = torch.zeros((B, self.cout, 2, Nx, Ny, 2), device=V.device, dtype=V.dtype)

        for mu in (0, 1):
            Vmu = V[:, :, mu]  # [B,Cin,Nx,Ny,2]
            for k_idx, k in enumerate(self.ks):
                Vt = self._transport_link_feature(U, Vmu, mu, k)  # [B,Cin,Nx,Ny,2]
                w = self.w[:, :, mu, k_idx]                       # Weight for this k and mu [Cout,Cin,2]

                Vt_bc = Vt.unsqueeze(1)                           # [B,1,Cin,Nx,Ny,2]
                w_bc  = w.unsqueeze(0).unsqueeze(3).unsqueeze(4)  # [1,Cout,Cin,1,1,2]

                w_exp  = w_bc.expand(B, -1, -1, Nx, Ny, -1)
                Vt_exp = Vt_bc.expand(B, self.cout, -1, Nx, Ny, -1)

                term = c_mul(w_exp, Vt_exp)                       # [B,Cout,Cin,Nx,Ny,2]
                out[:, :, mu] = out[:, :, mu] + term.sum(dim=2)   # sum over Cin

        return out





class LCBU1_2D(nn.Module):
    def __init__(self, cin: int, cout: int, K: int = 1, include_neg: bool = True, eps: float = 1e-12):
        super().__init__()
        self.conv  = LConvU1_2D(cin, cout, K, include_neg=include_neg)
        self.bilin = LPathBilinU1_2D(cout, cout, eps=eps)  # preserves link type

    def forward(self, U: torch.Tensor, V: torch.Tensor) -> torch.Tensor:
        V = self.conv(U, V)
        V = self.bilin(U, V)
        return V




class TraceU1PlaquetteInvariant(nn.Module):
    """
    Gauge-invariant site features from link-like features V via a closed plaquette.
    V: [B,C,2,Nx,Ny,2] -> S: [B,C,Nx,Ny]
    """
    def __init__(self, mode: str = "real"):
        super().__init__()
        assert mode in ("real", "angle")
        self.mode = mode

    def forward(self, V: torch.Tensor) -> torch.Tensor:
        B, C, two, Nx, Ny, _ = V.shape
        assert two == 2

        Vx = V[:, :, 0]  # [B,C,Nx,Ny,2]
        Vy = V[:, :, 1]

        Vy_xp = shift_xy(Vy, sx=+1, sy=0)
        Vx_yp = shift_xy(Vx, sx=0, sy=+1)

        P = c_mul(c_mul(c_mul(Vx, Vy_xp), c_conj(Vx_yp)), c_conj(Vy))  # [B,C,Nx,Ny,2]

        if self.mode == "real":
            return c_real(P)  # [B,C,Nx,Ny]
        else:
            return torch.atan2(c_im(P), c_re(P))


# TODO:: Remove this now that site-based model is working well
class U1LCNN2D(nn.Module):
    def __init__(self, cin: int = 8, hidden: int = 8, depth: int = 3, K: int = 1):
        """ 
        U(1) L-CNN model in 2D.
        cin: number of input link channels
        hidden: number of hidden link channels
        depth: number of LCBU1_2D blocks
        K: max path length for LConvU1_2D
        """
        super().__init__()
        self.cin = cin
        self.embed_re = nn.Parameter(torch.randn(cin) * 0.02)
        self.embed_im = nn.Parameter(torch.randn(cin) * 0.02)

        blocks = []
        c = cin
        for _ in range(depth):
            blocks.append(LCBU1_2D(c, hidden, K=K, include_neg=True))
            c = hidden
        self.blocks = nn.ModuleList(blocks)

        self.trace = TraceU1PlaquetteInvariant(mode="real")
        self.head = nn.Sequential(
            nn.Conv2d(c, c, kernel_size=1),
            nn.SiLU(),
            nn.Conv2d(c, 1, kernel_size=1),
        )

    def forward(self, U: torch.Tensor) -> torch.Tensor:
        """
        Forward pass of the U(1) L-CNN.
        U: [B,2,Nx,Ny,2]
        Returns:
        y: [B,1,Nx,Ny]

        """
        B, two, Nx, Ny, _ = U.shape
        assert two == 2

        a = self.embed_re.view(1, self.cin, 1, 1).expand(B, self.cin, Nx, Ny)
        b = self.embed_im.view(1, self.cin, 1, 1).expand(B, self.cin, Nx, Ny)
        w = c_make(a, b)  # [B,Cin,Nx,Ny,2]

        Vx = c_mul(w, U[:, 0].unsqueeze(1).expand(-1, self.cin, -1, -1, -1))
        Vy = c_mul(w, U[:, 1].unsqueeze(1).expand(-1, self.cin, -1, -1, -1))
        V = torch.stack([Vx, Vy], dim=2)  # [B,Cin,2,Nx,Ny,2]

        for blk in self.blocks:
            V = blk(U, V)

        S = self.trace(V)  # [B,C,Nx,Ny]
        y = self.head(S)    # [B,1,Nx,Ny]
        return y


# Data: compact U(1) 2D Monte Carlo 

@dataclass
class U1MCConfig:
    beta: float
    nx: int
    ny: int
    n_sweeps: int = 50
    step_size: float = 0.3


def random_u1_links(B: int, nx: int, ny: int, device=None) -> torch.Tensor:
    theta = (2 * math.pi) * (torch.rand(B, 2, nx, ny, device=device) - 0.5)
    U = c_exp_i(theta)
    return c_normalize_unit(U)

def action_density_plaq_cos(U: torch.Tensor) -> torch.Tensor:
    """
    Action density on plaquettes using cos(theta_P) = Re(P) where theta_P is the plaquette angle.
    U: [B,2,Nx,Ny,2]
    
    Returns:
    S: [B,1,Nx,Ny]  action density at each site
    """
    P = plaquette_u1(U) 
    return (1.0 - c_real(P)).unsqueeze(1)  # [B,1,Nx,Ny]


def staples_u1_2d(U: torch.Tensor):
    Ux = U[:, 0]
    Uy = U[:, 1]

    Ax_up = c_mul(c_mul(shift_xy(Uy, sx=+1, sy=0),
                        c_conj(shift_xy(Ux, sx=0, sy=+1))),
                  c_conj(Uy))

    A = c_mul(c_mul(shift_xy(Ux, sx=0, sy=-1),
                    shift_xy(Uy, sx=+1, sy=-1)),
              c_conj(shift_xy(Uy, sx=0, sy=-1)))
    Ax_dn = c_conj(A)

    Ax = Ax_up + Ax_dn   # <-- NO normalization

    Ay_left = c_mul(c_mul(shift_xy(Ux, sx=-1, sy=0),
                          c_conj(shift_xy(Ux, sx=-1, sy=+1))),
                    c_conj(shift_xy(Uy, sx=-1, sy=0)))

    B = c_mul(c_mul(Ux, shift_xy(Uy, sx=+1, sy=0)),
              c_conj(shift_xy(Ux, sx=0, sy=+1)))
    Ay_right = c_conj(B)

    Ay = Ay_left + Ay_right  # <-- NO normalization

    return Ax, Ay


def metropolis_u1_2d_staple(cfg: U1MCConfig, batch: int, device=None) -> torch.Tensor:
    U = random_u1_links(batch, cfg.nx, cfg.ny, device=device)

    # parity masks on lattice (broadcastable)
    xs = torch.arange(cfg.nx, device=device).view(cfg.nx, 1)
    ys = torch.arange(cfg.ny, device=device).view(1, cfg.ny)
    mask_x_even = ((xs % 2) == 0).expand(cfg.nx, cfg.ny)  # [Nx,Ny]
    mask_y_even = ((ys % 2) == 0).expand(cfg.nx, cfg.ny)  # [Nx,Ny]

    # make them broadcast to [B,Nx,Ny,1]
    mask_x_even = mask_x_even.view(1, cfg.nx, cfg.ny, 1)
    mask_x_odd  = (~mask_x_even)
    mask_y_even = mask_y_even.view(1, cfg.nx, cfg.ny, 1)
    mask_y_odd  = (~mask_y_even)

    for _ in range(cfg.n_sweeps):
        # ---- update Ux in two substeps (even y then odd y)
        for mask in (mask_y_even, mask_y_odd):
            Ax, _ = staples_u1_2d(U)
            dtheta = cfg.step_size * torch.randn(batch, cfg.nx, cfg.ny, device=device)
            Ux = U[:, 0]
            Ux_prop = c_mul(Ux, c_exp_i(dtheta))

            dS = -cfg.beta * (c_real(c_mul(Ux_prop, Ax)) - c_real(c_mul(Ux, Ax)))  # [B,Nx,Ny]
            prob = torch.exp((-dS).clamp(max=50.0)).unsqueeze(-1)                  # [B,Nx,Ny,1]
            acc  = (torch.rand_like(dS).unsqueeze(-1) < prob) & mask               # apply mask

            U[:, 0] = torch.where(acc, Ux_prop, Ux)

        # ---- update Uy in two substeps (even x then odd x)
        for mask in (mask_x_even, mask_x_odd):
            _, Ay = staples_u1_2d(U)
            dtheta = cfg.step_size * torch.randn(batch, cfg.nx, cfg.ny, device=device)
            Uy = U[:, 1]
            Uy_prop = c_mul(Uy, c_exp_i(dtheta))

            dS = -cfg.beta * (c_real(c_mul(Uy_prop, Ay)) - c_real(c_mul(Uy, Ay)))
            prob = torch.exp((-dS).clamp(max=50.0)).unsqueeze(-1)
            acc  = (torch.rand_like(dS).unsqueeze(-1) < prob) & mask

            U[:, 1] = torch.where(acc, Uy_prop, Uy)

    return U
    




@torch.no_grad()
def _u1_heatbath_from_staple(A: torch.Tensor, beta: float) -> torch.Tensor:
    """
    Sample U_new ~ exp(beta * Re(U * A)) exactly (U(1) heatbath).
    A: [B,Nx,Ny,2] (or any shape [...,2]) complex staple sum
    Returns U_new with same leading shape as A and last dim=2.
    """
    Are = A[..., 0]
    Aim = A[..., 1]

    r   = torch.sqrt(Are * Are + Aim * Aim).clamp_min(1e-12)  # |A|
    phi = torch.atan2(Aim, Are)                               # arg(A)
    kappa = beta * r                                          # concentration

    # ψ ~ vonMises(0, κ): density ∝ exp(κ cos ψ)
    vm = torch.distributions.VonMises(
        loc=torch.zeros_like(kappa),
        concentration=kappa
    )
    psi = vm.sample()

    # Want θ so that density ∝ exp(κ cos(θ + φ))
    # Setting θ = ψ - φ gives cos(θ + φ) = cos ψ.
    theta = psi - phi

    return torch.stack([torch.cos(theta), torch.sin(theta)], dim=-1)


def heatbath_u1_2d_checkerboard(cfg: U1MCConfig, batch: int, device=None) -> torch.Tensor:
    """
    True U(1) heatbath for 2D Wilson action using checkerboard updates.

    Updates:
      - Ux in two substeps by y-parity (even y then odd y)
      - Uy in two substeps by x-parity (even x then odd x)

    Returns:
      U: [B,2,Nx,Ny,2]
    """
    dev = device
    U = random_u1_links(batch, cfg.nx, cfg.ny, device=dev)

    Nx, Ny = cfg.nx, cfg.ny

    # parity masks on lattice (broadcastable to [B,Nx,Ny,1])
    xs = torch.arange(Nx, device=dev).view(Nx, 1)
    ys = torch.arange(Ny, device=dev).view(1, Ny)

    mask_x_even = ((xs % 2) == 0).expand(Nx, Ny).view(1, Nx, Ny, 1)
    mask_x_odd  = (~mask_x_even)

    mask_y_even = ((ys % 2) == 0).expand(Nx, Ny).view(1, Nx, Ny, 1)
    mask_y_odd  = (~mask_y_even)

    for _ in range(cfg.n_sweeps):
        # ---- update Ux: even-y then odd-y (these don't couple to each other via staples)
        for mask in (mask_y_even, mask_y_odd):
            Ax, _ = staples_u1_2d(U)                  # [B,Nx,Ny,2]
            Ux_new = _u1_heatbath_from_staple(Ax, cfg.beta)
            # apply only on masked sites
            U[:, 0] = torch.where(mask, Ux_new, U[:, 0])

        # ---- update Uy: even-x then odd-x
        for mask in (mask_x_even, mask_x_odd):
            _, Ay = staples_u1_2d(U)
            Uy_new = _u1_heatbath_from_staple(Ay, cfg.beta)
            U[:, 1] = torch.where(mask, Uy_new, U[:, 1])

  
    return U

# def metropolis_u1_2d(cfg: U1MCConfig, batch: int, device=None) -> torch.Tensor:
#     """
#     Metropolis-Hastings sampling of compact U(1) lattice gauge theory in 2D.
#     Returns: U: [B,2,Nx,Ny,2]
       
#     """
#     U = random_u1_links(batch, cfg.nx, cfg.ny, device=device)

#     def total_S(U_):
#         P = plaquette_u1(U_)
#         return (-cfg.beta * c_real(P).sum(dim=(-2, -1))).detach()

#     S = total_S(U)

#     for _ in range(cfg.n_sweeps):
#         dtheta = cfg.step_size * torch.randn(batch, 2, cfg.nx, cfg.ny, device=device)
#         U_prop = c_mul(U, c_exp_i(dtheta))

#         S_prop = total_S(U_prop)
#         dS = S_prop - S
#         accept = (torch.rand_like(dS) < torch.exp(-dS)).float().view(batch, 1, 1, 1, 1)

#         U = accept * U_prop + (1.0 - accept) * U
        
#         S = total_S(U)

#     return U


# Plotting utilities


def _tensor_to_flat_cpu(x: torch.Tensor) -> torch.Tensor:
    return x.detach().float().cpu().reshape(-1)

def plot_pred_vs_true_scatter(pred: torch.Tensor, y: torch.Tensor, outpath: str, title: str):
    """
    pred,y: [B,1,Nx,Ny]
    Makes a scatter plot of predicted value of the plaquette vs true value over all elements.
    """
    p = _tensor_to_flat_cpu(pred)
    t = _tensor_to_flat_cpu(y)

    plt.figure()
    plt.scatter(t.numpy(), p.numpy(), s=4, alpha=0.35)
    mn = min(t.min().item(), p.min().item())
    mx = max(t.max().item(), p.max().item())
    plt.plot([mn, mx], [mn, mx])
    plt.xlabel("true")
    plt.ylabel("pred")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(outpath, dpi=200)
    plt.close()

def plot_maps(pred: torch.Tensor, y: torch.Tensor, outpath: str, b0: int = 0, title: str = ""):
    """
    pred,y: [B,1,Nx,Ny]
    b0: batch index to plot   
    Save 3 panels: true, pred, error for batch index b0.
    
        

    """
    pred0 = pred.detach().float().cpu()[b0, 0]
    y0    = y.detach().float().cpu()[b0, 0]
    err0  = (pred0 - y0)

    plt.figure(figsize=(10, 3))
    ax1 = plt.subplot(1, 3, 1)
    ax1.imshow(y0.numpy(), origin="lower")
    ax1.set_title("true")
    ax1.set_axis_off()

    ax2 = plt.subplot(1, 3, 2)
    ax2.imshow(pred0.numpy(), origin="lower")
    ax2.set_title("pred")
    ax2.set_axis_off()

    ax3 = plt.subplot(1, 3, 3)
    ax3.imshow(err0.numpy(), origin="lower")
    ax3.set_title("pred-true")
    ax3.set_axis_off()

    plt.suptitle(title)
    plt.tight_layout()
    plt.savefig(outpath, dpi=200)
    plt.close()

def pearson_corr(pred: torch.Tensor, y: torch.Tensor) -> float:
    """
    Pearson correlation over all elements.
    We track this as a metric of prediction quality (beyond MSE loss). This helps to diagnose 
    cases where the model predicts a nearly constant map (low variance) that has low MSE but
    is not actually correlated with the true map or cases where the model predicts with correct shape
    but wrong overall scale/offset.
    pred,y: [B,1,Nx,Ny]

    """
    p = _tensor_to_flat_cpu(pred)
    t = _tensor_to_flat_cpu(y)
    p = p - p.mean()
    t = t - t.mean()
    denom = (p.norm() * t.norm()).item()
    if denom == 0.0:
        return float("nan")
    return (p @ t).item() / denom


# Training 
def train(
    steps_per_sweep: int = 20,
    n_sweeps: int = 50,
    step_size: float = 0.35,
    beta: float = 2.0,
    nx: int = 16,
    ny: int = 16,
    device: str = "cpu",
    steps: int = 200,
    batch: int = 16,
    outdir: str = "runs/u1lcnn",
    plot_every: int = 20,
    lr: float = 2e-3, 
    cin : int = 8,
    hidden : int = 12,
    depth : int = 3,
    K : int = 1,
):
    os.makedirs(outdir, exist_ok=True)
    metrics_path = os.path.join(outdir, "metrics.csv")
    write_header = not os.path.exists(metrics_path)

    dev = torch.device(device)
    cfg = U1MCConfig(beta=beta, nx=nx, ny=ny, n_sweeps=n_sweeps, step_size=step_size)
    model = U1SiteNet2D(c=32, depth=6, residual=True, init_from_plaquette=True).to(dev)


    opt = torch.optim.Adam(model.parameters(), lr=lr)

    # CSV logger
    with open(metrics_path, "a", newline="") as f:
        w = csv.writer(f)
        if write_header:
            w.writerow(["step", "loss", "pearson_corr"])

        for it in range(1, steps + 1):
            U = metropolis_u1_2d_staple(cfg, batch=batch, device=dev)
            y = action_density_plaq_cos(U)  # The target action density [B,1,Nx,Ny]

            pred = model(U)                 # [B,1,Nx,Ny]
            loss = F.mse_loss(pred, y) # MSE loss = sum_b sum_x,y (P_pred - P_true)^2 / (B * Nx * Ny)

            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()

            if it % 5 == 0:
                corr = pearson_corr(pred, y)
                print(f"step {it:04d} | loss {loss.item():.4e} | corr {corr: .4f}")
                w.writerow([it, float(loss.item()), float(corr)])
                f.flush()

            if it % plot_every == 0:
                scatter_path = os.path.join(outdir, f"pred_vs_true_step{it:04d}.png")
                maps_path     = os.path.join(outdir, f"maps_step{it:04d}_b0.png") # plot for batch index 0
                plot_pred_vs_true_scatter(
                    pred, y,
                    outpath=scatter_path,
                    title=f"pred vs true (step {it}, loss {loss.item():.3e})"
                )
                plot_maps(
                    pred, y,
                    outpath=maps_path,
                    b0=0,
                    title=f"maps (step {it}, loss {loss.item():.3e})"
                )

    # Save model weights
    ckpt = { 
        "model_state_dict": model.state_dict(),
        "model_kwargs": {
            "c": 32,
            "depth": 6,
            "residual": True,
            "init_from_plaquette": True
        },
        "hyperparameters": {
            "steps_per_sweep": steps_per_sweep,
            "n_sweeps": n_sweeps,
            "step_size": step_size,
            "beta": beta,
            "nx": nx,       
            "ny": ny,
            "device": device,
            "steps": steps,
            "batch": batch,
            "lr": lr
        },
        "optimizer_state_dict": opt.state_dict(),
        "epoch": it,
    }
    # ckpt = { 
    #     "model_state_dict": model.state_dict(),
    #     "model_kwargs": { 
    #         "cin": cin,
    #         "hidden": hidden,
    #         "depth": depth,
    #         "K": K
    #     },
    #     "hyperparameters": {
    #         "steps_per_sweep": steps_per_sweep,
    #         "n_sweeps": n_sweeps,
    #         "step_size": step_size,
    #         "beta": beta,
    #         "nx": nx,
    #         "ny": ny,
    #         "device": device,
    #         "steps": steps,
    #         "batch": batch,
    #         "lr": lr
    #     }, 

    #     "optimizer_state_dict": opt.state_dict(),
    #     "epoch": it,
    
    # }
    torch.save(ckpt, os.path.join(outdir, "ckpt.pt"))
    return model


def evaluate_from_checkpoint(model_path: str, cfg: U1MCConfig, batch: int, device: str, outdir: str, show_plots: bool = False):
    """
    Load model from checkpoint `model_path`, generate a fresh MC batch using `cfg`,
    run the model on the samples and compute/save simple metrics and plots.
    """
    dev = torch.device(device)
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Checkpoint not found: {model_path}")

    ckpt = torch.load(model_path, map_location=dev)
    mkwargs = ckpt.get("model_kwargs", {})
    # fallback to provided cfg values if ckpt lacks model kwargs
    cin = mkwargs.get("cin", 8)
    hidden = mkwargs.get("hidden", 12)
    depth = mkwargs.get("depth", 3)
    K = mkwargs.get("K", 1)

    model = U1LCNN2D(cin=cin, hidden=hidden, depth=depth, K=K).to(dev)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    # Generate test batch (fresh MC)
    U = metropolis_u1_2d_staple(cfg, batch=batch, device=dev)
    y_true = action_density_plaq_cos(U)

    with torch.no_grad():
        pred = model(U)
        loss = F.mse_loss(pred, y_true).item()
        corr = pearson_corr(pred, y_true)

    print(f"[test] MSE: {loss:.6e}  pearson: {corr:.6f}")

    os.makedirs(outdir, exist_ok=True)
    scatter_path = os.path.join(outdir, "test_pred_vs_true.png")
    maps_path = os.path.join(outdir, "test_maps_b0.png")

    plot_pred_vs_true_scatter(pred, y_true, outpath=scatter_path, title=f"Test pred vs true (MSE={loss:.3e})")
    plot_maps(pred, y_true, outpath=maps_path, b0=0, title=f"Test maps (MSE={loss:.3e})")

    print(f"[saved] {scatter_path}")
    print(f"[saved] {maps_path}")
    if show_plots:
        try:
            import matplotlib.pyplot as _plt
            _plt.show()
        except Exception:
            pass



if __name__ == "__main__":
    # Two-pass argparse: allow loading defaults from a YAML config file via --config
    cfg_parser = argparse.ArgumentParser(add_help=False)
    cfg_parser.add_argument("--config", type=str, default=None, help="Path to YAML config file.")
    cfg_args, remaining_argv = cfg_parser.parse_known_args()

    config = {}
    if cfg_args.config:
        try:
            import yaml
        except Exception:
            raise RuntimeError("PyYAML is required to read config files. Install with 'pip install pyyaml'")
        with open(cfg_args.config, "r") as f:
            config = yaml.safe_load(f) or {}

    def cfg_get(key, default):
        return config.get(key, default)

    parser = argparse.ArgumentParser()
    parser.add_argument("--device", type=str, default=cfg_get("device", "cpu"), help="Device to use (cpu or cuda).")
    parser.add_argument("--outdir", type=str, default=cfg_get("outdir", "runs/u1lcnn"), help="Output directory for logs and model.")
    parser.add_argument("--steps", type=int, default=cfg_get("steps", 200), help="Number of training steps.")
    parser.add_argument("--batch", type=int, default=cfg_get("batch", 16), help="Training batch size.")
    parser.add_argument("--plot_every", type=int, default=cfg_get("plot_every", 100), help="Plot every N steps.")
    parser.add_argument("--beta", type=float, default=cfg_get("beta", 2.0), help="Gauge coupling beta.")
    parser.add_argument("--nx", type=int, default=cfg_get("nx", 16), help="Lattice size in x.")
    parser.add_argument("--ny", type=int, default=cfg_get("ny", 16), help="Lattice size in y.")
    parser.add_argument("--seed", type=int, default=cfg_get("seed", 42), help="Random seed.")
    parser.add_argument("--steps_per_sweep", type=int, default=cfg_get("steps_per_sweep", 20), help="MCMC steps per sweep.")
    parser.add_argument("--step_size", type=float, default=cfg_get("step_size", 0.35), help="MCMC step size.")
    parser.add_argument("--n_sweeps", type=int, default=cfg_get("n_sweeps", 50), help="Number of MCMC sweeps per sample.")
    parser.add_argument("--model_outpath", type=str, default=cfg_get("model_outpath", "model.pt"), help="Path to save the trained model.")
    parser.add_argument("--metrics_outpath", type=str, default=cfg_get("metrics_outpath", "metrics.csv"), help="Path to save training metrics.")
    parser.add_argument("--learning_rate", type=float, default=cfg_get("learning_rate", 2e-3), help="Learning rate for optimizer.")
    parser.add_argument("--cin", type=int, default=cfg_get("cin", 8), help="Number of input link channels.")
    parser.add_argument("--hidden", type=int, default=cfg_get("hidden", 12), help="Number of hidden link channels.")
    parser.add_argument("--depth", type=int, default=cfg_get("depth", 3), help="Number of LCBU1_2D blocks.")
    parser.add_argument("--K", type=int, default=cfg_get("K", 1), help="Max path length for LConvU1_2D.")
    # keep the --config flag in the final parser for clarity
    parser.add_argument("--config", type=str, default=cfg_args.config, help="Path to YAML config file.")
    parser.add_argument("--test", action="store_true", help="Run evaluation using saved checkpoint instead of training.")
    parser.add_argument("--test-batch", type=int, default=cfg_get("batch", 16), help="Batch size to use for testing/eval.")
    parser.add_argument("--show_plots", action="store_true", help="Show plots interactively after saving (if possible).")

    args = parser.parse_args(remaining_argv)

    # print args
    print("Training configuration:")
    for k, v in vars(args).items():
        print(f"  {k}: {v}")

    torch.manual_seed(args.seed)
    if args.test:
        cfg = U1MCConfig(beta=args.beta, nx=args.nx, ny=args.ny, n_sweeps=args.n_sweeps, step_size=args.step_size)
        ckpt_path = args.model_outpath
        try:
            evaluate_from_checkpoint(ckpt_path, cfg, batch=args.test_batch, device=args.device, outdir=args.outdir, show_plots=args.show_plots)
        except Exception as e:
            print(f"[error] evaluation failed: {e}")
            raise
    else:
        train(
            steps_per_sweep=args.steps_per_sweep,
            n_sweeps=args.n_sweeps,
            step_size=args.step_size,
            beta=args.beta,
            nx=args.nx,
            ny=args.ny,
            device=args.device,
            steps=args.steps,
            batch=args.batch,
            outdir=args.outdir,
            plot_every=args.plot_every,
            lr=args.learning_rate,
            cin=args.cin,
            hidden=args.hidden,
            depth=args.depth,
            K=args.K,
        )
