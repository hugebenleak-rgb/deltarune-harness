"""model.py -- small CNN policy for the DELTARUNE bullet-dodge simulator.

Input : env observation, float32 raster (6, 43, 43) as produced by
        ``dodge_model.env.DodgeEnv`` (see DESIGN.md "观察"):
            ch0 bullet occupancy, ch1 mean hs/10, ch2 mean vs/10,
            ch3 soul gaussian, ch4 x ramp, ch5 y ramp
Output: 9 action logits in ``env.ACTION_NAMES`` order
        (stay, left, right, up, down, left+up, right+up, left+down, right+down)
        plus a scalar value (used only by the optional PPO fine-tune).

Architecture: 5 small 3x3 conv layers (ReLU, 2 max-pools) -> global avg+max
pool -> concat 8 scalar features (soul position, bullet density, mean/near
velocities, computed from the raster) -> 2-layer MLP -> logits / value.
~143k params; only standard conv/linear/relu/pool ops, so a state_dict trained
with torch 2.12 on the V100 loads unchanged on torch 2.7 locally.

Deployment:
    from dodge_model.model import load_policy, preprocess_obs
    model, meta = load_policy("dodge_model/out/policy.pt", device="cuda")
    logits = model(preprocess_obs(obs, "cuda"))     # obs: np (6,43,43)
    action = int(logits.argmax(1))
    # pure-numpy fallback (no torch):  from dodge_model.model import NumpyPolicy
    #                                  pol = NumpyPolicy("dodge_model/out/policy_npz.npz")
    #                                  action = pol.act(obs)
Normalization (per-channel mean/std) is stored in the model as buffers
(obs_mean / obs_std), so no external normalization info is needed at inference.
"""
from __future__ import annotations

import json
import os
from typing import Any, Dict, Optional, Tuple

import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except Exception as _e:  # pragma: no cover - allows numpy-only use of NumpyPolicy
    torch = None  # type: ignore
    nn = None  # type: ignore
    F = None  # type: ignore
    _TORCH_ERR = _e
else:
    _TORCH_ERR = None

N_ACTIONS = 9
ACTION_NAMES = ("stay", "left", "right", "up", "down",
                "left+up", "right+up", "left+down", "right+down")
OBS_SHAPE_DEFAULT = (6, 43, 43)

# architecture constants (kept in checkpoints; change here for experiments)
DEFAULT_ARCH: Dict[str, Any] = {
    "in_ch": 6,
    "channels": [24, 32, 48, 48],       # conv1..conv4
    "pool_after": [1, 3],               # 0-based conv indices after which to max-pool
    "feat_dim": 8,
    "hidden": 128,
    "hidden2": 64,
    "n_actions": N_ACTIONS,
}

# indices of the raster channels used for scalar features
_F_RAMP_X, _F_RAMP_Y = 4, 5


def _require_torch():
    if torch is None:
        raise RuntimeError("PyTorch is not available in this interpreter: %r" % (_TORCH_ERR,))
    return torch


# --------------------------------------------------------------------------- #
# scalar features (computed from the raw obs raster; shared with NumpyPolicy)
# --------------------------------------------------------------------------- #
def _features_torch(obs: "torch.Tensor") -> "torch.Tensor":
    """obs (N,6,H,W) raw -> (N,8) float features."""
    ch0 = obs[:, 0]
    ch1 = obs[:, 1]
    ch2 = obs[:, 2]
    ch3 = obs[:, 3].clamp(min=0.0)
    ramp_x = obs[:, _F_RAMP_X]
    ramp_y = obs[:, _F_RAMP_Y]
    wsum = ch3.sum(dim=(1, 2)).clamp(min=1e-6)
    soul_x = (ch3 * ramp_x).sum(dim=(1, 2)) / wsum
    soul_y = (ch3 * ramp_y).sum(dim=(1, 2)) / wsum
    hw = float(ch0.shape[1] * ch0.shape[2])
    bullet_frac = ch0.sum(dim=(1, 2)) / hw
    mean_hs = ch1.sum(dim=(1, 2)) / hw
    mean_vs = ch2.sum(dim=(1, 2)) / hw
    near = (ch0 * ch3).sum(dim=(1, 2)) / wsum
    near_vx = (ch1 * ch3).sum(dim=(1, 2)) / wsum
    near_vy = (ch2 * ch3).sum(dim=(1, 2)) / wsum
    return torch.stack([soul_x, soul_y, bullet_frac, mean_hs, mean_vs,
                        near, near_vx, near_vy], dim=1)


# --------------------------------------------------------------------------- #
# torch model
# --------------------------------------------------------------------------- #
if torch is not None:
    class DodgePolicy(nn.Module):
        def __init__(self, arch: Optional[Dict[str, Any]] = None):
            super().__init__()
            a = dict(DEFAULT_ARCH)
            if arch:
                a.update(arch)
            self.arch = a
            ch = list(a["channels"])
            self.pool_after = set(int(i) for i in a["pool_after"])
            convs = []
            cin = int(a["in_ch"])
            for i, cout in enumerate(ch):
                convs.append(nn.Conv2d(cin, cout, kernel_size=3, padding=1))
                cin = cout
            self.convs = nn.ModuleList(convs)
            pooled_dim = 2 * ch[-1]
            feat_dim = int(a["feat_dim"])
            hidden = int(a["hidden"])
            hidden2 = int(a["hidden2"])
            self.fc1 = nn.Linear(pooled_dim + feat_dim, hidden)
            self.fc2 = nn.Linear(hidden, hidden2)
            self.head = nn.Linear(hidden2, int(a["n_actions"]))
            self.value_head = nn.Linear(hidden2, 1)
            # per-channel observation normalization, filled from training data
            self.register_buffer("obs_mean", torch.zeros(int(a["in_ch"]), 1, 1))
            self.register_buffer("obs_std", torch.ones(int(a["in_ch"]), 1, 1))

        def set_norm(self, mean, std) -> None:
            m = torch.as_tensor(np.asarray(mean, dtype=np.float32)).reshape(-1, 1, 1)
            s = torch.as_tensor(np.asarray(std, dtype=np.float32)).reshape(-1, 1, 1)
            s = torch.clamp(s, min=1e-3)
            with torch.no_grad():
                self.obs_mean.copy_(m)
                self.obs_std.copy_(s)

        def features(self, obs: "torch.Tensor") -> "torch.Tensor":
            return _features_torch(obs)

        def forward_heads(self, obs: "torch.Tensor", detach_value: bool = False) -> Tuple["torch.Tensor", "torch.Tensor"]:
            """obs raw (N,6,H,W) -> (logits (N,9), value (N,))."""
            raw = obs
            x = (raw - self.obs_mean) / self.obs_std
            for i, conv in enumerate(self.convs):
                x = F.relu(conv(x))
                if i in self.pool_after:
                    x = F.max_pool2d(x, 2)
            avg = x.mean(dim=(2, 3))
            mx = x.amax(dim=(2, 3))
            h = torch.cat([avg, mx, self.features(raw)], dim=1)
            h = F.relu(self.fc1(h))
            h = F.relu(self.fc2(h))
            # the critic can be detached from the actor trunk (used by the PPO fine-tune)
            return self.head(h), self.value_head(h.detach() if detach_value else h).squeeze(-1)

        def forward(self, obs: "torch.Tensor") -> "torch.Tensor":
            """obs raw (N,6,H,W) -> logits (N,9)."""
            return self.forward_heads(obs)[0]

        def count_params(self) -> int:
            return int(sum(p.numel() for p in self.parameters()))
else:  # pragma: no cover
    class DodgePolicy:  # type: ignore
        def __init__(self, *a, **k):
            _require_torch()


# --------------------------------------------------------------------------- #
# preprocessing / loading
# --------------------------------------------------------------------------- #
def preprocess_obs(obs: Any, device: Any = "cpu") -> "torch.Tensor":
    """numpy obs (6,43,43) or (N,6,43,43) -> float32 tensor (N,6,43,43) on device."""
    t = _require_torch()
    if isinstance(obs, np.ndarray):
        arr = obs.astype(np.float32, copy=False)
    else:
        arr = np.asarray(obs, dtype=np.float32)
    if arr.ndim == 3:
        arr = arr[None]
    if arr.ndim != 4:
        raise ValueError("expected obs of shape (C,H,W) or (N,C,H,W), got %r" % (arr.shape,))
    return t.from_numpy(np.ascontiguousarray(arr)).to(device)


def build_model(arch: Optional[Dict[str, Any]] = None, device: Any = "cpu") -> "DodgePolicy":
    _require_torch()
    m = DodgePolicy(arch)
    return m.to(device)


def load_policy(path: str, device: Any = "cpu") -> Tuple["DodgePolicy", Dict[str, Any]]:
    """Load a checkpoint written by train.py (or eval.py of a later run)."""
    t = _require_torch()
    try:
        ckpt = t.load(path, map_location=device, weights_only=False)
    except TypeError:  # very old torch without weights_only
        ckpt = t.load(path, map_location=device)
    except Exception:
        ckpt = t.load(path, map_location=device, weights_only=True)
    if isinstance(ckpt, dict) and "state_dict" in ckpt:
        arch = ckpt.get("arch") or {}
        model = DodgePolicy(arch)
        state = ckpt["state_dict"]
        model.load_state_dict(state, strict=True)
        meta = ckpt.get("meta", {})
    else:
        # bare state_dict
        model = DodgePolicy(None)
        model.load_state_dict(ckpt, strict=True)
        meta = {}
    model.to(device)
    model.eval()
    return model, meta


def save_checkpoint(model: "DodgePolicy", path: str, meta: Optional[Dict[str, Any]] = None) -> None:
    t = _require_torch()
    ckpt = {
        "format": "dodge_policy_v1",
        "arch": dict(model.arch),
        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "meta": meta or {},
    }
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    t.save(ckpt, tmp)
    os.replace(tmp, path)


def save_norm_json(model: "DodgePolicy", path: str, extra: Optional[Dict[str, Any]] = None) -> None:
    info = {
        "obs_mean": [float(v) for v in model.obs_mean.detach().cpu().flatten().numpy()],
        "obs_std": [float(v) for v in model.obs_std.detach().cpu().flatten().numpy()],
        "arch": dict(model.arch),
        "action_names": list(ACTION_NAMES),
        "obs_shape": list(OBS_SHAPE_DEFAULT),
    }
    if extra:
        info.update(extra)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(info, f, indent=2)


# --------------------------------------------------------------------------- #
# pure-numpy export / inference (deployment fallback without torch)
# --------------------------------------------------------------------------- #
def _np_conv3x3(x: np.ndarray, w: np.ndarray, b: np.ndarray) -> np.ndarray:
    """x (N,C,H,W), w (O,C,3,3), b (O,) -> relu(conv3x3 pad1) (N,O,H,W)."""
    n, c, h, wd = x.shape
    o = w.shape[0]
    xp = np.pad(x, ((0, 0), (0, 0), (1, 1), (1, 1)), mode="constant")
    win = np.lib.stride_tricks.sliding_window_view(xp, (3, 3), axis=(2, 3))  # (N,C,H,W,3,3)
    cols = np.ascontiguousarray(win.transpose(0, 2, 3, 1, 4, 5)).reshape(n, h * wd, c * 9)
    wm = np.ascontiguousarray(w.reshape(o, c * 9).T)  # (C*9, O)
    out = cols @ wm  # (N,H*W,O)
    out = out.transpose(0, 2, 1).reshape(n, o, h, wd)
    out += b.reshape(1, o, 1, 1)
    return out


def _np_maxpool2(x: np.ndarray) -> np.ndarray:
    n, c, h, w = x.shape
    h2, w2 = h // 2, w // 2
    x = x[:, :, : h2 * 2, : w2 * 2]
    return x.reshape(n, c, h2, 2, w2, 2).max(axis=(3, 5))


def export_numpy(model: "DodgePolicy", path: str, meta: Optional[Dict[str, Any]] = None) -> None:
    """Export conv/linear weights + norm + arch to a .npz usable by NumpyPolicy."""
    a = dict(model.arch)
    sd = {k: v.detach().cpu().numpy() for k, v in model.state_dict().items()}
    out: Dict[str, Any] = {
        "arch_json": np.array(json.dumps(a)),
        "meta_json": np.array(json.dumps(meta or {})),
        "obs_mean": sd["obs_mean"].reshape(-1).astype(np.float32),
        "obs_std": sd["obs_std"].reshape(-1).astype(np.float32),
        "fc1_w": sd["fc1.weight"].astype(np.float32), "fc1_b": sd["fc1.bias"].astype(np.float32),
        "fc2_w": sd["fc2.weight"].astype(np.float32), "fc2_b": sd["fc2.bias"].astype(np.float32),
        "head_w": sd["head.weight"].astype(np.float32), "head_b": sd["head.bias"].astype(np.float32),
        "n_convs": np.array(len(a["channels"])),
        "action_names": np.array(json.dumps(list(ACTION_NAMES))),
    }
    for i in range(len(a["channels"])):
        out[f"conv{i}_w"] = sd[f"convs.{i}.weight"].astype(np.float32)
        out[f"conv{i}_b"] = sd[f"convs.{i}.bias"].astype(np.float32)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    np.savez_compressed(path, **out)


class NumpyPolicy:
    """NumPy re-implementation of DodgePolicy forward (argmax action). ~tens of ms/obs."""

    def __init__(self, path: str):
        z = np.load(path, allow_pickle=False)
        self.arch = json.loads(str(z["arch_json"]))
        self.meta = json.loads(str(z["meta_json"]))
        self.action_names = tuple(json.loads(str(z["action_names"])))
        self.mean = z["obs_mean"].reshape(1, -1, 1, 1).astype(np.float32)
        self.std = np.maximum(z["obs_std"].reshape(1, -1, 1, 1).astype(np.float32), 1e-3)
        self.pool_after = set(int(i) for i in self.arch.get("pool_after", [1, 3]))
        n = int(z["n_convs"])
        self.convs = [(z[f"conv{i}_w"].astype(np.float32), z[f"conv{i}_b"].astype(np.float32)) for i in range(n)]
        self.fc1 = (z["fc1_w"].astype(np.float32), z["fc1_b"].astype(np.float32))
        self.fc2 = (z["fc2_w"].astype(np.float32), z["fc2_b"].astype(np.float32))
        self.head = (z["head_w"].astype(np.float32), z["head_b"].astype(np.float32))

    @staticmethod
    def _features(raw: np.ndarray) -> np.ndarray:
        # raw (N,6,H,W)
        ch0, ch1, ch2 = raw[:, 0], raw[:, 1], raw[:, 2]
        ch3 = np.maximum(raw[:, 3], 0.0)
        ramp_x = raw[:, _F_RAMP_X]
        ramp_y = raw[:, _F_RAMP_Y]
        wsum = np.maximum(ch3.sum(axis=(1, 2)), 1e-6)
        hw = float(ch0.shape[1] * ch0.shape[2])
        return np.stack([
            (ch3 * ramp_x).sum(axis=(1, 2)) / wsum,
            (ch3 * ramp_y).sum(axis=(1, 2)) / wsum,
            ch0.sum(axis=(1, 2)) / hw,
            ch1.sum(axis=(1, 2)) / hw,
            ch2.sum(axis=(1, 2)) / hw,
            (ch0 * ch3).sum(axis=(1, 2)) / wsum,
            (ch1 * ch3).sum(axis=(1, 2)) / wsum,
            (ch2 * ch3).sum(axis=(1, 2)) / wsum,
        ], axis=1).astype(np.float32)

    def logits(self, obs) -> np.ndarray:
        arr = np.asarray(obs, dtype=np.float32)
        if arr.ndim == 3:
            arr = arr[None]
        raw = arr
        feats = self._features(raw)
        x = (raw - self.mean) / self.std
        for i, (w, b) in enumerate(self.convs):
            x = np.maximum(_np_conv3x3(x, w, b), 0.0)
            if i in self.pool_after:
                x = _np_maxpool2(x)
        avg = x.mean(axis=(2, 3))
        mx = x.max(axis=(2, 3))
        h = np.concatenate([avg, mx, feats], axis=1)
        w1, b1 = self.fc1
        h = np.maximum(h @ w1.T + b1, 0.0)
        w2, b2 = self.fc2
        h = np.maximum(h @ w2.T + b2, 0.0)
        wh, bh = self.head
        return h @ wh.T + bh

    def act(self, obs) -> int:
        return int(np.asarray(self.logits(obs)).reshape(-1, len(self.action_names)).argmax(axis=1)[0])


__all__ = [
    "N_ACTIONS", "ACTION_NAMES", "OBS_SHAPE_DEFAULT", "DEFAULT_ARCH",
    "DodgePolicy", "preprocess_obs", "build_model", "load_policy",
    "save_checkpoint", "save_norm_json", "export_numpy", "NumpyPolicy",
]
