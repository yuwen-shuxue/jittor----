"""
IterativePFN (de Silva Edirimuni et al., CVPR 2023) faithfully ported to THIS Jittor codebase.

The method = a chain of `num_modules` displacement DGCNNs. Module i predicts a displacement
from the CURRENT (partially-denoised) input; the target is the nearest point of a clean cloud
with PROGRESSIVELY-DECAYED noise (noise_decay) -> the net learns the intermediate denoising
states ("true iterative filtering"), not one big jump. Loss is seed-distance-weighted MSE,
summed over modules. Inference = run the modules in sequence (accumulate displacements).

WHY this might add value: it is a DIFFERENT class from m5 (displacement-regress) and scoredn
(score) -> decorrelated -> ensemble lift. (Its standalone ceiling on this task is unknown;
the EARLY GATE below tells us fast whether it even beats noisy / approaches m5.)

INTEGRATION NOTES (the things that bit us in ScoreDenoise, handled up front):
  * Edge conv uses MAX aggregation (reference PyG aggr='max'), NOT scatter-mean. Implemented
    by gather-knn -> mlp -> max over K. (# CHECK in smoke)
  * Dynamic graph: knn recomputed on the CURRENT features each conv (reference get_edge_index).
  * Patches are SEED-CENTERED in BOTH training (our AugmentPatch centers) AND inference
    (patch_based_denoise centers then un-centers) -- the centering bug we hit before is avoided.
  * noise_std is computed from the (noisy-clean) residual per patch -> NO data-pipeline change.
  * seed weights: patches are centered at the seed (origin), so seed-distance = point norm.

CODEX: run smoke_iterpfn.py FIRST (isolated). Any Jittor API error is at a # CHECK line; fix
there (tiny) before the pipeline. Then the EARLY GATE (judge at ~10-20 epochs) BEFORE full train.
"""
from typing import Dict, List

import jittor as jt
import numpy as np
from jittor import nn

from .spec import ModelSpec
from ..data.asset import Asset


# ---------------- knn / gather (cdist+topk: unambiguous, works for any feature dim) ----------------
def _knn_idx(x, K, exclude_self=True):
    """x: (B,N,C) -> idx (B,N,K) of K nearest (by feature distance), self excluded."""
    d = ((x.unsqueeze(2) - x.unsqueeze(1)) ** 2).sum(-1)       # (B,N,N)
    kk = K + 1 if exclude_self else K
    _, idx = jt.topk(d, kk, dim=-1, largest=False)            # CHECK: topk smallest
    return idx[:, :, 1:] if exclude_self else idx             # drop self (nearest is self)


def _knn_idx_xy(query, ref, K):
    """query (B,Q,3), ref (B,M,3) -> idx (B,Q,K) into ref."""
    d = ((query.unsqueeze(2) - ref.unsqueeze(1)) ** 2).sum(-1)
    _, idx = jt.topk(d, K, dim=-1, largest=False)
    return idx


def _gather(ref, idx):
    """ref (B,M,C), idx (B,Q,K) -> (B,Q,K,C)."""
    B = ref.shape[0]
    return jt.stack([ref[b][idx[b]] for b in range(B)], dim=0)


# ---------------- MAX-aggregation EdgeConv (port of reference DynamicEdgeConv, aggr='max') ----------
class EdgeConvMax(nn.Module):
    def __init__(self, in_ch, out_ch, activation='ReLU'):
        super().__init__()
        if activation == 'ReLU':
            self.mlp = nn.Sequential(nn.Linear(2 * in_ch, out_ch), nn.ReLU(),
                                     nn.Linear(out_ch, out_ch), nn.ReLU())
            self.lin = nn.Sequential(nn.Linear(in_ch, out_ch), nn.ReLU())
        else:
            self.mlp = nn.Sequential(nn.Linear(2 * in_ch, out_ch), nn.ReLU(),
                                     nn.Linear(out_ch, out_ch))
            self.lin = nn.Linear(in_ch, out_ch)

    def execute(self, x, knn_idx):
        # x: (B,N,C) ; knn_idx: (B,N,K) (self excluded)
        B, N, C = x.shape
        nb = _gather(x, knn_idx)                              # (B,N,K,C)
        xi = x.unsqueeze(2).broadcast(nb.shape)               # (B,N,K,C)
        edge = jt.concat([xi, nb - xi], dim=-1)              # (B,N,K,2C)
        K = nb.shape[2]
        msg = self.mlp(edge.reshape(B * N * K, 2 * C)).reshape(B, N, K, -1)
        out1 = msg.max(dim=2)                                 # MAX over neighbors -> (B,N,out)
        out2 = self.lin(x.reshape(B * N, C)).reshape(B, N, -1)
        return out1 + out2


# ---------------- one module: DGCNN -> per-point displacement (3) ----------------
class FeatureModule(nn.Module):
    def __init__(self, k=32, embedding_dim=512):
        super().__init__()
        self.k = k
        c1, c2 = embedding_dim // 8, embedding_dim // 4        # 64, 128 for 512
        self.conv1 = EdgeConvMax(3, c1)
        self.conv2 = EdgeConvMax(c1, c2)
        self.conv3 = EdgeConvMax(c1 + c2, embedding_dim, activation=None)
        self.lin1 = nn.Linear(embedding_dim, 256)
        self.lin2 = nn.Linear(256, 128)
        self.lin3 = nn.Linear(128, 3)

    def execute(self, x):
        # x: (B,N,3) -> displacement (B,N,3)
        B, N, _ = x.shape
        idx = _knn_idx(x, self.k)                             # dynamic graph on coords
        x1 = self.conv1(x, idx)
        idx = _knn_idx(x1, self.k)                            # dynamic graph on features
        x2 = self.conv2(x1, idx)
        idx = _knn_idx(x2, self.k)
        x_comb = jt.concat([x1, x2], dim=-1)
        x3 = self.conv3(x_comb, idx)
        h = nn.relu(self.lin1(x3.reshape(B * N, -1)))
        h = nn.relu(self.lin2(h))
        disp = jt.tanh(self.lin3(h)).reshape(B, N, 3)
        return disp


class IterativePFNModule(ModelSpec):
    def __init__(self, model_config, transform_config):
        super().__init__(model_config, transform_config)
        cfg = self.model_config
        self.frame_knn = cfg.get('frame_knn', 32)
        self.embedding_dim = cfg.get('feat_embedding_dim', 512)
        self.num_modules = cfg.get('num_modules', 4)
        self.noise_decay = cfg.get('noise_decay', 4.0)
        self.predict_seed_k = cfg.get('predict_seed_k', 6)
        self.predict_patch_size = cfg.get('predict_patch_size', 1000)
        self.predict_patch_chunk = cfg.get('predict_patch_chunk', 16)
        self.feature_nets = nn.ModuleList([
            FeatureModule(k=self.frame_knn, embedding_dim=self.embedding_dim)
            for _ in range(self.num_modules)
        ])

    # ---------------- training: iterative decreasing-noise targets ----------------
    def get_supervised_loss(self, pc_noisy, pc_clean):
        B, N, d = pc_noisy.shape
        # noise std estimated from residual (no data-pipeline change); patches are seed-centered
        noise_std = jt.sqrt(((pc_noisy - pc_clean) ** 2).sum(-1).mean(-1) + 1e-12)   # (B,)
        # seed weights (seed at origin since centered)
        sd = (pc_noisy ** 2).sum(-1, keepdims=True)           # (B,N,1)
        sd = sd / (sd.max(dim=1, keepdims=True) / 9.0 + 1e-9)
        sw = jt.exp(-sd).squeeze(-1)                          # (B,N)
        sw = sw / (sw.sum(1, keepdims=True) + 1e-9)           # (B,N)

        total = 0.0
        pcl_input = pc_noisy
        curr_std = noise_std
        prev_disp = None
        for i in range(self.num_modules):
            if i > 0:
                pcl_input = pcl_input + prev_disp
            pred_disp = self.feature_nets[i](pcl_input)
            if i < self.num_modules - 1:
                curr_std = curr_std / self.noise_decay
                tgt = pc_clean + jt.randn(pc_clean.shape) * curr_std.reshape(B, 1, 1)
            else:
                tgt = pc_clean
            nn_idx = _knn_idx_xy(pcl_input, tgt, 1)           # (B,N,1) nearest target pt
            nearest = _gather(tgt, nn_idx).squeeze(2)         # (B,N,3)
            target_disp = nearest - pcl_input
            dist = ((pred_disp - target_disp) ** 2).sum(-1)   # (B,N)
            total = total + (sw * dist).sum(-1).mean()
            prev_disp = pred_disp
        return total

    def training_step(self, batch: Dict) -> Dict:
        ps = batch['pc_noisy'].shape[-2]
        pc_noisy = batch['pc_noisy'].reshape(-1, ps, 3)
        pc_clean = batch['pc_clean'].reshape(-1, ps, 3)
        return {"loss": self.get_supervised_loss(pc_noisy, pc_clean)}

    def execute(self, **kwargs) -> Dict:  # type: ignore
        return self.training_step(**kwargs)

    # ---------------- inference: run modules in sequence ----------------
    def denoise_modules(self, patches):
        with jt.no_grad():
            pcl = patches.clone()
            for i in range(self.num_modules):
                pcl = pcl + self.feature_nets[i](pcl)
        return pcl

    @jt.no_grad()
    def patch_based_denoise_one(self, pcl_noisy):
        N, d = pcl_noisy.shape
        pcl = pcl_noisy.unsqueeze(0)                          # (1,N,3)
        num_patches = max(1, int(self.predict_seed_k * N / self.predict_patch_size))
        seeds, _ = farthest_point_sampling(pcl, num_patches)  # (1,P,3)
        pidx = _knn_idx_xy(seeds, pcl, self.predict_patch_size)[0]  # (P,M)
        patches = _gather(pcl, pidx.unsqueeze(0))[0]          # (P,M,3)
        seed_pts = seeds[0].unsqueeze(1)                      # (P,1,3)
        patches = patches - seed_pts                          # CENTER (matches training)
        outs = []
        ch = self.predict_patch_chunk
        for i in range(0, patches.shape[0], ch):
            outs.append(self.denoise_modules(patches[i:i + ch]))
        den = jt.concat(outs, dim=0) + seed_pts              # un-center -> (P,M,3)
        # hard-stitch: each original point takes the patch where it's closest to that seed
        d2s = ((patches + seed_pts - seed_pts) ** 2).sum(-1)  # == centered patch norm = dist to seed
        P, M, _ = den.shape
        flat_idx = pidx.reshape(-1)
        flat_pts = den.reshape(-1, 3)
        flat_d = d2s.reshape(-1)
        order = jt.argsort(flat_d, descending=True)[0]        # far first -> near overwrites (wins)
        out = pcl_noisy.clone()
        out[flat_idx[order]] = flat_pts[order]
        return out

    @jt.no_grad()
    def predict_step(self, batch: Dict) -> List[Dict]:
        b = batch['pc_noisy']
        assert b.ndim == 3
        res = []
        for i in range(b.shape[0]):
            res.append({"pc_denoised": self.patch_based_denoise_one(b[i]).numpy().astype(np.float32)})
        return res

    def process_fn(self, batch: List[Asset]) -> List[Dict]:
        res = []
        for b in batch:
            if not self.is_predict():
                assert b.meta is not None
                res.append({"pc_noisy": b.meta['pc_noisy'], "pc_clean": b.meta['pc_clean']})
            else:
                d = {"pc_noisy": b.sampled_vertices_noisy}
                if b.sampled_vertices is not None:
                    d["pc_clean"] = b.sampled_vertices
                res.append(d)
        return res


# ---------------- FPS (python loop; P small at inference -> fine) ----------------
def farthest_point_sampling(pcls, num_pnts):
    B, N, _ = pcls.shape
    sampled, indices = [], []
    for b in range(B):
        pts = pcls[b]
        dist = jt.ones((N,)) * 1e10
        farthest = 0
        sel = []
        for _ in range(num_pnts):
            sel.append(farthest)
            d = ((pts - pts[farthest]) ** 2).sum(dim=1)
            dist = jt.minimum(dist, d)
            farthest, _ = jt.argmax(dist, dim=-1)
            farthest = int(farthest.item())
        idx = jt.array(np.array(sel)).int32()
        sampled.append(pts[idx].unsqueeze(0))
        indices.append(idx.unsqueeze(0))
    return jt.concat(sampled, 0), jt.concat(indices, 0)
