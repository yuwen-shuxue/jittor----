"""
ScoreDenoise (Luo & Hu, ICCV 2021) faithfully ported into THIS Jittor codebase.

Restores the 3 mechanisms the baseline vm.py deleted (the reason every score/diffusion
attempt collapsed via shrinkage / lost coverage):
  1) ScoreNet: a QUERYABLE score FIELD  s(query_xyz | center_feature) -> 3D score
  2) DSM training: per center, predict scores at its frame_knn neighbors;
     target = direction to the mean of the nearest `num_clean_nbs` clean points
  3) ENSEMBLE Langevin inference: each point is moved by the scatter_add (sum) of the
     scores predicted by ALL centers whose denoise_knn frame contains it  <-- anti-shrinkage core

Reuses the existing FeatureExtraction encoder (== reference models/feature.py), so we can
WARM-START its weights from a trained displacement member (e.g. m5) for fast convergence.

Integrates via the standard ModelSpec interface (training_step / predict_step / process_fn),
mirroring src/model/vm.py exactly, so run.py + VMSystem + VMWriter drive it unchanged.

CODEX: run smoke_score_dn.py FIRST (isolated). If any Jittor API line errors, fix it there
(it is tiny) before touching the pipeline. Likely-to-need-checking spots are marked  # CHECK.
"""
from typing import Dict, List

import jittor as jt
import numpy as np
from jittor import nn

from .feature import FeatureExtraction
from .spec import ModelSpec
from ..data.asset import Asset


# ---------------- knn / gather helpers (cdist+topk: unambiguous; caller chunks for memory) ----------------
def _knn_idx(query, ref, K):
    """query (B,Q,3), ref (B,M,3) -> idx (B,Q,K): index of the K nearest ref points per query."""
    d = ((query.unsqueeze(2) - ref.unsqueeze(1)) ** 2).sum(-1)   # (B,Q,M)
    _, idx = jt.topk(d, K, dim=-1, largest=False)                # CHECK: jt.topk(values, indices)
    return idx


def _gather(ref, idx):
    """ref (B,M,C), idx (B,Q,K) -> (B,Q,K,C)."""
    B = ref.shape[0]
    out = [ref[b][idx[b]] for b in range(B)]                     # advanced index (used in vm.knn_points)
    return jt.stack(out, dim=0)


# ---------------- ScoreNet (port of reference models/score.py) ----------------
class ResnetBlockConv1d(nn.Module):
    def __init__(self, c_dim, size_in, size_h=None, size_out=None):
        super().__init__()
        size_h = size_in if size_h is None else size_h
        size_out = size_in if size_out is None else size_out
        self.bn_0 = nn.BatchNorm1d(size_in)                      # CHECK: BN on (N, C, L)
        self.bn_1 = nn.BatchNorm1d(size_h)
        self.fc_0 = nn.Conv1d(size_in, size_h, 1)
        self.fc_1 = nn.Conv1d(size_h, size_out, 1)
        self.fc_c = nn.Conv1d(c_dim, size_out, 1)
        self.actvn = nn.ReLU()
        self.shortcut = None if size_in == size_out else nn.Conv1d(size_in, size_out, 1, bias=False)
        # zero-init fc_1 so each block starts ~identity (reference: nn.init.zeros_(fc_1.weight))
        self.fc_1.weight.assign(jt.zeros(self.fc_1.weight.shape))

    def execute(self, x, c):
        net = self.fc_0(self.actvn(self.bn_0(x)))
        dx = self.fc_1(self.actvn(self.bn_1(net)))
        x_s = x if self.shortcut is None else self.shortcut(x)
        return x_s + dx + self.fc_c(c)


class ScoreNet(nn.Module):
    def __init__(self, z_dim, dim, out_dim, hidden_size, num_blocks):
        super().__init__()
        c_dim = z_dim + dim
        self.conv_p = nn.Conv1d(c_dim, hidden_size, 1)
        self.blocks = nn.ModuleList([ResnetBlockConv1d(c_dim, hidden_size) for _ in range(num_blocks)])
        self.bn_out = nn.BatchNorm1d(hidden_size)
        self.conv_out = nn.Conv1d(hidden_size, out_dim, 1)
        self.actvn_out = nn.ReLU()

    def execute(self, x, c):
        """x: (bs, npoints, dim) query coords ; c: (bs, z_dim) center feature -> (bs, npoints, out_dim)."""
        p = x.permute(0, 2, 1)                                    # (bs, dim, npoints)
        bs, _, npoints = p.shape
        c_expand = c.unsqueeze(2).broadcast([bs, c.shape[1], npoints])  # (bs, z_dim, npoints)
        c_xyz = jt.concat([p, c_expand], dim=1)                  # (bs, dim+z_dim, npoints)
        net = self.conv_p(c_xyz)
        for block in self.blocks:
            net = block(net, c_xyz)
        out = self.conv_out(self.actvn_out(self.bn_out(net)))    # (bs, out_dim, npoints)
        return out.permute(0, 2, 1)                              # (bs, npoints, out_dim)


# ---------------- FPS (python loop; fine for SMALL counts like seeds; SLOW for huge N) ----------------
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
            centroid = pts[farthest]
            d = ((pts - centroid) ** 2).sum(dim=1)
            dist = jt.minimum(dist, d)
            farthest, _ = jt.argmax(dist, dim=-1)
            farthest = int(farthest.item())
        idx = jt.array(np.array(sel)).int32()
        sampled.append(pts[idx].unsqueeze(0))
        indices.append(idx.unsqueeze(0))
    return jt.concat(sampled, 0), jt.concat(indices, 0)


def voxel_down_to_N(pts, target_n):
    """Fast diagnostic replacement for slow FPS: keep one point per occupied voxel, then pad/trim to N."""
    if pts.shape[0] <= target_n:
        return pts.astype(np.float32)
    lo, hi = 1e-4, 1.0
    best_idx = None
    for _ in range(25):
        v = (lo + hi) / 2.0
        keys = np.floor(pts / v).astype(np.int64)
        _, idx = np.unique(keys, axis=0, return_index=True)
        if best_idx is None or abs(len(idx) - target_n) < abs(len(best_idx) - target_n):
            best_idx = idx
        if len(idx) > target_n:
            lo = v
        else:
            hi = v
    idx = best_idx
    if idx is None or len(idx) == 0:
        idx = np.arange(min(target_n, pts.shape[0]))
    out = pts[np.sort(idx)]
    if out.shape[0] > target_n:
        sel = np.linspace(0, out.shape[0] - 1, target_n).astype(np.int64)
        out = out[sel]
    elif out.shape[0] < target_n:
        need = target_n - out.shape[0]
        extra = pts[np.linspace(0, pts.shape[0] - 1, need).astype(np.int64)]
        out = np.concatenate([out, extra], axis=0)
    return out.astype(np.float32)


class ScoreDenoiseModule(ModelSpec):

    def __init__(self, model_config, transform_config):
        super().__init__(model_config, transform_config)
        cfg = self.model_config
        # encoder (must match m5 for warm-start): FeatureExtraction(k=16, embedding_dim=512)
        self.encoder_knn = cfg.get('encoder_knn', 16)
        self.feat_embedding_dim = cfg.get('feat_embedding_dim', 512)
        # DSM
        self.frame_knn = cfg.get('frame_knn', 32)
        self.num_train_points = cfg.get('num_train_points', 128)
        self.num_clean_nbs = cfg.get('num_clean_nbs', 4)
        self.dsm_sigma = cfg.get('dsm_sigma', 0.01)
        self.score_hidden = cfg.get('score_net_hidden_dim', 128)
        self.score_blocks = cfg.get('score_net_num_blocks', 4)
        # inference (reference defaults)
        self.ld_step_size = cfg.get('ld_step_size', 0.2)
        self.ld_step_decay = cfg.get('ld_step_decay', 0.95)
        self.ld_num_steps = cfg.get('ld_num_steps', 30)
        self.denoise_knn = cfg.get('denoise_knn', 4)
        self.predict_seed_k = cfg.get('predict_seed_k', 3)
        self.predict_patch_size = cfg.get('predict_patch_size', 1000)
        self.predict_fusion = cfg.get('predict_fusion', 'anchored_mean')  # 'anchored_mean' | 'anchored_hard' | 'fps_union'
        self.predict_patch_chunk = cfg.get('predict_patch_chunk', 32)

        self.encoder = FeatureExtraction(k=self.encoder_knn, input_dim=3, embedding_dim=self.feat_embedding_dim)
        self.score_net = ScoreNet(z_dim=self.encoder.embedding_dim, dim=3, out_dim=3,
                                  hidden_size=self.score_hidden, num_blocks=self.score_blocks)

        # optional: warm-start encoder weights from a trained member (e.g. m5)
        ws = cfg.get('warmstart_encoder_ckpt', None)
        if ws:
            self._warmstart_encoder(ws)

    def _warmstart_encoder(self, path):
        sd = jt.load(path)
        if isinstance(sd, dict) and 'model' in sd and isinstance(sd['model'], dict):
            sd = sd['model']
        own = self.encoder.state_dict()
        loaded = 0
        for k, v in sd.items():
            key = k[len('encoder.'):] if k.startswith('encoder.') else k
            if key in own and tuple(own[key].shape) == tuple(v.shape):
                own[key].assign(v)
                loaded += 1
        print(f"[warmstart] loaded {loaded} encoder tensors from {path} (expect tens; 0 => key mismatch, check ckpt)")

    # ---------------- training: denoising score matching ----------------
    def get_supervised_loss(self, pc_noisy, pc_clean):
        B, M, d = pc_noisy.shape
        feat = self.encoder(pc_noisy, knn_pos=pc_noisy)          # (B,M,F)  same call as m5
        F = feat.shape[-1]
        n = min(self.num_train_points, M)
        sel = jt.array(np.random.permutation(M)[:n]).int32()
        feat_c = feat[:, sel, :]                                 # (B,n,F)
        centers = pc_noisy[:, sel, :]                            # (B,n,3)
        K = self.frame_knn
        fr_idx = _knn_idx(centers, pc_noisy, K)                  # (B,n,K)
        frames = _gather(pc_noisy, fr_idx)                       # (B,n,K,3)
        frames_centered = frames - centers.unsqueeze(2)          # (B,n,K,3)
        # nearest clean points for each frame point
        fr_flat = frames.reshape(B, n * K, 3)
        cl_idx = _knn_idx(fr_flat, pc_clean, self.num_clean_nbs) # (B, n*K, C)
        clean_nbs = _gather(pc_clean, cl_idx).reshape(B, n, K, self.num_clean_nbs, 3)
        noise_vec = (frames.unsqueeze(3) - clean_nbs).mean(dim=3)  # (B,n,K,3)
        target = -1.0 * noise_vec
        pred = self.score_net(frames_centered.reshape(B * n, K, 3),
                              feat_c.reshape(B * n, F)).reshape(B, n, K, 3)
        loss = 0.5 * (((target - pred) ** 2) * (1.0 / self.dsm_sigma)).sum(-1).mean()
        return loss

    def training_step(self, batch: Dict) -> Dict:
        ps = batch['pc_noisy'].shape[-2]
        pc_noisy = batch['pc_noisy'].reshape(-1, ps, 3)
        pc_clean = batch['pc_clean'].reshape(-1, ps, 3)
        return {"loss": self.get_supervised_loss(pc_noisy, pc_clean)}

    def execute(self, **kwargs) -> Dict:  # type: ignore
        return self.training_step(**kwargs)

    # ---------------- inference: ENSEMBLE Langevin ----------------
    def denoise_langevin_dynamics(self, patches):
        """patches: (P, M, 3) -> denoised (P, M, 3). feat computed ONCE on the noisy patch."""
        B, N, d = patches.shape
        feat = self.encoder(patches, knn_pos=patches)            # (P,M,F)
        F = feat.shape[-1]
        pcl_next = patches.clone()
        for step in range(self.ld_num_steps):
            idx = _knn_idx(patches, pcl_next, self.denoise_knn)  # (P,M,K) original->current neighbors
            frames = _gather(pcl_next, idx)                      # (P,M,K,3)
            fr_c = frames - patches.unsqueeze(2)                 # relative to ORIGINAL (feat is original's)
            grad = self.score_net(fr_c.reshape(B * N, self.denoise_knn, 3),
                                  feat.reshape(B * N, F)).reshape(B, N * self.denoise_knn, d)
            idx_flat = idx.reshape(B, N * self.denoise_knn)      # (P, M*K) indices into pcl_next
            acc = jt.zeros((B, N, d))
            acc = acc.scatter_(1, idx_flat.unsqueeze(-1).broadcast([B, N * self.denoise_knn, d]),
                               grad, reduce='add')               # ENSEMBLE: sum scores per point
            s = self.ld_step_size * (self.ld_step_decay ** step)
            pcl_next = pcl_next + s * acc
        return pcl_next

    @jt.no_grad()
    def patch_based_denoise_one(self, pcl_noisy):
        """pcl_noisy: (N,3) -> (N,3). Exactly N out (anchored_mean default)."""
        N, d = pcl_noisy.shape
        pcl = pcl_noisy.unsqueeze(0)                             # (1,N,3)
        num_patches = max(1, int(self.predict_seed_k * N / self.predict_patch_size))
        seeds, _ = farthest_point_sampling(pcl, num_patches)    # (1,P,3) (P small -> fast)
        pidx = _knn_idx(seeds, pcl, self.predict_patch_size)[0] # (P, M)
        patches = _gather(pcl, pidx.unsqueeze(0))[0]            # (P, M, 3)
        seed_pts = seeds[0].unsqueeze(1).broadcast(patches.shape)  # (P, 1, 3) -> (P, M, 3)
        patch_pt_dist = ((patches - seed_pts) ** 2).sum(-1)        # (P, M), source-space seed distance
        patches = patches - seed_pts                               # center each patch at its seed
        outs = []
        ch = self.predict_patch_chunk
        for i in range(0, patches.shape[0], ch):
            outs.append(self.denoise_langevin_dynamics(patches[i:i + ch]))
        patches_den = jt.concat(outs, dim=0)                    # (P, M, 3)
        patches_den = patches_den + seed_pts                   # back to absolute coordinates

        if self.predict_fusion == 'anchored_hard':
            # Hard, non-averaged anchored fusion: later (closer) patches overwrite earlier ones.
            pid = pidx.reshape(-1).numpy()                         # (P*M,) original indices
            den = patches_den.reshape(-1, 3).numpy()              # (P*M,3)
            d2s = patch_pt_dist.reshape(-1).numpy()               # (P*M,) seed distances in source space
            order = np.argsort(-d2s)                              # far first, near last -> near wins
            out = pcl_noisy.numpy().copy()
            out[pid[order]] = den[order]
            return jt.array(out.astype(np.float32))

        if self.predict_fusion == 'fps_union':
            # Diagnostic fast-FPS stand-in: spread the patch union by voxel occupancy.
            # TODO: replace with true fast FPS before final submission if this branch wins.
            pool = patches_den.reshape(-1, 3).numpy()
            return jt.array(voxel_down_to_N(pool, N))

        # default: anchored_mean -> exactly N, fast, keeps the ensemble (anti-shrinkage)
        P, M, _ = patches_den.shape
        flat_idx = pidx.reshape(-1)                             # (P*M,) into original N
        flat_pts = patches_den.reshape(-1, 3)
        acc = jt.zeros((N, 3))
        cnt = jt.zeros((N, 1))
        acc = acc.scatter_(0, flat_idx.unsqueeze(-1).broadcast([P * M, 3]), flat_pts, reduce='add')
        cnt = cnt.scatter_(0, flat_idx.unsqueeze(-1).broadcast([P * M, 1]), jt.ones([P * M, 1]), reduce='add')
        out = acc / (cnt + 1e-8)
        keep = (cnt > 0).float32()                              # uncovered points -> keep original
        out = out * keep.broadcast([N, 3]) + pcl_noisy * (1.0 - keep).broadcast([N, 3])
        return out

    @jt.no_grad()
    def predict_step(self, batch: Dict) -> List[Dict]:
        pc_noisy_batch = batch['pc_noisy']
        assert pc_noisy_batch.ndim == 3
        res = []
        for i in range(pc_noisy_batch.shape[0]):
            out = self.patch_based_denoise_one(pc_noisy_batch[i])
            res.append({"pc_denoised": out.numpy().astype(np.float32)})
        return res

    def process_fn(self, batch: List[Asset]) -> List[Dict]:
        res = []
        for b in batch:
            if not self.is_predict():
                assert b.meta is not None
                res.append({
                    "pc_noisy": b.meta['pc_noisy'],   # (num_patches, patch_size, 3)
                    "pc_clean": b.meta['pc_clean'],
                })
            else:
                d = {"pc_noisy": b.sampled_vertices_noisy}  # (N,3)
                if b.sampled_vertices is not None:
                    d["pc_clean"] = b.sampled_vertices
                res.append(d)
        return res
