from math import ceil
from typing import Dict, List

import jittor as jt
import numpy as np

from .feature import CoordDecoder, FeatureExtraction
from .spec import ModelSpec
from .vm import farthest_point_sampling, knn_points
from ..data.asset import Asset


def get_random_indices(n, m):
    assert m <= n
    idx = np.random.permutation(n)[:m]
    return jt.array(idx).int32()


def cosine_beta_schedule(timesteps, s=0.008):
    steps = timesteps + 1
    x = np.linspace(0, timesteps, steps, dtype=np.float64)
    alphas_cumprod = np.cos(((x / timesteps) + s) / (1 + s) * np.pi * 0.5) ** 2
    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
    betas = 1.0 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
    return np.clip(betas, 1e-5, 0.999).astype(np.float32)


def linear_beta_schedule(timesteps, beta_start=1e-4, beta_end=2e-2):
    return np.linspace(beta_start, beta_end, timesteps, dtype=np.float32)


def extract(a, t, x_shape):
    out = a[t]
    return out.reshape((t.shape[0],) + (1,) * (len(x_shape) - 1))


class SinusoidalTimeEmbedding(jt.nn.Module):
    def __init__(self, embed_dim=128, num_freqs=16):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_freqs = num_freqs
        in_dim = 2 * num_freqs + 1
        self.mlp = jt.nn.Sequential(
            jt.nn.Linear(in_dim, embed_dim),
            jt.nn.ReLU(),
            jt.nn.Linear(embed_dim, embed_dim),
        )

    def execute(self, t, total_steps):
        t = t.reshape(-1, 1).float32() / float(max(total_steps - 1, 1))
        freqs = jt.array([float(2.0 ** i) for i in range(self.num_freqs)]).reshape(1, -1)
        ang = t * freqs
        feat = jt.concat([jt.sin(ang), jt.cos(ang), t], dim=-1)
        return self.mlp(feat)


class DDPMSchedule:
    def __init__(self, timesteps=1000, beta_schedule="cosine"):
        self.timesteps = int(timesteps)
        if self.timesteps <= 1:
            raise ValueError("ddpm_timesteps must be > 1")
        if beta_schedule == "cosine":
            betas = cosine_beta_schedule(self.timesteps)
        elif beta_schedule == "linear":
            betas = linear_beta_schedule(self.timesteps)
        else:
            raise ValueError(f"unsupported beta_schedule: {beta_schedule}")

        alphas = 1.0 - betas
        alpha_bar = np.cumprod(alphas, axis=0)
        alpha_bar_prev = np.concatenate([np.ones((1,), dtype=np.float32), alpha_bar[:-1]], axis=0)
        posterior_variance = betas * (1.0 - alpha_bar_prev) / (1.0 - alpha_bar)

        self.betas = jt.array(betas.astype(np.float32))
        self.alphas = jt.array(alphas.astype(np.float32))
        self.alpha_bar = jt.array(alpha_bar.astype(np.float32))
        self.alpha_bar_prev = jt.array(alpha_bar_prev.astype(np.float32))
        self.sqrt_alpha_bar = jt.array(np.sqrt(alpha_bar).astype(np.float32))
        self.sqrt_one_minus_alpha_bar = jt.array(np.sqrt(1.0 - alpha_bar).astype(np.float32))
        self.sqrt_recip_alpha_bar = jt.array(np.sqrt(1.0 / alpha_bar).astype(np.float32))
        self.sqrt_recipm1_alpha_bar = jt.array(np.sqrt(1.0 / alpha_bar - 1.0).astype(np.float32))
        self.posterior_variance = jt.array(np.clip(posterior_variance, 1e-20, None).astype(np.float32))


class VelocityDDPMModule(ModelSpec):
    def __init__(self, model_config, transform_config):
        super().__init__(model_config, transform_config)
        cfg = self.model_config

        self.frame_knn = int(cfg["frame_knn"])
        self.num_train_points = int(cfg["num_train_points"])
        self.use_global_feat = bool(cfg.get("use_global_feat", True))
        self.time_embed_dim = int(cfg.get("time_embed_dim", 128))
        self.time_num_freqs = int(cfg.get("time_num_freqs", 16))
        self.ddpm_timesteps = int(cfg.get("ddpm_timesteps", 1000))
        self.ddim_sample_steps = int(cfg.get("ddim_sample_steps", 50))
        self.ddim_eta = float(cfg.get("ddim_eta", 0.0))
        self.residual_clip = float(cfg.get("residual_clip", 0.08))
        self.predict_patch_size = int(cfg.get("predict_patch_size", 1000))
        self.predict_seed_k = int(cfg.get("predict_seed_k", 10))
        self.predict_fusion_mode = cfg.get("predict_fusion_mode", "hard")
        self.predict_fusion_alpha = float(cfg.get("predict_fusion_alpha", 5.0))
        if self.predict_fusion_mode != "hard":
            raise ValueError("VelocityDDPMModule v1 only supports hard fusion")

        self.encoder = FeatureExtraction(
            k=self.frame_knn,
            input_dim=3,
            embedding_dim=int(cfg["feat_embedding_dim"]),
            distance_estimation=cfg.get("feature_distance_estimation", False),
            use_multilevel_feat=cfg.get("use_multilevel_feat", False),
        )
        decoder_input_dim = self.encoder.embedding_dim + 3 + 3 + self.time_embed_dim
        if self.use_global_feat:
            decoder_input_dim += self.encoder.embedding_dim
        self.decoder = CoordDecoder(
            input_dim=decoder_input_dim,
            hidden_size=int(cfg["decoder_hidden_dim"]),
            out_dim=3,
            dropout=cfg.get("decoder_dropout", 0.1),
        )
        self.time_embed = SinusoidalTimeEmbedding(
            embed_dim=self.time_embed_dim,
            num_freqs=self.time_num_freqs,
        )
        self.schedule = DDPMSchedule(
            timesteps=self.ddpm_timesteps,
            beta_schedule=cfg.get("beta_schedule", "cosine"),
        )

    def build_decoder_input(self, pc_noisy, z_t, feat, t):
        inputs = [feat]
        if self.use_global_feat:
            global_feat = jt.max(feat, dim=1, keepdims=True)
            inputs.append(global_feat.broadcast(feat.shape))
        inputs.append(pc_noisy)
        inputs.append(z_t)
        t_emb = self.time_embed(t, self.ddpm_timesteps)
        t_emb = t_emb.reshape(pc_noisy.shape[0], 1, self.time_embed_dim)
        inputs.append(t_emb.broadcast((pc_noisy.shape[0], pc_noisy.shape[1], self.time_embed_dim)))
        return jt.concat(inputs, dim=-1)

    def encode_condition(self, pc_noisy):
        return self.encoder(pc_noisy, knn_pos=pc_noisy)

    def predict_eps(self, pc_noisy, z_t, t, feat=None):
        if feat is None:
            feat = self.encode_condition(pc_noisy)
        decoder_input = self.build_decoder_input(pc_noisy, z_t, feat, t)
        B, N, F = decoder_input.shape
        return self.decoder(decoder_input.reshape(B * N, F)).reshape(B, N, 3)

    def q_sample(self, z0, t, noise):
        return (
            extract(self.schedule.sqrt_alpha_bar, t, z0.shape) * z0
            + extract(self.schedule.sqrt_one_minus_alpha_bar, t, z0.shape) * noise
        )

    def predict_z0_from_eps(self, z_t, t, eps):
        z0 = (
            extract(self.schedule.sqrt_recip_alpha_bar, t, z_t.shape) * z_t
            - extract(self.schedule.sqrt_recipm1_alpha_bar, t, z_t.shape) * eps
        )
        if self.residual_clip > 0:
            z0 = jt.clamp(z0, -self.residual_clip, self.residual_clip)
        return z0

    def training_step(self, batch):
        patch_size = batch["pc_noisy"].shape[-2]
        pc_noisy = batch["pc_noisy"].reshape(-1, patch_size, 3)
        pc_clean = batch["pc_clean"].reshape(-1, patch_size, 3)

        idx = get_random_indices(patch_size, self.num_train_points)
        pc_noisy = pc_noisy[:, idx, :]
        pc_clean = pc_clean[:, idx, :]
        z0 = pc_clean - pc_noisy

        B = z0.shape[0]
        t_np = np.random.randint(0, self.ddpm_timesteps, size=(B,), dtype=np.int32)
        t = jt.array(t_np).int32()
        noise = jt.randn(z0.shape)
        z_t = self.q_sample(z0, t, noise)
        eps_hat = self.predict_eps(pc_noisy, z_t, t)
        loss = ((eps_hat - noise) ** 2.0).mean()
        return {"loss": loss}

    def execute(self, **kwargs) -> Dict:
        return self.training_step(**kwargs)

    @jt.no_grad()
    def sample_residual(self, pc_noisy):
        B, N, _ = pc_noisy.shape
        steps = min(self.ddim_sample_steps, self.ddpm_timesteps)
        times = np.linspace(self.ddpm_timesteps - 1, 0, steps, dtype=np.int32)
        z_t = jt.randn(pc_noisy.shape)
        feat = self.encode_condition(pc_noisy)
        if self.residual_clip > 0:
            z_t = jt.clamp(z_t, -self.residual_clip, self.residual_clip)

        for i, time in enumerate(times):
            next_time = int(times[i + 1]) if i + 1 < len(times) else -1
            t = jt.array(np.full((B,), int(time), dtype=np.int32)).int32()
            eps = self.predict_eps(pc_noisy, z_t, t, feat=feat)
            z0 = self.predict_z0_from_eps(z_t, t, eps)
            if next_time < 0:
                z_t = z0
                break

            alpha = extract(self.schedule.alpha_bar, t, z_t.shape)
            t_next = jt.array(np.full((B,), next_time, dtype=np.int32)).int32()
            alpha_next = extract(self.schedule.alpha_bar, t_next, z_t.shape)
            sigma = self.ddim_eta * jt.sqrt(
                (1.0 - alpha / alpha_next)
                * (1.0 - alpha_next)
                / (1.0 - alpha + 1e-8)
                + 1e-12
            )
            c = jt.sqrt(jt.maximum(1.0 - alpha_next - sigma ** 2.0, jt.zeros_like(alpha_next)))
            z_t = jt.sqrt(alpha_next) * z0 + c * eps
            if self.ddim_eta > 0:
                z_t = z_t + sigma * jt.randn(z_t.shape)
            if self.residual_clip > 0:
                z_t = jt.clamp(z_t, -self.residual_clip, self.residual_clip)

        return z_t

    @jt.no_grad()
    def predict_step(self, batch: Dict) -> List[Dict]:
        pc_noisy_batch = batch["pc_noisy"]
        assert pc_noisy_batch.ndim == 3
        res = []
        for pc_noisy in pc_noisy_batch:
            pc_denoised = ddpm_patch_sample(
                self,
                pc_noisy,
                patch_size=self.predict_patch_size,
                seed_k=self.predict_seed_k,
                fusion_alpha=self.predict_fusion_alpha,
            )
            res.append({"pc_denoised": pc_denoised.detach().numpy()})
        return res

    def process_fn(self, batch: List[Asset]) -> List[Dict]:
        res = []
        for b in batch:
            if not self.is_predict():
                assert b.meta is not None
                res.append({
                    "pc_noisy": b.meta["pc_noisy"],
                    "pc_clean": b.meta["pc_clean"],
                })
            else:
                res.append({
                    "pc_noisy": b.sampled_vertices_noisy,
                })
        return res


def ddpm_patch_sample(model: VelocityDDPMModule, pcl_noisy, patch_size=1000, seed_k=10, fusion_alpha=5.0):
    assert len(pcl_noisy.shape) == 2
    N, _ = pcl_noisy.shape
    patch_size = min(int(patch_size), int(N))
    num_patches = max(1, int(seed_k * N / patch_size))
    pcl_orig = pcl_noisy
    pcl = pcl_noisy.unsqueeze(0)

    seed_pnts, _ = farthest_point_sampling(pcl, num_patches)
    patch_dists, point_idxs, patches = knn_points(seed_pnts, pcl, patch_size)
    patches = patches[0]
    patch_dists = patch_dists[0]
    point_idxs = point_idxs[0]

    seed_expand = seed_pnts[0].unsqueeze(1).broadcast(patches.shape)
    patches_centered = patches - seed_expand
    patch_dists = patch_dists / (patch_dists[:, -1:].broadcast(patch_dists.shape) + 1e-8)

    patches_out = []
    i = 0
    patch_step = max(1, int(ceil(N / patch_size)))
    while i < num_patches:
        curr = patches_centered[i:i + patch_step]
        residual = model.sample_residual(curr)
        patches_out.append(curr + residual)
        i += patch_step

    patches_denoised = jt.concat(patches_out, dim=0) + seed_expand

    all_dists = jt.ones((num_patches, N)) * 1e10
    for i in range(num_patches):
        all_dists[i][point_idxs[i]] = patch_dists[i]
    weights = jt.exp(-fusion_alpha * all_dists)
    best_weights_idx, _ = jt.argmax(weights, dim=0)

    pcl_out = []
    for pidx in range(N):
        patch_id = best_weights_idx[pidx].item()
        mask = point_idxs[patch_id] == pidx
        point_out = patches_denoised[patch_id][mask]
        if point_out.shape[0] == 0:
            point_out = pcl_orig[pidx:pidx + 1]
        else:
            point_out = point_out[:1]
        pcl_out.append(point_out)
    return jt.concat(pcl_out, dim=0)
