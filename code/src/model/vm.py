from math import ceil
from typing import Dict, List

import jittor as jt
import numpy as np

from .feature import FeatureExtraction, MultiScaleFeatureExtraction, Decoder, CoordDecoder
from .spec import ModelSpec

from ..data.asset import Asset

def get_random_indices(n, m):
    assert m < n
    idx = np.random.permutation(n)[:m]
    return jt.array(idx).int32()

def make_cosine_schedule(T, s=0.008, max_beta=0.999):
    t = np.arange(T + 1, dtype=np.float64)
    af = np.cos(((t / T) + s) / (1 + s) * np.pi / 2) ** 2
    af = af / af[0]
    betas = np.clip(1 - af[1:] / af[:-1], 1e-8, max_beta).astype('float32')
    alphas = (1 - betas).astype('float32')
    abar = np.cumprod(alphas).astype('float32')
    return betas, alphas, abar

class SigmaEmbedding(jt.nn.Module):
    def __init__(self, embed_dim=128, num_freqs=16, sigma_ref=0.02):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_freqs = num_freqs
        self.sigma_ref = sigma_ref
        in_dim = 2 * num_freqs + 1
        self.mlp = jt.nn.Sequential(
            jt.nn.Linear(in_dim, embed_dim),
            jt.nn.ReLU(),
            jt.nn.Linear(embed_dim, embed_dim),
        )

    def execute(self, sigma):
        ls = jt.log(sigma.reshape(-1, 1) / self.sigma_ref + 1e-8)
        freqs = jt.array([float(2.0 ** i) for i in range(self.num_freqs)]).reshape(1, -1)
        ang = ls * freqs
        feat = jt.concat([jt.sin(ang), jt.cos(ang), ls], dim=-1)
        return self.mlp(feat)


class TimeEmbedding(jt.nn.Module):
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

    def execute(self, t_norm):
        t_norm = t_norm.reshape(-1, 1)
        freqs = jt.array([float(2.0 ** i) for i in range(self.num_freqs)]).reshape(1, -1)
        ang = t_norm * freqs
        feat = jt.concat([jt.sin(ang), jt.cos(ang), t_norm], dim=-1)
        return self.mlp(feat)


class PatchNoiseRouter(jt.nn.Module):
    def __init__(self, feat_dim, hidden_dim=256, dropout=0.0):
        super().__init__()
        self.net = jt.nn.Sequential(
            jt.nn.Linear(feat_dim, hidden_dim),
            jt.nn.ReLU(),
            jt.nn.Dropout(dropout),
            jt.nn.Linear(hidden_dim, 1),
        )

    def execute(self, feat):
        pooled = jt.max(feat, dim=1)
        return jt.sigmoid(self.net(pooled))


class VelocityModule(ModelSpec):
    
    def __init__(self, model_config, transform_config):
        super().__init__(model_config, transform_config)
        
        cfg = self.model_config
        # geometry
        self.frame_knn = cfg['frame_knn']
        self.num_train_points = cfg['num_train_points']
        
        # score-matching
        self.dsm_sigma = cfg['dsm_sigma']
        self.target_mode = cfg.get('target_mode', 'clean_minus_noisy')
        if self.target_mode not in ['clean_minus_noisy', 'clean_minus_current']:
            raise ValueError(f"unsupported target_mode: {self.target_mode}")
        self.loss_type = cfg.get('loss_type', 'mse')
        if self.loss_type not in ['mse', 'charbonnier']:
            raise ValueError(f"unsupported loss_type: {self.loss_type}")
        self.charbonnier_eps = cfg.get('charbonnier_eps', 1e-3)
        self.input_feature_mode = cfg.get('input_feature_mode', 'xyz')
        if self.input_feature_mode not in ['xyz', 'xyz_norm_dist']:
            raise ValueError(f"unsupported input_feature_mode: {self.input_feature_mode}")
        self.decoder_condition_mode = cfg.get('decoder_condition_mode', 'none')
        if self.decoder_condition_mode not in ['none', 'radius_density']:
            raise ValueError(f"unsupported decoder_condition_mode: {self.decoder_condition_mode}")
        self.decoder_local_density_k = cfg.get('decoder_local_density_k', self.frame_knn)
        if self.decoder_local_density_k <= 0:
            raise ValueError("decoder_local_density_k must be positive")
        self.decoder_condition_dim = 3 if self.decoder_condition_mode == 'radius_density' else 0
        self.use_center_weighted_loss = cfg.get('use_center_weighted_loss', False)
        self.use_residual_gate = cfg.get('use_residual_gate', False)
        self.use_disp_clamp = cfg.get('use_disp_clamp', False)
        self.max_disp = cfg.get('max_disp', 0.05)
        self.gate_loss_weight = cfg.get('gate_loss_weight', 0.0)
        self.gate_target_scale = cfg.get('gate_target_scale', 0.03)
        self.predict_num_steps = cfg.get('predict_num_steps', 1)
        self.expansion_ratio = int(cfg.get('expansion_ratio', 1))
        self.noise_cond = bool(cfg.get('noise_cond', False))
        self.ddpm_residual = bool(cfg.get('ddpm_residual', False))
        self.ddpm_timesteps = int(cfg.get('ddpm_timesteps', 100))
        self.ddpm_rscale = float(cfg.get('ddpm_rscale', 0.02))
        self.ddpm_beta_low = float(cfg.get('ddpm_beta_low', 1e-4))
        self.ddpm_beta_high = float(cfg.get('ddpm_beta_high', 2e-2))
        self.ddpm_time_embed_dim = int(cfg.get('ddpm_time_embed_dim', 128))
        self.ddpm_time_num_freqs = int(cfg.get('ddpm_time_num_freqs', 16))
        if self.ddpm_residual:
            if self.ddpm_timesteps <= 0:
                raise ValueError("ddpm_timesteps must be positive")
            if self.ddpm_rscale <= 0:
                raise ValueError("ddpm_rscale must be positive")
            self.ddpm_schedule = cfg.get('ddpm_schedule', 'linear')
            if self.ddpm_schedule == 'cosine':
                self.ddpm_betas, self.ddpm_alphas, self.ddpm_abar = make_cosine_schedule(
                    self.ddpm_timesteps,
                    s=float(cfg.get('ddpm_cosine_s', 0.008)),
                    max_beta=float(cfg.get('ddpm_cosine_max_beta', 0.999)),
                )
            elif self.ddpm_schedule == 'linear':
                self.ddpm_betas = np.linspace(self.ddpm_beta_low, self.ddpm_beta_high, self.ddpm_timesteps).astype('float32')
                self.ddpm_alphas = (1.0 - self.ddpm_betas).astype('float32')
                self.ddpm_abar = np.cumprod(self.ddpm_alphas).astype('float32')
            else:
                raise ValueError(f"unsupported ddpm_schedule: {self.ddpm_schedule}")
        self.sigma_embed_dim = int(cfg.get('sigma_embed_dim', 0))
        self.sigma_ref = float(cfg.get('sigma_ref', 0.02))
        self.sigma_loss_norm = bool(cfg.get('sigma_loss_norm', True))
        self.sigma_loss_floor = float(cfg.get('sigma_loss_floor', 0.004))
        self._cur_sigma = None
        if self.sigma_embed_dim > 0:
            self.sigma_embed = SigmaEmbedding(embed_dim=self.sigma_embed_dim, num_freqs=int(cfg.get('sigma_num_freqs', 16)), sigma_ref=self.sigma_ref)
        self.predict_inner_steps = cfg.get('predict_inner_steps', 4)
        self.predict_patch_size = cfg.get('predict_patch_size', 1000)
        self.predict_seed_k = cfg.get('predict_seed_k', 10)
        self.predict_seed_k_alpha = cfg.get('predict_seed_k_alpha', 1)
        self.predict_fusion_mode = cfg.get('predict_fusion_mode', 'hard')
        if self.predict_fusion_mode not in ['hard', 'topk']:
            raise ValueError(f"unsupported predict_fusion_mode: {self.predict_fusion_mode}")
        self.predict_fusion_topk = cfg.get('predict_fusion_topk', 2)
        self.predict_fusion_alpha = cfg.get('predict_fusion_alpha', 5.0)
        self.predict_expansion_select_n = bool(cfg.get('predict_expansion_select_n', True))
        if self.predict_fusion_topk <= 0:
            raise ValueError("predict_fusion_topk must be positive")
        if self.predict_fusion_alpha <= 0:
            raise ValueError("predict_fusion_alpha must be positive")
        self.encoder_type = cfg.get('encoder_type', 'edgeconv')
        if self.encoder_type not in ['edgeconv', 'multiscale_edgeconv']:
            raise ValueError(f"unsupported encoder_type: {self.encoder_type}")
        self.magnitude_loss_weight = cfg.get('magnitude_loss_weight', 0.0)
        self.spacing_loss_weight = cfg.get('spacing_loss_weight', 0.0)
        self.spacing_loss_k = cfg.get('spacing_loss_k', 8)
        self.patch_cd_loss_weight = cfg.get('patch_cd_loss_weight', 0.0)
        self.patch_cd_loss_num_points = cfg.get('patch_cd_loss_num_points', self.num_train_points)
        self.flat_tangent_loss_weight = float(cfg.get('flat_tangent_loss_weight', 0.0))
        self.flat_tangent_k = int(cfg.get('flat_tangent_k', 8))
        self.flat_tangent_normal_k = int(cfg.get('flat_tangent_normal_k', 12))
        self.flat_tangent_flat_frac = float(cfg.get('flat_tangent_flat_frac', 0.5))
        self.flat_tangent_h_scale = float(cfg.get('flat_tangent_h_scale', 1.5))
        self.flat_tangent_shape_weight = float(cfg.get('flat_tangent_shape_weight', 0.5))
        self.use_patch_router = bool(cfg.get('use_patch_router', False))
        self.train_router_only = bool(cfg.get('train_router_only', False))
        self.freeze_backbone_for_router = bool(cfg.get('freeze_backbone_for_router', False))
        self.router_mode = str(cfg.get('router_mode', 'inner_patch'))
        self.router_loss_weight = float(cfg.get('router_loss_weight', 1.0))
        self.router_target_scale = float(cfg.get('router_target_scale', 0.03))
        self.router_hidden_dim = int(cfg.get('router_hidden_dim', 256))
        self.router_dropout = float(cfg.get('router_dropout', 0.0))
        self.router_stop_threshold = float(cfg.get('router_stop_threshold', 0.25))
        self.router_min_steps = int(cfg.get('router_min_steps', 1))
        self.router_max_steps = int(cfg.get('router_max_steps', 4))
        self.router_predict_patch_step = int(cfg.get('router_predict_patch_step', 0))
        if self.router_target_scale <= 0:
            raise ValueError("router_target_scale must be positive")
        if self.router_min_steps < 0:
            raise ValueError("router_min_steps must be non-negative")
        if self.router_max_steps <= 0:
            raise ValueError("router_max_steps must be positive")
        if self.router_min_steps > self.router_max_steps:
            raise ValueError("router_min_steps must be <= router_max_steps")
        if self.router_predict_patch_step < 0:
            raise ValueError("router_predict_patch_step must be non-negative")
        if self.router_mode not in ('inner_patch', 'outer_steps'):
            raise ValueError("router_mode must be one of: inner_patch, outer_steps")
        if self.magnitude_loss_weight < 0:
            raise ValueError("magnitude_loss_weight must be non-negative")
        if self.spacing_loss_weight < 0:
            raise ValueError("spacing_loss_weight must be non-negative")
        if self.spacing_loss_k <= 0:
            raise ValueError("spacing_loss_k must be positive")
        if self.patch_cd_loss_weight < 0:
            raise ValueError("patch_cd_loss_weight must be non-negative")
        if self.patch_cd_loss_num_points <= 0:
            raise ValueError("patch_cd_loss_num_points must be positive")
        if self.flat_tangent_loss_weight < 0:
            raise ValueError("flat_tangent_loss_weight must be non-negative")
        if self.flat_tangent_k <= 0:
            raise ValueError("flat_tangent_k must be positive")
        if self.flat_tangent_normal_k <= 3:
            raise ValueError("flat_tangent_normal_k must be greater than 3")
        if not (0.0 < self.flat_tangent_flat_frac <= 1.0):
            raise ValueError("flat_tangent_flat_frac must be in (0, 1]")
        if self.flat_tangent_h_scale <= 0:
            raise ValueError("flat_tangent_h_scale must be positive")
        if self.flat_tangent_shape_weight < 0:
            raise ValueError("flat_tangent_shape_weight must be non-negative")
        
        # networks
        encoder_input_dim = 3 if self.input_feature_mode == 'xyz' else 7
        if self.encoder_type == 'edgeconv':
            self.encoder = FeatureExtraction(
                k=self.frame_knn,
                input_dim=encoder_input_dim,
                embedding_dim=cfg['feat_embedding_dim'],
                use_multilevel_feat=cfg.get('use_multilevel_feat', False),
            )
        elif self.encoder_type == 'multiscale_edgeconv':
            self.encoder = MultiScaleFeatureExtraction(
                knn_list=cfg.get('multiscale_knn', [8, 16, 32]),
                input_dim=encoder_input_dim,
                branch_embedding_dim=cfg.get('multiscale_branch_embedding_dim', 128),
                embedding_dim=cfg['feat_embedding_dim'],
                use_multilevel_feat=cfg.get('use_multilevel_feat', False),
            )
        
        self.decoder = Decoder(
            z_dim=self.encoder.embedding_dim,
            dim=3,
            out_dim=3,
            hidden_size=cfg['decoder_hidden_dim'],
        )
        self.decoder_type = cfg.get('decoder_type', 'basic')
        self.use_global_feat = cfg.get('use_global_feat', False)
        self.gate_decoder = None
        
        if self.decoder_type == 'coord':
            decoder_input_dim = self.encoder.embedding_dim + 3 + self.decoder_condition_dim
            if self.use_global_feat:
                decoder_input_dim += self.encoder.embedding_dim
            if self.sigma_embed_dim > 0:
                decoder_input_dim += self.sigma_embed_dim
            elif self.noise_cond:
                decoder_input_dim += 1
            self.decoder_input_dim = decoder_input_dim
            self.decoder = CoordDecoder(
                input_dim=decoder_input_dim,
                hidden_size=cfg['decoder_hidden_dim'],
                out_dim=3 * self.expansion_ratio,
                dropout=cfg.get('decoder_dropout', 0.1),
            )
            if self.use_residual_gate:
                self.gate_decoder = CoordDecoder(
                    input_dim=decoder_input_dim,
                    hidden_size=cfg['decoder_hidden_dim'],
                    out_dim=1,
                    dropout=cfg.get('decoder_dropout', 0.1),
                )
        elif self.decoder_type != 'basic':
            raise ValueError(f"unsupported decoder_type: {self.decoder_type}")
        elif self.use_residual_gate:
            raise ValueError("use_residual_gate currently requires decoder_type: coord")

        self.patch_router = None
        if self.use_patch_router:
            self.patch_router = PatchNoiseRouter(
                feat_dim=self.encoder.embedding_dim,
                hidden_dim=self.router_hidden_dim,
                dropout=self.router_dropout,
            )
        if self.train_router_only and not self.use_patch_router:
            raise ValueError("train_router_only requires use_patch_router")
        if self.router_loss_weight < 0:
            raise ValueError("router_loss_weight must be non-negative")
        if self.train_router_only or self.freeze_backbone_for_router:
            self.set_router_only_trainable()

        self.ddpm_head = None
        self.ddpm_time_embed = None
        if self.ddpm_residual:
            self.ddpm_time_embed = TimeEmbedding(
                embed_dim=self.ddpm_time_embed_dim,
                num_freqs=self.ddpm_time_num_freqs,
            )
            self.ddpm_head_input_dim = self.encoder.embedding_dim + 3 + self.ddpm_time_embed_dim
            self.ddpm_head = CoordDecoder(
                input_dim=self.ddpm_head_input_dim,
                hidden_size=cfg.get('ddpm_head_hidden_dim', cfg['decoder_hidden_dim']),
                out_dim=3,
                dropout=cfg.get('ddpm_head_dropout', cfg.get('decoder_dropout', 0.1)),
            )

    def set_router_only_trainable(self):
        if self.patch_router is None:
            raise ValueError("set_router_only_trainable requires patch_router")
        for name, p in self.named_parameters():
            if name.startswith('patch_router.'):
                p.start_grad()
            else:
                p.stop_grad()

    def predict_router_score(self, feat):
        if self.patch_router is None:
            raise ValueError("patch_router is not enabled")
        return self.patch_router(feat)

    def get_router_loss(self, feat, pc_mix, pc_clean):
        score = self.predict_router_score(feat)
        residual_norm = jt.sqrt(((pc_clean - pc_mix) ** 2.0).sum(dim=-1) + 1e-12)
        target = residual_norm.mean(dim=1, keepdims=True) / self.router_target_scale
        target = jt.minimum(jt.maximum(target, jt.zeros_like(target)), jt.ones_like(target))
        return ((score - target) ** 2.0).mean()
    
    def build_encoder_input(self, pc):
        if self.input_feature_mode == 'xyz':
            return pc, pc

        if self.input_feature_mode == 'xyz_norm_dist':
            point_radius = jt.sqrt((pc ** 2.0).sum(dim=-1, keepdims=True) + 1e-12)
            patch_radius = point_radius.max(dim=1, keepdims=True)
            patch_radius = patch_radius + 1e-8
            normalized_xyz = pc / patch_radius.broadcast(pc.shape)
            dist_to_seed = point_radius / patch_radius.broadcast(point_radius.shape)
            encoder_input = jt.concat([pc, normalized_xyz, dist_to_seed], dim=-1)
            return encoder_input, pc

        raise ValueError(f"unsupported input_feature_mode: {self.input_feature_mode}")
    
    def build_decoder_condition(self, pc):
        if self.decoder_condition_mode == 'none':
            return None

        if self.decoder_condition_mode == 'radius_density':
            point_radius = jt.sqrt((pc ** 2.0).sum(dim=-1, keepdims=True) + 1e-12)
            patch_radius = point_radius.max(dim=1, keepdims=True)
            patch_radius_safe = patch_radius + 1e-8

            dist_to_seed = point_radius / patch_radius_safe.broadcast(point_radius.shape)
            patch_radius_feat = patch_radius.broadcast(point_radius.shape)

            density_k = min(self.decoder_local_density_k + 1, pc.shape[1])
            sq_dist = ((pc.unsqueeze(2) - pc.unsqueeze(1)) ** 2.0).sum(dim=-1)
            density_sq_dist, _ = jt.topk(sq_dist, k=density_k, dim=-1, largest=False)
            kth_density_dist = jt.sqrt(density_sq_dist[:, :, -1:] + 1e-12)
            local_density = kth_density_dist / patch_radius_safe.broadcast(point_radius.shape)

            return jt.concat([dist_to_seed, patch_radius_feat, local_density], dim=-1)

        raise ValueError(f"unsupported decoder_condition_mode: {self.decoder_condition_mode}")
    
    def build_decoder_input(self, pc, feat, decoder_condition=None):
        if self.decoder_type == 'basic':
            return feat
        
        decoder_inputs = [feat]
        if self.use_global_feat:
            global_feat = jt.max(feat, dim=1, keepdims=True)
            global_feat = global_feat.broadcast(feat.shape)
            decoder_inputs.append(global_feat)
        decoder_inputs.append(pc)
        if self.decoder_condition_mode != 'none':
            if decoder_condition is None:
                decoder_condition = self.build_decoder_condition(pc)
            decoder_inputs.append(decoder_condition)
        if getattr(self, 'sigma_embed_dim', 0) > 0 and self._cur_sigma is not None:
            _emb = self.sigma_embed(self._cur_sigma)
            _emb = _emb.reshape(-1, 1, self.sigma_embed_dim).broadcast((pc.shape[0], pc.shape[1], self.sigma_embed_dim))
            decoder_inputs.append(_emb)
        elif getattr(self, 'noise_cond', False) and self._cur_sigma is not None:
            decoder_inputs.append(self._cur_sigma.broadcast((pc.shape[0], pc.shape[1], 1)))
        return jt.concat(decoder_inputs, dim=-1)
    
    def clamp_displacement(self, disp):
        disp_norm = jt.sqrt((disp ** 2.0).sum(dim=-1, keepdims=True) + 1e-12)
        scale = self.max_disp / (disp_norm + 1e-8)
        scale = jt.minimum(scale, jt.ones_like(scale))
        return disp * scale.broadcast(disp.shape)
    
    def decode_expansion(self, pc, feat, decoder_condition=None):
        """expansion head -> r candidate displacements per point: (B, N, r, 3)."""
        B, N, d = pc.shape
        decoder_input = self.build_decoder_input(pc, feat, decoder_condition=decoder_condition)
        F_dim = decoder_input.shape[2]
        raw = self.decoder(c=decoder_input.reshape(-1, F_dim))
        return raw.reshape(B, N, self.expansion_ratio, 3)

    def get_expansion_loss(self, pc_mix, pc_clean, pc_weight=None):
        """axis-4: r candidates per point, output DECOUPLED from input 1:1.
        loss = bidirectional Chamfer(candidates, clean) [precision+coverage] + repulsion [uniform]."""
        B, M, d = pc_mix.shape
        idx = get_random_indices(M, self.num_train_points)
        encoder_input, knn_pos = self.build_encoder_input(pc_mix)
        feat = self.encoder(encoder_input, knn_pos=knn_pos)
        cond = self.build_decoder_condition(pc_mix)
        feat = feat[:, idx, :]; pcm = pc_mix[:, idx, :]; pcc = pc_clean[:, idx, :]
        if cond is not None:
            cond = cond[:, idx, :]
        disps = self.decode_expansion(pcm, feat, cond)                # (B, n, r, 3)
        cand = (pcm.unsqueeze(2) + disps).reshape(B, -1, 3)           # (B, n*r, 3)
        # bidirectional Chamfer cand <-> clean
        sq = ((cand.unsqueeze(2) - pcc.unsqueeze(1)) ** 2.0).sum(dim=-1)   # (B, n*r, n)
        p2c, _ = jt.topk(sq, k=1, dim=-1, largest=False)             # cand->clean (precision)
        c2p, _ = jt.topk(sq, k=1, dim=1, largest=False)              # clean->cand (coverage)
        w_prec = float(self.model_config.get('expansion_prec_weight', 1.0))
        cd = (w_prec * p2c.mean() + c2p.mean()) / self.dsm_sigma
        rep = self.compute_repulsion_loss(cand)
        w_cd = float(self.model_config.get('expansion_cd_weight', 1.0))
        w_rep = float(self.model_config.get('expansion_rep_weight', 0.1))
        return w_cd * cd + w_rep * rep

    def decode_direction(self, pc, feat, return_gate: bool=False, decoder_condition=None):
        B, N, d = pc.shape
        decoder_input = self.build_decoder_input(pc, feat, decoder_condition=decoder_condition)
        F_dim = decoder_input.shape[2]
        raw_dir = self.decoder(
            c=decoder_input.reshape(-1, F_dim)
        ).reshape(B, N, d)
        pred_dir = raw_dir
        gate = None
        
        if self.use_residual_gate:
            assert self.gate_decoder is not None
            gate = self.gate_decoder(
                c=decoder_input.reshape(-1, F_dim)
            ).reshape(B, N, 1)
            gate = jt.sigmoid(gate)
            pred_dir = raw_dir * gate.broadcast(raw_dir.shape)
        
        if self.use_disp_clamp:
            pred_dir = self.clamp_displacement(pred_dir)
        
        if return_gate:
            return pred_dir, gate, raw_dir
        return pred_dir

    def reduce_point_loss(self, loss_point, pc_weight=None):
        if pc_weight is not None:
            return (loss_point * pc_weight).sum() / (pc_weight.sum() + 1e-8)
        return loss_point.mean()

    def decode_ddpm_eps(self, feat, rt, t_norm):
        B, N, d = rt.shape
        assert self.ddpm_time_embed is not None
        assert self.ddpm_head is not None
        t_feat = self.ddpm_time_embed(t_norm.reshape(B, 1))
        t_feat = t_feat.reshape(B, 1, self.ddpm_time_embed_dim).broadcast((B, N, self.ddpm_time_embed_dim))
        head_input = jt.concat([feat, rt, t_feat], dim=-1)
        return self.ddpm_head(c=head_input.reshape(-1, head_input.shape[-1])).reshape(B, N, d)

    def get_ddpm_residual_loss(self, pc_noisy, pc_clean):
        B, N_noisy, d = pc_noisy.shape
        pnt_idx = get_random_indices(N_noisy, self.num_train_points)

        encoder_input, knn_pos = self.build_encoder_input(pc_noisy)
        feat = self.encoder(encoder_input, knn_pos=knn_pos)

        feat = feat[:, pnt_idx, :]
        pc_noisy = pc_noisy[:, pnt_idx, :]
        pc_clean = pc_clean[:, pnt_idx, :]

        r0 = (pc_clean - pc_noisy) / self.ddpm_rscale
        t_np = np.random.randint(0, self.ddpm_timesteps, size=(B,)).astype('int64')
        abar_t = jt.array(self.ddpm_abar[t_np]).reshape(B, 1, 1)
        eps = jt.randn(r0.shape)
        rt = jt.sqrt(abar_t).broadcast(r0.shape) * r0 + jt.sqrt(1.0 - abar_t).broadcast(r0.shape) * eps

        t_norm = jt.array((t_np.astype('float32') / float(self.ddpm_timesteps))).reshape(B, 1)
        pred_eps = self.decode_ddpm_eps(feat, rt, t_norm)
        return ((pred_eps - eps) ** 2.0).mean()

    def compute_spacing(self, pc):
        knn_k = min(self.spacing_loss_k + 1, pc.shape[1])
        if knn_k <= 1:
            return jt.zeros((pc.shape[0], pc.shape[1]))
        sq_dist = ((pc.unsqueeze(2) - pc.unsqueeze(1)) ** 2.0).sum(dim=-1)
        spacing_sq_dist, _ = jt.topk(sq_dist, k=knn_k, dim=-1, largest=False)
        spacing_dist = jt.sqrt(spacing_sq_dist[:, :, 1:] + 1e-12)
        return spacing_dist.mean(dim=-1)

    def compute_repulsion_loss(self, pc):
        # repel points closer than h -> UNIFORM (blue-noise) spacing, NOT clean/IID spacing.
        # this is the axis-1 fix: the old spacing_loss matched CLEAN(=IID) spacing, so it
        # could never learn more-uniform-than-IID (the WLOP optimum the board rewards).
        k = int(self.model_config.get('repulsion_k', 6))
        kk = min(k + 1, pc.shape[1])
        sq = ((pc.unsqueeze(2) - pc.unsqueeze(1)) ** 2.0).sum(dim=-1)
        nn_sq, _ = jt.topk(sq, k=kk, dim=-1, largest=False)
        dist = jt.sqrt(nn_sq[:, :, 1:] + 1e-12)
        h = dist.mean() * float(self.model_config.get('repulsion_h_scale', 1.5))
        pen = jt.maximum(h - dist, jt.zeros_like(dist))
        return (pen ** 2.0).mean() / self.dsm_sigma

    def compute_patch_cd_loss(self, pc_pred, pc_clean):
        cd_num_points = min(self.patch_cd_loss_num_points, pc_pred.shape[1])
        if cd_num_points < pc_pred.shape[1]:
            cd_idx = get_random_indices(pc_pred.shape[1], cd_num_points)
            pc_pred = pc_pred[:, cd_idx, :]
            pc_clean = pc_clean[:, cd_idx, :]

        sq_dist = ((pc_pred.unsqueeze(2) - pc_clean.unsqueeze(1)) ** 2.0).sum(dim=-1)
        pred_to_clean_sq, _ = jt.topk(sq_dist, k=1, dim=-1, largest=False)
        clean_to_pred_sq, _ = jt.topk(sq_dist, k=1, dim=1, largest=False)
        return (pred_to_clean_sq.mean() + clean_to_pred_sq.mean()) / self.dsm_sigma

    def _gather_points(self, pc, idx):
        out = [pc[b][idx[b]] for b in range(pc.shape[0])]
        return jt.stack(out, dim=0)

    def _cross(self, a, b):
        return jt.stack([
            a[:, :, 1] * b[:, :, 2] - a[:, :, 2] * b[:, :, 1],
            a[:, :, 2] * b[:, :, 0] - a[:, :, 0] * b[:, :, 2],
            a[:, :, 0] * b[:, :, 1] - a[:, :, 1] * b[:, :, 0],
        ], dim=-1)

    def _normal_proxy_and_flat_mask(self, pc, flat_frac):
        kk = min(3, pc.shape[1])
        sq = ((pc.unsqueeze(2) - pc.unsqueeze(1)) ** 2.0).sum(dim=-1)
        _, idx = jt.topk(sq, k=kk, dim=-1, largest=False)
        nb = self._gather_points(pc, idx[:, :, 1:])
        v1 = nb[:, :, 0, :] - pc
        v2 = nb[:, :, 1, :] - pc
        normal_raw = self._cross(v1, v2)
        stability = jt.sqrt((normal_raw ** 2.0).sum(dim=-1) + 1e-12)
        normal = normal_raw / stability.unsqueeze(-1).broadcast(normal_raw.shape)
        flat_n = max(1, int(pc.shape[1] * flat_frac))
        flat_n = min(flat_n, pc.shape[1])
        stable_vals, _ = jt.topk(stability, k=flat_n, dim=-1, largest=True)
        thresh = stable_vals[:, -1:].broadcast(stability.shape)
        mask = (stability >= thresh).float32()
        return normal, mask

    def compute_flat_tangent_loss(self, pc_pred, pc_clean):
        k = min(self.flat_tangent_k + 1, pc_pred.shape[1])
        if k <= 1:
            return jt.array(0.0)

        with jt.no_grad():
            normal, flat_mask = self._normal_proxy_and_flat_mask(
                pc_clean,
                self.flat_tangent_flat_frac,
            )

        sq = ((pc_pred.unsqueeze(2) - pc_pred.unsqueeze(1)) ** 2.0).sum(dim=-1)
        _, nn_idx = jt.topk(sq, k=k, dim=-1, largest=False)
        nb_pred = self._gather_points(pc_pred, nn_idx[:, :, 1:])
        diff = pc_pred.unsqueeze(2) - nb_pred
        normal_i = normal.unsqueeze(2).broadcast(diff.shape)
        tangent = diff - (diff * normal_i).sum(dim=-1, keepdims=True) * normal_i
        dist = jt.sqrt((tangent ** 2.0).sum(dim=-1) + 1e-12)
        h = dist.mean() * self.flat_tangent_h_scale
        close_pen = jt.maximum(h - dist, jt.zeros_like(dist)) ** 2.0
        uniform_loss_point = close_pen.mean(dim=-1) / self.dsm_sigma
        uniform_loss = (uniform_loss_point * flat_mask).sum() / (flat_mask.sum() + 1e-8)

        if self.flat_tangent_shape_weight <= 0:
            return uniform_loss

        normal_drift = ((pc_pred - pc_clean) * normal).sum(dim=-1) ** 2.0
        normal_loss = ((normal_drift / self.dsm_sigma) * flat_mask).sum() / (flat_mask.sum() + 1e-8)
        return uniform_loss + self.flat_tangent_shape_weight * normal_loss
    
    def get_supervised_loss(self, pc_noisy, pc_mix, pc_clean, pc_weight=None):
        """
        pcl_noisy: (B, N, 3)
        pcl_clean: (B, N, 3)
        """
        if self.expansion_ratio > 1:
            return self.get_expansion_loss(pc_mix, pc_clean, pc_weight)
        if self.ddpm_residual:
            return self.get_ddpm_residual_loss(pc_noisy, pc_clean)
        B, N_noisy, d = pc_mix.shape
        
        pnt_idx = get_random_indices(N_noisy, self.num_train_points)
        
        # Feature extraction
        encoder_input, knn_pos = self.build_encoder_input(pc_mix)
        feat = self.encoder(encoder_input, knn_pos=knn_pos)  # (B, N, F)
        decoder_condition = self.build_decoder_condition(pc_mix)
        
        # gather
        feat = feat[:, pnt_idx, :]
        pc_noisy = pc_noisy[:, pnt_idx, :]
        pc_mix = pc_mix[:, pnt_idx, :]
        pc_clean = pc_clean[:, pnt_idx, :]
        if pc_weight is not None:
            pc_weight = pc_weight[:, pnt_idx]
        if decoder_condition is not None:
            decoder_condition = decoder_condition[:, pnt_idx, :]
        
        # target
        if self.target_mode == 'clean_minus_noisy':
            grad_dir_t_target = pc_clean - pc_noisy
        elif self.target_mode == 'clean_minus_current':
            grad_dir_t_target = pc_clean - pc_mix
        else:
            raise ValueError(f"unsupported target_mode: {self.target_mode}")
        
        if getattr(self, 'sigma_embed_dim', 0) > 0:
            _d2 = ((pc_noisy - pc_clean) ** 2.0).sum(dim=-1)
            _sig_pa = jt.sqrt(_d2.mean(dim=1, keepdims=True) / 3.0 + 1e-12)
            self._cur_sigma = _sig_pa.unsqueeze(-1)
        elif getattr(self, 'noise_cond', False):
            _d2 = ((pc_noisy - pc_clean) ** 2.0).sum(dim=-1)
            _sig = jt.sqrt(_d2.mean(dim=1, keepdims=True) + 1e-12)
            self._cur_sigma = (_sig / 0.02).unsqueeze(-1)
        # decoder
        pred_dir, gate, _ = self.decode_direction(
            pc=pc_mix,
            feat=feat,
            return_gate=True,
            decoder_condition=decoder_condition,
        )
        
        loss_error = pred_dir - grad_dir_t_target
        if self.loss_type == 'mse':
            if getattr(self, 'sigma_embed_dim', 0) > 0 and getattr(self, 'sigma_loss_norm', False) and self._cur_sigma is not None:
                _sig2 = jt.maximum(self._cur_sigma.squeeze(-1), self.sigma_loss_floor) ** 2.0
                loss_point = ((loss_error ** 2.0).sum(dim=-1)) / _sig2
            else:
                loss_point = ((loss_error ** 2.0) / self.dsm_sigma).sum(dim=-1)
        elif self.loss_type == 'charbonnier':
            loss_point = jt.sqrt((loss_error ** 2.0) + (self.charbonnier_eps ** 2.0)).sum(dim=-1)
        else:
            raise ValueError(f"unsupported loss_type: {self.loss_type}")
        loss = self.reduce_point_loss(loss_point, pc_weight=pc_weight)

        pc_pred = None
        _base_loss = loss

        _cw = float(self.model_config.get('cover_loss_weight', 0.0))
        if _cw > 0.0:
            pc_pred = pc_mix + pred_dir
            _d2 = ((pc_pred.unsqueeze(2) - pc_clean.unsqueeze(1)) ** 2).sum(dim=-1)  # (B,P_pred,P_clean)
            cover_loss = (_d2.min(dim=1) / self.dsm_sigma).mean()   # clean -> pred coverage
            loss = loss + _cw * cover_loss
            self._last_cover_loss_debug = (_base_loss, cover_loss, loss, _cw)

        if self.patch_cd_loss_weight > 0:
            pc_pred = pc_mix + pred_dir
            patch_cd_loss = self.compute_patch_cd_loss(pc_pred, pc_clean)
            loss = loss + self.patch_cd_loss_weight * patch_cd_loss

        if self.magnitude_loss_weight > 0:
            magnitude_loss_point = ((pred_dir ** 2.0) / self.dsm_sigma).sum(dim=-1)
            magnitude_loss = self.reduce_point_loss(magnitude_loss_point, pc_weight=pc_weight)
            loss = loss + self.magnitude_loss_weight * magnitude_loss

        if self.spacing_loss_weight > 0:
            if pc_pred is None:
                pc_pred = pc_mix + pred_dir
            pred_spacing = self.compute_spacing(pc_pred)
            clean_spacing = self.compute_spacing(pc_clean)
            spacing_error = (pred_spacing - clean_spacing) / (clean_spacing + 1e-6)
            spacing_loss_point = spacing_error ** 2.0
            spacing_loss = self.reduce_point_loss(spacing_loss_point, pc_weight=pc_weight)
            loss = loss + self.spacing_loss_weight * spacing_loss

        if float(self.model_config.get('repulsion_loss_weight', 0.0)) > 0:
            if pc_pred is None:
                pc_pred = pc_mix + pred_dir
            rep_loss = self.compute_repulsion_loss(pc_pred)
            loss = loss + float(self.model_config.get('repulsion_loss_weight', 0.0)) * rep_loss

        if self.flat_tangent_loss_weight > 0:
            if pc_pred is None:
                pc_pred = pc_mix + pred_dir
            flat_tangent_loss = self.compute_flat_tangent_loss(pc_pred, pc_clean)
            loss = loss + self.flat_tangent_loss_weight * flat_tangent_loss
        
        if self.use_residual_gate and self.gate_loss_weight > 0:
            assert gate is not None
            gate_target = jt.sqrt((grad_dir_t_target ** 2.0).sum(dim=-1, keepdims=True) + 1e-12)
            gate_target = gate_target / self.gate_target_scale
            gate_target = jt.minimum(gate_target, jt.ones_like(gate_target))
            gate_loss_point = ((gate - gate_target) ** 2.0).squeeze(-1)
            gate_loss = self.reduce_point_loss(gate_loss_point, pc_weight=pc_weight)
            loss = loss + self.gate_loss_weight * gate_loss
        
        return loss

    def denoise_langevin_dynamics(self, pcl_noisy, num_steps: int=4):
        """
        pcl_noisy: (B, N, 3)
        """
        B, N, d = pcl_noisy.shape
        with jt.no_grad():
            pcl_next = pcl_noisy.clone()
            for it in range(num_steps):
                encoder_input, knn_pos = self.build_encoder_input(pcl_next)
                feat = self.encoder(encoder_input, knn_pos=knn_pos)  # (B, N, F)
                decoder_condition = self.build_decoder_condition(pcl_next)
                
                pred_dir = self.decode_direction(
                    pc=pcl_next,
                    feat=feat,
                    decoder_condition=decoder_condition,
                )
                
                pcl_next = pcl_next + (float(self.model_config.get('predict_alpha', 1.0)) / num_steps) * pred_dir
        return pcl_next, None
    
    def training_step(self, batch: Dict) -> Dict:
        patch_size = batch['pc_noisy'].shape[-2]
        pc_noisy = batch['pc_noisy'].reshape(-1, patch_size, 3)
        pc_mix = batch['pc_mix'].reshape(-1, patch_size, 3)
        pc_clean = batch['pc_clean'].reshape(-1, patch_size, 3)
        pc_weight = None
        if self.use_center_weighted_loss:
            pc_weight = batch['pc_weight'].reshape(-1, patch_size)
        if self.train_router_only:
            with jt.no_grad():
                encoder_input, knn_pos = self.build_encoder_input(pc_mix)
                feat = self.encoder(encoder_input, knn_pos=knn_pos)
            router_loss = self.get_router_loss(feat, pc_mix, pc_clean) * self.router_loss_weight
            return {"router_loss": router_loss}
        loss = self.get_supervised_loss(
            pc_noisy=pc_noisy,
            pc_mix=pc_mix,
            pc_clean=pc_clean,
            pc_weight=pc_weight,
        )
        return {"loss": loss}
    
    def execute(self, **kwargs) -> Dict: # type: ignore
        return self.training_step(**kwargs)
    
    @jt.no_grad()
    def predict_step(self, batch: Dict) -> List[Dict]:
        pc_noisy_batch = batch['pc_noisy']
        assert pc_noisy_batch.ndim == 3
        
        res = []
        for i, pc_noisy in enumerate(pc_noisy_batch):
            if getattr(self, 'ddpm_residual', False):
                pc_next = ddpm_residual_denoise(
                    self, pc_noisy, patch_size=self.predict_patch_size,
                    seed_k=self.predict_seed_k, seed_k_alpha=self.predict_seed_k_alpha,
                    fusion_mode=self.predict_fusion_mode, fusion_topk=self.predict_fusion_topk,
                    fusion_alpha=self.predict_fusion_alpha,
                )
                res.append({"pc_denoised": pc_next.detach().numpy()}); continue
            if getattr(self, 'noise_cond', False):
                pc_next = diffusion_denoise(
                    self, pc_noisy, patch_size=self.predict_patch_size,
                    seed_k=self.predict_seed_k, fusion_alpha=self.predict_fusion_alpha,
                )
                res.append({"pc_denoised": pc_next.detach().numpy()}); continue
            if self.expansion_ratio > 1:
                pc_next = expansion_denoise(
                    self, pc_noisy,
                    patch_size=self.predict_patch_size, seed_k=self.predict_seed_k,
                    fusion_alpha=self.predict_fusion_alpha,
                    select_n=self.predict_expansion_select_n,
                )
                res.append({"pc_denoised": pc_next.detach().numpy()}); continue
            if self.model_config.get('predict_query_mode', False):
                from tools.query_denoise import denoise_with_uniform_queries
                pc_next = denoise_with_uniform_queries(
                    self,
                    pc_noisy,
                    patch_based_denoise,
                    gen=self.model_config.get('predict_query_gen', 3),
                    gen_radius=self.model_config.get('predict_query_radius', 1.6),
                    query_seed=self.model_config.get('predict_query_seed', 0),
                    num_steps=self.predict_num_steps,
                    patch_size=self.model_config.get(
                        'predict_query_patch_size',
                        2 * self.predict_patch_size,
                    ),
                    seed_k=self.predict_seed_k,
                    seed_k_alpha=self.predict_seed_k_alpha,
                    fusion_mode=self.predict_fusion_mode,
                    fusion_topk=self.predict_fusion_topk,
                    fusion_alpha=self.predict_fusion_alpha,
                )
                if pc_next is None:
                    pc_next = pc_noisy
                res.append({"pc_denoised": pc_next.detach().numpy()}); continue
            if self.use_patch_router:
                if self.router_mode == 'outer_steps':
                    pc_next = pc_noisy
                    for it in range(self.predict_num_steps):
                        if it < self.router_min_steps:
                            pc_next = patch_based_denoise(
                                model=self,
                                pcl_noisy=pc_next,
                                patch_size=self.predict_patch_size,
                                seed_k=self.predict_seed_k,
                                seed_k_alpha=self.predict_seed_k_alpha,
                                fusion_mode=self.predict_fusion_mode,
                                fusion_topk=self.predict_fusion_topk,
                                fusion_alpha=self.predict_fusion_alpha,
                            )
                        else:
                            pc_next = router_filtered_patch_based_denoise(
                                model=self,
                                pcl_noisy=pc_next,
                                patch_size=self.predict_patch_size,
                                seed_k=self.predict_seed_k,
                                seed_k_alpha=self.predict_seed_k_alpha,
                                fusion_mode=self.predict_fusion_mode,
                                fusion_topk=self.predict_fusion_topk,
                                fusion_alpha=self.predict_fusion_alpha,
                                patch_step=self.router_predict_patch_step,
                            )
                else:
                    pc_next = routed_patch_based_denoise(
                        model=self,
                        pcl_noisy=pc_noisy,
                        patch_size=self.predict_patch_size,
                        seed_k=self.predict_seed_k,
                        seed_k_alpha=self.predict_seed_k_alpha,
                        fusion_mode=self.predict_fusion_mode,
                        fusion_topk=self.predict_fusion_topk,
                        fusion_alpha=self.predict_fusion_alpha,
                        patch_step=self.router_predict_patch_step,
                    )
            else:
                pc_next = pc_noisy
                for it in range(self.predict_num_steps):
                    pc_next = patch_based_denoise(
                        model=self,
                        pcl_noisy=pc_next,
                        patch_size=self.predict_patch_size,
                        seed_k=self.predict_seed_k,
                        seed_k_alpha=self.predict_seed_k_alpha,
                        fusion_mode=self.predict_fusion_mode,
                        fusion_topk=self.predict_fusion_topk,
                        fusion_alpha=self.predict_fusion_alpha,
                    )
            pc_denoised = pc_next.detach().numpy()
            res.append({"pc_denoised": pc_denoised})
        return res
    
    def process_fn(self, batch: List[Asset]) -> List[Dict]:
        res = []
        for b in batch:
            if not self.is_predict():
                assert b.meta is not None
                res.append({
                    "pc_noisy": b.meta['pc_noisy'], # (num_patches, patch_size, 3)
                    "pc_clean": b.meta['pc_clean'],
                    "pc_mix": b.meta['pc_mix'],
                    "pc_weight": b.meta['pc_weight'],
                })
            else:
                d = {
                    "pc_noisy": b.sampled_vertices_noisy, # (N, 3)
                }
                if b.sampled_vertices is not None:
                    d["pc_clean"] = b.sampled_vertices
                res.append(d)
        return res

def farthest_point_sampling(pcls, num_pnts):
    """
    pcls: (B, N, 3)
    return:
        sampled: (B, num_pnts, 3)
        indices: (B, num_pnts)
    """
    B, N, _ = pcls.shape
    sampled = []
    indices = []
    for b in range(B):
        pts = pcls[b]  # (N, 3)
        selected = []
        dist = jt.ones((N,)) * 1e10
        farthest = 0
        for i in range(num_pnts):
            selected.append(farthest)
            centroid = pts[farthest]  # (3,)
            d = ((pts - centroid) ** 2).sum(dim=1)
            dist = jt.minimum(dist, d)
            farthest, _ = jt.argmax(dist, dim=-1)
            farthest = farthest.item()
        idx = jt.array(selected).int32()
        sampled.append(pts[idx][None, ...])
        indices.append(idx[None, ...])
    sampled = jt.concat(sampled, dim=0)
    indices = jt.concat(indices, dim=0)
    return sampled, indices

def knn_points(x, y, k):
    """
    x: (B, P, 3)
    y: (B, N, 3)
    return:
        dist: (B, P, k)
        idx:  (B, P, k)
        nn:   (B, P, k, 3)
    """
    dist = ((x.unsqueeze(2) - y.unsqueeze(1)) ** 2).sum(-1)
    dist_k, idx = jt.topk(dist, k=k, dim=-1, largest=False)
    B = x.shape[0]
    nn = []
    for b in range(B):
        nn.append(y[b][idx[b]])
    nn = jt.stack(nn, dim=0)
    return dist_k, idx, nn

def _grid_select_n(C, N, seed=0):
    """numpy: pick the most-uniform N of pool C via jittered-grid first-per-cell, bisect spacing."""
    import numpy as _np
    from scipy.spatial import cKDTree as _KD
    C = _np.asarray(C, dtype=_np.float64)
    if len(C) <= N:
        return C
    rng = _np.random.default_rng(seed)
    d1, _ = _KD(C).query(C, k=2)
    h = float(_np.median(d1[:, 1])) or 1.0
    order = rng.permutation(len(C))
    def sel(r):
        k = _np.floor(C / r).astype(_np.int64); k -= k.min(0); dims = k.max(0) + 1
        cell = (k[:, 0] * dims[1] + k[:, 1]) * dims[2] + k[:, 2]
        _, first = _np.unique(cell[order], return_index=True)
        return order[first]
    lo, hi, best = 0.3 * h, 3.0 * h, None
    for _ in range(8):
        mid = 0.5 * (lo + hi); idx = sel(mid)
        if len(idx) >= N: best, lo = idx, mid
        else: hi = mid
    idx = best if best is not None else sel(lo)
    if len(idx) > N:
        idx = idx[rng.permutation(len(idx))[:N]]
    elif len(idx) < N:
        m = _np.ones(len(C), bool); m[idx] = False; rej = _np.where(m)[0]
        dd, _ = _KD(C[idx]).query(C[rej]); idx = _np.concatenate([idx, rej[_np.argsort(-dd)[:N - len(idx)]]])
    return C[idx]


def expansion_denoise(model, pcl_noisy, patch_size=1000, seed_k=10, fusion_alpha=5.0, select_n=True):
    """axis-4: each input point -> r candidate positions (decoupled from input), then
    select the most-uniform N globally. Breaks the input-anchoring coverage cap."""
    assert len(pcl_noisy.shape) == 2
    N, d = pcl_noisy.shape
    r = int(getattr(model, 'expansion_ratio', 1))
    P = pcl_noisy.unsqueeze(0)
    num_patches = int(seed_k * N / patch_size)
    seed_pnts, seed_idx = farthest_point_sampling(P, num_patches)
    patch_dists, point_idxs, patches = knn_points(seed_pnts, P, patch_size)
    patches = patches[0]; patch_dists = patch_dists[0]; point_idxs = point_idxs[0]
    seed_exp = seed_pnts.squeeze().unsqueeze(1).broadcast(patches.shape)
    patches_c = patches - seed_exp
    patch_dn = patch_dists / (patch_dists[:, -1:].broadcast(patch_dists.shape) + 1e-8)
    cands = []
    i = 0; step = max(1, int(ceil(N / patch_size)))
    while i < num_patches:
        cur = patches_c[i:i + step]
        enc_in, knn_pos = model.build_encoder_input(cur)
        feat = model.encoder(enc_in, knn_pos=knn_pos)
        cond = model.build_decoder_condition(cur)
        disps = model.decode_expansion(cur, feat, cond)          # (c,M,r,3)
        cands.append(cur.unsqueeze(2) + disps)
        i += step
    cand = jt.concat(cands, dim=0) + seed_exp.unsqueeze(2)        # (num_patches,M,r,3)
    all_dists = jt.ones((num_patches, N)) * 1e10
    for pp in range(num_patches):
        all_dists[pp][point_idxs[pp]] = patch_dn[pp]
    weights = jt.exp(-fusion_alpha * all_dists)
    best_idx, _ = jt.argmax(weights, dim=0)
    pool = []
    for pidx in range(N):
        pp = best_idx[pidx].item()
        mask = (point_idxs[pp] == pidx)
        c = cand[pp][mask]
        pool.append(c[0] if c.shape[0] > 0 else pcl_noisy[pidx:pidx + 1].broadcast((r, 3)))
    pool = jt.concat(pool, dim=0).numpy()                        # (N*r, 3)
    import numpy as _np
    if not select_n:
        return jt.array(pool.astype(_np.float32))
    return jt.array(_grid_select_n(pool, N).astype(_np.float32))


def ddpm_residual_denoise(
    model: VelocityModule,
    pcl_noisy,
    patch_size=1000,
    seed_k=10,
    seed_k_alpha=1,
    fusion_mode='hard',
    fusion_topk=2,
    fusion_alpha=5.0,
) -> jt.Var:
    """Stochastic ancestral residual DDPM over local patches.
    The condition feature is computed once on the original noisy patch and kept fixed.
    """
    assert len(pcl_noisy.shape) == 2

    N, d = pcl_noisy.shape
    num_patches = int(seed_k * N / patch_size)
    pcl_noisy_orig = pcl_noisy
    pcl_noisy = pcl_noisy.unsqueeze(0)

    seed_pnts, seed_idx = farthest_point_sampling(pcl_noisy, num_patches)
    patch_dists, point_idxs, patches = knn_points(seed_pnts, pcl_noisy, patch_size)

    patches = patches[0]
    patch_dists = patch_dists[0]
    point_idxs = point_idxs[0]

    seed_expand = seed_pnts.squeeze().unsqueeze(1).broadcast(patches.shape)
    patches = patches - seed_expand
    patch_dists = patch_dists / (patch_dists[:, -1:].broadcast(patch_dists.shape) + 1e-8)

    patches_denoised = []
    i = 0
    patch_step = int(ceil(N / (seed_k_alpha * patch_size)))
    assert patch_step > 0
    stoch_frac = float(model.model_config.get('stoch_stop_frac', 0.6))
    if stoch_frac < 0.0 or stoch_frac > 1.0:
        raise ValueError("stoch_stop_frac must be in [0, 1]")
    stop_t = (1.0 - stoch_frac) * float(model.ddpm_timesteps)
    while i < num_patches:
        curr = patches[i:i + patch_step]
        try:
            encoder_input, knn_pos = model.build_encoder_input(curr)
            feat = model.encoder(encoder_input, knn_pos=knn_pos)
            rt = jt.randn(curr.shape)
            B = curr.shape[0]
            for t in range(model.ddpm_timesteps - 1, -1, -1):
                t_norm = jt.array(np.full((B, 1), t / float(model.ddpm_timesteps), dtype='float32'))
                eps = model.decode_ddpm_eps(feat, rt, t_norm)
                a = float(model.ddpm_alphas[t])
                ab = float(model.ddpm_abar[t])
                b = float(model.ddpm_betas[t])
                mean = (rt - (b / np.sqrt(1.0 - ab)) * eps) / np.sqrt(a)
                if t > 0 and t >= stop_t:
                    rt = mean + np.sqrt(b) * jt.randn(rt.shape)
                else:
                    rt = mean
            out = curr + rt * model.ddpm_rscale
        except Exception as e:
            print("DDPM residual denoise error:", e)
            return None
        patches_denoised.append(out)
        try:
            jt.sync_all()
            jt.gc()
        except Exception:
            pass
        i += patch_step

    patches_denoised = jt.concat(patches_denoised, dim=0)
    patches_denoised = patches_denoised + seed_expand

    all_dists = jt.ones((num_patches, N)) * 1e10
    for i in range(num_patches):
        all_dists[i][point_idxs[i]] = patch_dists[i]

    weights = jt.exp(-fusion_alpha * all_dists)
    pcl_out = []

    if fusion_mode == 'hard':
        best_weights_idx, _ = jt.argmax(weights, dim=0)
        for pidx in range(N):
            patch_id = best_weights_idx[pidx].item()
            mask = (point_idxs[patch_id] == pidx)
            point_out = patches_denoised[patch_id][mask]
            if point_out.shape[0] == 0:
                point_out = pcl_noisy_orig[pidx:pidx + 1]
            else:
                point_out = point_out[:1]
            pcl_out.append(point_out)
    elif fusion_mode == 'topk':
        topk = min(fusion_topk, num_patches)
        top_weights, top_patch_ids = jt.topk(weights, k=topk, dim=0, largest=True)
        for pidx in range(N):
            acc = None
            weight_sum = None
            for rank in range(topk):
                patch_id = top_patch_ids[rank, pidx].item()
                weight = top_weights[rank, pidx]
                if weight.item() <= 0:
                    continue
                mask = (point_idxs[patch_id] == pidx)
                point_out = patches_denoised[patch_id][mask]
                if point_out.shape[0] == 0:
                    continue
                point_out = point_out[:1]
                weighted_point = point_out * weight
                if acc is None:
                    acc = weighted_point
                    weight_sum = weight
                else:
                    acc = acc + weighted_point
                    weight_sum = weight_sum + weight
            if acc is None or weight_sum is None:
                pcl_out.append(pcl_noisy_orig[pidx:pidx + 1])
            else:
                pcl_out.append(acc / (weight_sum + 1e-8))
    else:
        raise ValueError(f"unsupported fusion_mode: {fusion_mode}")
    return jt.concat(pcl_out, dim=0)


def diffusion_denoise(model, pcl_noisy, patch_size=1000, seed_k=10, fusion_alpha=5.0):
    """noise-conditioned diffusion: anneal sigma high->low, denoise conditioned on sigma each step."""
    import numpy as _np
    sig_hi = float(model.model_config.get('diff_sigma_high', 0.03))
    sig_lo = float(model.model_config.get('diff_sigma_low', 0.004))
    K = int(model.model_config.get('diff_steps', 6))
    sigmas = _np.geomspace(sig_hi, sig_lo, K)
    pcl = pcl_noisy
    _noise_scale = float(model.model_config.get('diff_noise_scale', 0.0))
    for _i, sg in enumerate(sigmas):
        if getattr(model, 'sigma_embed_dim', 0) > 0:
            model._cur_sigma = jt.array(_np.full((1, 1, 1), float(sg), dtype='float32'))
        else:
            model._cur_sigma = jt.array(_np.full((1, 1, 1), float(sg) / 0.02, dtype='float32'))
        out = patch_based_denoise(model, pcl, patch_size=patch_size, seed_k=seed_k,
                                  fusion_mode='hard', fusion_alpha=fusion_alpha)
        if out is None:
            model._cur_sigma = None
            return None
        if _noise_scale > 0.0 and _i < len(sigmas) - 1:
            out = out + (_noise_scale * float(sigmas[_i + 1])) * jt.randn(out.shape)
        pcl = out
    model._cur_sigma = None
    return pcl


def routed_patch_based_denoise(
    model: VelocityModule,
    pcl_noisy,
    patch_size=1000,
    seed_k=6,
    seed_k_alpha=1,
    fusion_mode='hard',
    fusion_topk=2,
    fusion_alpha=5.0,
    patch_step=0,
) -> jt.Var:
    assert len(pcl_noisy.shape) == 2

    N, d = pcl_noisy.shape
    num_patches = int(seed_k * N / patch_size)
    pcl_noisy_orig = pcl_noisy
    pcl_noisy = pcl_noisy.unsqueeze(0)

    seed_pnts, seed_idx = farthest_point_sampling(pcl_noisy, num_patches)
    patch_dists, point_idxs, patches = knn_points(seed_pnts, pcl_noisy, patch_size)

    patches = patches[0]
    patch_dists = patch_dists[0]
    point_idxs = point_idxs[0]

    seed_expand = seed_pnts.squeeze().unsqueeze(1).broadcast(patches.shape)
    patches = patches - seed_expand
    patch_dists = patch_dists / (patch_dists[:, -1:].broadcast(patch_dists.shape) + 1e-8)

    patches_denoised = []
    i = 0
    if patch_step <= 0:
        patch_step = int(ceil(N / (seed_k_alpha * patch_size)))
    assert patch_step > 0
    while i < num_patches:
        curr = patches[i:i + patch_step].clone()
        try:
            active = np.ones((curr.shape[0],), dtype=np.bool_)
            for step_idx in range(model.router_max_steps):
                encoder_input, knn_pos = model.build_encoder_input(curr)
                feat = model.encoder(encoder_input, knn_pos=knn_pos)
                score = model.predict_router_score(feat).reshape(-1).detach().numpy()
                should_update = active & (
                    (step_idx < model.router_min_steps)
                    | (score >= model.router_stop_threshold)
                )
                if not should_update.any():
                    break

                decoder_condition = model.build_decoder_condition(curr)
                pred_dir = model.decode_direction(
                    pc=curr,
                    feat=feat,
                    decoder_condition=decoder_condition,
                )
                alpha = float(model.model_config.get('predict_alpha', 1.0)) / float(model.router_max_steps)
                update_mask = jt.array(should_update.astype(np.float32)).reshape(-1, 1, 1)
                curr = curr + alpha * pred_dir * update_mask.broadcast(curr.shape)
                active = should_update
        except Exception as e:
            print("Routed denoise error:", e)
            return None
        patches_denoised.append(curr)
        try:
            jt.sync_all()
            jt.gc()
        except Exception:
            pass
        i += patch_step

    patches_denoised = jt.concat(patches_denoised, dim=0)
    patches_denoised = patches_denoised + seed_expand

    all_dists = jt.ones((num_patches, N)) * 1e10
    for i in range(num_patches):
        all_dists[i][point_idxs[i]] = patch_dists[i]

    weights = jt.exp(-fusion_alpha * all_dists)
    pcl_out = []

    if fusion_mode == 'hard':
        best_weights_idx, _ = jt.argmax(weights, dim=0)
        for pidx in range(N):
            patch_id = best_weights_idx[pidx].item()
            mask = (point_idxs[patch_id] == pidx)
            point_out = patches_denoised[patch_id][mask]
            if point_out.shape[0] == 0:
                point_out = pcl_noisy_orig[pidx:pidx + 1]
            else:
                point_out = point_out[:1]
            pcl_out.append(point_out)
    elif fusion_mode == 'topk':
        topk = min(fusion_topk, num_patches)
        top_weights, top_patch_ids = jt.topk(weights, k=topk, dim=0, largest=True)
        for pidx in range(N):
            acc = None
            weight_sum = None
            for rank in range(topk):
                patch_id = top_patch_ids[rank, pidx].item()
                weight = top_weights[rank, pidx]
                if weight.item() <= 0:
                    continue
                mask = (point_idxs[patch_id] == pidx)
                point_out = patches_denoised[patch_id][mask]
                if point_out.shape[0] == 0:
                    continue
                point_out = point_out[:1]
                weighted_point = point_out * weight
                if acc is None:
                    acc = weighted_point
                    weight_sum = weight
                else:
                    acc = acc + weighted_point
                    weight_sum = weight_sum + weight
            if acc is None or weight_sum is None:
                pcl_out.append(pcl_noisy_orig[pidx:pidx + 1])
            else:
                pcl_out.append(acc / (weight_sum + 1e-8))
    else:
        raise ValueError(f"unsupported fusion_mode: {fusion_mode}")
    return jt.concat(pcl_out, dim=0)


def router_filtered_patch_based_denoise(
    model: VelocityModule,
    pcl_noisy,
    patch_size=1000,
    seed_k=6,
    seed_k_alpha=1,
    fusion_mode='hard',
    fusion_topk=2,
    fusion_alpha=5.0,
    patch_step=0,
) -> jt.Var:
    """One original patch denoise pass, with router deciding which patches update."""
    assert len(pcl_noisy.shape) == 2

    N, d = pcl_noisy.shape
    num_patches = int(seed_k * N / patch_size)
    pcl_noisy_orig = pcl_noisy
    pcl_noisy = pcl_noisy.unsqueeze(0)

    seed_pnts, seed_idx = farthest_point_sampling(pcl_noisy, num_patches)
    patch_dists, point_idxs, patches = knn_points(seed_pnts, pcl_noisy, patch_size)

    patches = patches[0]
    patch_dists = patch_dists[0]
    point_idxs = point_idxs[0]

    seed_expand = seed_pnts.squeeze().unsqueeze(1).broadcast(patches.shape)
    patches = patches - seed_expand
    patch_dists = patch_dists / (patch_dists[:, -1:].broadcast(patch_dists.shape) + 1e-8)

    patches_denoised = []

    i = 0
    if patch_step <= 0:
        patch_step = int(ceil(N / (seed_k_alpha * patch_size)))
    assert patch_step > 0
    while i < num_patches:
        curr = patches[i:i + patch_step]
        try:
            encoder_input, knn_pos = model.build_encoder_input(curr)
            feat = model.encoder(encoder_input, knn_pos=knn_pos)
            score = model.predict_router_score(feat).reshape(-1).detach().numpy()
            should_update = score >= model.router_stop_threshold

            out = curr.clone()
            if should_update.any():
                update_idx = jt.array(np.where(should_update)[0]).int32()
                out_update, _ = model.denoise_langevin_dynamics(
                    curr[update_idx],
                    num_steps=model.predict_inner_steps,
                )
                out[update_idx] = out_update
        except Exception as e:
            print("Router filtered denoise error:", e)
            return None
        patches_denoised.append(out)
        try:
            jt.sync_all()
            jt.gc()
        except Exception:
            pass
        i += patch_step

    patches_denoised = jt.concat(patches_denoised, dim=0)
    patches_denoised = patches_denoised + seed_expand

    all_dists = jt.ones((num_patches, N)) * 1e10
    for i in range(num_patches):
        all_dists[i][point_idxs[i]] = patch_dists[i]

    weights = jt.exp(-fusion_alpha * all_dists)
    pcl_out = []

    if fusion_mode == 'hard':
        best_weights_idx, _ = jt.argmax(weights, dim=0)
        for pidx in range(N):
            patch_id = best_weights_idx[pidx].item()
            mask = (point_idxs[patch_id] == pidx)
            point_out = patches_denoised[patch_id][mask]
            if point_out.shape[0] == 0:
                point_out = pcl_noisy_orig[pidx:pidx + 1]
            else:
                point_out = point_out[:1]
            pcl_out.append(point_out)
    elif fusion_mode == 'topk':
        topk = min(fusion_topk, num_patches)
        top_weights, top_patch_ids = jt.topk(weights, k=topk, dim=0, largest=True)
        for pidx in range(N):
            acc = None
            weight_sum = None
            for rank in range(topk):
                patch_id = top_patch_ids[rank, pidx].item()
                weight = top_weights[rank, pidx]
                if weight.item() <= 0:
                    continue
                mask = (point_idxs[patch_id] == pidx)
                point_out = patches_denoised[patch_id][mask]
                if point_out.shape[0] == 0:
                    continue
                point_out = point_out[:1]
                weighted_point = point_out * weight
                if acc is None:
                    acc = weighted_point
                    weight_sum = weight
                else:
                    acc = acc + weighted_point
                    weight_sum = weight_sum + weight
            if acc is None or weight_sum is None:
                pcl_out.append(pcl_noisy_orig[pidx:pidx + 1])
            else:
                pcl_out.append(acc / (weight_sum + 1e-8))
    else:
        raise ValueError(f"unsupported fusion_mode: {fusion_mode}")
    return jt.concat(pcl_out, dim=0)


def patch_based_denoise(
    model: VelocityModule,
    pcl_noisy,
    patch_size=1000,
    seed_k=6,
    seed_k_alpha=1,
    fusion_mode='hard',
    fusion_topk=2,
    fusion_alpha=5.0,
) -> jt.Var:
    """
    pcl_noisy: (N, 3)
    """
    assert len(pcl_noisy.shape) == 2
    
    N, d = pcl_noisy.shape
    num_patches = int(seed_k * N / patch_size)
    pcl_noisy_orig = pcl_noisy
    pcl_noisy = pcl_noisy.unsqueeze(0)  # (1, N, 3)
    
    seed_pnts, seed_idx = farthest_point_sampling(pcl_noisy, num_patches)
    patch_dists, point_idxs, patches = knn_points(seed_pnts, pcl_noisy, patch_size)
    
    patches = patches[0]              # (P, M, 3)
    patch_dists = patch_dists[0]      # (P, M)
    point_idxs = point_idxs[0]        # (P, M)
    
    seed_expand = seed_pnts.squeeze().unsqueeze(1).broadcast(patches.shape)
    patches = patches - seed_expand
    
    patch_dists = patch_dists / (patch_dists[:, -1:].broadcast(patch_dists.shape) + 1e-8)
    
    patches_denoised = []
    
    i = 0
    patch_step = int(ceil(N / (seed_k_alpha * patch_size)))
    assert patch_step > 0
    while i < num_patches:
        curr = patches[i:i+patch_step]
        try:
            out, _ = model.denoise_langevin_dynamics(curr, num_steps=model.predict_inner_steps)
        except Exception as e:
            print("Denoise error:", e)
            return None
        patches_denoised.append(out)
        i += patch_step
    
    patches_denoised = jt.concat(patches_denoised, dim=0)
    patches_denoised = patches_denoised + seed_expand
    
    all_dists = jt.ones((num_patches, N)) * 1e10
    for i in range(num_patches):
        all_dists[i][point_idxs[i]] = patch_dists[i]
    
    weights = jt.exp(-fusion_alpha * all_dists)
    pcl_out = []

    if fusion_mode == 'hard':
        best_weights_idx, _ = jt.argmax(weights, dim=0)
        for pidx in range(N):
            patch_id = best_weights_idx[pidx].item()
            mask = (point_idxs[patch_id] == pidx)
            point_out = patches_denoised[patch_id][mask]
            if point_out.shape[0] == 0:
                point_out = pcl_noisy_orig[pidx:pidx+1]
            else:
                point_out = point_out[:1]
            pcl_out.append(point_out)
    elif fusion_mode == 'topk':
        topk = min(fusion_topk, num_patches)
        top_weights, top_patch_ids = jt.topk(weights, k=topk, dim=0, largest=True)
        for pidx in range(N):
            acc = None
            weight_sum = None
            for rank in range(topk):
                patch_id = top_patch_ids[rank, pidx].item()
                weight = top_weights[rank, pidx]
                if weight.item() <= 0:
                    continue
                mask = (point_idxs[patch_id] == pidx)
                point_out = patches_denoised[patch_id][mask]
                if point_out.shape[0] == 0:
                    continue
                point_out = point_out[:1]
                weighted_point = point_out * weight
                if acc is None:
                    acc = weighted_point
                    weight_sum = weight
                else:
                    acc = acc + weighted_point
                    weight_sum = weight_sum + weight
            if acc is None or weight_sum is None:
                pcl_out.append(pcl_noisy_orig[pidx:pidx+1])
            else:
                pcl_out.append(acc / (weight_sum + 1e-8))
    else:
        raise ValueError(f"unsupported fusion_mode: {fusion_mode}")
    pcl_out = jt.concat(pcl_out, dim=0)
    return pcl_out
