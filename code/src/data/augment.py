from abc import ABC, abstractmethod
from copy import deepcopy
from dataclasses import dataclass
from scipy.spatial import cKDTree
from typing import Dict, List, Optional, Tuple, Union

import numpy as np

from .asset import Asset
from .spec import ConfigSpec
from .utils import random_euler_rotation, sample_vertex_groups

@dataclass(frozen=True)
class Augment(ConfigSpec):
    
    @classmethod
    @abstractmethod
    def parse(cls, **kwags) -> 'Augment':
        pass
    
    @abstractmethod
    def apply(self, asset: Asset, **kwargs):
        pass

@dataclass(frozen=True)
class AugmentSample(Augment):
    
    num_samples: int # total number of vertices on the face to be sampled
    
    num_vertex_samples: int=0 # number of vertices to be chosen
    
    @classmethod
    def parse(cls, **kwargs) -> 'AugmentSample':
        cls.check_keys(kwargs)
        return AugmentSample(**kwargs)
    
    def apply(self, asset: Asset, **kwargs):
        assert asset.vertices is not None
        assert asset.faces is not None
        sampled_vertices, sampled_normals, sampled_vertex_groups, hidden_states = sample_vertex_groups(
            vertices=asset.vertices,
            faces=asset.faces,
            num_samples=self.num_samples,
            num_vertex_samples=self.num_vertex_samples,
        )
        asset.sampled_vertices = sampled_vertices

@dataclass(frozen=True)
class AugmentSubsample(Augment):
    """
    Replacement for `AugmentSample` when training from a precomputed cache
    (tools/precompute_cache.py). The cached `sampled_vertices` is a large
    normalized IID surface cloud (e.g. 50000 pts); here we draw `num_samples`
    of them (without replacement) so every epoch sees a different subset
    (cheap augmentation), then renormalize to unit sphere to exactly match
    the original sample->normalize semantics.

    A uniform random subset of an IID area-weighted sample is itself an IID
    area-weighted sample of the same distribution, so this is distributionally
    identical to the on-the-fly `AugmentSample`, just ~50x cheaper.
    """

    num_samples: int

    renormalize: bool = True

    @classmethod
    def parse(cls, **kwargs) -> 'AugmentSubsample':
        cls.check_keys(kwargs)
        return AugmentSubsample(**kwargs)

    def apply(self, asset: Asset, **kwargs):
        pc = asset.sampled_vertices
        assert pc is not None, "AugmentSubsample needs cached sampled_vertices (use loader: npy_cloud)"
        n = pc.shape[0]
        m = self.num_samples
        if m < n:
            idx = np.random.permutation(n)[:m]
            pc = pc[idx]
        elif m > n:
            # cache smaller than requested: keep all, top up with replacement
            extra = np.random.randint(0, n, size=m - n)
            pc = np.concatenate([pc, pc[extra]], axis=0)
        # m == n: use the whole cached cloud as-is

        if self.renormalize:
            p_max = pc.max(axis=0)
            p_min = pc.min(axis=0)
            pc = pc - (p_max + p_min) / 2
            scale = np.sqrt((pc ** 2).sum(axis=1).max())
            pc = pc / scale
        asset.sampled_vertices = np.ascontiguousarray(pc, dtype=np.float64)

@dataclass(frozen=True)
class AugmentNormalizePC(Augment):
    
    @classmethod
    def parse(cls, **kwargs) -> 'AugmentNormalizePC':
        cls.check_keys(kwargs)
        return AugmentNormalizePC(**kwargs)
    
    def apply(self, asset: Asset, **kwargs):
        pc = asset.sampled_vertices
        assert pc is not None, "sampled_vertices is None, cannot apply AugmentNormalizePC"
        p_max = pc.max(axis=0)
        p_min = pc.min(axis=0)
        center = (p_max + p_min) / 2
        pc = pc - center
        scale = np.sqrt((pc**2).sum(axis=1).max()).max()
        asset.sampled_vertices = pc / scale

@dataclass(frozen=True)
class AugmentAddNoise(Augment):
    
    noise_std_min: float
    
    noise_std_max: float
    
    @classmethod
    def parse(cls, **kwargs) -> 'AugmentAddNoise':
        cls.check_keys(kwargs)
        return AugmentAddNoise(**kwargs)
    
    def apply(self, asset: Asset, **kwargs):
        pc = asset.sampled_vertices
        assert pc is not None, "sampled_vertices is None, cannot apply AugmentAddNoise"
        noise_std = np.random.uniform(self.noise_std_min, self.noise_std_max)
        noise = np.random.laplace(0, noise_std, size=pc.shape)
        asset.sampled_vertices_noisy = pc + noise

@dataclass(frozen=True)
class AugmentAddNoiseOutlier(Augment):
    
    noise_std_min: float
    
    noise_std_max: float
    
    outlier_ratio: float = 0.01
    
    outlier_scale: float = 3.0
    
    @classmethod
    def parse(cls, **kwargs) -> 'AugmentAddNoiseOutlier':
        cls.check_keys(kwargs)
        if kwargs['noise_std_min'] < 0 or kwargs['noise_std_max'] < kwargs['noise_std_min']:
            raise ValueError("noise std range must satisfy 0 <= min <= max")
        outlier_ratio = kwargs.get('outlier_ratio', 0.01)
        outlier_scale = kwargs.get('outlier_scale', 3.0)
        if outlier_ratio < 0 or outlier_ratio > 1:
            raise ValueError("outlier_ratio must be in [0, 1]")
        if outlier_scale < 0:
            raise ValueError("outlier_scale must be non-negative")
        return AugmentAddNoiseOutlier(**kwargs)
    
    def apply(self, asset: Asset, **kwargs):
        pc = asset.sampled_vertices
        assert pc is not None, "sampled_vertices is None, cannot apply AugmentAddNoiseOutlier"
        noise_std = np.random.uniform(self.noise_std_min, self.noise_std_max)
        noise = np.random.laplace(0, noise_std, size=pc.shape)
        
        if self.outlier_ratio > 0 and self.outlier_scale > 0:
            outlier_mask = np.random.rand(pc.shape[0]) < self.outlier_ratio
            if outlier_mask.any():
                outlier_noise = np.random.laplace(
                    0,
                    noise_std * self.outlier_scale,
                    size=(int(outlier_mask.sum()), pc.shape[1]),
                )
                noise[outlier_mask] += outlier_noise
        
        asset.sampled_vertices_noisy = pc + noise

@dataclass(frozen=True)
class AugmentAddNoiseMixture(Augment):
    
    noise_std_mins: Tuple[float, ...]
    
    noise_std_maxs: Tuple[float, ...]
    
    weights: Tuple[float, ...]
    
    @classmethod
    def parse(cls, **kwargs) -> 'AugmentAddNoiseMixture':
        cls.check_keys(kwargs)
        noise_std_mins = tuple(kwargs['noise_std_mins'])
        noise_std_maxs = tuple(kwargs['noise_std_maxs'])
        weights = tuple(kwargs['weights'])
        if not (len(noise_std_mins) == len(noise_std_maxs) == len(weights)):
            raise ValueError("noise_std_mins, noise_std_maxs, and weights must have the same length")
        if len(weights) == 0:
            raise ValueError("noise mixture must contain at least one component")
        if any(w < 0 for w in weights) or sum(weights) <= 0:
            raise ValueError("noise mixture weights must be non-negative and sum to a positive value")
        for lo, hi in zip(noise_std_mins, noise_std_maxs):
            if lo < 0 or hi < lo:
                raise ValueError("each noise std range must satisfy 0 <= min <= max")
        return AugmentAddNoiseMixture(
            noise_std_mins=noise_std_mins,
            noise_std_maxs=noise_std_maxs,
            weights=weights,
        )
    
    def apply(self, asset: Asset, **kwargs):
        pc = asset.sampled_vertices
        assert pc is not None, "sampled_vertices is None, cannot apply AugmentAddNoiseMixture"
        probs = np.asarray(self.weights, dtype=np.float64)
        probs = probs / probs.sum()
        component = np.random.choice(len(probs), p=probs)
        noise_std = np.random.uniform(self.noise_std_mins[component], self.noise_std_maxs[component])
        noise = np.random.laplace(0, noise_std, size=pc.shape)
        asset.sampled_vertices_noisy = pc + noise

@dataclass(frozen=True)
class AugmentLinear(Augment):
    
    scale: Tuple[float, float]=(1.0, 1.0)
    
    rotate_x_range: Tuple[float, float]=(0.0, 0.0)
    
    rotate_y_range: Tuple[float, float]=(0.0, 0.0)
    
    rotate_z_range: Tuple[float, float]=(0.0, 0.0)
    
    scale_p: float=0.0
    
    rotate_p: float=0.0
    
    @classmethod
    def parse(cls, **kwargs) -> 'AugmentLinear':
        cls.check_keys(kwargs)
        return AugmentLinear(**kwargs)
    
    def apply(self, asset: Asset, **kwargs):
        trans_vertex = np.eye(4, dtype=np.float32)
        if np.random.rand() < self.rotate_p:
            r = random_euler_rotation(
                1,
                x_range=self.rotate_x_range,
                y_range=self.rotate_y_range,
                z_range=self.rotate_z_range,
            )[0]
            trans_vertex = r @ trans_vertex
        if np.random.rand() < self.scale_p:
            scale = np.zeros((4, 4), dtype=np.float32)
            scale[0, 0] = np.random.uniform(self.scale[0], self.scale[1])
            scale[1, 1] = np.random.uniform(self.scale[0], self.scale[1])
            scale[2, 2] = np.random.uniform(self.scale[0], self.scale[1])
            scale[3, 3] = 1.0
            trans_vertex = scale @ trans_vertex
        asset.transform(trans_vertex)

@dataclass(frozen=True)
class AugmentPatch(Augment):
    
    patch_size: int
    
    num_patches: int
    
    train_cvm_network: bool
    
    mix_mode: str = "mixed"

    seed_mode: str = "uniform"

    sparse_k: int = 8

    sparse_gamma: float = 1.5
    
    @classmethod
    def parse(cls, **kwargs) -> 'AugmentPatch':
        cls.check_keys(kwargs)
        return AugmentPatch(**kwargs)

    def _sample_uniform_seeds(self, n: int, count: int) -> np.ndarray:
        if count <= 0:
            return np.empty((0,), dtype=np.int64)
        return np.random.permutation(n)[:count]

    def _sample_sparse_biased_seeds(self, pc_noisy: np.ndarray, tree: cKDTree, count: int) -> np.ndarray:
        if count <= 0:
            return np.empty((0,), dtype=np.int64)

        n = pc_noisy.shape[0]
        density_k = min(max(self.sparse_k + 1, 2), n)
        sparse_dist, _ = tree.query(pc_noisy, k=density_k)
        if sparse_dist.ndim == 1:
            density_score = sparse_dist
        else:
            density_score = sparse_dist[:, -1]

        density_score = np.maximum(density_score, 1e-8)
        prob = density_score ** self.sparse_gamma
        prob_sum = prob.sum()
        if not np.isfinite(prob_sum) or prob_sum <= 0:
            return self._sample_uniform_seeds(n, count)

        prob = prob / prob_sum
        replace = count > n
        return np.random.choice(n, size=count, replace=replace, p=prob)

    def _sample_seed_indices(self, pc_noisy: np.ndarray, tree: cKDTree) -> np.ndarray:
        n = pc_noisy.shape[0]
        if self.seed_mode == "uniform":
            return self._sample_uniform_seeds(n, self.num_patches)

        if self.seed_mode == "uniform_plus_sparse":
            uniform_count = int(np.ceil(self.num_patches / 2))
            sparse_count = self.num_patches - uniform_count
            uniform_idx = self._sample_uniform_seeds(n, uniform_count)
            sparse_idx = self._sample_sparse_biased_seeds(pc_noisy, tree, sparse_count)
            return np.concatenate([uniform_idx, sparse_idx], axis=0)

        if self.seed_mode == "sparse":
            return self._sample_sparse_biased_seeds(pc_noisy, tree, self.num_patches)

        raise ValueError(f"unsupported seed_mode: {self.seed_mode}")
    
    def apply(self, asset: Asset, **kwargs):
        pc = asset.sampled_vertices
        pc_noisy = asset.sampled_vertices_noisy
        
        assert pc is not None
        assert pc_noisy is not None
        
        N = pc_noisy.shape[0]
        
        tree = cKDTree(pc_noisy)
        seed_idx = self._sample_seed_indices(pc_noisy, tree)     # (P,)
        seed_points = pc_noisy[seed_idx]                         # (P, 3)
        
        nn_dist, nn_idx = tree.query(seed_points, k=self.patch_size)   # (P, M)

        pat_A = pc_noisy[nn_idx]  # (P, M, 3)
        pat_B = pc[nn_idx]        # (P, M, 3)

        l1, l2 = 1e-8, 1.0
        t = np.random.rand(self.num_patches, self.patch_size, 1)
        t = (l2 - l1) * t + l1
        
        if self.mix_mode == "noise_only":
            pat_t = pat_A
            seed_points_t = pc_noisy[seed_idx][:, None, :]
        elif self.mix_mode == "noise_biased_mix":
            mix_t = np.random.beta(0.5, 4.0, size=(self.num_patches, self.patch_size, 1)).astype(np.float32)
            pat_t = mix_t * pat_B + (1 - mix_t) * pat_A
            seed_points_t = (
                mix_t[:, 0:1, :] * pc[seed_idx][:, None, :] +
                (1 - mix_t[:, 0:1, :]) * pc_noisy[seed_idx][:, None, :]
            )
        elif self.mix_mode == "mixed":
            pat_t = t * pat_B + (1 - t) * pat_A
            seed_points_t = (
                t[:, 0:1, :] * pc[seed_idx][:, None, :] +
                (1 - t[:, 0:1, :]) * pc_noisy[seed_idx][:, None, :]
            )
        else:
            raise ValueError(f"unsupported mix_mode: {self.mix_mode}")
        
        pat_A = pat_A - seed_points_t
        pat_B = pat_B - seed_points_t
        pat_t = pat_t - seed_points_t
        
        if asset.meta is None:
            asset.meta = {}
        asset.meta['pc_noisy'] = pat_A
        asset.meta['pc_clean'] = pat_B
        asset.meta['pc_mix'] = pat_t
        patch_dist = nn_dist / (nn_dist[:, -1:] + 1e-8)
        asset.meta['pc_weight'] = np.exp(-patch_dist).astype(np.float32)

def get_augments(*args) -> List[Augment]:
    MAP = {
        "sample": AugmentSample,
        "subsample": AugmentSubsample,
        "normalize_pc": AugmentNormalizePC,
        "add_noise": AugmentAddNoise,
        "add_noise_outlier": AugmentAddNoiseOutlier,
        "add_noise_mixture": AugmentAddNoiseMixture,
        "linear": AugmentLinear,
        "patch": AugmentPatch,
    }
    MAP: Dict[str, type[Augment]]
    augments = []
    for (i, config) in enumerate(args):
        __target__ = config.get('__target__')
        assert __target__ is not None, f"do not find `__target__` in augment of position {i}"
        c = deepcopy(config)
        del c['__target__']
        augments.append(MAP[__target__].parse(**c))
    return augments
