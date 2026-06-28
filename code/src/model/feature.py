from typing import Optional
from jittor import nn

import jittor as jt

class EdgeConv(nn.Module):
    def __init__(self, in_channels, out_channels, activation: Optional[str]='ReLU'):
        super().__init__()
        
        if activation == 'ReLU':
            self.mlp = nn.Sequential(
                nn.Linear(2 * in_channels, out_channels),
                nn.ReLU(),
                nn.Linear(out_channels, out_channels),
                nn.ReLU()
            )
            self.lin = nn.Sequential(
                nn.Linear(in_channels, out_channels),
                nn.ReLU()
            )
        elif activation is None:
            self.mlp = nn.Sequential(
                nn.Linear(2 * in_channels, out_channels),
                nn.ReLU(),
                nn.Linear(out_channels, out_channels),
            )
            self.lin = nn.Linear(in_channels, out_channels)
        else:
            raise Exception("Please assign valid activation to MLP!")
    
    def execute(self, x, edge_index):
        """
        x: (N, C)
        edge_index: (2, E)
        """
        src = edge_index[0]  # (E,)
        dst = edge_index[1]  # (E,)
        
        # gather
        x_i = x[dst]  # (E, C)
        x_j = x[src]  # (E, C)
        
        # message
        tmp = jt.concat([x_i, x_j - x_i], dim=1)  # (E, 2C)
        msg = self.mlp(tmp)  # (E, out_channels)
        
        N = x.shape[0]
        out = jt.full((N, msg.shape[1]), 0)
        cnt = jt.full((N, msg.shape[1]), 0)
        
        # scatter mean
        out = out.scatter_(0, dst.unsqueeze(1).broadcast(msg.shape), msg, reduce='add')
        cnt = cnt.scatter_(0, dst.unsqueeze(1).broadcast(msg.shape), jt.ones_like(msg), reduce='add')
        out = out / (cnt + 1)
        out_2 = self.lin(x)
        return out + out_2

class DynamicEdgeConv(EdgeConv):
    def __init__(self, in_channels, out_channels, activation: Optional[str]='ReLU'):
        super().__init__(in_channels, out_channels, activation)
    
    def execute(self, x, edge_index):
        return super().execute(x, edge_index)

class FeatureExtraction(nn.Module):
    def __init__(self, k=32, input_dim=0, embedding_dim=512, distance_estimation=False, use_multilevel_feat=False):
        super().__init__()

        self.k = k
        self.input_dim = input_dim
        self.embedding_dim = embedding_dim
        self.distance_estimation = distance_estimation
        self.use_multilevel_feat = use_multilevel_feat
        self.conv1_dim = embedding_dim // 8
        self.conv2_dim = embedding_dim // 4

        self.conv1 = DynamicEdgeConv(self.input_dim, self.conv1_dim)
        self.conv2 = DynamicEdgeConv(self.conv1_dim, self.conv2_dim)
        self.conv3 = DynamicEdgeConv(
            self.conv1_dim + self.conv2_dim,
            embedding_dim,
            activation=None
        )
        if self.use_multilevel_feat:
            self.multilevel_fuse = nn.Sequential(
                nn.Linear(self.conv1_dim + self.conv2_dim + embedding_dim, embedding_dim),
                nn.ReLU()
            )

    # ========= edge_index 构建 =========
    def get_edge_index(self, x, knn_pos=None):
        # x: (B, N, C)
        pos = x if knn_pos is None else knn_pos
        B, N, _ = pos.shape
        knn_idx = get_knn_idx(pos, pos, self.k + 1)  # (B, N, k+1)
        knn_idx = knn_idx[:, :, 1:]
        base = jt.arange(B) * N  # (B,)
        base = base.reshape(B, 1, 1)
        
        knn_idx = knn_idx + base  # (B, N, k)
        
        dst = jt.arange(N)
        dst = dst.reshape(1, N, 1).broadcast((B, N, self.k))
        dst = dst + base
        
        src = knn_idx.reshape(-1)
        dst = dst.reshape(-1)
        
        edge_index = jt.stack([src, dst], dim=0)  # (2, E)
        
        return edge_index
    
    def normalize_patch(self, pcl):
        scale = jt.sqrt((pcl ** 2).sum(-1, keepdims=True))
        scale = scale.max(dim=-2, keepdims=True)
        return pcl / (scale + 1e-8) # type: ignore
    
    def execute(self, x, knn_pos=None):
        # x: (B, N, C)
        B, N, _ = x.shape
        
        if self.distance_estimation:
            x = self.normalize_patch(x)
            if knn_pos is not None:
                knn_pos = self.normalize_patch(knn_pos)
        
        # -------- conv1 --------
        edge_index = self.get_edge_index(x, knn_pos)
        x_flat = x.reshape(B * N, -1)
        
        x1 = self.conv1(x_flat, edge_index)
        x1 = x1.reshape(B, N, -1)
        
        # -------- conv2 --------
        edge_index = self.get_edge_index(x1, knn_pos)
        x1_flat = x1.reshape(B * N, -1)
        
        x2 = self.conv2(x1_flat, edge_index)
        x2 = x2.reshape(B, N, -1)
        
        # -------- conv3 --------
        edge_index = self.get_edge_index(x2, knn_pos)
        
        x_combined = jt.concat([x1, x2], dim=-1)
        x_combined_flat = x_combined.reshape(B * N, -1) # type: ignore
        
        x3 = self.conv3(x_combined_flat, edge_index)
        x3 = x3.reshape(B, N, -1)

        if self.use_multilevel_feat:
            x_multi = jt.concat([x1, x2, x3], dim=-1)
            x_multi = x_multi.reshape(B * N, -1)
            x_multi = self.multilevel_fuse(x_multi)
            return x_multi.reshape(B, N, -1)

        return x3

class MultiScaleFeatureExtraction(nn.Module):
    def __init__(
        self,
        knn_list,
        input_dim=3,
        branch_embedding_dim=128,
        embedding_dim=256,
        distance_estimation=False,
        use_multilevel_feat=False,
    ):
        super().__init__()

        self.knn_list = knn_list
        self.input_dim = input_dim
        self.branch_embedding_dim = branch_embedding_dim
        self.embedding_dim = embedding_dim
        self.branches = nn.ModuleList([
            FeatureExtraction(
                k=k,
                input_dim=input_dim,
                embedding_dim=branch_embedding_dim,
                distance_estimation=distance_estimation,
                use_multilevel_feat=use_multilevel_feat,
            )
            for k in knn_list
        ])
        self.fuse = nn.Sequential(
            nn.Linear(branch_embedding_dim * len(knn_list), embedding_dim),
            nn.ReLU(),
            nn.Linear(embedding_dim, embedding_dim),
            nn.ReLU(),
        )

    def execute(self, x, knn_pos=None):
        # Fuse small/mid/large KNN neighborhoods while preserving the decoder interface.
        B, N, _ = x.shape
        feats = [branch(x, knn_pos=knn_pos) for branch in self.branches]
        feat = jt.concat(feats, dim=-1)
        feat = feat.reshape(B * N, -1)
        feat = self.fuse(feat)
        return feat.reshape(B, N, -1)

class Decoder(nn.Module):
    
    def __init__(self, z_dim, dim, out_dim, hidden_size):
        super().__init__()
        self.z_dim = z_dim
        self.dim = dim
        self.out_dim = out_dim
        self.hidden_size = hidden_size
        c_dim = z_dim
        self.lin_1 = nn.Linear(c_dim, c_dim)
        self.bn_1_out = nn.BatchNorm1d(c_dim)
        
        self.lin_2 = nn.Linear(c_dim, hidden_size)
        self.bn_2_out = nn.BatchNorm1d(hidden_size)
        
        self.lin_3 = nn.Linear(hidden_size, out_dim)
        
        self.actvn_out = nn.ReLU()
        self.dropout = nn.Dropout(0.1)
    
    def execute(self, c, B=None, N=None):
        """
        c: (B*N, F)
        """
        net = self.lin_1(c)
        net = self.bn_1_out(net)
        net = self.actvn_out(net)
        net = self.dropout(net)
        
        net = self.lin_2(net)
        net = self.bn_2_out(net)
        net = self.actvn_out(net)
        net = self.dropout(net)
        
        if self.out_dim == 1:
            net = net.reshape(B, N, -1)
            net = jt.max(net, dim=1, keepdims=True)
            net = self.lin_3(net)
            net = jt.sigmoid(net)
        else:
            net = self.lin_3(net)
        return net

class CoordDecoder(nn.Module):
    
    def __init__(self, input_dim, hidden_size, out_dim=3, dropout=0.1):
        super().__init__()
        mid_size = max(hidden_size // 2, out_dim)
        
        self.lin_1 = nn.Linear(input_dim, hidden_size)
        self.bn_1 = nn.BatchNorm1d(hidden_size)
        
        self.lin_2 = nn.Linear(hidden_size, mid_size)
        self.bn_2 = nn.BatchNorm1d(mid_size)
        
        self.lin_3 = nn.Linear(mid_size, out_dim)
        
        self.actvn = nn.ReLU()
        self.dropout = nn.Dropout(dropout)
    
    def execute(self, c):
        """
        c: (B*N, input_dim), usually concat(local_feat, global_feat, point_coord)
        """
        net = self.lin_1(c)
        net = self.bn_1(net)
        net = self.actvn(net)
        net = self.dropout(net)
        
        net = self.lin_2(net)
        net = self.bn_2(net)
        net = self.actvn(net)
        net = self.dropout(net)
        
        return self.lin_3(net)

def get_knn_idx(x, y, k, offset=0):
    """
    x: (B, N, d)
    y: (B, M, d)
    return: (B, N, k)
    """
    K = k + offset
    if x.shape[-1] == 3:
        _, idx = jt.misc.knn(x, y, K)
    else:
        dist = ((x.unsqueeze(2) - y.unsqueeze(1)) ** 2).sum(-1)
        _, idx = jt.topk(dist, k=K, dim=-1, largest=False)
    return idx[:, :, offset:]
