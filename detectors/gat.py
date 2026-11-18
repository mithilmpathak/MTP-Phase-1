"""
Edge-featured GAT in plain PyTorch (no torch_geometric / torch_scatter needed).

A line-by-line port of the official `GATwithEdgeConv` + `MyGAT` (PI/gat_with_attr_conv.py, PI/model.py).
Parameter NAMES are the same as the repo's, so a checkpoint trained with the official code loads here
(and the other way round).

One layer, for a target node j with incoming edges (i -> j), H heads, C channels per head:
    s_ij   = LeakyReLU( a_src . W x_i  +  a_dst . W x_j  +  a_edge . W_e e_ij )      attention score
    alpha  = softmax over all edges that end in j
    m_ij   = alpha_ij * ( W x_i  +  W_e' e_ij )                                       message
    out_j  = sum_i m_ij + bias                                                        (heads concatenated)
A node with NO incoming edge receives no message at all: its output is only the bias, so the detector
has no evidence about it. (In a density-0.2 random graph on 8 nodes about 21% of nodes are like that.)
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def _glorot(t: torch.Tensor):
    stdv = math.sqrt(6.0 / (t.size(-2) + t.size(-1)))
    t.data.uniform_(-stdv, stdv)


def group_softmax(alpha, index, num_nodes):
    """softmax of alpha (E, H) within groups given by index (E,), same as PyG's `softmax`."""
    if alpha.numel() == 0:
        return alpha
    idx = index.unsqueeze(-1).expand_as(alpha)
    mx = alpha.new_full((num_nodes, alpha.size(1)), float("-inf")).scatter_reduce(0, idx, alpha, reduce="amax", include_self=True)
    ex = (alpha - mx[index]).exp()
    den = alpha.new_zeros(num_nodes, alpha.size(1)).index_add_(0, index, ex)
    return ex / (den[index] + 1e-16)


class EdgeGATLayer(nn.Module):
    def __init__(self, in_channels, out_channels, heads, edge_dim, negative_slope=0.2):
        super().__init__()
        self.in_channels, self.out_channels, self.heads, self.negative_slope = in_channels, out_channels, heads, negative_slope
        hc = heads * out_channels
        self.lin = nn.Linear(in_channels, hc, bias=False)
        self.att_src = nn.Parameter(torch.empty(1, heads, out_channels))
        self.att_dst = nn.Parameter(torch.empty(1, heads, out_channels))
        self.lin_edge = nn.Linear(edge_dim, hc, bias=False)        # used for the attention score
        self.lin_edge_attr = nn.Linear(edge_dim, hc, bias=False)   # used inside the message
        self.att_edge = nn.Parameter(torch.empty(1, heads, out_channels))
        self.bias = nn.Parameter(torch.zeros(hc))
        self.reset_parameters()

    def reset_parameters(self):
        for lin in (self.lin, self.lin_edge, self.lin_edge_attr):
            nn.init.xavier_uniform_(lin.weight)
        for p in (self.att_src, self.att_dst, self.att_edge):
            _glorot(p)
        nn.init.zeros_(self.bias)

    def forward(self, x, edge_index, edge_attr):
        H, C, N = self.heads, self.out_channels, x.size(0)
        src, dst = edge_index[0], edge_index[1]
        xl = self.lin(x).view(N, H, C)
        a_src = (xl * self.att_src).sum(-1)                        # (N, H)
        a_dst = (xl * self.att_dst).sum(-1)
        ea = self.lin_edge(edge_attr).view(-1, H, C)
        alpha = a_src[src] + a_dst[dst] + (ea * self.att_edge).sum(-1)
        alpha = group_softmax(F.leaky_relu(alpha, self.negative_slope), dst, N)
        e_proj = self.lin_edge_attr(edge_attr)                     # (E, H*C), also returned like the repo does
        msg = (xl[src] + e_proj.view(-1, H, C)) * alpha.unsqueeze(-1)
        out = xl.new_zeros(N, H, C).index_add_(0, dst, msg).reshape(N, H * C) + self.bias
        return out, e_proj


class MyGAT(nn.Module):
    """Same constructor idea as the repo's MyGAT. `edge_dim` is the embedding size D (an int);
    edge_attr may be (E, T, D) (averaged over the T turns, aggr 'mean') or already (E, D)."""
    def __init__(self, in_channels, hidden_channels, out_channels=1, heads=8, edge_dim=384,
                 num_layers=2, dropout=0.2):
        super().__init__()
        self.num_layers, self.dropout = num_layers, dropout
        head_ch = hidden_channels // heads
        hidden = head_ch * heads
        self.convs = nn.ModuleList([EdgeGATLayer(in_channels, head_ch, heads, edge_dim)])
        for _ in range(num_layers - 1):
            self.convs.append(EdgeGATLayer(hidden, head_ch, heads, hidden))
        self.out = nn.Linear(hidden, out_channels)

    def forward(self, x, edge_index, edge_attr):
        if edge_attr.dim() == 3:
            edge_attr = edge_attr.mean(dim=1)
        for conv in self.convs:
            x, edge_attr = conv(x, edge_index, edge_attr)
            x = F.dropout(F.relu(x), p=self.dropout, training=self.training)
        return self.out(x)
