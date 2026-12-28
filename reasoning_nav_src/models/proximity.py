"""Directed HSPR reasoning. Rows are source classes, columns are destinations."""
import torch
from torch.nn import functional as F


def three_step_matrix(relation, gamma=0.9):
    """Best simple path i -> a -> b -> j for every pair of room types (Eq. 10)."""
    n = len(relation)
    i, a, b, j = [torch.arange(n, device=relation.device).view(
        *[n if axis == k else 1 for axis in range(4)]) for k in range(4)]
    first = relation[:, :, None, None]
    middle = relation[None, :, :, None]
    last = relation[None, None, :, :]
    valid = ((i != a) & (i != b) & (i != j) & (a != b) & (a != j) & (b != j)
             & (first > 0) & (middle > 0) & (last > 0))
    score = .6 * first + .3 * gamma * middle + .1 * gamma ** 2 * last
    return score.masked_fill(~valid, 0).amax(dim=(1, 2))


def proximity_scores(views, target, relation, paths, valid):
    """Marginalize over predicted classes, ignoring invalid actions before gating."""
    def expected(matrix):
        toward_goal = F.linear(target, matrix)
        return (views * toward_goal[:, None]).sum(-1).masked_fill(~valid, 0)

    direct = expected(relation)
    indirect = expected(paths)
    confident = (direct >= .8).any(dim=1, keepdim=True)
    return torch.where(confident, direct, torch.maximum(direct, indirect))


def residual_fusion(global_scores, local_scores, beta, global_ids, local_ids, valid):
    """Mix complete action scores once. Non-local actions keep the global score."""
    # STOP has ID None in both lists. Padded positions have no ID.
    indices = []
    for nodes, candidates in zip(global_ids, local_ids):
        by_id = {vp: j for j, vp in enumerate(candidates)}
        indices.append([by_id.get(vp, -1) for vp in nodes] + [-1] * (global_scores.size(1) - len(nodes)))
    indices = torch.tensor(indices, device=global_scores.device)
    aligned = local_scores.gather(1, indices.clamp_min(0))
    local = torch.where(indices >= 0, aligned, global_scores)
    # Apply the final mask after mixing, so saturated gates never multiply -inf by zero.
    fused = beta * global_scores + (1 - beta) * local
    return fused.masked_fill(~valid, -float('inf'))


def policy_scores(outputs, inputs, fusion):
    if fusion == 'local':
        return outputs['fused_local_logits'], inputs['vp_cand_vpids']
    if fusion == 'global':
        return outputs['fused_global_logits'], inputs['gmap_vpids']
    return outputs['all_fused_logits'], inputs['gmap_vpids']


def room_supervision(labels, observations, ended, inputs, outputs):
    """Training loss only. The labels never enter the policy forward pass."""
    device = outputs['target_rooms'].device
    active = [i for i, done in enumerate(ended) if not done]
    rooms = [labels[ob['scan']] for ob in observations]
    targets = [rooms[i][observations[i]['gt_path'][-1]] for i in active]
    loss = F.cross_entropy(outputs['target_rooms'][active], torch.tensor(targets, device=device), reduction='sum')
    for key, ids in [('local_rooms', 'vp_cand_vpids'), ('global_rooms', 'gmap_vpids')]:
        for i in active:
            types = [rooms[i][vp] for vp in inputs[ids][i][1:]]
            if types:
                loss = loss + F.cross_entropy(outputs[key][i, :len(types)], torch.tensor(types, device=device))
    return loss
