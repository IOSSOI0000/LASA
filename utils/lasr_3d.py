import torch
import torch.nn.functional as F


def rebuild_mixed_image_3d(
    volume_batch,  # (B_l + B_u, C, H, W, D)
    gt_batch,  # (B_l, H, W, D) or (B_l, 1, H, W, D)
    teacher_logits_batch,  # (B_u, K, H, W, D) or (B_l + B_u, K, H, W, D)
    stat_eps=1e-6,
):
    if gt_batch.dim() == 5:
        gt_batch = gt_batch[:, 0]

    B, C, H, W, D = volume_batch.shape
    labeled_bs = gt_batch.shape[0]
    unlabeled_bs = B - labeled_bs

    if labeled_bs < 2:
        raise ValueError(f"需要至少 2 个 labeled 样本，但得到 labeled_bs={labeled_bs}")

    if unlabeled_bs < 2:
        raise ValueError(f"需要至少 2 个 unlabeled 样本，但得到 unlabeled_bs={unlabeled_bs}")

    device = volume_batch.device
    vol_dtype = volume_batch.dtype
    label_dtype = gt_batch.dtype

    if teacher_logits_batch.shape[0] == B:
        logits_u = teacher_logits_batch[labeled_bs:B]
    elif teacher_logits_batch.shape[0] == unlabeled_bs:
        logits_u = teacher_logits_batch
    else:
        raise ValueError(
            f"teacher_logits batch mismatch: logits={teacher_logits_batch.shape[0]}, "
            f"expected {unlabeled_bs} or {B}"
        )

    logits_u = logits_u.detach()

    if logits_u.shape[1] == 1:
        pseudo_u = (torch.sigmoid(logits_u[:, 0]) >= 0.5).to(label_dtype)
    else:
        pseudo_u = torch.argmax(F.softmax(logits_u, dim=1), dim=1).to(label_dtype)

    h_mid = H // 2
    w_mid = W // 2
    d_mid = D // 2

    octant_slices = []
    for hs in [slice(0, h_mid), slice(h_mid, H)]:
        for ws in [slice(0, w_mid), slice(w_mid, W)]:
            for ds in [slice(0, d_mid), slice(d_mid, D)]:
                octant_slices.append((hs, ws, ds))

    def _align_block_intensity(src_block, ref_block):
        src_mu = src_block.mean(dim=(1, 2, 3), keepdim=True)
        src_std = src_block.std(dim=(1, 2, 3), keepdim=True).clamp_min(stat_eps)

        ref_mu = ref_block.mean(dim=(1, 2, 3), keepdim=True)
        ref_std = ref_block.std(dim=(1, 2, 3), keepdim=True).clamp_min(stat_eps)

        return (src_block - src_mu) / src_std * ref_std + ref_mu

    anchor_idx = int(torch.randint(0, labeled_bs, (1,), device=device).item())

    labeled_candidates = torch.arange(labeled_bs, device=device)
    labeled_candidates = labeled_candidates[labeled_candidates != anchor_idx]
    labeled_src_idx = int(
        labeled_candidates[torch.randint(0, labeled_candidates.numel(), (1,), device=device)].item()
    )

    unlabeled_perm = torch.randperm(unlabeled_bs, device=device)
    u_idx_1 = int(unlabeled_perm[0].item())
    u_idx_2 = int(unlabeled_perm[1].item())

    mixed_volume = volume_batch[anchor_idx : anchor_idx + 1].clone()
    mixed_label = gt_batch[anchor_idx : anchor_idx + 1].clone().to(label_dtype)

    block_perm = torch.randperm(8, device=device).tolist()

    labeled_blocks = block_perm[:4]
    unlabeled_blocks_1 = block_perm[4:6]
    unlabeled_blocks_2 = block_perm[6:8]

    for block_idx in labeled_blocks:
        hs, ws, ds = octant_slices[block_idx]

        ref_block = volume_batch[anchor_idx, :, hs, ws, ds]
        src_block = volume_batch[labeled_src_idx, :, hs, ws, ds]
        aligned_block = _align_block_intensity(src_block, ref_block)

        mixed_volume[0, :, hs, ws, ds] = aligned_block
        mixed_label[0, hs, ws, ds] = gt_batch[labeled_src_idx, hs, ws, ds].to(label_dtype)

    for block_idx in unlabeled_blocks_1:
        hs, ws, ds = octant_slices[block_idx]
        src_idx = labeled_bs + u_idx_1

        ref_block = volume_batch[anchor_idx, :, hs, ws, ds]
        src_block = volume_batch[src_idx, :, hs, ws, ds]
        aligned_block = _align_block_intensity(src_block, ref_block)

        mixed_volume[0, :, hs, ws, ds] = aligned_block
        mixed_label[0, hs, ws, ds] = pseudo_u[u_idx_1, hs, ws, ds]

    for block_idx in unlabeled_blocks_2:
        hs, ws, ds = octant_slices[block_idx]
        src_idx = labeled_bs + u_idx_2

        ref_block = volume_batch[anchor_idx, :, hs, ws, ds]
        src_block = volume_batch[src_idx, :, hs, ws, ds]
        aligned_block = _align_block_intensity(src_block, ref_block)

        mixed_volume[0, :, hs, ws, ds] = aligned_block
        mixed_label[0, hs, ws, ds] = pseudo_u[u_idx_2, hs, ws, ds]

    return mixed_volume.to(dtype=vol_dtype).contiguous(), mixed_label.contiguous()
