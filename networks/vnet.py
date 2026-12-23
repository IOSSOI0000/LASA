import math

import torch
import torch.nn.functional as F
from torch import nn


class ConvBlock(nn.Module):
    def __init__(self, n_stages, n_filters_in, n_filters_out, normalization="none"):
        super(ConvBlock, self).__init__()

        ops = []
        for i in range(n_stages):
            if i == 0:
                input_channel = n_filters_in
            else:
                input_channel = n_filters_out

            ops.append(nn.Conv3d(input_channel, n_filters_out, 3, padding=1))
            if normalization == "batchnorm":
                ops.append(nn.BatchNorm3d(n_filters_out))
            elif normalization == "groupnorm":
                ops.append(nn.GroupNorm(num_groups=16, num_channels=n_filters_out))
            elif normalization == "instancenorm":
                ops.append(nn.InstanceNorm3d(n_filters_out))
            elif normalization != "none":
                assert False
            ops.append(nn.ReLU(inplace=True))

        self.conv = nn.Sequential(*ops)

    def forward(self, x):
        x = self.conv(x)
        return x


class ResidualConvBlock(nn.Module):
    def __init__(self, n_stages, n_filters_in, n_filters_out, normalization="none"):
        super(ResidualConvBlock, self).__init__()

        ops = []
        for i in range(n_stages):
            if i == 0:
                input_channel = n_filters_in
            else:
                input_channel = n_filters_out

            ops.append(nn.Conv3d(input_channel, n_filters_out, 3, padding=1))
            if normalization == "batchnorm":
                ops.append(nn.BatchNorm3d(n_filters_out))
            elif normalization == "groupnorm":
                ops.append(nn.GroupNorm(num_groups=16, num_channels=n_filters_out))
            elif normalization == "instancenorm":
                ops.append(nn.InstanceNorm3d(n_filters_out))
            elif normalization != "none":
                assert False

            if i != n_stages - 1:
                ops.append(nn.ReLU(inplace=True))

        self.conv = nn.Sequential(*ops)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.conv(x) + x
        x = self.relu(x)
        return x


class DownsamplingConvBlock(nn.Module):
    def __init__(self, n_filters_in, n_filters_out, stride=2, normalization="none"):
        super(DownsamplingConvBlock, self).__init__()

        ops = []
        if normalization != "none":
            ops.append(nn.Conv3d(n_filters_in, n_filters_out, stride, padding=0, stride=stride))
            if normalization == "batchnorm":
                ops.append(nn.BatchNorm3d(n_filters_out))
            elif normalization == "groupnorm":
                ops.append(nn.GroupNorm(num_groups=16, num_channels=n_filters_out))
            elif normalization == "instancenorm":
                ops.append(nn.InstanceNorm3d(n_filters_out))
            else:
                assert False
        else:
            ops.append(nn.Conv3d(n_filters_in, n_filters_out, stride, padding=0, stride=stride))

        ops.append(nn.ReLU(inplace=True))

        self.conv = nn.Sequential(*ops)

    def forward(self, x):
        x = self.conv(x)
        return x


class Upsampling_function(nn.Module):
    def __init__(
        self, n_filters_in, n_filters_out, stride=2, normalization="none", mode_upsampling=1
    ):
        super(Upsampling_function, self).__init__()

        ops = []
        if mode_upsampling == 0:
            ops.append(
                nn.ConvTranspose3d(n_filters_in, n_filters_out, stride, padding=0, stride=stride)
            )
        if mode_upsampling == 1:
            ops.append(nn.Upsample(scale_factor=stride, mode="trilinear", align_corners=True))
            ops.append(nn.Conv3d(n_filters_in, n_filters_out, kernel_size=3, padding=1))
        elif mode_upsampling == 2:
            ops.append(nn.Upsample(scale_factor=stride, mode="nearest"))
            ops.append(nn.Conv3d(n_filters_in, n_filters_out, kernel_size=3, padding=1))

        if normalization == "batchnorm":
            ops.append(nn.BatchNorm3d(n_filters_out))
        elif normalization == "groupnorm":
            ops.append(nn.GroupNorm(num_groups=16, num_channels=n_filters_out))
        elif normalization == "instancenorm":
            ops.append(nn.InstanceNorm3d(n_filters_out))
        elif normalization != "none":
            assert False
        ops.append(nn.ReLU(inplace=True))

        self.conv = nn.Sequential(*ops)

    def forward(self, x):
        x = self.conv(x)
        return x


class Encoder(nn.Module):
    def __init__(
        self,
        n_channels=3,
        n_classes=2,
        n_filters=16,
        normalization="none",
        has_dropout=False,
        has_residual=False,
    ):
        super(Encoder, self).__init__()
        self.has_dropout = has_dropout
        convBlock = ConvBlock if not has_residual else ResidualConvBlock

        self.block_one = convBlock(1, n_channels, n_filters, normalization=normalization)
        self.block_one_dw = DownsamplingConvBlock(
            n_filters, 2 * n_filters, normalization=normalization
        )

        self.block_two = convBlock(2, n_filters * 2, n_filters * 2, normalization=normalization)
        self.block_two_dw = DownsamplingConvBlock(
            n_filters * 2, n_filters * 4, normalization=normalization
        )

        self.block_three = convBlock(3, n_filters * 4, n_filters * 4, normalization=normalization)
        self.block_three_dw = DownsamplingConvBlock(
            n_filters * 4, n_filters * 8, normalization=normalization
        )

        self.block_four = convBlock(3, n_filters * 8, n_filters * 8, normalization=normalization)
        self.block_four_dw = DownsamplingConvBlock(
            n_filters * 8, n_filters * 16, normalization=normalization
        )

        self.block_five = convBlock(3, n_filters * 16, n_filters * 16, normalization=normalization)

        self.dropout = nn.Dropout3d(p=0.5, inplace=False)

    def forward(self, input):
        x1 = self.block_one(input)
        x1_dw = self.block_one_dw(x1)

        x2 = self.block_two(x1_dw)
        x2_dw = self.block_two_dw(x2)

        x3 = self.block_three(x2_dw)
        x3_dw = self.block_three_dw(x3)

        x4 = self.block_four(x3_dw)
        x4_dw = self.block_four_dw(x4)

        x5 = self.block_five(x4_dw)

        if self.has_dropout:
            x5 = self.dropout(x5)

        res = [x1, x2, x3, x4, x5]
        return res


class Decoder(nn.Module):
    def __init__(
        self,
        n_channels=3,
        n_classes=2,
        n_filters=16,
        normalization="none",
        has_dropout=False,
        has_residual=False,
        up_type=0,
    ):
        super(Decoder, self).__init__()
        self.has_dropout = has_dropout

        convBlock = ConvBlock if not has_residual else ResidualConvBlock

        self.block_five_up = Upsampling_function(
            n_filters * 16, n_filters * 8, normalization=normalization, mode_upsampling=up_type
        )

        self.block_six = convBlock(3, n_filters * 8, n_filters * 8, normalization=normalization)
        self.block_six_up = Upsampling_function(
            n_filters * 8, n_filters * 4, normalization=normalization, mode_upsampling=up_type
        )

        self.block_seven = convBlock(3, n_filters * 4, n_filters * 4, normalization=normalization)
        self.block_seven_up = Upsampling_function(
            n_filters * 4, n_filters * 2, normalization=normalization, mode_upsampling=up_type
        )

        self.block_eight = convBlock(2, n_filters * 2, n_filters * 2, normalization=normalization)
        self.block_eight_up = Upsampling_function(
            n_filters * 2, n_filters, normalization=normalization, mode_upsampling=up_type
        )

        self.block_nine = convBlock(1, n_filters, n_filters, normalization=normalization)
        self.out_conv = nn.Conv3d(n_filters, n_classes, 1, padding=0)

        self.dropout = nn.Dropout3d(p=0.5, inplace=False)

    def forward(self, features):
        x1 = features[0]
        x2 = features[1]
        x3 = features[2]
        x4 = features[3]
        x5 = features[4]

        x5_up = self.block_five_up(x5)
        x5_up = x5_up + x4

        x6 = self.block_six(x5_up)
        x6_up = self.block_six_up(x6)
        x6_up = x6_up + x3

        x7 = self.block_seven(x6_up)
        x7_up = self.block_seven_up(x7)
        x7_up = x7_up + x2

        x8 = self.block_eight(x7_up)
        x8_up = self.block_eight_up(x8)
        x8_up = x8_up + x1
        x9 = self.block_nine(x8_up)
        if self.has_dropout:
            x9 = self.dropout(x9)
        out_seg = self.out_conv(x9)

        return out_seg


class UpsamplingDeconvBlock(nn.Module):
    def __init__(self, n_filters_in, n_filters_out, stride=2, normalization="none"):
        super(UpsamplingDeconvBlock, self).__init__()

        ops = []
        if normalization != "none":
            ops.append(
                nn.ConvTranspose3d(n_filters_in, n_filters_out, stride, padding=0, stride=stride)
            )
            if normalization == "batchnorm":
                ops.append(nn.BatchNorm3d(n_filters_out))
            elif normalization == "groupnorm":
                ops.append(nn.GroupNorm(num_groups=16, num_channels=n_filters_out))
            elif normalization == "instancenorm":
                ops.append(nn.InstanceNorm3d(n_filters_out))
            else:
                assert False
        else:
            ops.append(
                nn.ConvTranspose3d(n_filters_in, n_filters_out, stride, padding=0, stride=stride)
            )

        ops.append(nn.ReLU(inplace=True))

        self.conv = nn.Sequential(*ops)

    def forward(self, x):
        x = self.conv(x)
        return x


class Upsampling(nn.Module):
    def __init__(self, n_filters_in, n_filters_out, stride=2, normalization="none"):
        super(Upsampling, self).__init__()

        ops = []
        ops.append(nn.Upsample(scale_factor=stride, mode="trilinear", align_corners=False))
        ops.append(nn.Conv3d(n_filters_in, n_filters_out, kernel_size=3, padding=1))
        if normalization == "batchnorm":
            ops.append(nn.BatchNorm3d(n_filters_out))
        elif normalization == "groupnorm":
            ops.append(nn.GroupNorm(num_groups=16, num_channels=n_filters_out))
        elif normalization == "instancenorm":
            ops.append(nn.InstanceNorm3d(n_filters_out))
        elif normalization != "none":
            assert False
        ops.append(nn.ReLU(inplace=True))

        self.conv = nn.Sequential(*ops)

    def forward(self, x):
        x = self.conv(x)
        return x


class DASC3D(nn.Module):
    def __init__(
        self,
        stat_eps=1e-6,
        selected_layers=None,
        labeled_channel_drop_p=0.2,
        tau_g=0.7,
    ):
        super().__init__()
        self.stat_eps = float(stat_eps)
        self.tau_g = float(tau_g)
        if not 0 <= self.tau_g <= 1:
            raise ValueError("tau_g must lie in [0, 1]")
        self.selected_layers = selected_layers
        self.labeled_channel_drop_p = float(labeled_channel_drop_p)

    def _get_interp_mode(self, feat):
        if feat.dim() == 5:
            return "trilinear"
        if feat.dim() == 4:
            return "bilinear"
        raise ValueError(f"unsupported feature dim: {feat.dim()}, expected 4D or 5D")

    def _build_random_labeled_assignment(self, B_u, B_l, device):
        if B_u <= 0:
            return torch.zeros(0, dtype=torch.long, device=device)

        if B_l <= 0:
            return torch.zeros(B_u, dtype=torch.long, device=device)

        return torch.randint(
            low=0,
            high=B_l,
            size=(B_u,),
            device=device,
            dtype=torch.long,
        )

    def _select_layers(self, num_layers, device):
        if num_layers <= 0:
            return []

        if self.selected_layers is None:
            return list(range(num_layers))

        valid = []
        for x in self.selected_layers:
            x = int(x)
            if 0 <= x < num_layers:
                valid.append(x)

        return sorted(list(set(valid)))

    def _build_shared_source_idx_random(self, B_l, B_u, feat_example):
        device = feat_example.device
        dtype = feat_example.dtype

        shared_source_idx = self._build_random_labeled_assignment(
            B_u=B_u,
            B_l=B_l,
            device=device,
        )

        shared_source_quality = torch.ones(
            B_u,
            device=device,
            dtype=dtype,
        )

        return shared_source_idx.long(), shared_source_quality

    def _resize_labeled_mask(self, labeled_mask, feat_labeled):
        if labeled_mask is None or feat_labeled is None or feat_labeled.numel() == 0:
            return None

        B_l = feat_labeled.size(0)

        if labeled_mask.size(0) != B_l:
            if labeled_mask.size(0) == 2 * B_l:
                labeled_mask = labeled_mask.chunk(2, dim=0)[0]
            else:
                return None

        if labeled_mask.dim() == feat_labeled.dim() - 1:
            labeled_mask = labeled_mask.unsqueeze(1)
        elif labeled_mask.dim() != feat_labeled.dim():
            return None

        if labeled_mask.shape[2:] != feat_labeled.shape[2:]:
            labeled_mask = F.interpolate(
                labeled_mask.float(),
                size=feat_labeled.shape[2:],
                mode="nearest",
            )

        fg_mask = (labeled_mask > 0).float()
        return fg_mask

    def _resize_unlabeled_prob_maps(self, unlabeled_logits, feat_unlabeled, B_l):
        if unlabeled_logits is None or feat_unlabeled is None or feat_unlabeled.numel() == 0:
            return None, None, None

        logits = unlabeled_logits.detach()
        B_u = feat_unlabeled.size(0)

        if logits.dim() != feat_unlabeled.dim():
            return None, None, None

        if logits.size(0) == B_u:
            pass
        elif logits.size(0) == B_l + B_u:
            logits = logits[B_l : B_l + B_u]
        else:
            return None, None, None

        if logits.shape[2:] != feat_unlabeled.shape[2:]:
            logits = F.interpolate(
                logits.float(),
                size=feat_unlabeled.shape[2:],
                mode=self._get_interp_mode(feat_unlabeled),
                align_corners=False,
            )

        if logits.size(1) == 1:
            fg_prob = torch.sigmoid(logits)
            bg_prob = 1.0 - fg_prob
            prob = torch.cat([bg_prob, fg_prob], dim=1)
        else:
            prob = torch.softmax(logits, dim=1)

        prob = prob.clamp(self.stat_eps, 1.0)

        conf_vol = prob.max(dim=1, keepdim=True).values

        entropy = -(prob * torch.log(prob)).sum(dim=1, keepdim=True)
        if prob.size(1) > 1:
            entropy = entropy / math.log(float(prob.size(1)))
        entropy = entropy.clamp(0.0, 1.0)

        fg_prob = 1.0 - prob[:, 0:1]

        return conf_vol, entropy, fg_prob

    def _global_stats(self, x):
        spatial_dims = tuple(range(2, x.dim()))
        mu = x.mean(dim=spatial_dims, keepdim=True)
        var = ((x - mu) ** 2).mean(dim=spatial_dims, keepdim=True)
        std = torch.sqrt(var + self.stat_eps)
        return mu, std

    def _compute_mix_gate(
        self,
        x_t,
        x_s,
        lambda_p=0.5,
    ):
        device = x_t.device
        dtype = x_t.dtype

        if lambda_p is None:
            p = torch.tensor(0.0, device=device, dtype=dtype)
        elif torch.is_tensor(lambda_p):
            p = lambda_p.detach().to(device=device, dtype=dtype)
            if p.numel() > 1:
                p = p.mean()
        else:
            p = torch.tensor(float(lambda_p), device=device, dtype=dtype)

        p = p.clamp(0.0, 1.0)

        mu_t, std_t = self._global_stats(x_t)
        mu_s, std_s = self._global_stats(x_s)

        mu_gap = (mu_t - mu_s).abs() / (mu_t.abs() + mu_s.abs() + self.stat_eps)

        std_gap = (std_t - std_s).abs() / (std_t + std_s + self.stat_eps)

        g_mu = p * mu_gap.clamp(0.0, self.tau_g).reshape(-1)
        g_sigma = p * std_gap.clamp(0.0, self.tau_g).reshape(-1)

        beta_region = 0.5 * (g_mu.mean() + g_sigma.mean())

        return g_mu, g_sigma, beta_region

    def _calibrate_channels(self, x_t, x_s, g_mu, g_sigma):
        mu_t, std_t = self._global_stats(x_t)
        mu_s, std_s = self._global_stats(x_s)

        view_shape = [1, x_t.size(1)] + [1] * (x_t.dim() - 2)

        g_mu = g_mu.view(*view_shape).to(device=x_t.device, dtype=x_t.dtype)
        g_sigma = g_sigma.view(*view_shape).to(device=x_t.device, dtype=x_t.dtype)

        mu_mix = (1.0 - g_mu) * mu_t + g_mu * mu_s
        std_mix = (1.0 - g_sigma) * std_t + g_sigma * std_s
        std_mix = std_mix.clamp_min(self.stat_eps)

        x_norm = (x_t - mu_t) / std_t
        x_mixed = x_norm * std_mix + mu_mix

        return x_mixed

    def forward(
        self,
        feature_list,
        labeled_mask=None,
        unlabeled_logits=None,
        lambda_p=0.5,
    ):
        if feature_list is None:
            return None, []

        feature_list = list(feature_list)
        num_layers = len(feature_list)

        if num_layers == 0:
            return feature_list, []

        device = feature_list[0].device
        dtype = feature_list[0].dtype

        feat0_l, feat0_u = feature_list[0].chunk(2, dim=0)
        B_l = feat0_l.size(0)
        B_u = feat0_u.size(0)

        if unlabeled_logits is None:
            aux_list = []
            for i in range(num_layers):
                aux_list.append(
                    {
                        "layer_index": i,
                        "selected": False,
                        "shared_source_idx": None,
                        "shared_source_quality": None,
                        "mix_applied": None,
                    }
                )
            return feature_list, aux_list

        selected_layers = self._select_layers(num_layers, device=device)

        shared_source_idx, shared_source_quality = self._build_shared_source_idx_random(
            B_l=B_l,
            B_u=B_u,
            feat_example=feature_list[0],
        )

        new_feature_list = []
        aux_list = []

        for i in range(num_layers):
            feat_i = feature_list[i]
            feat_l, feat_u = feat_i.chunk(2, dim=0)

            if i not in selected_layers:
                new_feature_list.append(feat_i)
                aux_list.append(
                    {
                        "layer_index": i,
                        "selected": False,
                        "shared_source_idx": shared_source_idx.clone(),
                        "shared_source_quality": shared_source_quality.clone(),
                        "mix_applied": torch.zeros(B_u, dtype=torch.bool, device=device),
                    }
                )
                continue

            fg_l = self._resize_labeled_mask(
                labeled_mask=labeled_mask,
                feat_labeled=feat_l,
            )

            conf_u, uncert_u, fg_u = self._resize_unlabeled_prob_maps(
                unlabeled_logits=unlabeled_logits,
                feat_unlabeled=feat_u,
                B_l=B_l,
            )

            if fg_l is None or conf_u is None:
                new_feature_list.append(feat_i)
                aux_list.append(
                    {
                        "layer_index": i,
                        "selected": True,
                        "shared_source_idx": shared_source_idx.clone(),
                        "shared_source_quality": shared_source_quality.clone(),
                        "mix_applied": torch.zeros(B_u, dtype=torch.bool, device=device),
                    }
                )
                continue

            C = feat_u.size(1)

            aux = {
                "layer_index": i,
                "selected": True,
                "shared_source_idx": shared_source_idx.clone(),
                "shared_source_quality": shared_source_quality.clone(),
                "mix_applied": torch.zeros(B_u, dtype=torch.bool, device=device),
                "source_idx": shared_source_idx.clone(),
                "source_image_sim": torch.zeros(B_u, dtype=dtype, device=device),
                "target_mean_unc": torch.zeros(B_u, dtype=dtype, device=device),
                "target_mean_conf": torch.zeros(B_u, dtype=dtype, device=device),
                "lambda_p": torch.zeros(B_u, dtype=dtype, device=device),
                "beta_region": torch.zeros(B_u, dtype=dtype, device=device),
                "g_mu": torch.zeros(B_u, C, dtype=dtype, device=device),
                "g_sigma": torch.zeros(B_u, C, dtype=dtype, device=device),
            }

            mixed_u_list = []

            for b in range(B_u):
                x_t = feat_u[b : b + 1]

                src_k = int(shared_source_idx[b].item())
                src_q = shared_source_quality[b]

                # Stop reference gradients through both the discrepancy gate and the matched statistics.
                x_s = feat_l[src_k : src_k + 1].detach()

                conf_t = conf_u[b : b + 1]
                uncert_t = uncert_u[b : b + 1]

                g_mu, g_sigma, beta_region = self._compute_mix_gate(
                    x_t=x_t,
                    x_s=x_s,
                    lambda_p=lambda_p,
                )

                if (
                    float(torch.max(g_mu.abs()).item()) <= self.stat_eps
                    and float(torch.max(g_sigma.abs()).item()) <= self.stat_eps
                ):
                    mixed_u_list.append(x_t)
                    continue

                x_new = self._calibrate_channels(
                    x_t=x_t,
                    x_s=x_s,
                    g_mu=g_mu,
                    g_sigma=g_sigma,
                )

                mixed_u_list.append(x_new)

                if torch.is_tensor(lambda_p):
                    rate_log = lambda_p.detach().to(device=device, dtype=dtype)
                    if rate_log.numel() > 1:
                        rate_log = rate_log.mean()
                else:
                    rate_log = torch.tensor(float(lambda_p), device=device, dtype=dtype)

                aux["mix_applied"][b] = True
                aux["target_mean_unc"][b] = uncert_t.mean().detach()
                aux["target_mean_conf"][b] = conf_t.mean().detach()
                aux["source_image_sim"][b] = src_q.to(device=device, dtype=dtype)
                aux["lambda_p"][b] = rate_log.clamp(0.0, 1.0)
                aux["beta_region"][b] = beta_region.detach()
                aux["g_mu"][b] = g_mu
                aux["g_sigma"][b] = g_sigma

            mixed_u = torch.cat(mixed_u_list, dim=0)

            if (
                self.labeled_channel_drop_p > 0
                and float(torch.rand(1, device=feat_l.device).item()) > 0.5
            ):
                if feat_l.dim() == 5:
                    feat_l_drop = F.dropout3d(
                        feat_l,
                        p=self.labeled_channel_drop_p,
                        training=self.training,
                    )
                elif feat_l.dim() == 4:
                    feat_l_drop = F.dropout2d(
                        feat_l,
                        p=self.labeled_channel_drop_p,
                        training=self.training,
                    )
                else:
                    feat_l_drop = F.dropout(
                        feat_l,
                        p=self.labeled_channel_drop_p,
                        training=self.training,
                    )

                feat_new = torch.cat([feat_l_drop, mixed_u], dim=0)
            else:
                feat_new = torch.cat([feat_l, mixed_u], dim=0)

            new_feature_list.append(feat_new)
            aux_list.append(aux)

        return new_feature_list, aux_list


class VNet(nn.Module):
    def __init__(
        self,
        n_channels=3,
        n_classes=2,
        n_filters=16,
        normalization="none",
        has_dropout=False,
        dataset=None,
        tau_g=0.7,
    ):
        super(VNet, self).__init__()
        self.has_dropout = has_dropout
        self.dataset = dataset

        self.block_one = ConvBlock(1, n_channels, n_filters, normalization=normalization)
        self.block_one_dw = DownsamplingConvBlock(
            n_filters, 2 * n_filters, normalization=normalization
        )

        self.block_two = ConvBlock(2, n_filters * 2, n_filters * 2, normalization=normalization)
        self.block_two_dw = DownsamplingConvBlock(
            n_filters * 2, n_filters * 4, normalization=normalization
        )

        self.block_three = ConvBlock(3, n_filters * 4, n_filters * 4, normalization=normalization)
        self.block_three_dw = DownsamplingConvBlock(
            n_filters * 4, n_filters * 8, normalization=normalization
        )

        self.block_four = ConvBlock(3, n_filters * 8, n_filters * 8, normalization=normalization)
        self.block_four_dw = DownsamplingConvBlock(
            n_filters * 8, n_filters * 16, normalization=normalization
        )

        self.block_five = ConvBlock(3, n_filters * 16, n_filters * 16, normalization=normalization)
        self.block_five_up = UpsamplingDeconvBlock(
            n_filters * 16, n_filters * 8, normalization=normalization
        )

        self.block_six = ConvBlock(3, n_filters * 8, n_filters * 8, normalization=normalization)
        self.block_six_up = UpsamplingDeconvBlock(
            n_filters * 8, n_filters * 4, normalization=normalization
        )

        self.block_seven = ConvBlock(3, n_filters * 4, n_filters * 4, normalization=normalization)
        self.block_seven_up = UpsamplingDeconvBlock(
            n_filters * 4, n_filters * 2, normalization=normalization
        )

        self.block_eight = ConvBlock(2, n_filters * 2, n_filters * 2, normalization=normalization)
        self.block_eight_up = UpsamplingDeconvBlock(
            n_filters * 2, n_filters, normalization=normalization
        )

        self.block_nine = ConvBlock(1, n_filters, n_filters, normalization=normalization)
        self.out_conv = nn.Conv3d(n_filters, n_classes, 1, padding=0)

        self.dropout = nn.Dropout3d(p=0.5, inplace=False)

        # deep supervision
        self.out_conv_2 = nn.Conv3d(n_filters * 2, n_classes, 1, padding=0)
        self.out_conv_3 = nn.Conv3d(n_filters * 4, n_classes, 1, padding=0)
        self.out_conv_4 = nn.Conv3d(n_filters * 8, n_classes, 1, padding=0)

        self.perturb_u = DASC3D(
            stat_eps=1e-6,
            labeled_channel_drop_p=0.2,
            selected_layers=[0, 1, 2, 3],
            tau_g=tau_g,
        )

    def encoder(self, input):
        x1 = self.block_one(input)
        x1_dw = self.block_one_dw(x1)

        x2 = self.block_two(x1_dw)
        x2_dw = self.block_two_dw(x2)

        x3 = self.block_three(x2_dw)
        x3_dw = self.block_three_dw(x3)

        x4 = self.block_four(x3_dw)
        x4_dw = self.block_four_dw(x4)

        x5 = self.block_five(x4_dw)

        self.x5_pre = x5
        if self.has_dropout:
            x5 = self.dropout(x5)

        res = [x1, x2, x3, x4, x5]

        return res

    def decoder(self, features, do_mix, lambda_p, labeled_mask, unlabeled_logits):

        features = list(features)

        aux_list = []

        if self.training and do_mix:
            new_features, aux_list = self.perturb_u(
                features[:-1],
                lambda_p=lambda_p,
                labeled_mask=labeled_mask,
                unlabeled_logits=unlabeled_logits,
            )

            features = list(new_features) + [features[-1]]

        x1 = features[0]
        x2 = features[1]
        x3 = features[2]
        x4 = features[3]
        x5 = features[4]

        out = []
        valid_feat = []

        x5_up = self.block_five_up(x5)
        x5_up = x5_up + x4
        out.append(self.out_conv_4(x5_up))

        x6 = self.block_six(x5_up)
        x6_up = self.block_six_up(x6)
        x6_up = x6_up + x3
        out.append(self.out_conv_3(x6_up))

        x7 = self.block_seven(x6_up)
        x7_up = self.block_seven_up(x7)
        x7_up = x7_up + x2
        out.append(self.out_conv_2(x7_up))

        x8 = self.block_eight(x7_up)
        x8_up = self.block_eight_up(x8)
        x8_up = x8_up + x1

        valid_feat.append(x8_up)
        valid_feat.append(x7_up)
        valid_feat.append(x6_up)
        valid_feat.append(x5_up)

        x9 = self.block_nine(x8_up)

        if self.has_dropout:
            x9 = self.dropout(x9)

        out_logits = self.out_conv(x9)

        out.append(out_logits)

        if not do_mix:
            return out[-1], out, aux_list, valid_feat
        else:
            output = [
                F.interpolate(out_logits, size=i.shape[2:], mode="trilinear", align_corners=False)
                for i in features[::-1][1:]
            ] + [out_logits]
            return out[-1], output, aux_list, valid_feat

    def forward(self, input, do_mix=False, lambda_p=0.5, labeled_mask=None, unlabeled_logits=None):
        features = self.encoder(input)
        output, out, aux, feature = self.decoder(
            features, do_mix, lambda_p, labeled_mask, unlabeled_logits
        )
        return (output, out, aux, feature)


if __name__ == "__main__":
    x = torch.randn(4, 1, 96, 96, 96).cuda()
    mask = torch.rand(2, 96, 96, 96).cuda()
    conf = [
        torch.randn(2, 1, 96, 96, 96).cuda(),
        torch.randn(2, 1, 48, 48, 48).cuda(),
        torch.randn(2, 1, 24, 24, 24).cuda(),
        torch.randn(2, 1, 12, 12, 12).cuda(),
        torch.randn(2, 1, 6, 6, 6).cuda(),
    ]
    model = VNet(n_channels=1, n_classes=2, normalization="batchnorm", has_dropout=True).cuda()
    output, outputs, aux, feature = model(
        x, do_mix=1, labeled_mask=mask, unlabeled_logits=torch.randn(2, 1, 96, 96, 96).cuda()
    )
    for i in outputs:
        print(i.shape)
