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
            ops.append(nn.ConvTranspose3d(n_filters_in, n_filters_out, stride, padding=0, stride=stride))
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
        self.block_one_dw = DownsamplingConvBlock(n_filters, 2 * n_filters, normalization=normalization)

        self.block_two = convBlock(2, n_filters * 2, n_filters * 2, normalization=normalization)
        self.block_two_dw = DownsamplingConvBlock(n_filters * 2, n_filters * 4, normalization=normalization)

        self.block_three = convBlock(3, n_filters * 4, n_filters * 4, normalization=normalization)
        self.block_three_dw = DownsamplingConvBlock(n_filters * 4, n_filters * 8, normalization=normalization)

        self.block_four = convBlock(3, n_filters * 8, n_filters * 8, normalization=normalization)
        self.block_four_dw = DownsamplingConvBlock(n_filters * 8, n_filters * 16, normalization=normalization)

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

        self.block_five_up = Upsampling_function(n_filters * 16, n_filters * 8, normalization=normalization, mode_upsampling=up_type)

        self.block_six = convBlock(3, n_filters * 8, n_filters * 8, normalization=normalization)
        self.block_six_up = Upsampling_function(n_filters * 8, n_filters * 4, normalization=normalization, mode_upsampling=up_type)

        self.block_seven = convBlock(3, n_filters * 4, n_filters * 4, normalization=normalization)
        self.block_seven_up = Upsampling_function(n_filters * 4, n_filters * 2, normalization=normalization, mode_upsampling=up_type)

        self.block_eight = convBlock(2, n_filters * 2, n_filters * 2, normalization=normalization)
        self.block_eight_up = Upsampling_function(n_filters * 2, n_filters, normalization=normalization, mode_upsampling=up_type)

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
            ops.append(nn.ConvTranspose3d(n_filters_in, n_filters_out, stride, padding=0, stride=stride))
            if normalization == "batchnorm":
                ops.append(nn.BatchNorm3d(n_filters_out))
            elif normalization == "groupnorm":
                ops.append(nn.GroupNorm(num_groups=16, num_channels=n_filters_out))
            elif normalization == "instancenorm":
                ops.append(nn.InstanceNorm3d(n_filters_out))
            else:
                assert False
        else:
            ops.append(nn.ConvTranspose3d(n_filters_in, n_filters_out, stride, padding=0, stride=stride))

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


class DASA3D(nn.Module):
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

    def _sample_labeled_indices(self, B_u, B_l, device):
        if B_u <= 0:
            return torch.zeros(0, dtype=torch.long, device=device)

        if B_l <= 0:
            return torch.zeros(B_u, dtype=torch.long, device=device)

        return torch.randint(low=0, high=B_l, size=(B_u,), device=device, dtype=torch.long)

    def _resolve_skip_levels(self, num_layers, device):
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

    def _channel_statistics(self, x):
        spatial_dims = tuple(range(2, x.dim()))
        mu = x.mean(dim=spatial_dims, keepdim=True)
        var = ((x - mu) ** 2).mean(dim=spatial_dims, keepdim=True)
        std = torch.sqrt(var + self.stat_eps)
        return mu, std

    def _compute_alignment_weights(self, target, anchor, lambda_p):
        rate = target.new_tensor(lambda_p).clamp(0.0, 1.0)

        target_mean, target_std = self._channel_statistics(target)
        anchor_mean, anchor_std = self._channel_statistics(anchor)

        mean_discrepancy = (target_mean - anchor_mean).abs() / (
            target_mean.abs() + anchor_mean.abs() + self.stat_eps
        )

        std_discrepancy = (target_std - anchor_std).abs() / (
            target_std + anchor_std + self.stat_eps
        )

        g_mu = rate * mean_discrepancy.clamp(0.0, self.tau_g).reshape(-1)
        g_sigma = rate * std_discrepancy.clamp(0.0, self.tau_g).reshape(-1)
        return g_mu, g_sigma

    def _align_channels(self, target, anchor, g_mu, g_sigma):
        target_mean, target_std = self._channel_statistics(target)
        anchor_mean, anchor_std = self._channel_statistics(anchor)

        view_shape = [1, target.size(1)] + [1] * (target.dim() - 2)

        g_mu = g_mu.view(*view_shape).to(device=target.device, dtype=target.dtype)
        g_sigma = g_sigma.view(*view_shape).to(device=target.device, dtype=target.dtype)

        aligned_mean = (1.0 - g_mu) * target_mean + g_mu * anchor_mean
        aligned_std = (1.0 - g_sigma) * target_std + g_sigma * anchor_std
        aligned_std = aligned_std.clamp_min(self.stat_eps)

        normalized_target = (target - target_mean) / target_std
        aligned_target = normalized_target * aligned_std + aligned_mean

        return aligned_target

    def forward(self, feature_list, labeled_bs, lambda_p):
        device = feature_list[0].device
        unlabeled_bs = feature_list[0].size(0) - labeled_bs
        selected_layers = self._resolve_skip_levels(len(feature_list), device=device)
        anchor_indices = self._sample_labeled_indices(unlabeled_bs, labeled_bs, device)

        aligned_features = []
        for i, level_features in enumerate(feature_list):
            if i not in selected_layers:
                aligned_features.append(level_features)
                continue

            labeled_features = level_features[:labeled_bs]
            unlabeled_features = level_features[labeled_bs:]
            aligned_samples = []
            for b in range(unlabeled_bs):
                target = unlabeled_features[b : b + 1]
                anchor_index = int(anchor_indices[b].item())
                anchor = labeled_features[anchor_index : anchor_index + 1].detach()
                g_mu, g_sigma = self._compute_alignment_weights(target, anchor, lambda_p)

                if g_mu.abs().max().item() <= self.stat_eps and g_sigma.abs().max().item() <= self.stat_eps:
                    aligned_samples.append(target)
                else:
                    aligned_samples.append(self._align_channels(target, anchor, g_mu, g_sigma))

            aligned_unlabeled = torch.cat(aligned_samples, dim=0)
            if self.labeled_channel_drop_p > 0 and torch.rand(1, device=device).item() > 0.5:
                labeled_features = F.dropout3d(labeled_features, p=self.labeled_channel_drop_p, training=self.training)
            aligned_features.append(torch.cat([labeled_features, aligned_unlabeled], dim=0))

        return aligned_features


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
        lambda_p=0.5,
    ):
        super(VNet, self).__init__()
        self.lambda_p = float(lambda_p)
        self.has_dropout = has_dropout
        self.dataset = dataset

        self.block_one = ConvBlock(1, n_channels, n_filters, normalization=normalization)
        self.block_one_dw = DownsamplingConvBlock(n_filters, 2 * n_filters, normalization=normalization)

        self.block_two = ConvBlock(2, n_filters * 2, n_filters * 2, normalization=normalization)
        self.block_two_dw = DownsamplingConvBlock(n_filters * 2, n_filters * 4, normalization=normalization)

        self.block_three = ConvBlock(3, n_filters * 4, n_filters * 4, normalization=normalization)
        self.block_three_dw = DownsamplingConvBlock(n_filters * 4, n_filters * 8, normalization=normalization)

        self.block_four = ConvBlock(3, n_filters * 8, n_filters * 8, normalization=normalization)
        self.block_four_dw = DownsamplingConvBlock(n_filters * 8, n_filters * 16, normalization=normalization)

        self.block_five = ConvBlock(3, n_filters * 16, n_filters * 16, normalization=normalization)
        self.block_five_up = UpsamplingDeconvBlock(n_filters * 16, n_filters * 8, normalization=normalization)

        self.block_six = ConvBlock(3, n_filters * 8, n_filters * 8, normalization=normalization)
        self.block_six_up = UpsamplingDeconvBlock(n_filters * 8, n_filters * 4, normalization=normalization)

        self.block_seven = ConvBlock(3, n_filters * 4, n_filters * 4, normalization=normalization)
        self.block_seven_up = UpsamplingDeconvBlock(n_filters * 4, n_filters * 2, normalization=normalization)

        self.block_eight = ConvBlock(2, n_filters * 2, n_filters * 2, normalization=normalization)
        self.block_eight_up = UpsamplingDeconvBlock(n_filters * 2, n_filters, normalization=normalization)

        self.block_nine = ConvBlock(1, n_filters, n_filters, normalization=normalization)
        self.out_conv = nn.Conv3d(n_filters, n_classes, 1, padding=0)

        self.dropout = nn.Dropout3d(p=0.5, inplace=False)


        self.out_conv_2 = nn.Conv3d(n_filters * 2, n_classes, 1, padding=0)
        self.out_conv_3 = nn.Conv3d(n_filters * 4, n_classes, 1, padding=0)
        self.out_conv_4 = nn.Conv3d(n_filters * 8, n_classes, 1, padding=0)

        self.dasa = DASA3D(stat_eps=1e-6, labeled_channel_drop_p=0.2, selected_layers=[0, 1, 2, 3], tau_g=tau_g)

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

    def decoder(self, features, labeled_bs, lambda_p):
        features = list(features)
        if self.training and labeled_bs > 0:
            features[:-1] = self.dasa(features[:-1], labeled_bs, lambda_p)

        x1, x2, x3, x4, x5 = features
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

        return self.out_conv(x9)

    def forward(self, x, x_u=None):
        labeled_bs = 0 if x_u is None else x.size(0)
        if x_u is not None:
            x = torch.cat([x, x_u], dim=0)
        features = self.encoder(x)
        return self.decoder(features, labeled_bs, self.lambda_p)


if __name__ == "__main__":
    x = torch.randn(4, 1, 96, 96, 96).cuda()
    model = VNet(n_channels=1, n_classes=2, normalization="batchnorm", has_dropout=True).cuda()
    print(model(x[:2], x[2:]).shape)
