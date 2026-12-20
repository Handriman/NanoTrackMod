import torch
import torch.nn as nn
import math  

class BAN(nn.Module):
    def __init__(self):
        super(BAN, self).__init__()

    def forward(self, z_f, x_f):
        raise NotImplementedError

import torch.nn.functional as F

def xcorr_fast(x, kernel):
    """group conv2d to calculate cross correlation, fast version
    """
    batch = kernel.size()[0]
    pk = kernel.view(-1, x.size()[1], kernel.size()[2], kernel.size()[3])
    px = x.view(1, -1, x.size()[2], x.size()[3])
    po = F.conv2d(px, pk, groups=batch)
    po = po.view(batch, -1, po.size()[2], po.size()[3]) 
    return po 

class UPChannelBAN(BAN):
    def __init__(self, feature_in=256, cls_out_channels=2):
        super(UPChannelBAN, self).__init__()

        cls_output = cls_out_channels
        loc_output = 4 
        
        self.template_cls_conv = nn.Conv2d(feature_in, 
                feature_in * cls_output, kernel_size=3)
        self.template_loc_conv = nn.Conv2d(feature_in, 
                feature_in * loc_output, kernel_size=3)

        self.search_cls_conv = nn.Conv2d(feature_in, 
                feature_in, kernel_size=3)
        self.search_loc_conv = nn.Conv2d(feature_in, 
                feature_in, kernel_size=3)

        self.loc_adjust = nn.Conv2d(loc_output, loc_output, kernel_size=1)

    def forward(self, z_f, x_f):
        cls_kernel = self.template_cls_conv(z_f)
        loc_kernel = self.template_loc_conv(z_f)

        cls_feature = self.search_cls_conv(x_f)
        loc_feature = self.search_loc_conv(x_f)

        cls = xcorr_fast(cls_feature, cls_kernel)
        loc = self.loc_adjust(xcorr_fast(loc_feature, loc_kernel))
        return cls, loc

def xcorr_depthwise(x, kernel): 
    """depthwise cross correlation
    """
    batch = kernel.size(0)  
    channel = kernel.size(1) 
    x = x.view(1, batch*channel, x.size(2), x.size(3)) 
    kernel = kernel.view(batch*channel, 1, kernel.size(2), kernel.size(3))  
    out = F.conv2d(x, kernel,padding=1,groups=batch*channel)
    out = out.view(batch, channel, out.size(2), out.size(3)) 

    return out

class DepthwiseXCorr(nn.Module): 
    def __init__(self, in_channels,  out_channels, kernel_size=3):
        super(DepthwiseXCorr, self).__init__()

        self.conv_kernel = nn.Sequential(
                # pw 
                nn.Conv2d(in_channels,out_channels, kernel_size=1, stride=1),
                nn.BatchNorm2d(out_channels) 
                )
        
        self.conv_search = nn.Sequential(
                # pw 
                nn.Conv2d(in_channels,out_channels, kernel_size=1, stride=1),
                nn.BatchNorm2d(out_channels),
                ) 
        
        for modules in [self.conv_kernel, self.conv_search]:
            for m in modules.modules():
                if isinstance(m, nn.Conv2d):
                    n = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
                    m.weight.data.normal_(0, math.sqrt(2. / n))
                    if m.bias is not None:
                        m.bias.data.zero_()
                elif isinstance(m, nn.BatchNorm2d):
                    m.weight.data.fill_(1)
                    m.bias.data.zero_()
                elif isinstance(m, nn.Linear):
                    m.weight.data.normal_(0, 0.01)
                    m.bias.data.zero_() 

    def forward(self, kernel, search):
        kernel = self.conv_kernel(kernel) # 
        search = self.conv_search(search) # 1,96, 16, 16
        feature = xcorr_depthwise(search, kernel) 
        return feature 

class CAModule(nn.Module):
    """Channel attention module"""

    def __init__(self, channels=64, reduction=1):
        super(CAModule, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc1 = nn.Conv2d(channels, channels // reduction, kernel_size=1,
                             padding=0)
        self.relu = nn.ReLU(inplace=True)
        self.fc2 = nn.Conv2d(channels // reduction, channels, kernel_size=1,
                             padding=0)
        self.sigmoid = nn.Sigmoid() 

    def forward(self, x):
        module_input = x
        x = self.avg_pool(x)
        x = self.fc1(x)
        x = self.relu(x)
        x = self.fc2(x)
        x = self.sigmoid(x)
        return module_input * x

class SEBlock(nn.Module):
    def __init__(self, channels, reduction=4):
        super(SEBlock, self).__init__()
        hidden_channels = channels // reduction

        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Conv2d(channels, hidden_channels, kernel_size=1, padding=0),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_channels, channels, kernel_size=1, padding=0),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return x * self.fc(self.avg_pool(x))

class HSigmoid(nn.Module):
    def __init__(self):
        super(HSigmoid, self).__init__()

    def forward(self, x):
        return F.relu6(x + 3, inplace=True) / 6

class HSwish(nn.Module):
    def __init__(self):
        super(HSwish, self).__init__()
        self.h_sigmoid = HSigmoid()

    def forward(self, x):
        return x * self.h_sigmoid(x)

class CoordAttention(nn.Module):
    def __init__(self, channels, reduction=4):
        super(CoordAttention, self).__init__()
        hidden_channels = max(8, channels // reduction)

        self.conv1 = nn.Conv2d(channels, hidden_channels, kernel_size=1, stride=1, padding=0)
        self.bn1 = nn.BatchNorm2d(hidden_channels)
        self.act = HSwish()

        self.conv_h = nn.Conv2d(hidden_channels, channels, kernel_size=1, stride=1, padding=0)
        self.conv_w = nn.Conv2d(hidden_channels, channels, kernel_size=1, stride=1, padding=0)

    def forward(self, x):
        identity = x
        h, w = x.size(2), x.size(3)

        x_h = x.mean(dim=3, keepdim=True)
        x_w = x.mean(dim=2, keepdim=True).permute(0, 1, 3, 2)

        y = torch.cat([x_h, x_w], dim=2)
        y = self.conv1(y)
        y = self.bn1(y)
        y = self.act(y)

        x_h, x_w = torch.split(y, [h, w], dim=2)
        x_w = x_w.permute(0, 1, 3, 2)

        a_h = self.conv_h(x_h).sigmoid()
        a_w = self.conv_w(x_w).sigmoid()

        return identity * a_h * a_w

class ResidualCoordAttention(nn.Module):
    def __init__(self, channels, reduction=4):
        super(ResidualCoordAttention, self).__init__()
        hidden_channels = max(8, channels // reduction)

        self.conv1 = nn.Conv2d(channels, hidden_channels, kernel_size=1, stride=1, padding=0)
        self.bn1 = nn.BatchNorm2d(hidden_channels)
        self.act = HSwish()

        self.conv_h = nn.Conv2d(hidden_channels, channels, kernel_size=1, stride=1, padding=0)
        self.conv_w = nn.Conv2d(hidden_channels, channels, kernel_size=1, stride=1, padding=0)
        self.gamma = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        identity = x
        h, w = x.size(2), x.size(3)

        x_h = x.mean(dim=3, keepdim=True)
        x_w = x.mean(dim=2, keepdim=True).permute(0, 1, 3, 2)

        y = torch.cat([x_h, x_w], dim=2)
        y = self.conv1(y)
        y = self.bn1(y)
        y = self.act(y)

        x_h, x_w = torch.split(y, [h, w], dim=2)
        x_w = x_w.permute(0, 1, 3, 2)

        a_h = self.conv_h(x_h).sigmoid()
        a_w = self.conv_w(x_w).sigmoid()

        return identity + self.gamma * (identity * a_h * a_w)

def xcorr_pixelwise(x,kernel): #z=kernel 
    """Pixel-wise correlation (implementation by matrix multiplication)
    The speed is faster because the computation is vectorized"""
    b, c, h, w = x.size() 
    kernel_mat = kernel.view((b, c, -1)).transpose(1, 2)  # (b, hz * wz, c) # 1,64,96
    x_mat = x.view((b, c, -1))  # (b, c, hx * wx) # 1, 96, 256 
    return torch.matmul(kernel_mat, x_mat).view((b, -1, h, w))  # (b, hz * wz, hx * wx) --> (b, hz * wz, hx, wx)

class PixelwiseXCorr(nn.Module): 
    def __init__(self, in_channels,  out_channels, kernel_size=3):
        super(PixelwiseXCorr, self).__init__()

        channels = 64

        self.CA_layer = CAModule(channels)

        self.conv_kernel = nn.Sequential(
                #  pw 
                nn.Conv2d(in_channels,out_channels, kernel_size=1, stride=1),
                nn.BatchNorm2d(out_channels) 
                )
        
        self.conv_search = nn.Sequential(
                # pw 
                nn.Conv2d(in_channels,out_channels, kernel_size=1, stride=1),
                nn.BatchNorm2d(out_channels),
                ) 

        self.conv = nn.Sequential(
            # dw
            nn.Conv2d(channels, channels, kernel_size=2, groups=channels,bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU6(inplace=True),
            # pw 
            nn.Conv2d(channels, channels, kernel_size=1, stride=1),
            nn.BatchNorm2d(channels),
        )

        for modules in [self.conv_kernel, self.conv_search, self.conv]:
            for m in modules.modules():
                if isinstance(m, nn.Conv2d):
                    n = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
                    m.weight.data.normal_(0, math.sqrt(2. / n))
                    if m.bias is not None:
                        m.bias.data.zero_()
                elif isinstance(m, nn.BatchNorm2d):
                    m.weight.data.fill_(1)
                    m.bias.data.zero_()
                elif isinstance(m, nn.Linear):
                    m.weight.data.normal_(0, 0.01)
                    m.bias.data.zero_() 

    def forward(self, kernel, search):  

        kernel=self.conv_kernel(kernel)
        search=self.conv_search(search)
        
        feature = xcorr_pixelwise(search,kernel) #
       
        corr = self.CA_layer(feature) 
        
        corr=self.conv(corr) 

        return corr

class DepthwiseBAN(BAN): 
    def __init__(self, in_channels=96, out_channels=96, weighted=False):
        super(DepthwiseBAN, self).__init__()

        self.corr_dw_reg = DepthwiseXCorr(in_channels, out_channels)
        self.corr_pw_reg = PixelwiseXCorr(in_channels, out_channels)

        self.corr_dw_cls = DepthwiseXCorr(in_channels, out_channels)
        self.corr_pw_cls = PixelwiseXCorr(in_channels, out_channels)
        
        cls_tower = []
        bbox_tower = [] 
        
        #------------------------------------------------------cls-----------------------------------------------------#
        for i in range(6):  # 
            # dw
            cls_tower.append(nn.Conv2d(in_channels, in_channels, kernel_size=3, stride=1, padding=1, groups=in_channels, bias=False))
            cls_tower.append(nn.BatchNorm2d(in_channels))
            cls_tower.append(nn.ReLU6(inplace=True))

            # pw-linear 
            cls_tower.append(nn.Conv2d(in_channels,in_channels, kernel_size=1, stride=1, padding=0, bias=False))
            cls_tower.append(nn.BatchNorm2d(in_channels))
        
        #------------------------------------------------------box-----------------------------------------------------#
        for i in range(6): 
            # dw 
            bbox_tower.append(nn.Conv2d(in_channels, in_channels, kernel_size=3, stride=1, padding=1, groups=in_channels, bias=False))
            bbox_tower.append(nn.BatchNorm2d(in_channels))
            bbox_tower.append(nn.ReLU6(inplace=True))

            # pw-linear  
            bbox_tower.append(nn.Conv2d(in_channels,in_channels, kernel_size=1, stride=1, padding=0, bias=False))
            bbox_tower.append(nn.BatchNorm2d(in_channels))

        self.add_module('cls_tower', nn.Sequential(*cls_tower))
        self.add_module('bbox_tower', nn.Sequential(*bbox_tower))

        self.cls_logits =nn.Sequential(
            nn.Conv2d(in_channels,  2, kernel_size=1, stride=1, padding=0),    
        ) 
        
        self.bbox_pred =nn.Sequential( 
            nn.Conv2d(in_channels, 4, kernel_size=1, stride=1, padding=0),
        )

        self.down_reg = nn.Sequential( 
            nn.Conv2d(in_channels+64, in_channels, kernel_size=1, stride=1, padding=0),
        )

        self.down_cls = nn.Sequential( 
            nn.Conv2d(in_channels+64, in_channels, kernel_size=1, stride=1, padding=0),
        )

        for modules in [self.cls_tower, self.bbox_tower,
                        self.cls_logits, self.bbox_pred,self.down_cls,self.down_reg]:
            for m in modules.modules():
                if isinstance(m, nn.Conv2d):
                    n = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
                    m.weight.data.normal_(0, math.sqrt(2. / n))
                    if m.bias is not None:
                        m.bias.data.zero_()
                elif isinstance(m, nn.BatchNorm2d):
                    m.weight.data.fill_(1) 
                    m.bias.data.zero_()
                elif isinstance(m, nn.Linear): 
                    m.weight.data.normal_(0, 0.01) 
                    m.bias.data.zero_()

    def crop(self,x):
        if x.size(3) >4: 
            l = 2
            r = l + 4 
            x = x[:, :, l:r, l:r]
        return x 

    def forward(self, z_f, x_f): 

        crop_z_f=self.crop(z_f)
       
        x_pw_reg = self.corr_pw_reg(z_f, x_f) #
        x_pw_cls = self.corr_pw_cls(z_f, x_f) # 
        
        x_dw_reg = self.corr_dw_reg(crop_z_f, x_f)
        x_dw_cls = self.corr_dw_cls(crop_z_f, x_f) 

        x_reg = self.down_reg(torch.cat((x_pw_reg,x_dw_reg), 1))
        x_cls = self.down_cls(torch.cat((x_pw_cls,x_dw_cls), 1))
        
        cls_tower = self.cls_tower(x_cls)
        logits = self.cls_logits(cls_tower)

        bbox_tower=self.bbox_tower(x_reg)
        bbox_reg=self.bbox_pred(bbox_tower)
        bbox_reg = torch.exp(torch.clamp(bbox_reg, min=-10, max=10))
        
        return logits, bbox_reg


def _make_dwconv_tower(channels, num_blocks):
    """Build the same DWConv block used by the original DepthwiseBAN."""
    layers = []
    for _ in range(num_blocks):
        layers.extend([
            nn.Conv2d(channels, channels, kernel_size=3, stride=1,
                      padding=1, groups=channels, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU6(inplace=True),
            nn.Conv2d(channels, channels, kernel_size=1, stride=1,
                      padding=0, bias=False),
            nn.BatchNorm2d(channels),
        ])
    return nn.Sequential(*layers)


class LiteDepthwiseBAN(BAN):
    """A narrow two-block DepthwiseBAN branch for the level-8 feature."""

    def __init__(self, in_channels=48, out_channels=48, num_blocks=2):
        super(LiteDepthwiseBAN, self).__init__()
        if in_channels != out_channels:
            raise ValueError('LiteDepthwiseBAN does not expand channels')
        if num_blocks < 1:
            raise ValueError('num_blocks must be at least 1')

        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.num_blocks = int(num_blocks)
        self.corr_dw_reg = DepthwiseXCorr(in_channels, out_channels)
        self.corr_pw_reg = PixelwiseXCorr(in_channels, out_channels)
        self.corr_dw_cls = DepthwiseXCorr(in_channels, out_channels)
        self.corr_pw_cls = PixelwiseXCorr(in_channels, out_channels)

        # PixelwiseXCorr always emits 64 channels; the depthwise path emits
        # out_channels. For the intended 48-channel branch this is 112 -> 48.
        combined_channels = out_channels + 64
        self.down_reg = nn.Sequential(nn.Conv2d(
            combined_channels, out_channels, kernel_size=1))
        self.down_cls = nn.Sequential(nn.Conv2d(
            combined_channels, out_channels, kernel_size=1))
        self.cls_tower = _make_dwconv_tower(out_channels, num_blocks)
        self.bbox_tower = _make_dwconv_tower(out_channels, num_blocks)
        self.cls_aux = nn.Conv2d(out_channels, 2, kernel_size=1)
        self.loc_aux = nn.Conv2d(out_channels, 4, kernel_size=1)

        for module in (self.down_reg, self.down_cls, self.cls_tower,
                       self.bbox_tower, self.cls_aux, self.loc_aux):
            for layer in module.modules():
                if isinstance(layer, nn.Conv2d):
                    n = layer.kernel_size[0] * layer.kernel_size[1] * \
                        layer.out_channels
                    layer.weight.data.normal_(0, math.sqrt(2. / n))
                    if layer.bias is not None:
                        layer.bias.data.zero_()
                elif isinstance(layer, nn.BatchNorm2d):
                    layer.weight.data.fill_(1)
                    layer.bias.data.zero_()

    @staticmethod
    def crop(x):
        if torch.jit.is_tracing() or torch.onnx.is_in_onnx_export():
            return x[:, :, 2:6, 2:6]
        if x.size(3) > 4:
            return x[:, :, 2:6, 2:6]
        return x

    def forward(self, z_f, x_f):
        crop_z_f = self.crop(z_f)
        x_pw_reg = self.corr_pw_reg(z_f, x_f)
        x_pw_cls = self.corr_pw_cls(z_f, x_f)
        x_dw_reg = self.corr_dw_reg(crop_z_f, x_f)
        x_dw_cls = self.corr_dw_cls(crop_z_f, x_f)

        x_reg = self.down_reg(torch.cat((x_pw_reg, x_dw_reg), dim=1))
        x_cls = self.down_cls(torch.cat((x_pw_cls, x_dw_cls), dim=1))
        logits = self.cls_aux(self.cls_tower(x_cls))
        bbox_reg = self.loc_aux(self.bbox_tower(x_reg))
        # Keep bbox arithmetic byte-for-byte equivalent to DepthwiseBAN.
        bbox_reg = torch.exp(torch.clamp(bbox_reg, min=-10, max=10))
        return logits, bbox_reg


class ChannelLayerNorm2d(nn.Module):
    """LayerNorm over channels for NCHW tensors.

    The statistics are deliberately accumulated in FP32.  Keeping the cast
    explicit makes mixed-precision training stable, while an FP32 ONNX export
    folds the no-op casts away.
    """

    def __init__(self, channels, eps=1e-5):
        super(ChannelLayerNorm2d, self).__init__()
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(channels))
        self.bias = nn.Parameter(torch.zeros(channels))

    def forward(self, x):
        if x.dtype == torch.float32:
            mean = x.mean(dim=1, keepdim=True)
            variance = (x - mean).pow(2).mean(dim=1, keepdim=True)
            normalized = (x - mean) * torch.rsqrt(variance + self.eps)
            return normalized * self.weight.view(1, -1, 1, 1) + \
                self.bias.view(1, -1, 1, 1)

        input_dtype = x.dtype
        x_float = x.float()
        mean = x_float.mean(dim=1, keepdim=True)
        variance = (x_float - mean).pow(2).mean(dim=1, keepdim=True)
        normalized = (x_float - mean) * torch.rsqrt(variance + self.eps)
        normalized = normalized.to(dtype=input_dtype)
        weight = self.weight.to(dtype=input_dtype).view(1, -1, 1, 1)
        bias = self.bias.to(dtype=input_dtype).view(1, -1, 1, 1)
        return normalized * weight + bias


class ExportableExemplarBlock(nn.Module):
    """Exemplar-transformer block implemented with static expert banks."""

    def __init__(self, channels=48, num_experts=4, query_dim=32,
                 ffn_ratio=2, dropout=0.1, norm_eps=1e-5):
        super(ExportableExemplarBlock, self).__init__()
        if channels < 1 or num_experts < 1 or query_dim < 1:
            raise ValueError(
                'channels, num_experts, and query_dim must be positive')
        if ffn_ratio <= 0:
            raise ValueError('ffn_ratio must be positive')

        self.channels = int(channels)
        self.num_experts = int(num_experts)
        self.query_dim = int(query_dim)
        hidden_channels = int(round(channels * ffn_ratio))
        if hidden_channels < 1:
            raise ValueError('ffn_ratio produces an empty FFN')

        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.query = nn.Conv2d(channels, query_dim, kernel_size=1)
        self.query_relu = nn.ReLU(inplace=False)
        self.keys = nn.Parameter(torch.empty(num_experts, query_dim))
        self.attention_scale = query_dim ** -0.5

        # Expert-major channel layout: [expert0 channels, expert1 channels,
        # ...].  Both convolutions therefore remain ordinary static grouped
        # convolutions in exported graphs.
        bank_channels = num_experts * channels
        self.depthwise_bank = nn.Conv2d(
            bank_channels, bank_channels, kernel_size=3, padding=1,
            groups=bank_channels, bias=False)
        self.depthwise_bn = nn.BatchNorm2d(channels)
        self.depthwise_relu = nn.ReLU(inplace=False)
        self.pointwise_bank = nn.Conv2d(
            bank_channels, bank_channels, kernel_size=1,
            groups=num_experts, bias=False)
        self.pointwise_bn = nn.BatchNorm2d(channels)
        self.pointwise_relu = nn.ReLU(inplace=False)

        self.norm1 = ChannelLayerNorm2d(channels, eps=norm_eps)
        self.ffn = nn.Sequential(
            nn.Conv2d(channels, hidden_channels, kernel_size=1),
            nn.ReLU(inplace=False),
            nn.Dropout(dropout),
            nn.Conv2d(hidden_channels, channels, kernel_size=1),
        )
        self.norm2 = ChannelLayerNorm2d(channels, eps=norm_eps)
        self._last_attention = None
        self.reset_parameters()

    def reset_parameters(self):
        for module in (self.query, self.depthwise_bank,
                       self.pointwise_bank, self.ffn[0], self.ffn[3]):
            nn.init.kaiming_normal_(module.weight, mode='fan_out',
                                    nonlinearity='relu')
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        nn.init.normal_(self.keys, mean=0.0, std=0.02)
        for module in (self.depthwise_bn, self.pointwise_bn):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)
        for module in (self.norm1, self.norm2):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)

    def attention_weights(self, x):
        query = self.query_relu(self.query(self.avg_pool(x)))
        query = query.flatten(1)
        logits = torch.matmul(query, self.keys.t()) * self.attention_scale
        return torch.softmax(logits, dim=1)

    def _mix_experts(self, expert_outputs, attention):
        batch, _, height, width = expert_outputs.shape
        expert_outputs = expert_outputs.reshape(
            batch, self.num_experts, self.channels, height, width)
        return (expert_outputs * attention[:, :, None, None, None]).sum(1)

    def forward(self, x):
        attention = self.attention_weights(x)
        # Diagnostics are intentionally detached and are not part of the
        # module state_dict or the exported dataflow.
        if not torch.jit.is_tracing() and not torch.onnx.is_in_onnx_export():
            self._last_attention = attention.detach()

        repeated = x.repeat(1, self.num_experts, 1, 1)
        depthwise = self.depthwise_bank(repeated)
        depthwise = self._mix_experts(depthwise, attention)
        depthwise = self.depthwise_relu(self.depthwise_bn(depthwise))

        repeated = depthwise.repeat(1, self.num_experts, 1, 1)
        pointwise = self.pointwise_bank(repeated)
        pointwise = self._mix_experts(pointwise, attention)
        pointwise = self.pointwise_relu(self.pointwise_bn(pointwise))

        x = self.norm1(x + pointwise)
        return self.norm2(x + self.ffn(x))

    @staticmethod
    def _mean_pairwise_cosine(weight, num_experts):
        flattened = weight.reshape(num_experts, -1).float()
        flattened = F.normalize(flattened, p=2, dim=1, eps=1e-12)
        similarities = torch.matmul(flattened, flattened.t())
        if num_experts == 1:
            return similarities.new_tensor(1.0)
        mask = torch.triu(
            torch.ones_like(similarities, dtype=torch.bool), diagonal=1)
        return similarities.masked_select(mask).mean()

    def diagnostics(self):
        result = {
            'depthwise_kernel_cosine': self._mean_pairwise_cosine(
                self.depthwise_bank.weight, self.num_experts),
            'pointwise_kernel_cosine': self._mean_pairwise_cosine(
                self.pointwise_bank.weight, self.num_experts),
        }
        if self._last_attention is not None:
            attention = self._last_attention.float()
            mean_weights = attention.mean(dim=0)
            entropy = -(attention * attention.clamp_min(1e-12).log()).sum(1)
            top1 = F.one_hot(
                attention.argmax(dim=1), num_classes=self.num_experts)
            result['attention_entropy'] = entropy.mean()
            for index in range(self.num_experts):
                result['expert{}_mean_weight'.format(index)] = \
                    mean_weights[index]
                result['expert{}_top1_fraction'.format(index)] = \
                    top1[:, index].float().mean()

        gradient_parameters = {
            'keys_grad_norm': self.keys,
            'depthwise_bank_grad_norm': self.depthwise_bank.weight,
            'pointwise_bank_grad_norm': self.pointwise_bank.weight,
        }
        for name, parameter in gradient_parameters.items():
            if parameter.grad is not None:
                result[name] = parameter.grad.detach().float().norm(2)
        return result


class DepthwiseBANET(BAN):
    """DepthwiseBAN correlations followed by independent ET branches."""

    def __init__(self, in_channels=96, out_channels=96, et_channels=48,
                 num_blocks=3, num_experts=4, query_dim=32, ffn_ratio=2,
                 dropout=0.1, norm_eps=1e-5, weighted=False):
        super(DepthwiseBANET, self).__init__()
        if num_blocks < 1:
            raise ValueError('num_blocks must be at least 1')

        self.corr_dw_reg = DepthwiseXCorr(in_channels, out_channels)
        self.corr_pw_reg = PixelwiseXCorr(in_channels, out_channels)
        self.corr_dw_cls = DepthwiseXCorr(in_channels, out_channels)
        self.corr_pw_cls = PixelwiseXCorr(in_channels, out_channels)

        combined_channels = out_channels + 64
        self.down_reg = nn.Conv2d(combined_channels, out_channels, 1)
        self.down_cls = nn.Conv2d(combined_channels, out_channels, 1)
        self.reg_projection = nn.Conv2d(out_channels, et_channels, 1)
        self.cls_projection = nn.Conv2d(out_channels, et_channels, 1)

        block_kwargs = dict(
            channels=et_channels, num_experts=num_experts,
            query_dim=query_dim, ffn_ratio=ffn_ratio, dropout=dropout,
            norm_eps=norm_eps)
        self.reg_blocks = nn.ModuleList([
            ExportableExemplarBlock(**block_kwargs)
            for _ in range(num_blocks)
        ])
        self.cls_blocks = nn.ModuleList([
            ExportableExemplarBlock(**block_kwargs)
            for _ in range(num_blocks)
        ])
        self.cls_logits = nn.Conv2d(et_channels, 2, 1)
        self.bbox_pred = nn.Conv2d(et_channels, 4, 1)

        for module in (self.down_reg, self.down_cls,
                       self.reg_projection, self.cls_projection):
            nn.init.kaiming_normal_(module.weight, mode='fan_out',
                                    nonlinearity='relu')
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        for module in (self.cls_logits, self.bbox_pred):
            nn.init.normal_(module.weight, mean=0.0, std=0.01)
            nn.init.zeros_(module.bias)

    @staticmethod
    def crop(x):
        if torch.jit.is_tracing() or torch.onnx.is_in_onnx_export():
            return x[:, :, 2:6, 2:6]
        if x.size(3) > 4:
            x = x[:, :, 2:6, 2:6]
        return x

    def _correlate(self, z_f, x_f, branch):
        crop_z_f = self.crop(z_f)
        corr_pw = getattr(self, 'corr_pw_' + branch)(z_f, x_f)
        corr_dw = getattr(self, 'corr_dw_' + branch)(crop_z_f, x_f)
        return getattr(self, 'down_' + branch)(
            torch.cat((corr_pw, corr_dw), dim=1))

    def forward(self, z_f, x_f):
        x_cls = self.cls_projection(self._correlate(z_f, x_f, 'cls'))
        x_reg = self.reg_projection(self._correlate(z_f, x_f, 'reg'))
        for block in self.cls_blocks:
            x_cls = block(x_cls)
        for block in self.reg_blocks:
            x_reg = block(x_reg)

        logits = self.cls_logits(x_cls)
        bbox_reg = self.bbox_pred(x_reg)
        bbox_reg = torch.exp(torch.clamp(bbox_reg, min=-10, max=10))
        return logits, bbox_reg

    def et_diagnostics(self):
        diagnostics = {}
        for branch_name, blocks in (
                ('cls', self.cls_blocks), ('reg', self.reg_blocks)):
            for index, block in enumerate(blocks):
                prefix = '{}_block{}'.format(branch_name, index)
                for name, value in block.diagnostics().items():
                    diagnostics['{}/{}'.format(prefix, name)] = value
        return diagnostics


class MultiBAN(BAN):
    """Late fusion over fully independent DepthwiseBAN branches."""

    def __init__(self, in_channels=96, out_channels=96, num_branches=2,
                 cls_init_logits=None, loc_init_logits=None,
                 fusion_temperature=1.0, loc_fusion_mode='linear',
                 loc_fusion_epsilon=1e-6,
                 equal_fusion_warmup_epochs=0):
        super(MultiBAN, self).__init__()
        if num_branches < 1:
            raise ValueError('num_branches must be at least 1')
        if fusion_temperature <= 0:
            raise ValueError('fusion_temperature must be positive')
        if loc_fusion_mode not in ('linear', 'log'):
            raise ValueError("loc_fusion_mode must be 'linear' or 'log'")
        if loc_fusion_epsilon <= 0:
            raise ValueError('loc_fusion_epsilon must be positive')
        if equal_fusion_warmup_epochs < 0:
            raise ValueError('equal_fusion_warmup_epochs cannot be negative')

        self.num_branches = num_branches
        self.fusion_temperature = float(fusion_temperature)
        self.loc_fusion_mode = loc_fusion_mode
        self.loc_fusion_epsilon = float(loc_fusion_epsilon)
        self.equal_fusion_warmup_epochs = int(equal_fusion_warmup_epochs)
        self.training_epoch = 0
        self.fusion_mode = 'learned'
        self.branches = nn.ModuleList([
            DepthwiseBAN(in_channels=in_channels, out_channels=out_channels)
            for _ in range(num_branches)
        ])

        if cls_init_logits is None:
            cls_init_logits = [0.0] * num_branches
        if loc_init_logits is None:
            loc_init_logits = [0.0] * num_branches
        if len(cls_init_logits) != num_branches:
            raise ValueError('cls_init_logits must match num_branches')
        if len(loc_init_logits) != num_branches:
            raise ValueError('loc_init_logits must match num_branches')

        self.cls_fusion_logits = nn.Parameter(torch.tensor(
            cls_init_logits, dtype=torch.float32))
        self.loc_fusion_logits = nn.Parameter(torch.tensor(
            loc_init_logits, dtype=torch.float32))

    def _validate_features(self, name, features):
        if torch.is_tensor(features):
            features = [features]
        if not isinstance(features, (list, tuple)):
            raise TypeError('{} features must be a tensor, list, or tuple'.format(
                name))
        if len(features) != self.num_branches:
            raise ValueError('expected {} {} features, got {}'.format(
                self.num_branches, name, len(features)))
        return features

    def fusion_weights(self):
        use_equal_warmup = self.training and \
            self.training_epoch < self.equal_fusion_warmup_epochs
        if self.fusion_mode == 'equal' or use_equal_warmup:
            weights = torch.full_like(
                self.cls_fusion_logits, 1.0 / self.num_branches)
            return weights, torch.full_like(
                self.loc_fusion_logits, 1.0 / self.num_branches)
        if self.fusion_mode.startswith('branch'):
            index = int(self.fusion_mode[len('branch'):])
            cls_weights = torch.zeros_like(self.cls_fusion_logits)
            loc_weights = torch.zeros_like(self.loc_fusion_logits)
            cls_weights[index] = 1.0
            loc_weights[index] = 1.0
            return cls_weights, loc_weights
        return (
            torch.softmax(self.cls_fusion_logits /
                          self.fusion_temperature, dim=0),
            torch.softmax(self.loc_fusion_logits /
                          self.fusion_temperature, dim=0),
        )

    def set_fusion_mode(self, mode):
        valid_modes = ['learned', 'equal'] + [
            'branch{}'.format(index) for index in range(self.num_branches)]
        if mode not in valid_modes:
            raise ValueError('fusion mode must be one of {}'.format(
                valid_modes))
        self.fusion_mode = mode

    def set_epoch(self, epoch):
        self.training_epoch = int(epoch)

    def forward_branches(self, z_features, x_features):
        z_features = self._validate_features('template', z_features)
        x_features = self._validate_features('search', x_features)

        cls_outputs = []
        loc_outputs = []
        output_size = None
        for index, (branch, z_feature, x_feature) in enumerate(zip(
                self.branches, z_features, x_features)):
            cls_i, loc_i = branch(z_feature, x_feature)
            if output_size is None:
                output_size = cls_i.size()[-2:]
            if not torch.jit.is_tracing() and (
                    cls_i.size()[-2:] != output_size or
                    loc_i.size()[-2:] != output_size):
                raise ValueError(
                    'MultiBAN branch {} output size does not match {}'.format(
                        index, output_size))
            cls_outputs.append(cls_i)
            loc_outputs.append(loc_i)
        return cls_outputs, loc_outputs

    def _fuse(self, cls_outputs, loc_outputs):
        cls_weights, loc_weights = self.fusion_weights()
        cls = cls_outputs[0] * cls_weights[0]
        for index in range(1, self.num_branches):
            cls = cls + cls_outputs[index] * cls_weights[index]

        if self.loc_fusion_mode == 'linear':
            loc = loc_outputs[0] * loc_weights[0]
            for index in range(1, self.num_branches):
                loc = loc + loc_outputs[index] * loc_weights[index]
        else:
            loc = torch.log(loc_outputs[0] + self.loc_fusion_epsilon) * \
                loc_weights[0]
            for index in range(1, self.num_branches):
                loc = loc + torch.log(
                    loc_outputs[index] + self.loc_fusion_epsilon) * \
                    loc_weights[index]
            loc = torch.exp(loc)
        return cls, loc

    def diagnostics(self, z_features=None, x_features=None):
        cls_weights, loc_weights = self.fusion_weights()
        diagnostics = {
            'cls_weights': cls_weights,
            'loc_weights': loc_weights,
            'cls_entropy': -(cls_weights * torch.log(
                cls_weights.clamp_min(1e-12))).sum(),
            'loc_entropy': -(loc_weights * torch.log(
                loc_weights.clamp_min(1e-12))).sum(),
            'cls_logit_gap': self.cls_fusion_logits.max() -
                self.cls_fusion_logits.min(),
            'loc_logit_gap': self.loc_fusion_logits.max() -
                self.loc_fusion_logits.min(),
        }
        if z_features is not None or x_features is not None:
            if z_features is None or x_features is None:
                raise ValueError(
                    'z_features and x_features must be provided together')
            cls_outputs, loc_outputs = self.forward_branches(
                z_features, x_features)
            cls, loc = self._fuse(cls_outputs, loc_outputs)
            diagnostics.update({
                'cls_outputs': cls_outputs,
                'loc_outputs': loc_outputs,
                'cls': cls,
                'loc': loc,
            })
        return diagnostics

    def forward(self, z_features, x_features):
        cls_outputs, loc_outputs = self.forward_branches(
            z_features, x_features)
        return self._fuse(cls_outputs, loc_outputs)


class MultiBANLite(MultiBAN):
    """Level-8 Lite branch followed by an unchanged level-9 full branch."""

    def __init__(self, aux_width=48, aux_blocks=2, main_width=96,
                 cls_init_logits=None, loc_init_logits=None,
                 fusion_temperature=1.0, loc_fusion_mode='linear',
                 loc_fusion_epsilon=1e-6):
        if cls_init_logits is None:
            cls_init_logits = [-0.42364893, 0.42364893]
        if loc_init_logits is None:
            loc_init_logits = [-0.42364893, 0.42364893]
        super(MultiBANLite, self).__init__(
            in_channels=main_width, out_channels=main_width,
            num_branches=2, cls_init_logits=cls_init_logits,
            loc_init_logits=loc_init_logits,
            fusion_temperature=fusion_temperature,
            loc_fusion_mode=loc_fusion_mode,
            loc_fusion_epsilon=loc_fusion_epsilon,
            equal_fusion_warmup_epochs=0)
        self.aux_width = int(aux_width)
        self.aux_blocks = int(aux_blocks)
        self.main_width = int(main_width)
        # branch1 created by MultiBAN remains the ordinary, unmodified
        # DepthwiseBAN(main_width, main_width).
        self.branches[0] = LiteDepthwiseBAN(
            in_channels=aux_width, out_channels=aux_width,
            num_blocks=aux_blocks)

class DepthwiseBANSE(DepthwiseBAN):
    def __init__(self, in_channels=96, out_channels=96, weighted=False):
        super(DepthwiseBANSE, self).__init__(in_channels, out_channels, weighted)

        self.se_reg = SEBlock(in_channels, reduction=4)
        self.se_cls = SEBlock(in_channels, reduction=4)

        for modules in [self.se_reg, self.se_cls]:
            for m in modules.modules():
                if isinstance(m, nn.Conv2d):
                    n = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
                    m.weight.data.normal_(0, math.sqrt(2. / n))
                    if m.bias is not None:
                        m.bias.data.zero_()

    def forward(self, z_f, x_f):

        crop_z_f = self.crop(z_f)

        x_pw_reg = self.corr_pw_reg(z_f, x_f)
        x_pw_cls = self.corr_pw_cls(z_f, x_f)

        x_dw_reg = self.corr_dw_reg(crop_z_f, x_f)
        x_dw_cls = self.corr_dw_cls(crop_z_f, x_f)

        x_reg = self.down_reg(torch.cat((x_pw_reg, x_dw_reg), 1))
        x_cls = self.down_cls(torch.cat((x_pw_cls, x_dw_cls), 1))

        x_reg = self.se_reg(x_reg)
        x_cls = self.se_cls(x_cls)

        cls_tower = self.cls_tower(x_cls)
        logits = self.cls_logits(cls_tower)

        bbox_tower = self.bbox_tower(x_reg)
        bbox_reg = self.bbox_pred(bbox_tower)
        bbox_reg = torch.exp(torch.clamp(bbox_reg, min=-10, max=10))

        return logits, bbox_reg

class DepthwiseBANCoordAtt(DepthwiseBAN):
    def __init__(self, in_channels=96, out_channels=96, weighted=False):
        super(DepthwiseBANCoordAtt, self).__init__(in_channels, out_channels, weighted)

        self.coord_reg = CoordAttention(in_channels, reduction=4)
        self.coord_cls = CoordAttention(in_channels, reduction=4)

        for modules in [self.coord_reg, self.coord_cls]:
            for m in modules.modules():
                if isinstance(m, nn.Conv2d):
                    n = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
                    m.weight.data.normal_(0, math.sqrt(2. / n))
                    if m.bias is not None:
                        m.bias.data.zero_()
                elif isinstance(m, nn.BatchNorm2d):
                    m.weight.data.fill_(1)
                    m.bias.data.zero_()

    def forward(self, z_f, x_f):

        crop_z_f = self.crop(z_f)

        x_pw_reg = self.corr_pw_reg(z_f, x_f)
        x_pw_cls = self.corr_pw_cls(z_f, x_f)

        x_dw_reg = self.corr_dw_reg(crop_z_f, x_f)
        x_dw_cls = self.corr_dw_cls(crop_z_f, x_f)

        x_reg = self.down_reg(torch.cat((x_pw_reg, x_dw_reg), 1))
        x_cls = self.down_cls(torch.cat((x_pw_cls, x_dw_cls), 1))

        x_reg = self.coord_reg(x_reg)
        x_cls = self.coord_cls(x_cls)

        cls_tower = self.cls_tower(x_cls)
        logits = self.cls_logits(cls_tower)

        bbox_tower = self.bbox_tower(x_reg)
        bbox_reg = self.bbox_pred(bbox_tower)
        bbox_reg = torch.exp(torch.clamp(bbox_reg, min=-10, max=10))

        return logits, bbox_reg

class DepthwiseBANCoordAttResidual(DepthwiseBAN):
    def __init__(self, in_channels=96, out_channels=96, weighted=False):
        super(DepthwiseBANCoordAttResidual, self).__init__(in_channels, out_channels, weighted)

        self.coord_reg = ResidualCoordAttention(in_channels, reduction=4)
        self.coord_cls = ResidualCoordAttention(in_channels, reduction=4)

        for modules in [self.coord_reg, self.coord_cls]:
            for m in modules.modules():
                if isinstance(m, nn.Conv2d):
                    n = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
                    m.weight.data.normal_(0, math.sqrt(2. / n))
                    if m.bias is not None:
                        m.bias.data.zero_()
                elif isinstance(m, nn.BatchNorm2d):
                    m.weight.data.fill_(1)
                    m.bias.data.zero_()

    def forward(self, z_f, x_f):

        crop_z_f = self.crop(z_f)

        x_pw_reg = self.corr_pw_reg(z_f, x_f)
        x_pw_cls = self.corr_pw_cls(z_f, x_f)

        x_dw_reg = self.corr_dw_reg(crop_z_f, x_f)
        x_dw_cls = self.corr_dw_cls(crop_z_f, x_f)

        x_reg = self.down_reg(torch.cat((x_pw_reg, x_dw_reg), 1))
        x_cls = self.down_cls(torch.cat((x_pw_cls, x_dw_cls), 1))

        x_reg = self.coord_reg(x_reg)
        x_cls = self.coord_cls(x_cls)

        cls_tower = self.cls_tower(x_cls)
        logits = self.cls_logits(cls_tower)

        bbox_tower = self.bbox_tower(x_reg)
        bbox_reg = self.bbox_pred(bbox_tower)
        bbox_reg = torch.exp(torch.clamp(bbox_reg, min=-10, max=10))

        return logits, bbox_reg
