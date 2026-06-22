import os
import sys
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

# 1. 优先处理路径（必须在导入自定义包之前）
local_path = '/root/autodl-tmp/MM-BSN'
if local_path not in sys.path:
    sys.path.insert(0, local_path)

# 2. 统一导入新模型
try:
    from depth_anything_v2.dpt import DepthAnythingV2
except ImportError:
    print("Warning: depth_anything_v2 module not found at the specified path.")

# 3. 导入你的掩膜卷积（需要确认 masks.py 已按要求修改）
from .masks import CentralMaskedConv2d, RowMaskedConv2d, ColMaskedConv2d, \
    SzMaskedConv2d, fSzMaskedConv2d, angle45MaskedConv2d, \
    angle135MaskedConv2d, chaMaskedConv2d, fchaMaskedConv2d, huiMaskedConv2d, \
    CornersMaskedConv2d


# ==========================================
# 语义注入器 (SPADE架构) - 替换原FiLM
# ==========================================
class SPADEInjector(nn.Module):
    """
    SPADE (Spatially-Adaptive Denormalization) 模块
    逻辑: 1. 对去噪特征做 InstanceNorm (抹平噪声)
         2. 从语义特征生成像素级 Gamma 和 Beta
         3. 执行 Norm(x) * Gamma + Beta
    """
    def __init__(self, in_ch, sem_dim=384):
        super().__init__()
        
        # 1. 归一化层：SPADE 的核心，affine=False 因为缩放和平移由语义支路提供
        self.norm = nn.InstanceNorm2d(in_ch, affine=False, eps=1e-5)  # <-- 修改点 3
        
        # 2. 语义参数生成支路 (2层卷积)
        # 第一层建议用 3x3 卷积，以捕获语义图的空间上下文
        hidden_dim = in_ch
        self.mlp_shared = nn.Sequential(
            nn.Conv2d(sem_dim, hidden_dim, kernel_size=3, padding=1),
            nn.GELU()
        )
        # 第二层用 1x1 卷积生成像素级的 Gamma 和 Beta
        self.mlp_gamma = nn.Conv2d(hidden_dim, in_ch, kernel_size=1)
        self.mlp_beta = nn.Conv2d(hidden_dim, in_ch, kernel_size=1)
        
        self._init_weights()

    def _init_weights(self):
        # 初始化，保证模型训练初期输出稳定
        nn.init.kaiming_normal_(self.mlp_gamma.weight, nonlinearity='linear')
        nn.init.kaiming_normal_(self.mlp_beta.weight, nonlinearity='linear')
        nn.init.constant_(self.mlp_gamma.bias, 1.0)
        nn.init.constant_(self.mlp_beta.bias, 0.0)

    def forward(self, x, f_semantic):
        if f_semantic is None:
            return x
        
        # --- [1. 动态对齐] --- 
        # 保留你优秀的插值逻辑，确保语义图和当前特征图大小一致
        if f_semantic.shape[2:] != x.shape[2:]:
            f_semantic = F.interpolate(f_semantic, size=x.shape[2:], 
                                      mode='bilinear', align_corners=False)
        
        # --- [2. 归一化去噪支路] ---
        # 这一步抹平了斑点噪声带来的剧烈激活波动
        x_norm = self.norm(x)
        
        # --- [3. 生成空间自适应参数] ---
        shared = self.mlp_shared(f_semantic)
        gamma = self.mlp_gamma(shared)
        beta = self.mlp_beta(shared)
        
        # --- [4. 执行自适应去正态化] ---
        # 利用几何先验把结构“画”回到被抹平的特征图上
        return x_norm * gamma + beta


# ==========================================
# 深层维纳滤波块 (Deep Wiener Block) 
# ==========================================
class DeepWienerBlock(nn.Module):
    """
    实现物理驱动的自适应增益控制 (智能阀门)
    Gain H = S^2 / (S^2 + N^2 + eps)
    """
    def __init__(self, stride, in_ch, sem_dim=384):
        super().__init__()
        # --- 【修正点】用标准 Same-Padding 公式，消除膨胀卷积引发的尺寸坍缩 ---
        k_size = 2 * stride - 1
        pad = (k_size - 1) * stride // 2
        
        self.body = nn.Sequential(
            nn.Conv2d(in_ch, in_ch, kernel_size=k_size, stride=1, 
                      padding=pad, dilation=stride, bias=False), 
            nn.ReLU(inplace=True),
            nn.Conv2d(in_ch, in_ch, kernel_size=1)
        )
        
        # --- [棋盘稀疏掩膜定义 - Expert 3/4 专用] ---
        self.register_buffer('checker_mask', None)
        if stride == 3: 
            # 5x5 棋盘格：(i+j)为偶数且非中心
            mask = torch.tensor([
                [1, 0, 1, 0, 1],
                [0, 1, 0, 1, 0],
                [1, 0, 0, 0, 1],
                [0, 1, 0, 1, 0],
                [1, 0, 1, 0, 1]
            ]).float()
            self.register_buffer('checker_mask', mask.view(1, 1, 5, 5))
        
        hidden_dim = in_ch // 2
        
        # 2. 信号功率估计 (S-Branch): 3x3 卷积捕捉几何形状
        self.s_estimator = nn.Sequential(
            nn.Conv2d(sem_dim, hidden_dim, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_dim, in_ch, kernel_size=1)
        )
        
        # 3. 噪声功率估计 (N-Branch): 1x1 卷积保持噪声独立性
        self.n_estimator = nn.Sequential(
            nn.Conv2d(in_ch, hidden_dim, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_dim, in_ch, kernel_size=1)   # ✅ 正确
        )
            
        self.eps = 1e-6

    def forward(self, x, f_guidance):
        # --- 修改点 1：DeepWienerBlock.forward 替换 ---
        if self.checker_mask is not None:
            masked_weight = self.body[0].weight * self.checker_mask
            feat = F.conv2d(x, masked_weight, bias=None,
                            stride=self.body[0].stride,
                            padding=self.body[0].padding,
                            dilation=self.body[0].dilation)
            feat = self.body[1](feat)
            feat = self.body[2](feat)
        else:
            feat = self.body(x)

        S_map = F.softplus(self.s_estimator(f_guidance))
        N_map = F.softplus(self.n_estimator(x))
        S2 = S_map.pow(2).clamp(min=1e-6)
        N2 = N_map.pow(2).clamp(min=1e-6)
        H = (S2 / (S2 + N2)).clamp(0.0, 1.0)
        return x + (feat * H)


# ==========================================================
# [分区路由版] 安全的 Patch-level Router
# ==========================================================
class SonarMoERouter(nn.Module):
    def __init__(self, in_ch=1, sem_dim=384, num_experts=4, patch_size=16):
        super().__init__()
        self.patch_size = patch_size
        self.num_experts = num_experts

        # 全部用 1×1 卷积，不引入任何空间感受野
        self.energy_proj = nn.Sequential(
            nn.Conv2d(in_ch, 16, kernel_size=1),
            nn.GELU()
        )
        self.texture_proj = nn.Sequential(
            nn.Conv2d(in_ch, 16, kernel_size=1),
            nn.GELU()
        )
        self.semantic_proj = nn.Sequential(
            nn.Conv2d(sem_dim, 32, kernel_size=1),
            nn.GELU()
        )
        # --- [新增] Shearlet 剪切波能量分支 ---
        self.shearlet_proj = nn.Sequential(
            nn.Conv2d(in_ch, 32, kernel_size=1),
            nn.GELU()
        )
        # 决策头：输入通道 = 16 + 16 + 32 + 32 = 96
        self.decision_head = nn.Sequential(
            nn.Conv2d(96, 32, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(32, num_experts, kernel_size=1)
        )

    def forward(self, x, f_sem, f_shearlet=None):
        # 语义编码器加载失败时，退化为均等权重
        if f_sem is None:
            B, C, H, W = x.shape
            return torch.ones(B, self.num_experts, H, W,
                              device=x.device) / self.num_experts

        B, C, H, W = x.shape

        # 关键第1步：池化到 patch 网格，消除单像素噪声信息
        patch_h = max(1, H // self.patch_size)
        patch_w = max(1, W // self.patch_size)
        x_patch     = F.adaptive_avg_pool2d(x,    (patch_h, patch_w))
        f_sem_patch = F.adaptive_avg_pool2d(f_sem, (patch_h, patch_w))

        e_feat = self.energy_proj(x_patch)
        t_feat = self.texture_proj(x_patch)
        s_feat = self.semantic_proj(f_sem_patch)

        # --- [新增] Shearlet 剪切波分支 ---
        if f_shearlet is not None:
            f_shearlet_patch = F.adaptive_avg_pool2d(f_shearlet, (patch_h, patch_w))
            d_feat = self.shearlet_proj(f_shearlet_patch)
            fused = torch.cat([e_feat, t_feat, d_feat, s_feat], dim=1)
        else:
            # 无 Shearlet 输入时，用零填充保持维度一致
            d_feat = torch.zeros(B, 32, patch_h, patch_w, device=x.device)
            fused = torch.cat([e_feat, t_feat, d_feat, s_feat], dim=1)

        logits        = self.decision_head(fused)
        weights_patch = F.softmax(logits, dim=1)

        # 关键第2步：nearest 插值放大回原始尺寸
        # nearest 保证同一 patch 内每个像素权重完全一致
        weights = F.interpolate(weights_patch, size=(H, W), mode='nearest')
        return weights


# ==========================================
# BSN 单元包装类 - 方案二的核心
# ==========================================
class BSN_Unit(nn.Module):
    def __init__(self, stride, in_ch, mask1, mask2, DCL1_num, DCL2_num, sem_dim):
        super().__init__()
        # 1. 两个独立的方向分支 (内部自带语义注入逻辑)
        self.branch1 = DC_branchl(stride, in_ch, mask1, DCL1_num, sem_dim)
        self.branch2 = DC_branchl(stride, in_ch, mask2, DCL1_num, sem_dim)
        
        # 2. 该单元专属的融合层 (只融合这2个分支)
        self.fuse = nn.Sequential(
            nn.Conv2d(in_ch * 2, in_ch, kernel_size=1),
            nn.ReLU(inplace=True)
        )
        # 3. 该单元专属的精修层 (图中绿色的 DCL 模块)
        self.refiner = DC_branchl2(stride, in_ch, DCL2_num)

    def forward(self, x, f_semantic):
        # 两个输入：特征 x 和 语义 f_semantic
        e1, br1 = self.branch1(x, f_semantic)
        e2, br2 = self.branch2(x, f_semantic)
        
        # 内部融合：将 br 拼接后通过融合层和精修层
        refined = self.refiner(self.fuse(torch.cat([br1, br2], dim=1)))
        
        # 三个输出：细节1, 细节2, 精修融合
        return e1, e2, refined


class MMBSN(nn.Module):
    '''
    Dilated Blind-Spot Network with Semantic Guidance
    6-Expert MoE 架构 (显式 MoE)
    专家列表：
    E1: 3x3 central (o) 和 3x3 row (r)
    E2: 3x3 central (o) 和 3x3 col (c)
    E3: 5x5 central (o) 和 5x5 angle45 (a45)
    E4: 5x5 central (o) 和 5x5 angle135 (a135)
    E5: 3x3 central (o) 和 3x3 corners (corners)
    E6: 5x5 central (o) 和 5x5 fcha (fcha)
    '''
    def __init__(self, in_ch=3, out_ch=3, base_ch=128, DCL1_num=2, DCL2_num=7, mask_type='ignored', use_input_modulator=False):
        super().__init__()

        assert base_ch % 2 == 0, "base channel should be divided with 2"

        # ============== 语义特征提取器 ==============
        self.semantic_dim = 384  # ViT-S/14 维度
        self.semantic_encoder = None
        self.load_depth_anything() 
        
        # 图像标准化参数 (固定)
        self.register_buffer('mean', torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer('std', torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
        # ===============================================

        self.use_input_modulator = use_input_modulator

        # ==========================================================
        # 🌟 显式 MoE 修改 1：初始化 6 个 Head
        # ==========================================================
        if not self.use_input_modulator:
            self.heads = nn.ModuleList([
                nn.Sequential(nn.Conv2d(in_ch, base_ch, kernel_size=1), nn.ReLU(inplace=True))
                for _ in range(6)
            ])
        else:
            raise NotImplementedError("use_input_modulator=True 尚未实现")

        # ============== [修改] 初始化路由器，num_experts 改为 6 ==============
        self.router = SonarMoERouter(
            in_ch=in_ch,
            sem_dim=self.semantic_dim,
            num_experts=6,          # <--- 改为 6
            patch_size=16
        )

        # ============== 定义 6 个完全独立的 BSN 单元 ==============
        self.bsns = nn.ModuleList([
            BSN_Unit(2, base_ch, 'central', 'r',    DCL1_num, DCL2_num, self.semantic_dim), # E1
            BSN_Unit(2, base_ch, 'central', 'c',    DCL1_num, DCL2_num, self.semantic_dim), # E2
            BSN_Unit(3, base_ch, 'central', 'a45',  DCL1_num, DCL2_num, self.semantic_dim), # E3
            BSN_Unit(3, base_ch, 'central', 'a135', DCL1_num, DCL2_num, self.semantic_dim), # E4
            BSN_Unit(2, base_ch, 'central', 'corners', DCL1_num, DCL2_num, self.semantic_dim), # E5
            BSN_Unit(3, base_ch, 'central', 'fcha', DCL1_num, DCL2_num, self.semantic_dim), # E6
        ])

        # ============== 尾部网络，输入通道改为 18 * base_ch ==============
        self.tail = nn.Sequential(
            nn.Conv2d(base_ch * 18, base_ch, kernel_size=1),  # 6个专家 * 每个专家3输出 = 18
            nn.ReLU(inplace=True),
            nn.Conv2d(base_ch, base_ch // 2, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(base_ch // 2, base_ch // 2, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(base_ch // 2, out_ch, kernel_size=1)
        )

    
    def load_depth_anything(self):
        """
        完全吸收了 load_dinov2 的优秀特点：
        1. 本地路径验证 2. 自动 sys.path 注入 3. 严格冻结参数 4. 健壮的异常处理
        """
        print("Loading local Depth Anything V2 (ViT-S) model...")
        try:
            # --- [1. 吸收：本地路径定义] ---
            # 对应你上传的路径
            local_repo_path = '/root/autodl-tmp/MM-BSN/depth_anything_v2' 
            local_weight_path = '/root/autodl-tmp/MM-BSN/depth_anything_v2_local/depth_anything_v2_vits.pth'
            
            # --- [2. 吸收：存在性验证] ---
            if not os.path.exists(local_repo_path):
                print(f"Error: Depth Anything V2 repo not found at {local_repo_path}")
                self.semantic_encoder = None
                return
                
            if not os.path.exists(local_weight_path):
                print(f"Error: Weights not found at {local_weight_path}")
                self.semantic_encoder = None
                return
            
            # --- [3. 吸收：sys.path 注入] ---
            # 确保 Python 能找到你上传的 depth_anything_v2 文件夹
            if os.path.dirname(local_repo_path) not in sys.path:
                sys.path.insert(0, os.path.dirname(local_repo_path))
            
            # --- [4. 适配：Depth Anything V2 架构实例化] ---
            # 注意：这里我们直接从你上传的代码中 import
            from depth_anything_v2.dpt import DepthAnythingV2
            
            model_configs = {
                'vits': {'encoder': 'vits', 'features': 64, 'out_channels': [48, 96, 192, 384]}
            }
            
            # 初始化模型架构
            full_model = DepthAnythingV2(**model_configs['vits'])
            
            # --- [5. 吸收：本地权重加载] ---
            state_dict = torch.load(local_weight_path, map_location='cpu')
            full_model.load_state_dict(state_dict)
            
            # 提取 Encoder 部分
            self.semantic_encoder = full_model.pretrained
            
            # --- [6. 吸收：严格冻结与评估模式] ---
            for param in self.semantic_encoder.parameters():
                param.requires_grad = False
            self.semantic_encoder.eval()
            
            print("Depth Anything V2 (ViT-S) loaded successfully and frozen.")
            
        except Exception as e:
            # --- [7. 吸收：健壮的异常捕获] ---
            print(f"Error loading Depth Anything V2: {e}")
            self.semantic_encoder = None






    
    # ============== 提取语义特征 - 最终完美版 ==============
    def get_semantic_feature(self, x):
        """
        完全吸收了 DINOv2 版的优秀逻辑，针对 Depth Anything V2 深度适配
        """
        if self.semantic_encoder is None:
            return None
        
        with torch.no_grad():
            # --- [1. 吸收：通道适配] ---
            if x.shape[1] == 1: 
                x_dino = x.expand(-1, 3, -1, -1)
            elif x.shape[1] > 3: 
                x_dino = x[:, :3, :, :]
            else: 
                x_dino = x
            
            # --- [2. 吸收：自动范围判定] ---
            if x_dino.max() > 1.1:
                x_dino = x_dino.clone() / 255.0
    
            # --- [3. 吸收：标准化] ---
            x_dino = (x_dino - self.mean) / self.std
            
            # --- [4. 吸收：动态尺寸适配 (14的倍数)] ---
            h, w = x_dino.shape[2], x_dino.shape[3]
            target_h = int(math.ceil(h / 14) * 14)
            target_w = int(math.ceil(w / 14) * 14)
            
            if h != target_h or w != target_w:
                x_dino = F.interpolate(x_dino, size=(target_h, target_w), 
                                      mode='bicubic', align_corners=False)
    
            # --- [5. 适配：Depth Anything V2 前向传播] ---
            # 这里的调用方式与 DINOv2 一致，因为 DA-V2 封装了相同的接口
            out = self.semantic_encoder.forward_features(x_dino)
            
            # --- [6. 适配：提取 Patch Tokens] ---
            f_patch = out['x_norm_patchtokens']  # [B, N, 384]
            B, N, C = f_patch.shape
            
            # --- [7. 吸收：计算 grid 并重排] ---
            grid_h = target_h // 14
            grid_w = target_w // 14
            f_semantic = f_patch.transpose(1, 2).reshape(B, C, grid_h, grid_w)
            
            # --- [8. 吸收：上采样回原始尺寸 (空间对齐)] ---
            f_semantic = F.interpolate(f_semantic, size=(h, w), 
                                      mode='bilinear', align_corners=False)
                
        return f_semantic
            


    def forward(self, x):
        # 1. 提取语义特征 (全局上下文)
        f_semantic = self.get_semantic_feature(x)
        
        # 2. 【防泄露】：对 Router 输入进行平滑处理
        x_router = F.avg_pool2d(x, kernel_size=3, stride=1, padding=1)
        f_shearlet = x_router  

        # 3. 路由权重计算 [B, 6, H, W]
        weight_masks = self.router(x_router, f_semantic, f_shearlet)
        
        # 4. 生成 6 份特征
        x_ins = [head(x) for head in self.heads]
        # 调试输出（首次验证可打开）
        # print(f"Heads size: {len(x_ins)}")     # 应为 6
        
        # 5. 循环调用 6 个专家并加权拼接
        outputs = []
        for i, bsn in enumerate(self.bsns):
            # bsn 返回 (e1, e2, refined)
            e1, e2, refined = bsn(x_ins[i], f_semantic)
            
            # 取出对应的权重图 [B, 1, H, W]
            w = weight_masks[:, i:i+1]
            
            # 加权输出
            outputs.append(e1 * w)
            outputs.append(e2 * w)
            outputs.append(refined * w)
            
        # 调试输出
        # print(f"Outputs size: {len(outputs)}") # 应为 18
        
        # 6. 拼接 18 个输出图，送入 tail
        out_cat = torch.cat(outputs, dim=1)
        return self.tail(out_cat)


    def _initialize_weights(self):
        """权重初始化"""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                m.weight.data.normal_(0, (2 / (9.0 * 64)) ** 0.5)


class DC_branchl(nn.Module):
    """带语义注入的Dilated Conv分支"""
    def __init__(self, stride, in_ch, mask_type, num_module, semantic_dim=384):
        super().__init__()

        # 掩膜卷积选择
        mask_conv_map = {
            'r': RowMaskedConv2d,
            'c': ColMaskedConv2d,
            'sz': SzMaskedConv2d,
            'fsz': fSzMaskedConv2d,
            'corners': CornersMaskedConv2d,
            'a45': angle45MaskedConv2d,
            'a135': angle135MaskedConv2d,
            'hui': huiMaskedConv2d,
            'cha': chaMaskedConv2d,
            'fcha': fchaMaskedConv2d,
        }
        
        ConvClass = mask_conv_map.get(mask_type, CentralMaskedConv2d)
        
        # 头部网络 (此处 padding=stride-1 是 dilation=1 下的标准 Same-Padding，无需修改)
        self.head = nn.Sequential(
            ConvClass(in_ch, in_ch, kernel_size=2*stride-1, stride=1, padding=stride-1),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_ch, in_ch, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_ch, in_ch, kernel_size=1),
            nn.ReLU(inplace=True)
        )

        # 路径1的1x1卷积
        self.conv1_1 = nn.Sequential(
            nn.Conv2d(in_ch, in_ch, kernel_size=1),
            nn.ReLU(inplace=True)
        )
        
        # 路径2的1x1卷积
        self.conv1_2 = nn.Sequential(
            nn.Conv2d(in_ch, in_ch, kernel_size=1),
            nn.ReLU(inplace=True)
        )

        # 主体网络：交替的DeepWienerBlock模块和语义注入器
        self.body_layers = nn.ModuleList([
            DeepWienerBlock(stride, in_ch, sem_dim=semantic_dim) for _ in range(num_module)
        ])
        
        self.injectors = nn.ModuleList([
            SPADEInjector(in_ch, sem_dim=semantic_dim) for _ in range(num_module)
        ])
        
        # 主体尾部
        self.body_tail = nn.Sequential(
            nn.Conv2d(in_ch, in_ch, kernel_size=1),
            nn.ReLU(inplace=True)
        )

        # 特征融合
        self.conv1_3 = nn.Sequential(
            nn.Conv2d(in_ch * 2, in_ch, kernel_size=1),
            nn.ReLU(inplace=True)
        )

    def forward(self, x, f_semantic=None):
        y0 = self.head(x)
        
        # 路径1：带语义注入的特征处理
        conv1_1 = self.conv1_1(y0)
        
        # 交替执行DeepWienerBlock和语义注入
        feat = conv1_1
        for layer, injector in zip(self.body_layers, self.injectors):
            feat = layer(feat, f_semantic)  # DeepWienerBlock需要两个输入
            feat = injector(feat, f_semantic)  # 语义注入
        
        y1 = self.body_tail(feat)
        
        # 特征融合
        cat0 = torch.cat([conv1_1, y1], dim=1)
        conv1_3 = self.conv1_3(cat0)

        # 路径2：简单的1x1卷积
        conv1_2 = self.conv1_2(y0)

        return conv1_2, conv1_3


class DC_branchl2(nn.Module):
    """第二阶段的DCl模块（不带语义注入）"""
    def __init__(self, stride, in_ch, num_module):
        super().__init__()
        
        # --- 【修正点】用标准 Same-Padding 公式，消除膨胀卷积引发的尺寸坍缩 ---
        k_size = 2 * stride - 1
        pad = (k_size - 1) * stride // 2
        
        self.dilated_blocks = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(in_ch, in_ch, kernel_size=k_size, stride=1, 
                          padding=pad, dilation=stride, bias=False),
                nn.ReLU(inplace=True),
                nn.Conv2d(in_ch, in_ch, kernel_size=1)
            ) for _ in range(num_module)
        ])
        
        # --- [棋盘稀疏掩膜定义 - Expert 3/4 专用] ---
        self.register_buffer('checker_mask', None)
        if stride == 3:
            mask = torch.tensor([
                [1, 0, 1, 0, 1],
                [0, 1, 0, 1, 0],
                [1, 0, 0, 0, 1],
                [0, 1, 0, 1, 0],
                [1, 0, 1, 0, 1]
            ]).float()
            self.register_buffer('checker_mask', mask.view(1, 1, 5, 5))

        self.tail_conv = nn.Sequential(
            nn.Conv2d(in_ch, in_ch, kernel_size=1),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        # --- 修改点 2：DC_branchl2.forward 替换 ---
        out = x
        for block in self.dilated_blocks:
            if self.checker_mask is not None:
                masked_weight = block[0].weight * self.checker_mask
                feat = F.conv2d(out, masked_weight, bias=None,
                                stride=block[0].stride,
                                padding=block[0].padding,
                                dilation=block[0].dilation)
                feat = block[1](feat)
                feat = block[2](feat)
                out = out + feat
            else:
                out = out + block(out)
        out = self.tail_conv(out)
        return out