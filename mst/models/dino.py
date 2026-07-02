import torch 
from .base_model import BasicClassifier
# from transformers import Dinov2Model
from .utils.transformer_blocks import TransformerEncoderLayer
import torch.nn as nn
from einops import rearrange
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from .extern.dinov2.vision_transformer import vit_small, vit_base, vit_large, vit_giant2
import torch.nn.functional as F

def slices2rgb(tensor):
    # [B, 1, D, H, W] -> [B*D//3, 3, H, W]
    B, C, D, H, W = tensor.shape

    assert C == 1, "More than one channel"

    # If D is not divisible by 3, we need to pad by repeating the first slice
    if D % 3 != 0:
        padding_size = 3 - (D % 3)  # Find out how much padding is needed
        padding = tensor[:, :, :padding_size]  # Take the first slices to pad
        tensor = torch.cat([tensor, padding], dim=2)  # Concatenate along D axis
    
    # Reshape the tensor from [B, 1, D, H, W] to [B * (D // 3), 3, H, W]
    B, _, D, H, W = tensor.shape
    tensor = tensor.view(B, D // 3, 3, H, W)  # Reshape to [B, D//3, 3, H, W]
    tensor = tensor.reshape(-1, 3, H, W)  # [B*D//3, 3, H, W]
    
    return tensor 


class CosineClassifier(nn.Module):
    def __init__(self, in_features, out_features, scale=20.0):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.scale = nn.Parameter(torch.tensor(scale))
        self.weight = nn.Parameter(torch.Tensor(out_features, in_features))
        nn.init.xavier_uniform_(self.weight)

    def forward(self, x):
        # Normalize weights and input features
        w_norm = F.normalize(self.weight, p=2, dim=1)
        x_norm = F.normalize(x, p=2, dim=1)
        # Cosine similarity (result in [-1, 1])
        logits = F.linear(x_norm, w_norm)
        # Scaled logits for better gradient flow in softmax
        return logits * self.scale


class DinoV2ClassifierSlice(BasicClassifier):
    def __init__(
            self, 
            in_ch,
            out_ch,
            spatial_dims=2,
            pretrained=True,
            save_attn = False,
            rotary_positional_encoding=None,
            diff_lr = True,
            optimizer_kwargs=None,
            enc_lr : float | None = None,
            tf_lr : float | None = None,
            head_lr : float | None = None,
            weight_decay : float | None = None,
            model_size = 's', # [s, b, l, 'g']
            use_registers = False,
            use_bottleneck=False,
            use_slice_pos_emb=False,
            enable_linear = False,
            enable_trans = True, # Deprecated 
            slice_fusion='transformer',
            freeze=False,
            drop_path_rate=0.0,
            head_type='linear', # ['linear', 'cosine', 'mlp']
            head_scale=20.0,
            **kwargs
        ):
        super().__init__(in_ch, out_ch, spatial_dims=spatial_dims, optimizer_kwargs=optimizer_kwargs or {'lr': 1e-6, 'weight_decay': 1e-2})
        self.save_attn = save_attn
        self.attention_maps = []
        self.attention_maps_slice = []
        self.use_registers = use_registers
        self.slice_fusion_type = slice_fusion
        self.diff_lr = diff_lr
        base_lr = (optimizer_kwargs or {}).get("lr", 1e-5)
        self.enc_lr = enc_lr if enc_lr is not None else base_lr * 0.1   # encoder: 保守微調 (1e-6)
        self.tf_lr = tf_lr if tf_lr is not None else base_lr            # slice_fusion: 中等 (1e-5)
        self.head_lr = head_lr if head_lr is not None else base_lr * 10 # head: 快速收斂 (1e-4)
        self.wd = weight_decay if weight_decay is not None else (optimizer_kwargs or {}).get("weight_decay", 1e-2)


        if pretrained:
            if use_registers:
                self.encoder = torch.hub.load('facebookresearch/dinov2', f'dinov2_vit{model_size}14_reg')
            else:
                self.encoder = torch.hub.load('facebookresearch/dinov2', f'dinov2_vit{model_size}14')
        else:
            Model = {'s': vit_small, 'b': vit_base, 'l':vit_large, 'g':vit_giant2 }[model_size]
            self.encoder = Model(patch_size=14, num_register_tokens=0, drop_path_rate=drop_path_rate)

        if hasattr(self.encoder, "set_grad_checkpointing"):
            self.encoder.set_grad_checkpointing(True)
        # Freeze backbone 
        if freeze:
            for param in self.encoder.parameters():
                param.requires_grad = False

    
        emb_ch = self.encoder.num_features 
        if use_bottleneck:
            self.bottleneck = nn.Linear(emb_ch, emb_ch//4)
            emb_ch = emb_ch//4 
        self.emb_ch = emb_ch

        if slice_fusion == 'transformer':
            if use_slice_pos_emb:
                self.slice_pos_emb = nn.Embedding(256, emb_ch) # WARNING: Assuming max. 256 slices

            self.slice_fusion = nn.TransformerEncoder(
                encoder_layer=TransformerEncoderLayer(
                    d_model=emb_ch,
                    nhead=12, 
                    dim_feedforward=1*emb_ch,
                    dropout=0.0,
                    batch_first=True,
                    norm_first=True,
                    rotary_positional_encoding=rotary_positional_encoding
                ),
                num_layers=1,
                norm=nn.LayerNorm(emb_ch)
            )
            self.cls_token = nn.Parameter(torch.randn(1, 1, emb_ch))
        elif slice_fusion == 'linear':
            emb_ch = emb_ch*32
        elif slice_fusion == 'average':
            pass 

        if not enable_linear:
            self.linear = nn.Identity()
        elif head_type == 'cosine':
            self.linear = CosineClassifier(emb_ch, out_ch, scale=head_scale)
        elif head_type == 'mlp':
            self.linear = nn.Sequential(
                nn.Linear(emb_ch, 2),
                nn.ReLU(inplace=True),
                nn.Linear(2, out_ch)
            )
        else:
            self.linear = nn.Linear(emb_ch, out_ch)



    def configure_optimizers(self):
        # 不分組：照父類別邏輯（單一 LR、同 wd、同 scheduler）
        if not self.diff_lr:
            return super().configure_optimizers()

        # 分組：encoder vs 後段（transformer/slice_fusion）vs head（linear）
        enc_params, back_params, head_params = [], [], []
        for name, p in self.named_parameters():
            if not p.requires_grad:
                continue
            if name.startswith("encoder."):
                enc_params.append(p)
            elif name.startswith("linear."):
                head_params.append(p)
            elif name.startswith("slice_fusion."):
                back_params.append(p)
            else:
                back_params.append(p)

        param_groups = []
        if enc_params:
            param_groups.append({"params": enc_params, "lr": self.enc_lr, "weight_decay": self.wd})
        if back_params:
            param_groups.append({"params": back_params, "lr": self.tf_lr,  "weight_decay": self.wd})
        if head_params:
            param_groups.append({"params": head_params, "lr": self.head_lr, "weight_decay": self.wd})

        # 承接父類別傳進來的 optimizer_kwargs（但去掉由 param_groups 決定的鍵）
        extra = dict(self.optimizer_kwargs)
        extra.pop("lr", None)
        extra.pop("weight_decay", None)

        opt = self.optimizer(param_groups, **extra)  # ← 這裡會用 Adam（或你建模時指定的 optimizer）

        # 保持與父類別相容的 scheduler 行為（若你有設定 self.lr_scheduler）
        if self.lr_scheduler is not None:
            sch = self.lr_scheduler(opt, **self.lr_scheduler_kwargs)
            return [opt], [{"scheduler": sch, "interval": "step", "frequency": 1}]
        else:
            return [opt]

    # 小檢查（可選）：開訓時列出各組 lr / wd
    def on_fit_start(self):
        opt = self.trainer.optimizers[0]
        for i, pg in enumerate(opt.param_groups):
            self.print(f"pg{i}: n={len(pg['params'])}, lr={pg['lr']}, wd={pg['weight_decay']}")

    def forward(self, source, save_attn=False, src_key_padding_mask=None, **kwargs):

        # torch.cuda.reset_peak_memory_stats() # 重設峰值計數
        # mem_before = torch.cuda.memory_allocated() / 1024**2 # 轉成 MB

        if save_attn:
            if hasattr(self.encoder, "set_grad_checkpointing"):
                self.encoder.set_grad_checkpointing(False)
            fastpath_enabled = torch.backends.mha.get_fastpath_enabled()
            torch.backends.mha.set_fastpath_enabled(False)
            self.attention_maps_slice = []
            self.attention_maps = []
            self.hooks = []
            self.register_hooks()


        try:
            x = source.to(self.device) # [B, C, D, H, W]
            B, C, *_ = x.shape
     
            x = rearrange(x, 'b c d h w -> (b d c) h w')
            x = x[:, None]
            x = x.repeat(1, 3, 1, 1) # Gray to RGB 因為ViT訓練時是吃三通道的RGB影像的

            # x = slices2rgb(x) # [B, 1, D, H, W] -> [B*D//3, 3, H, W]

            x = self.encoder(x) # [(B D), C, H, W] -> [(B D), out] 

            # Bottleneck: force to focus on relevant features for classification 
            # 看來他們最終是沒有設定降維的bottleneck的
            if hasattr(self, 'bottleneck'):
                x = self.bottleneck(x)
            
            # Slice fusion 
            # 將每個slice的特徵向量轉換為 [B, D, E]，其中D是slice數量，E是特徵維度
            x = rearrange(x, '(b d) e -> b d e', b=B)

            # 將切片位置編碼添加到特徵向量中
            if hasattr(self, 'slice_pos_emb'):
                pos = torch.arange(0, x.shape[1], dtype=torch.long, device=x.device)
                x += self.slice_pos_emb(pos)
            
            if self.slice_fusion_type == 'transformer':
                x = torch.concat([self.cls_token.repeat(B, 1, 1), x], dim=1)
                # 如果slice長度不同就補齊的用意，但我們是batch size = 1 的時候，每次 forward 只處理一個樣本，所以不用這個。
                if src_key_padding_mask is not None and torch.is_tensor(src_key_padding_mask):
                    src_key_padding_mask = src_key_padding_mask.to(self.device)
                    src_key_padding_mask_cls = torch.zeros((B, 1), device=self.device, dtype=bool)
                    src_key_padding_mask = torch.concat([src_key_padding_mask_cls, src_key_padding_mask], dim=1)# [Batch, L]
                else:
                    src_key_padding_mask = None
           
                x = self.slice_fusion(x, src_key_padding_mask=src_key_padding_mask)
                x = x[:, 0]
            elif self.slice_fusion_type == 'linear':
                x = rearrange(x, 'b d e -> b (d e)')
            elif self.slice_fusion_type == 'average':
                x = x.mean(dim=1, keepdim=False)

            # Logits 
            if kwargs.get('without_linear', False):
                return x 
            x = self.linear(x) 
            return x

        finally:
            if save_attn:
                torch.backends.mha.set_fastpath_enabled(fastpath_enabled)
                if hasattr(self.encoder, "set_grad_checkpointing"):
                    self.encoder.set_grad_checkpointing(True)
                self.deregister_hooks()
    



    
    def get_slice_attention(self):
        enhanced = getattr(self, 'use_enhanced_attention', False)
        attention_map_slice = self.attention_maps_slice[-1] # [B, Heads, 1+D(+regs), 1+D(+regs)]
        if enhanced:
            attention_map_slice = self.get_attention_cls_slice() # [B, Heads, 1+D, 1+D]
        else:
            attention_map_slice = self.attention_maps_slice[-1] # [B, Heads, 1+D, 1+D]

        attention_map_slice = attention_map_slice[:, :, 0, 1:] # [B, Heads, D]
        attention_map_slice /= attention_map_slice.sum(dim=-1, keepdim=True)

        # Option 1: Mean Pooling 
        attention_map_slice = attention_map_slice.mean(dim=1)  # [B, D]
        attention_map_slice = attention_map_slice.view(-1) # [B*D]
        attention_map_slice = attention_map_slice[:, None, None] # [B*D, 1, 1]
        
        return attention_map_slice

    def get_plane_attention(self):
        enhanced = getattr(self, 'use_enhanced_attention', False)
        if enhanced:
            attention_map_dino = self.get_attention_cls() # [B*D, Heads, 1+HW, 1+HW]
        else:
            attention_map_dino = self.attention_maps[-1] # [B*D, Heads, 1+HW, 1+HW]

        img_slice = slice(5, None) if self.use_registers else slice(1, None) # see https://github.com/facebookresearch/dinov2/blob/e1277af2ba9496fbadf7aec6eba56e8d882d1e35/dinov2/models/vision_transformer.py#L264 
        attention_map_dino = attention_map_dino[:,:, 0, img_slice] # [B*D, Heads, HW]
        attention_map_dino[:,:,0] = 0
        attention_map_dino /= attention_map_dino.sum(dim=-1, keepdim=True)
        return attention_map_dino

    def get_attention_maps(self):
        attention_map_dino = self.get_plane_attention()
        attention_map_slice = self.get_slice_attention()
        
        attention_map = attention_map_slice*attention_map_dino
        return attention_map
    
    def get_attention_cls(self):
        """ Calculate the attention in the first layer starting from the CLS token in the last layer. """
        attention_to_cls = self.attention_maps[-1]
        # Propagate the attention backwards
        for attn in reversed(self.attention_maps[:-1]):
            attention_to_cls = torch.matmul(attn, attention_to_cls)
        
        # The attention to the first layer from the CLS token
        return attention_to_cls

    def get_attention_cls_slice(self):
        """ Calculate the attention in the first layer starting from the CLS token in the last layer. """
        attention_to_cls = self.attention_maps_slice[-1]
        # Propagate the attention backwards
        for attn in reversed(self.attention_maps_slice[:-1]):
            attention_to_cls = torch.matmul(attn, attention_to_cls)
        
        # The attention to the first layer from the CLS token
        return attention_to_cls
    
    def register_hooks(self):
        def enable_attention(module):
            forward_orig = module.forward
            def forward_wrap(*args, **kwargs):
                kwargs["need_weights"] = True
                kwargs["average_attn_weights"] = False
                return forward_orig(*args, **kwargs)
            module.forward = forward_wrap
            module.foward_orig = forward_orig

        def enable_attention2(mod):
                forward_orig = mod.forward
                def forward_wrap(self2, x):
                    # forward_orig.__self__
                    B, N, C = x.shape
                    qkv = self2.qkv(x).reshape(B, N, 3, self2.num_heads, C // self2.num_heads).permute(2, 0, 3, 1, 4)
                    
                    q, k, v = qkv[0] * self2.scale, qkv[1], qkv[2]
                    attn = q @ k.transpose(-2, -1)
           
                    attn = attn.softmax(dim=-1)
                    if isinstance(self2.attn_drop, nn.Module):
                        attn = self2.attn_drop(attn)
                    elif isinstance(self2.attn_drop, (float, int)):
                        attn = F.dropout(attn, p=float(self2.attn_drop), training=self2.training)

                    x = (attn @ v).transpose(1, 2).reshape(B, N, C)
                    x = self2.proj(x)
                    if isinstance(self2.proj_drop, nn.Module):
                        x = self2.proj_drop(x)
                    elif isinstance(self2.proj_drop, (float, int)):
                        x = F.dropout(x, p=float(self2.proj_drop), training=self2.training)

                    # Hook attention map 
                    self.attention_maps.append(attn)

                    return x
                
                mod.forward = lambda x: forward_wrap(mod, x)
                mod.foward_orig = forward_orig

        def append_attention_maps(module, input, output):
            self.attention_maps_slice.append(output[1])

        # Hook Dino Attention
        for name, mod in self.encoder.named_modules():
            if name.endswith('.attn'):
                enable_attention2(mod)

        # Hook Slice Attention
        if hasattr(self, 'slice_fusion'):
            for _, mod in self.slice_fusion.named_modules():
                if isinstance(mod, nn.MultiheadAttention):
                    enable_attention(mod)
                    self.hooks.append(mod.register_forward_hook(append_attention_maps))


    def deregister_hooks(self):
        for handle in self.hooks:
            handle.remove()

        # Dino Attention
        for name, mod in self.encoder.named_modules():
            if name.endswith('.attn'):
                mod.forward = mod.foward_orig
    
        # Slice Attention
        if hasattr(self, 'slice_fusion'):
            for _, mod in self.slice_fusion.named_modules():
                if isinstance(mod, nn.MultiheadAttention):
                    mod.forward = mod.foward_orig


