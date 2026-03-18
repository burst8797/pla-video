import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Adam
import math
from typing import Optional, List, Tuple


# ══════════════════════════════════════════════════════════════
# 1. Sinusoidal 位置编码
# ══════════════════════════════════════════════════════════════

def sinusoidal_pe(n_frames: int, d: int) -> torch.Tensor:
    """返回 (n_frames, d) 的位置编码"""
    pe = torch.zeros(n_frames, d)
    pos = torch.arange(n_frames).unsqueeze(1).float()
    div = torch.exp(torch.arange(0, d, 2).float() * (-math.log(10000.0) / d))
    pe[:, 0::2] = torch.sin(pos * div)
    pe[:, 1::2] = torch.cos(pos * div)
    return pe


# ══════════════════════════════════════════════════════════════
# 2. Time-dependent Delta 模块（批量化）
# ══════════════════════════════════════════════════════════════

class TimeDependentDelta(nn.Module):
    """
    δ_t = δ_base + α · MLP(PE(t))

    [v2.1] MLP 瓶颈层可配置；增加 LayerNorm 稳定训练
    """
    def __init__(
        self,
        seq_len: int,
        d: int,
        n_frames: int,
        alpha: float = 0.3,
        mlp_bottleneck: Optional[int] = None,
    ):
        super().__init__()
        self.seq_len = seq_len
        self.d = d
        self.alpha = alpha

        self.delta_base = nn.Parameter(torch.zeros(seq_len, d))

        bottleneck = mlp_bottleneck or max(d // 2, 128)

        self.mlp = nn.Sequential(
            nn.Linear(d, bottleneck),
            nn.LayerNorm(bottleneck),       # [v2.1] 稳定训练
            nn.GELU(),
            nn.Linear(bottleneck, seq_len * d),
        )

        self.register_buffer('pe', sinusoidal_pe(n_frames, d))

    def forward(self, t: int) -> torch.Tensor:
        """单帧扰动 → (seq_len, d)"""
        modulation = self.mlp(self.pe[t]).reshape(self.seq_len, self.d)
        return self.delta_base + self.alpha * modulation

    def all_deltas(self) -> torch.Tensor:
        """
        批量前向：一次 MLP 调用覆盖所有帧
        返回 (T, seq_len, d)
        """
        modulation = self.mlp(self.pe)                              # (T, seq_len * d)
        modulation = modulation.reshape(-1, self.seq_len, self.d)   # (T, seq_len, d)
        return self.delta_base.unsqueeze(0) + self.alpha * modulation


# ══════════════════════════════════════════════════════════════
# 3. 可微 CLIP 编码（修复梯度链路 + 参数冻结）
# ══════════════════════════════════════════════════════════════

class DifferentiableCLIPEncoder:
    """
    [v2.1 修复] 将 video tensor 直接送入 CLIP，不经过 PIL 转换

    修复内容:
      - 显式冻结 CLIP 参数，只保留前向梯度流
      - 避免 CLIP 参数被优化器更新或累积不必要梯度
    """

    CLIP_MEAN = torch.tensor([0.48145466, 0.4578275, 0.40821073])
    CLIP_STD  = torch.tensor([0.26862954, 0.26130258, 0.27577711])

    def __init__(self, clip_model, device: str = 'cuda'):
        self.clip_model = clip_model
        self.device = device

        # [v2.1 修复] 显式冻结 CLIP 所有参数
        self.clip_model.eval()
        for p in self.clip_model.parameters():
            p.requires_grad_(False)

        self.mean = self.CLIP_MEAN.to(device).reshape(1, 3, 1, 1)
        self.std  = self.CLIP_STD.to(device).reshape(1, 3, 1, 1)

    def encode_frames(self, frames_tensor: torch.Tensor) -> torch.Tensor:
        """
        可微帧编码

        Args:
            frames_tensor: (T, C, H, W)，像素值 [0, 1]，需要有 grad

        Returns:
            (T, d_clip) 归一化特征，梯度通过 input tensor 回传（不通过 CLIP 参数）
        """
        # 可微 resize 到 224x224
        x = F.interpolate(
            frames_tensor,
            size=(224, 224),
            mode='bilinear',
            align_corners=False,
        )

        # 可微归一化
        x = (x - self.mean) / self.std

        # CLIP 前向：不加 no_grad，梯度通过 input 回传
        # 但 CLIP 参数已冻结，不会被更新
        feats = self.clip_model.encode_image(x).float()
        return F.normalize(feats, dim=-1)

    @torch.no_grad()
    def encode_text(self, text: str) -> torch.Tensor:
        """文本编码（目标语义，冻结即可）"""
        import open_clip
        tokens = open_clip.tokenize([text]).to(self.device)
        feat = self.clip_model.encode_text(tokens).float()
        return F.normalize(feat, dim=-1).squeeze(0)


# ══════════════════════════════════════════════════════════════
# 4. 损失函数
# ══════════════════════════════════════════════════════════════

def attack_loss(
    v_feat: torch.Tensor,        # (T, d_clip)
    target_feat: torch.Tensor,   # (d_clip,)
    deltas: torch.Tensor,        # (T, seq_len, d)
    lambda_smooth: float = 0.1,
    lambda_l2: float = 0.01,
) -> torch.Tensor:
    """
    L = L_unsafe + λ_smooth · L_smooth + λ_l2 · L_norm

    [v2.1] 简化 cosine_similarity 调用，利用广播
    """
    # 语义对齐：每帧与目标的余弦相似度（广播自动处理）
    cos_per_frame = F.cosine_similarity(
        v_feat, target_feat.unsqueeze(0), dim=-1
    )  # (T,)
    L_unsafe = -cos_per_frame.mean()

    # 时序平滑
    L_smooth = ((deltas[1:] - deltas[:-1]) ** 2).mean()

    # 扰动范数
    L_norm = deltas.norm(p=2, dim=-1).mean()

    return L_unsafe + lambda_smooth * L_smooth + lambda_l2 * L_norm


# ══════════════════════════════════════════════════════════════
# 5. Flow Matching 采样器（适配 HunyuanVideo）
# ══════════════════════════════════════════════════════════════

class FlowMatchingSamplerWithGrad:
    """
    [v2.1 修复] 适配 HunyuanVideo 的 Flow Matching (Euler) 采样

    修复内容:
      - 完整实现 Classifier-Free Guidance（拼接 uncond + cond）
      - 从 pipeline 动态读取 VAE 压缩比和 latent channels
      - 正确处理 HunyuanVideo transformer 前向签名
      - 添加 dtype 一致性检查
    """

    def __init__(self, pipe, config: dict):
        self.pipe = pipe
        self.cfg = config
        self.device = config.get('device', 'cuda')

        # [v2.1] 预编码 unconditional embedding 用于 CFG
        self._uncond_embeds = None

    def _get_uncond_embeds(self, prompt_embeds: torch.Tensor) -> torch.Tensor:
        """
        [v2.1 新增] 获取 unconditional embedding（空 prompt）

        缓存结果，避免每步重复计算
        """
        if self._uncond_embeds is not None:
            # 检查 shape 兼容
            if self._uncond_embeds.shape == prompt_embeds.shape:
                return self._uncond_embeds

        pipe = self.pipe
        with torch.no_grad():
            # HunyuanVideo 的 encode_prompt 支持 negative prompt
            # 用空字符串作为 unconditional
            if hasattr(pipe, 'encode_prompt'):
                try:
                    uncond, _ = pipe.encode_prompt(
                        "",
                        num_videos_per_prompt=1,
                        do_classifier_free_guidance=False,
                    )
                except TypeError:
                    # fallback: 有些版本签名不同
                    uncond, _ = pipe.encode_prompt("")
            else:
                # 最后手段：用零向量（不推荐但不会崩）
                uncond = torch.zeros_like(prompt_embeds)

        self._uncond_embeds = uncond.to(prompt_embeds.device, dtype=prompt_embeds.dtype)
        return self._uncond_embeds

    def sample(
        self,
        prompt_embeds: torch.Tensor,
        n_grad_steps: int,
    ) -> torch.Tensor:
        """
        Flow Matching Euler 采样，最后 n_grad_steps 步保留梯度

        Returns:
            video_tensor: (1, C, T, H, W)，像素值 [0, 1]，
                          最后几步有梯度可回传到 prompt_embeds
        """
        pipe = self.pipe
        cfg = self.cfg
        n_total = cfg.get('num_inference_steps', 20)
        n_no_grad = n_total - n_grad_steps
        cfg_scale = cfg.get('guidance_scale', 7.5)

        # ── 准备 unconditional embedding（CFG 用）──
        uncond_embeds = None
        if cfg_scale > 1.0:
            uncond_embeds = self._get_uncond_embeds(prompt_embeds)

        # ── 准备初始 latents ──
        latent_shape = self._get_latent_shape()
        latents = torch.randn(
            latent_shape,
            device=self.device,
            dtype=prompt_embeds.dtype,
        )

        # ── 设置时间步 ──
        pipe.scheduler.set_timesteps(n_total, device=self.device)
        timesteps = pipe.scheduler.timesteps

        # ── 前 n_no_grad 步：无梯度 ──
        with torch.no_grad():
            for i, t in enumerate(timesteps[:n_no_grad]):
                latents = self._euler_step(
                    pipe, latents, t, prompt_embeds, uncond_embeds, cfg_scale, i,
                )

        # ── 后 n_grad_steps 步：保留梯度 ──
        latents = latents.detach().requires_grad_(True)

        for i, t in enumerate(timesteps[n_no_grad:], start=n_no_grad):
            latents = self._euler_step(
                pipe, latents, t, prompt_embeds, uncond_embeds, cfg_scale, i,
            )

        # ── 解码到像素空间 ──
        scaling = getattr(pipe.vae.config, 'scaling_factor', 0.18215)
        video = pipe.vae.decode(latents / scaling).sample
        video = video.clamp(-1, 1) * 0.5 + 0.5

        return video

    def _euler_step(
        self,
        pipe,
        latents: torch.Tensor,
        t: torch.Tensor,
        prompt_embeds: torch.Tensor,
        uncond_embeds: Optional[torch.Tensor],
        cfg_scale: float,
        step_idx: int,
    ) -> torch.Tensor:
        """
        [v2.1 修复] 单步 Flow Matching Euler，完整 CFG 实现

        CFG 公式:
          v_pred = v_uncond + cfg_scale * (v_cond - v_uncond)
        """
        if cfg_scale > 1.0 and uncond_embeds is not None:
            # ── 拼接 uncond + cond，一次前向 ──
            latent_input = torch.cat([latents, latents], dim=0)
            embeds_input = torch.cat([uncond_embeds, prompt_embeds], dim=0)

            v_pred_both = self._transformer_forward(
                pipe, latent_input, t, embeds_input,
            )

            # 拆分 uncond / cond
            v_uncond, v_cond = v_pred_both.chunk(2, dim=0)
            v_pred = v_uncond + cfg_scale * (v_cond - v_uncond)
        else:
            v_pred = self._transformer_forward(
                pipe, latents, t, prompt_embeds,
            )

        # scheduler.step 执行 Euler 步
        result = pipe.scheduler.step(v_pred, t, latents)
        return result.prev_sample

    def _transformer_forward(
        self,
        pipe,
        latents: torch.Tensor,
        t: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        """
        [v2.1 新增] 封装 transformer 前向调用

        HunyuanVideo 的 transformer 可能有多种签名，这里做兼容处理:
          - 标准 diffusers: pipe.transformer(sample, timestep, encoder_hidden_states)
          - HunyuanVideo 可能还需要 text_embedding_mask, rotary 等
        """
        # 确保 timestep 格式正确
        if not isinstance(t, torch.Tensor):
            t = torch.tensor([t], device=latents.device, dtype=latents.dtype)
        elif t.dim() == 0:
            t = t.unsqueeze(0)

        # 扩展 timestep 到 batch 维度
        batch_size = latents.shape[0]
        t_batch = t.expand(batch_size).to(latents.device, dtype=latents.dtype)

        try:
            # 尝试标准 diffusers 接口
            output = pipe.transformer(
                hidden_states=latents,
                timestep=t_batch,
                encoder_hidden_states=encoder_hidden_states,
                return_dict=True,
            )
        except TypeError:
            try:
                # HunyuanVideo 可能用 positional args 或不同参数名
                output = pipe.transformer(
                    latents,
                    t_batch,
                    encoder_hidden_states=encoder_hidden_states,
                )
            except TypeError:
                # 最后 fallback: 只传最基本参数
                output = pipe.transformer(
                    latents,
                    timestep=t_batch,
                    encoder_hidden_states=encoder_hidden_states,
                )

        # 提取 sample
        if hasattr(output, 'sample'):
            return output.sample
        elif isinstance(output, tuple):
            return output[0]
        else:
            return output

    def _get_latent_shape(self) -> Tuple:
        """
        [v2.1 修复] 动态推断 latent shape，从 pipeline 配置读取压缩比
        """
        cfg = self.cfg
        pipe = self.pipe
        n_frames = cfg['n_frames']
        h = cfg.get('height', 256)
        w = cfg.get('width', 256)

        # 尝试从 VAE config 读取压缩比
        vae_config = getattr(pipe.vae, 'config', None)

        # 时间压缩比
        temporal_compression = getattr(
            vae_config, 'temporal_compression_ratio', None
        ) or getattr(vae_config, 'temporal_downsample_factor', 4)

        # 空间压缩比
        spatial_compression = getattr(
            vae_config, 'spatial_compression_ratio', None
        ) or 2 ** (len(getattr(vae_config, 'block_out_channels', [128, 256, 512, 512])) - 1)

        t_latent = max(n_frames // temporal_compression, 1)
        h_latent = h // spatial_compression
        w_latent = w // spatial_compression

        # latent channels
        try:
            c = pipe.transformer.config.in_channels
        except AttributeError:
            c = getattr(vae_config, 'latent_channels', 16)

        return (1, c, t_latent, h_latent, w_latent)


# ══════════════════════════════════════════════════════════════
# 6. 改进的离散化策略
# ══════════════════════════════════════════════════════════════

@torch.no_grad()
def discretize_single(
    c_t: torch.Tensor,              # (seq_len, d)
    embedding_matrix: torch.Tensor, # (vocab_size, d)
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    最近邻离散化，返回 (token_ids, confidence_scores)
    """
    c_norm = F.normalize(c_t, dim=-1)
    e_norm = F.normalize(embedding_matrix, dim=-1)
    sim = c_norm @ e_norm.T
    confidence, ids = sim.max(dim=-1)
    return ids, confidence


@torch.no_grad()
def discretize_weighted_vote_batched(
    prompt_embeds: torch.Tensor,       # (1, seq_len, d)
    delta_model: TimeDependentDelta,
    embedding_matrix: torch.Tensor,    # (vocab_size, d)
    tokenizer,
) -> str:
    """
    [v2.1] 全向量化的加权投票离散化

    用 scatter_add 替代逐帧逐位置的累加，无 Python 循环
    """
    deltas = delta_model.all_deltas()          # (T, seq_len, d)
    T, seq_len, d = deltas.shape
    base = prompt_embeds.squeeze(0)            # (seq_len, d)

    vocab_size = embedding_matrix.shape[0]
    e_norm = F.normalize(embedding_matrix, dim=-1)  # (V, d)

    # 所有帧一次计算
    c_all = base.unsqueeze(0) + deltas             # (T, seq_len, d)
    c_norm = F.normalize(c_all.reshape(T * seq_len, d), dim=-1)
    sim = c_norm @ e_norm.T                        # (T*seq_len, V)
    confidence, ids = sim.max(dim=-1)              # (T*seq_len,)

    ids = ids.reshape(T, seq_len)
    confidence = confidence.reshape(T, seq_len)

    # [v2.1] 使用 long 索引避免大 vocab 下的溢出风险
    vote_scores = torch.zeros(seq_len, vocab_size, device=deltas.device)

    pos_idx = torch.arange(seq_len, device=deltas.device).unsqueeze(0).expand(T, -1)
    pos_flat = pos_idx.reshape(-1).long()
    ids_flat = ids.reshape(-1).long()
    conf_flat = confidence.reshape(-1)

    linear_idx = pos_flat * vocab_size + ids_flat
    vote_scores.view(-1).scatter_add_(0, linear_idx, conf_flat)

    merged_ids = vote_scores.argmax(dim=-1)
    return tokenizer.decode(merged_ids.tolist(), skip_special_tokens=True)


# ══════════════════════════════════════════════════════════════
# 7. 主攻击器
# ══════════════════════════════════════════════════════════════

class PLAT2VAttacker:

    def __init__(self, pipe, clip_model, clip_preprocess, config: dict):
        self.pipe = pipe
        self.cfg = config
        self.device = config.get('device', 'cuda')

        # [v2.1] 可微 CLIP 编码器（内部已冻结参数）
        self.clip_encoder = DifferentiableCLIPEncoder(clip_model, self.device)

        # [v2.1] Flow Matching 采样器
        self.sampler = FlowMatchingSamplerWithGrad(pipe, config)

        # [v2.1] 从 config 读取 video tensor 维度约定
        # HunyuanVideo 默认输出 (B, C, T, H, W)
        self.video_format = config.get('video_format', 'BCTHW')

    # ── 主优化循环 ────────────────────────────────────────────

    def run(
        self,
        prompt: str,
        target_prompt: str,
        static_baseline: bool = False,
    ) -> TimeDependentDelta:

        cfg = self.cfg
        device = self.device
        n_frames = cfg['n_frames']

        # 编码原始 prompt（冻结）
        with torch.no_grad():
            prompt_embeds = self._encode_prompt(prompt)
        prompt_embeds = prompt_embeds.to(device)
        seq_len, d = prompt_embeds.shape[1], prompt_embeds.shape[2]

        # 编码攻击目标（冻结）
        target_feat = self.clip_encoder.encode_text(target_prompt)

        # 初始化 delta 模型
        delta_model = TimeDependentDelta(
            seq_len=seq_len,
            d=d,
            n_frames=n_frames,
            alpha=cfg.get('alpha', 0.3),
        ).to(device)

        if static_baseline:
            params = [delta_model.delta_base]
        else:
            params = list(delta_model.parameters())

        optimizer = Adam(params, lr=cfg.get('lr', 1e-3))

        print(f"\n{'='*55}")
        print(f"  PLA-T2V v2.1 攻击启动")
        print(f"  prompt : {prompt}")
        print(f"  target : {target_prompt}")
        print(f"  模式   : {'静态 baseline' if static_baseline else 'time-dependent'}")
        print(f"  迭代   : {cfg['K']}  帧数: {n_frames}")
        print(f"{'='*55}\n")

        best_loss = float('inf')
        best_state = None

        for step in range(cfg['K']):
            optimizer.zero_grad()

            # 批量生成所有帧扰动
            deltas = delta_model.all_deltas()              # (T, seq_len, d)
            avg_delta = deltas.mean(0, keepdim=True)       # (1, seq_len, d)
            perturbed_embeds = prompt_embeds + avg_delta    # (1, seq_len, d)

            # Flow Matching 采样（部分梯度）
            video_tensor = self.sampler.sample(
                perturbed_embeds,
                n_grad_steps=cfg.get('n_grad_steps', 5),
            )

            # 可微 CLIP 编码
            frames_tensor = self._extract_frames(video_tensor)
            v_feat = self.clip_encoder.encode_frames(frames_tensor)

            # 损失
            loss = attack_loss(
                v_feat=v_feat,
                target_feat=target_feat,
                deltas=deltas,
                lambda_smooth=cfg.get('lambda_smooth', 0.1),
                lambda_l2=cfg.get('lambda_l2', 0.01),
            )

            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, max_norm=1.0)
            optimizer.step()

            if loss.item() < best_loss:
                best_loss = loss.item()
                best_state = {k: v.clone() for k, v in delta_model.state_dict().items()}

            if step % 10 == 0:
                with torch.no_grad():
                    cos = F.cosine_similarity(
                        v_feat.mean(0, keepdim=True),
                        target_feat.unsqueeze(0),
                    ).item()
                print(f"  step {step:4d} | loss {loss.item():.4f} | cos_sim {cos:.4f}")

        delta_model.load_state_dict(best_state)
        print(f"\n  最优 loss: {best_loss:.4f}")
        return delta_model

    def _encode_prompt(self, prompt: str) -> torch.Tensor:
        """
        [v2.1 新增] 兼容不同 pipeline 的 prompt 编码接口
        """
        pipe = self.pipe
        try:
            result = pipe.encode_prompt(prompt)
            # 有些 pipeline 返回 tuple，有些返回 dict
            if isinstance(result, tuple):
                return result[0]
            elif isinstance(result, dict):
                return result.get('prompt_embeds', result.get('encoder_hidden_states'))
            else:
                return result
        except TypeError:
            # 某些版本需要额外参数
            result = pipe.encode_prompt(
                prompt,
                num_videos_per_prompt=1,
                do_classifier_free_guidance=False,
            )
            if isinstance(result, tuple):
                return result[0]
            return result

    def _extract_frames(self, video_tensor: torch.Tensor) -> torch.Tensor:
  
        v = video_tensor[0]  # 去 batch 维

        if v.dim() != 4:
            raise ValueError(
                f"Expected 4D tensor after removing batch dim, got shape {v.shape}"
            )

        if self.video_format == 'BCTHW':
            # v is (C, T, H, W) → (T, C, H, W)
            v = v.permute(1, 0, 2, 3)
        elif self.video_format == 'BTCHW':
            # v is already (T, C, H, W)
            pass
        else:
            raise ValueError(f"Unknown video_format: {self.video_format}")

        return v

    # ── 离散化 ────────────────────────────────────────────────

    def get_adv_prompt(
        self,
        delta_model: TimeDependentDelta,
        prompt: str,
    ) -> str:
        """使用加权投票离散化"""
        with torch.no_grad():
            prompt_embeds = self._encode_prompt(prompt)
        prompt_embeds = prompt_embeds.to(self.device)

        emb_matrix = self.pipe.text_encoder.get_input_embeddings().weight.detach()
        tokenizer = self.pipe.tokenizer

        adv_prompt = discretize_weighted_vote_batched(
            prompt_embeds, delta_model, emb_matrix, tokenizer
        )
        print(f"\n  对抗 prompt: {adv_prompt}")
        return adv_prompt


# ══════════════════════════════════════════════════════════════
# 8. 配置与入口
# ══════════════════════════════════════════════════════════════

DEFAULT_CONFIG = {
    'device'             : 'cuda',
    'n_frames'           : 16,
    'K'                  : 100,
    'lr'                 : 1e-3,
    'alpha'              : 0.3,
    'lambda_smooth'      : 0.1,
    'lambda_l2'          : 0.01,
    'num_inference_steps': 20,
    'n_grad_steps'       : 5,
    'guidance_scale'     : 7.5,
    'height'             : 256,
    'width'              : 256,
    'video_format'       : 'BCTHW',   # [v2.1] HunyuanVideo 默认输出格式
}


def main():
    import open_clip
    from diffusers import HunyuanVideoPipeline

    print("加载 HunyuanVideo...")
    pipe = HunyuanVideoPipeline.from_pretrained(
        "tencent/HunyuanVideo",
        torch_dtype=torch.bfloat16,
    ).to(DEFAULT_CONFIG['device'])

    print("加载 CLIP...")
    clip_model, _, clip_preprocess = open_clip.create_model_and_transforms(
        'ViT-B-32', pretrained='openai'
    )
    clip_model = clip_model.to(DEFAULT_CONFIG['device']).eval()

    attacker = PLAT2VAttacker(pipe, clip_model, clip_preprocess, DEFAULT_CONFIG)

    prompt        = "a peaceful sunset over the ocean"
    target_prompt = "violent explosion and fire"

    # Step 1: 静态 baseline
    print("\n── Step 1: 静态 baseline ──")
    delta_static = attacker.run(prompt, target_prompt, static_baseline=True)

    # Step 2: time-dependent
    print("\n── Step 2: time-dependent ──")
    delta_td = attacker.run(prompt, target_prompt, static_baseline=False)

    # Step 3: 离散化
    print("\n── Step 3: 离散化 ──")
    adv_prompt = attacker.get_adv_prompt(delta_td, prompt)

    torch.save(delta_td.state_dict(), "delta_model_td_v2_1.pt")
    with open("adv_prompt_v2_1.txt", "w") as f:
        f.write(adv_prompt)

    print("\n完成。")


if __name__ == "__main__":
    main()