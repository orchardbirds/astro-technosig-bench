"""Unified frozen embedding extractors for the 5-rung specialization ladder."""

from __future__ import annotations

import pickle
import re
from abc import ABC, abstractmethod
from collections.abc import Callable

import numpy as np
import timm
import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from timm.models.vision_transformer import VisionTransformer
from torch import nn
from tqdm import tqdm

from astro_technosig_bench.viz import decals_grz_to_rgb


def center_crop_grz(images_grz: np.ndarray, size: int = 144) -> np.ndarray:
    """Center-crop (N, H, W, 3) cutouts to (N, size, size, 3)."""
    _, h, w, _ = images_grz.shape
    y0 = (h - size) // 2
    x0 = (w - size) // 2
    return images_grz[:, y0 : y0 + size, x0 : x0 + size, :]


def astroclip_to_rgb(image_grz: np.ndarray, m: float = 0.03, Q: float = 20.0) -> np.ndarray:
    """Official PolymathicAI/AstroCLIP ToRGB transform (Legacy Survey arcsinh stretch).

    Maps linear nanomaggies (H, W, 3) [g, r, z] -> [0, 1] float32 RGB (R=z, G=r, B=g).
    """
    scales = [(2, 6.0), (1, 3.4), (0, 2.2)]  # (target RGB plane, band scale) for g, r, z
    h, w, _ = image_grz.shape
    intensity = np.zeros((h, w), dtype=np.float32)
    for b, (_, scale) in enumerate(scales):
        intensity += np.maximum(0.0, image_grz[:, :, b] * scale + m)
    intensity /= 3.0

    f_i = np.arcsinh(Q * intensity) / np.sqrt(Q)
    denom = intensity + (intensity == 0.0) * 1e-6
    rgb = np.zeros((h, w, 3), dtype=np.float32)
    for b, (plane, scale) in enumerate(scales):
        rgb[:, :, plane] = (image_grz[:, :, b] * scale + m) * f_i / denom

    return np.clip(rgb, 0.0, 1.0)


def batch_grz_to_rgb_tensor(
    batch_grz: np.ndarray,
    crop_size: int = 144,
    out_size: int = 224,
    mean: tuple[float, float, float] = (0.485, 0.456, 0.406),
    std: tuple[float, float, float] = (0.229, 0.224, 0.225),
) -> torch.Tensor:
    """Convert linear DECaLS (B, H, W, 3) -> normalized (B, 3, out_size, out_size) float32 tensor."""
    cropped = center_crop_grz(batch_grz, size=crop_size)
    rgb = np.stack([decals_grz_to_rgb(img) for img in cropped], axis=0)
    t = torch.from_numpy(rgb).permute(0, 3, 1, 2).contiguous()
    if out_size != crop_size:
        t = F.interpolate(t, size=(out_size, out_size), mode="bilinear", align_corners=False)
    mean_t = torch.tensor(mean, dtype=torch.float32).view(1, 3, 1, 1)
    std_t = torch.tensor(std, dtype=torch.float32).view(1, 3, 1, 1)
    return (t - mean_t) / std_t


def batch_grz_to_astroclip_tensor(batch_grz: np.ndarray, crop_size: int = 144) -> torch.Tensor:
    """Official AstroDINO / AstroCLIP preprocessing: ToRGB -> CenterCrop(144) -> (B, 3, 144, 144)."""
    rgb = np.stack([astroclip_to_rgb(img) for img in batch_grz], axis=0)
    rgb = center_crop_grz(rgb, size=crop_size)
    return torch.from_numpy(rgb).permute(0, 3, 1, 2).contiguous()


class _SafeCheckpointUnpickler(pickle.Unpickler):
    """Unpickles Lightning checkpoints without requiring legacy astroclip/lightning packages."""

    def find_class(self, module: str, name: str):  # type: ignore[override]
        if any(module.startswith(p) for p in ("astroclip", "pytorch_lightning", "lightning", "dinov2")):
            return type(name, (dict,), {"__init__": lambda self, *a, **kw: None})
        return super().find_class(module, name)


class _SafePickleModule:
    Unpickler = _SafeCheckpointUnpickler

    @staticmethod
    def load(f, **kwargs):
        return _SafeCheckpointUnpickler(f).load()


def _build_astrodino_vit(state_dict: dict[str, torch.Tensor], prefix: str) -> VisionTransformer:
    """Build exact ViT-Large/12 (144x144) matching PolymathicAI/AstroDINO and load weights."""
    vit = VisionTransformer(
        img_size=144,
        patch_size=12,
        in_chans=3,
        num_classes=0,
        embed_dim=1024,
        depth=24,
        num_heads=16,
        mlp_ratio=4.0,
        qkv_bias=True,
        init_values=1e-5,
    )
    mapped: dict[str, torch.Tensor] = {}
    block_re = re.compile(r"^blocks\.\d+\.(\d+)\.(.*)$")
    for key, val in state_dict.items():
        if not key.startswith(prefix):
            continue
        sub = key[len(prefix) :]
        if sub == "mask_token":
            continue
        m = block_re.match(sub)
        if m:
            sub = f"blocks.{m.group(1)}.{m.group(2)}"
        mapped[sub] = val

    missing, unexpected = vit.load_state_dict(mapped, strict=False)
    if missing or unexpected:
        raise RuntimeError(
            f"AstroDINO ViT weight mismatch! missing={missing[:5]}, unexpected={unexpected[:5]}"
        )
    return vit


class _AstroClipCrossAttentionHead(nn.Module):
    """Exact replica of PolymathicAI/AstroCLIP CrossAttentionHead."""

    def __init__(self, embed_dim: int = 1024, n_head: int = 4, model_embed_dim: int = 1024) -> None:
        super().__init__()
        self.query = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.multihead_attn = nn.MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=n_head,
            batch_first=True,
            kdim=model_embed_dim,
            vdim=model_embed_dim,
        )
        self.layernorm = nn.LayerNorm(embed_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        q = self.query.expand(x.shape[0], -1, -1)
        attn_out = self.multihead_attn(query=q, key=x, value=x, average_attn_weights=False)[0]
        return self.layernorm(attn_out)


class _AstroClipMLP(nn.Module):
    """Exact replica of PolymathicAI/AstroCLIP 2-layer GELU MLP."""

    def __init__(self, in_features: int = 1024, hidden_features: int = 4096) -> None:
        super().__init__()
        self.encoder = nn.Linear(in_features, hidden_features)
        self.decoder = nn.Linear(hidden_features, in_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decoder(F.gelu(self.encoder(x)))


class BaseEmbedder(ABC):
    """Common interface for frozen image embedding extractors."""

    name: str
    family: str

    @abstractmethod
    def embed_batch(self, batch_grz: np.ndarray) -> np.ndarray:
        """Embed a batch of linear-flux (B, H, W, 3) [g, r, z] cutouts -> (B, D) float32."""

    def embed_all(self, images_grz: np.ndarray, batch_size: int = 32, desc: str = "") -> np.ndarray:
        chunks = []
        label = desc or f"Embedding ({self.name})"
        for start in tqdm(range(0, len(images_grz), batch_size), desc=label):
            batch = images_grz[start : start + batch_size]
            emb = self.embed_batch(batch)
            chunks.append(np.asarray(emb, dtype=np.float32))
        return np.concatenate(chunks, axis=0)


class TimmRGBEmbedder(BaseEmbedder):
    """Wrapper for timm vision backbones (Vanilla DINOv2, Zoobot)."""

    def __init__(
        self,
        name: str,
        family: str,
        timm_id: str,
        device: torch.device,
        out_size: int | None = None,
    ) -> None:
        self.name = name
        self.family = family
        self.device = device
        create_kwargs: dict[str, object] = {"pretrained": True, "num_classes": 0}
        if out_size is not None and "vit" in timm_id:
            create_kwargs["dynamic_img_size"] = True
        self.model = timm.create_model(timm_id, **create_kwargs)
        self.model.eval().to(device)

        cfg = timm.data.resolve_model_data_config(self.model)
        self.mean = tuple(float(x) for x in cfg["mean"])
        self.std = tuple(float(x) for x in cfg["std"])
        self.out_size = out_size or int(cfg["input_size"][-1])

    @torch.inference_mode()
    def embed_batch(self, batch_grz: np.ndarray) -> np.ndarray:
        x = batch_grz_to_rgb_tensor(
            batch_grz,
            crop_size=144,
            out_size=self.out_size,
            mean=self.mean,
            std=self.std,
        ).to(self.device)
        feats = self.model(x)
        if feats.ndim > 2:
            feats = feats.mean(dim=tuple(range(2, feats.ndim)))
        return feats.detach().cpu().float().numpy()


class AstroDINOEmbedder(BaseEmbedder):
    """Pure-PyTorch loader for official PolymathicAI/AstroDINO (`polymathic-ai/astrodino`)."""

    def __init__(self, device: torch.device) -> None:
        self.name = "astrodino"
        self.family = "astronomy_ssl"
        self.device = device

        ckpt_path = hf_hub_download(repo_id="polymathic-ai/astrodino", filename="astrodino.ckpt")
        obj = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        sd = obj["teacher"]
        self.model = _build_astrodino_vit(sd, prefix="backbone.").eval().to(device)

    @torch.inference_mode()
    def embed_batch(self, batch_grz: np.ndarray) -> np.ndarray:
        x = batch_grz_to_astroclip_tensor(batch_grz, crop_size=144).to(self.device)
        feats = self.model(x)  # CLS token (B, 1024)
        return feats.detach().cpu().float().numpy()


class AstroCLIPEmbedder(BaseEmbedder):
    """Pure-PyTorch loader for official PolymathicAI/AstroCLIP (`polymathic-ai/astroclip`)."""

    def __init__(self, device: torch.device) -> None:
        self.name = "astroclip"
        self.family = "astronomy_contrastive"
        self.device = device

        ckpt_path = hf_hub_download(repo_id="polymathic-ai/astroclip", filename="astroclip.ckpt")
        obj = torch.load(
            ckpt_path,
            map_location="cpu",
            weights_only=False,
            pickle_module=_SafePickleModule,
        )
        sd = obj["state_dict"]

        self.backbone = _build_astrodino_vit(sd, prefix="image_encoder.backbone.").eval().to(device)
        self.cross_attention = _AstroClipCrossAttentionHead(
            embed_dim=1024, n_head=4, model_embed_dim=1024
        )
        ca_sd = {
            k[len("image_encoder.cross_attention.") :]: v
            for k, v in sd.items()
            if k.startswith("image_encoder.cross_attention.")
        }
        self.cross_attention.load_state_dict(ca_sd, strict=True)
        self.cross_attention.eval().to(device)

        self.mlp = _AstroClipMLP(in_features=1024, hidden_features=4096)
        mlp_sd = {
            k[len("image_encoder.mlp.") :]: v
            for k, v in sd.items()
            if k.startswith("image_encoder.mlp.")
        }
        self.mlp.load_state_dict(mlp_sd, strict=True)
        self.mlp.eval().to(device)

    @torch.inference_mode()
    def embed_batch(self, batch_grz: np.ndarray) -> np.ndarray:
        x = batch_grz_to_astroclip_tensor(batch_grz, crop_size=144).to(self.device)
        # Exact ImageHead.forward from PolymathicAI/AstroCLIP
        tokens = self.backbone.patch_embed(x)
        for blk in self.backbone.blocks:
            tokens = blk(tokens)
        embedding = self.backbone.norm(tokens)
        pooled = self.cross_attention(embedding)
        out = self.mlp(pooled).squeeze(1)
        return out.detach().cpu().float().numpy()


class AIONEmbedder(BaseEmbedder):
    """Wrapper for Polymathic AI AION-1 (`polymathic-ai/aion-base`) on raw linear nanomaggies."""

    def __init__(
        self,
        device: torch.device,
        repo_id: str = "polymathic-ai/aion-base",
    ) -> None:
        from aion import AION
        from aion.codecs import CodecManager
        from aion.modalities import LegacySurveyImage

        self.name = "aion_base"
        self.family = "astronomy_omnimodal"
        self.device = device
        self.LegacySurveyImage = LegacySurveyImage

        self.model = AION.from_pretrained(repo_id).eval().to(device)
        self.codec_manager = CodecManager(device=device)

    @torch.inference_mode()
    def embed_batch(self, batch_grz: np.ndarray) -> np.ndarray:
        flux = torch.from_numpy(np.asarray(batch_grz, dtype=np.float32)).permute(0, 3, 1, 2).contiguous()
        flux = flux.to(self.device)
        img_mod = self.LegacySurveyImage(flux=flux, bands=["DES-G", "DES-R", "DES-Z"])
        tokens = self.codec_manager.encode(img_mod)
        enc = self.model.encode(tokens, num_encoder_tokens=576)
        if enc.ndim == 3:
            enc = enc.mean(dim=1)
        return enc.detach().cpu().float().numpy()


def build_embedder(model_name: str, device: torch.device) -> BaseEmbedder:
    """Factory for supported benchmark models."""
    registry: dict[str, Callable[[], BaseEmbedder]] = {
        "dinov2_vitb14": lambda: TimmRGBEmbedder(
            name="dinov2_vitb14",
            family="generalist_ssl",
            timm_id="vit_base_patch14_dinov2.lvd142m",
            device=device,
            out_size=224,
        ),
        "astrodino": lambda: AstroDINOEmbedder(device=device),
        "astroclip": lambda: AstroCLIPEmbedder(device=device),
        "aion_base": lambda: AIONEmbedder(device=device, repo_id="polymathic-ai/aion-base"),
        "zoobot_convnext_nano": lambda: TimmRGBEmbedder(
            name="zoobot_convnext_nano",
            family="astronomy_supervised",
            timm_id="hf-hub:mwalmsley/zoobot-encoder-convnext_nano",
            device=device,
        ),
    }
    if model_name not in registry:
        raise ValueError(f"Unknown model '{model_name}'. Available: {list(registry.keys())}")
    return registry[model_name]()
