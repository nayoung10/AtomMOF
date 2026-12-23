"""
Building-block sequence generator for MOF generation.

Port of the sequence generator of MOFFlow-2 (https://github.com/nayoung10/MOFFlow-2, MIT License):
an autoregressive Transformer over SMILES tokens. One sequence describes one MOF:

    <BOS> metal.metal <SEP> linker.linker <EOS>

The conditional model attends to an embedding of a target property (CO2 working capacity, mmol/g).

The checkpoint is a slim copy of the MOFFlow-2 checkpoint:
    {"state_dict": weights, "model_cfg": model settings, "vocab": token -> index, "source": str}
"""
import math
from pathlib import Path
from typing import List, Optional

import torch
import torch.nn as nn
from tqdm import tqdm
from x_transformers import Decoder, TransformerWrapper, XLAutoregressiveWrapper


class Fourier(nn.Module):
    """Random Fourier features of a scalar (frequencies and phases are stored in the checkpoint)."""

    def __init__(self, embedding_size: int, bandwidth: float = 1.0):
        super().__init__()
        self.bandwidth = bandwidth
        self.frequencies = nn.Parameter(torch.randn(embedding_size), requires_grad=False)
        self.phases = nn.Parameter(torch.rand(embedding_size), requires_grad=False)

    def forward(self, a: torch.Tensor) -> torch.Tensor:
        return torch.cos((2 * torch.pi) * (self.bandwidth * a * self.frequencies + self.phases))


class SequenceGenerator(nn.Module):
    def __init__(self, vocab: dict, model_cfg: dict):
        super().__init__()
        self.vocab = dict(vocab)
        self.inv_vocab = {int(i): token for token, i in self.vocab.items()}
        self.max_seq_len = model_cfg["max_seq_len"]
        self.is_conditional = model_cfg["conditional"]

        attn = model_cfg["attention"]
        self.model = TransformerWrapper(
            num_tokens=len(self.vocab),
            max_seq_len=self.max_seq_len,
            attn_layers=Decoder(
                dim=attn["dim"],
                depth=attn["depth"],
                heads=attn["heads"],
                rotary_pos_emb=attn["rotary_pos_emb"],
                attn_flash=attn["attn_flash"],
                use_scalenorm=attn["use_scalenorm"],
                cross_attend=self.is_conditional,
            ),
        )
        if self.is_conditional:
            self.prop_linear = nn.Linear(1, attn["dim"])
            self.prop_fourier = Fourier(embedding_size=attn["dim"], bandwidth=1.0)

    @classmethod
    def from_checkpoint(cls, ckpt_path: str, device: str = "cpu") -> "SequenceGenerator":
        if not Path(ckpt_path).exists():
            raise FileNotFoundError(
                f"Sequence generator checkpoint not found: {ckpt_path}. "
                "Download `generation/` from https://huggingface.co/nayoung10/AtomMOF-ckpt (see README)."
            )
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        generator = cls(vocab=ckpt["vocab"], model_cfg=ckpt["model_cfg"])
        generator.load_state_dict(ckpt["state_dict"], strict=True)
        return generator.to(device).eval()

    def embed_property(self, target: torch.Tensor) -> torch.Tensor:
        """(B, 1) target values -> (B, 1, dim) context for cross-attention."""
        return (self.prop_linear(target) + self.prop_fourier(target)).unsqueeze(1)

    def decode(self, token_ids: List[int]) -> str:
        """Token indices -> sequence string, cut after the first <EOS> (the rest is padding)."""
        eos = self.vocab["<EOS>"]
        if eos in token_ids:
            token_ids = token_ids[: token_ids.index(eos) + 1]
        return "".join(self.inv_vocab.get(i, "<UNK>") for i in token_ids if i != self.vocab["<PAD>"])

    @torch.no_grad()
    def sample(
        self,
        num_samples: int,
        batch_size: int = 100,
        temperature: float = 1.0,
        target_property: Optional[float] = None,
    ) -> List[str]:
        """Sample `num_samples` sequences. `target_property` is required by the conditional model."""
        device = next(self.parameters()).device
        if self.is_conditional and target_property is None:
            raise ValueError("The conditional sequence generator needs `target_property`.")
        if not self.is_conditional and target_property is not None:
            raise ValueError("`target_property` is set, but this sequence generator is unconditional.")

        context = None
        if self.is_conditional:
            target = torch.full((batch_size, 1), float(target_property), dtype=torch.float32, device=device)
            context = self.embed_property(target)

        wrapper = XLAutoregressiveWrapper(self.model, ignore_index=-100, pad_value=self.vocab["<PAD>"])
        sequences = []
        for _ in tqdm(range(math.ceil(num_samples / batch_size)), desc="Sampling building blocks"):
            prompt = torch.full((batch_size, 1), self.vocab["<BOS>"], dtype=torch.long, device=device)
            generated = wrapper.generate(
                prompt,
                mask=None,
                seq_len=self.max_seq_len,
                eos_token=self.vocab["<EOS>"],
                temperature=temperature,
                context=context,
            )
            sequences.extend(self.decode(seq.tolist()) for seq in generated)
        return sequences[:num_samples]
