"""Load the original MiniCPM-o 4.5 code so that it also runs, correctly, on a Mac."""

from pathlib import Path

import numpy as np
import soundfile
import torch
from PIL import Image
from transformers import AutoModel

PROMPT = "Streaming Duplex Conversation! You are a helpful assistant."  # what the fast engine uses


def load(folder: Path, device: str, **settings):
    """Return the live version of the model. The voice part runs on the CPU unless there is an NVIDIA GPU."""
    if not torch.cuda.is_available():
        _run_voice_on_cpu()
    if device == "mps":
        _fix_attention()
    model = AutoModel.from_pretrained(
        str(folder), trust_remote_code=True, attn_implementation="sdpa", torch_dtype=torch.bfloat16, local_files_only=True
    )
    # The fast engine always listens for the first three seconds.
    return model.eval().to(device).as_duplex(force_listen_count=3, **settings)


def start(model, voice: Path, speak: bool = True) -> None:
    """Start a new conversation."""
    sample, rate = soundfile.read(voice, dtype="float32")
    if rate != 16000:
        import librosa

        sample = librosa.resample(sample, orig_sr=rate, target_sr=16000)
    # prepare() keeps what the model heard in the previous conversation, so clear it here.
    model.model.audio_past_key_values = None
    model.prepare(prefix_system_prompt=PROMPT, ref_audio=sample, prompt_wav_path=str(voice) if speak else None)


def take_in(model, sound: np.ndarray, picture: Image.Image) -> None:
    """Give the model one second of sound and a picture."""
    result = model.streaming_prefill(audio_waveform=sound, frame_list=[picture], max_slice_nums=1)
    if not result["success"]:
        raise RuntimeError(result["reason"] if "reason" in result else result)


def _run_voice_on_cpu() -> None:
    """The voice part asks for an NVIDIA GPU by name."""
    torch.Tensor.cuda = lambda self, *a, **k: self.to("cpu")
    torch.nn.Module.cuda = lambda self, *a, **k: self.to("cpu")
    import stepaudio2.token2wav as voice

    class Torch:
        def __getattr__(self, name):
            real = getattr(torch, name)
            if name not in ("tensor", "zeros", "ones"):
                return real
            return lambda *a, **k: real(*a, **(k | {"device": "cpu"} if k.get("device") == "cuda" else k))

    voice.torch = Torch()


def _fix_attention() -> None:
    """PyTorch 2.8 gets 16-bit attention wrong on a Mac GPU once the context reaches 1,024 tokens.

    The same step in 32-bit matches the CPU.
    """
    real = torch.nn.functional.scaled_dot_product_attention

    def exact(query, key, value, attn_mask=None, *args, **kwargs):
        if query.device.type != "mps" or query.dtype == torch.float32:
            return real(query, key, value, attn_mask, *args, **kwargs)
        mask = attn_mask.float() if attn_mask is not None and attn_mask.is_floating_point() else attn_mask
        return real(query.float(), key.float(), value.float(), mask, *args, **kwargs).to(query.dtype)

    torch.nn.functional.scaled_dot_product_attention = exact
