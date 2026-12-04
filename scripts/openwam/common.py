import torch
from resources import sha256 as sha256_file

class Recorder:
    """Captures reference/candidate step artifacts and timings."""

    def __init__(self):
        self.steps = []
        self.raw_actions = None
        self.final_latents = None
        self.video_frames = None
        self.forward_times = []
        self.export_times = []
        self.chain_times = []
        self.finalize_times = []

    def record_forward(self, t_v, t_a, latents, action_latents, noise, action_noise):
        self.steps.append({
            "t_v": float(t_v), "t_a": float(t_a),
            "latents": latents.detach().float().cpu(),
            "action_latents": action_latents.detach().float().cpu(),
            "noise": None if noise is None else noise.detach().float().cpu(),
            "action_noise": None if action_noise is None else action_noise.detach().float().cpu(),
        })


def build_joint_mask(driver, vstate, astate, cache):
    if "mask" in cache:
        return cache["mask"]
    s_video = int(vstate.hidden_states.shape[1])
    s_action = int(astate.payload.x_action.shape[1])
    mask = driver._build_attention_mask(
        s_video=s_video,
        s_action=s_action,
        video_tokens_per_frame=driver._video_tokens_per_frame(vstate),
        device=vstate.hidden_states.device,
    )
    cache["mask"] = mask.detach().cpu()
    return cache["mask"]


def cosine(a, b):
    a = a.double().reshape(-1)
    b = b.double().reshape(-1)
    return float(torch.dot(a, b) / (torch.linalg.vector_norm(a) * torch.linalg.vector_norm(b)))


def rel_l2(a, b):
    a = a.double().reshape(-1)
    b = b.double().reshape(-1)
    return float(torch.linalg.vector_norm(a - b) / torch.linalg.vector_norm(b))


def finite(t):
    return bool(torch.isfinite(t).all())



def to_u16(tensor):
    return tensor.detach().to(device="cpu", dtype=torch.bfloat16).contiguous().view(torch.uint16).numpy()
