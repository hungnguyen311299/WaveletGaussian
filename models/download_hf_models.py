from huggingface_hub import hf_hub_download

hf_hub_download(
    repo_id="stable-diffusion-v1-5/stable-diffusion-v1-5",
    filename="v1-5-pruned.ckpt",
    local_dir=".",
)

hf_hub_download(
    repo_id="lllyasviel/ControlNet-v1-1",
    revision="69fc48b9cbd98661f6d0288dc59b59a5ccb32a6b",
    filename="control_v11f1e_sd15_tile.pth",
    local_dir=".",
)

hf_hub_download(  # inpainting ControlNet (waveletgaussian on Mip-NeRF 360)
    repo_id="lllyasviel/ControlNet-v1-1",
    revision="69fc48b9cbd98661f6d0288dc59b59a5ccb32a6b",
    filename="control_v11p_sd15_inpaint.pth",
    local_dir=".",
)
