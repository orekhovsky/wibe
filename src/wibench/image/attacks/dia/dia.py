"""DDIM Inversion Attack (DIA), Hong et al., ICCV 2025."""

import math
from collections.abc import Callable
from contextlib import nullcontext

import torch

from wibench.common.attacks import BaseAttack
from wibench.pipeline_type import PipelineType
from .objectives import project_l2


class DIAAttack(BaseAttack):
    """DDIM Inversion Attack with trajectory and reconstruction variants.

    Implements DIA-PT and DIA-R from `DIA: The Adversarial Exposure of
    Deterministic Inversion in Diffusion Models
    <https://arxiv.org/abs/2510.00778>`_. Based on the authors'
    `implementation <https://github.com/sohn1029/DIA>`__, distributed under
    the MIT license. Source details and adaptations are recorded in
    ``vendor/provenance.json``; the license is retained in ``vendor/LICENSE``.

    Parameters
    ----------
    variant : str
        ``"pt"`` for the trajectory objective or ``"r"`` for reconstruction.
    model_id : str
        Hugging Face identifier or local path of an epsilon-prediction
        Stable Diffusion model used by the attack.
    eps : float
        Maximum pixelwise perturbation in the input's ``[0, 1]`` scale.
        Zero returns a copy without loading the model.
    step_size : float
        Optimization step size in the same ``[0, 1]`` pixel scale.
    iterations : int
        Number of attack optimization iterations. Must be positive.
    num_inference_steps : int
        Number of DDIM steps, between 2 and 1000 inclusive.
    prompt : str
        Text conditioning for inversion and reconstruction. Defaults to an
        empty prompt; the original generation prompt is not required.
    seed : int or None
        An integer repeats an isolated attack RNG stream for each image.
        ``None`` consumes the caller's RNG stream.
    device : str or torch.device
        Device used for model execution.
    precision : str
        Model precision, ``"float16"`` or ``"float32"``. CPU execution
        requires ``"float32"``.
    revision : str or None
        Model revision passed to Hugging Face loading. Use ``"fp16"`` for
        an existing cache of SD 1.4's fp16 branch.
    cache_dir : str or None
        Cache directory passed to Hugging Face loading.
    local_files_only : bool
        Load cached model files without downloading missing files.
    objective : str
        ``"original"`` preserves the authors' PT/R implementation.
        ``"spectral"`` uses a project-specific random-target frequency
        objective on the inverted latent.
        ``"gaussian_shading"`` uses a smooth random-sign objective on the
        inverted latent. ``"hybrid"`` combines the spectral and sign losses
        using the same random target. All three require ``variant="pt"``.
    alpha : float
        Spectral weight for the hybrid objective in [0, 1] (default 0.5).
        The sign loss has weight 1 - alpha.
    pixel_norm : str
        Pixel budget: "linf" (default) or "l2" for the random-target objectives.
    min_psnr_db : float
        L2 mode: minimum PSNR relative to input RGB in [0,1], before PNG rounding.
    step_fraction : float
        L2 step length as a fraction of the per-image radius (default 0.1).
    reference_rmse : float
        Pixel scale in [0,1] for the quality penalty. Defaults to eps for Linf
        and 0.05 for L2, matching the Gaussian Shading Linf preset.
    spectral_band_weights : tuple of float
        Weights of radial frequency bands [0, 1/8), [1/8, 1/4),
        [1/4, 1/2), and [1/2, sqrt(1/2)] in cycles per latent pixel.
        All latent channels participate; no watermark mask is required.
    quality_weight : float
        Weight of mean squared pixel change normalized by the squared reference RMSE
        for the random-target objectives. This is not a perceptual guarantee.
    latent_scale_weight : float
        Weight of per-channel mean and log-standard-deviation changes
        for the random-target objectives.
    sign_temperature : float
        Positive temperature of the Gaussian Shading sign loss, in units of
        the clean inverted latent's channel standard deviation.

    Notes
    -----
    Supports IMAGE and PROMPT pipelines with 512x512 RGB inputs. The model
    is loaded on first use and reused across images. The attack receives
    neither the watermark key nor the detector.

    The default ``eps=0.025`` and ``step_size=1/510`` correspond to the
    authors' ``eps=0.05`` and ``lr=1/255`` in ``[-1, 1]``. A final float32
    projection enforces the requested perturbation budget. PNG quantization
    is separate and may change the saved pixel differences.

    Exact repeatability on CUDA also requires deterministic kernels; a seed
    alone does not guarantee bitwise-identical gradients across backends.
    The paper evaluates image editing disruption; watermark removal
    effectiveness must be measured for each watermark method.

    Example configurations are provided in ``configs/image/treering_dia.yml``
    and ``configs/image/gaussian_shading_dia_gs.yml``.
    """

    name = "dia"
    pipeline_type = PipelineType.ALL_IMAGE

    def __init__(
        self,
        variant: str = "pt",
        model_id: str = "CompVis/stable-diffusion-v1-4",
        eps: float | None = None,
        step_size: float | None = None,
        iterations: int = 20,
        num_inference_steps: int = 10,
        prompt: str = "",
        seed: int | None = 1234,
        device: str | torch.device = "cuda",
        precision: str = "float16",
        revision: str | None = None,
        cache_dir: str | None = None,
        local_files_only: bool = False,
        objective: str = "original",
        spectral_band_weights: tuple[float, ...] = (4.0, 2.0, 1.0, 1.0),
        quality_weight: float = 0.1,
        latent_scale_weight: float = 0.05,
        sign_temperature: float = 1.0,
        pixel_norm: str = "linf",
        min_psnr_db: float | None = None,
        step_fraction: float | None = None,
        reference_rmse: float | None = None,
        alpha: float = 0.5,
    ) -> None:
        super().__init__()
        if variant not in ("pt", "r"):
            raise ValueError("variant must be 'pt' or 'r'")
        if objective not in ("original", "spectral", "gaussian_shading", "hybrid"):
            raise ValueError("objective must be 'original', 'spectral', 'gaussian_shading' or 'hybrid'")
        if objective != "original" and variant != "pt":
            raise ValueError(f"The {objective} objective requires variant='pt'")
        if objective == "hybrid" and not 0 <= alpha <= 1:
            raise ValueError("alpha must be in [0, 1]")
        if objective in ("gaussian_shading", "hybrid"):
            if not math.isfinite(sign_temperature) or sign_temperature <= 0:
                raise ValueError("sign_temperature must be finite and positive")
        if (
            len(spectral_band_weights) != 4
            or any(not math.isfinite(w) or w < 0 for w in spectral_band_weights)
            or sum(spectral_band_weights) <= 0
        ):
            raise ValueError("Provide four finite nonnegative band weights with positive sum")
        for name, value in (("quality_weight", quality_weight),
                            ("latent_scale_weight", latent_scale_weight)):
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        if pixel_norm == "l2":
            if objective == "original" or eps is not None or step_size is not None:
                raise ValueError("L2 requires a random-target objective and PSNR-based parameters")
            if min_psnr_db is None or not math.isfinite(min_psnr_db) or min_psnr_db < 0:
                raise ValueError("L2 requires a finite nonnegative min_psnr_db")
            step_fraction = 0.1 if step_fraction is None else step_fraction
            # The public input contract is one RGB image at 512 x 512.
            eps = math.sqrt(3 * 512 * 512) * 10 ** (-min_psnr_db / 20)
            step_size = step_fraction * eps
            default_reference = 0.05
        elif pixel_norm == "linf":
            if min_psnr_db is not None or step_fraction is not None:
                raise ValueError("min_psnr_db and step_fraction require pixel_norm=l2")
            eps = 0.025 if eps is None else eps
            step_size = 1 / 510 if step_size is None else step_size
            if not math.isfinite(eps) or not 0 <= eps <= 1:
                raise ValueError("eps must be finite and in [0, 1]")
            default_reference = eps or 0.025
        else:
            raise ValueError("pixel_norm must be linf or l2")
        if reference_rmse is None:
            reference_rmse = default_reference
        elif objective == "original" or not math.isfinite(reference_rmse) or reference_rmse <= 0:
            raise ValueError("reference_rmse must be positive and requires a random-target objective")
        self.pixel_norm = pixel_norm
        if not math.isfinite(step_size) or step_size <= 0:
            raise ValueError("step_size must be finite and positive")
        if not isinstance(iterations, int) or iterations < 1:
            raise ValueError("iterations must be a positive integer")
        if (
            not isinstance(num_inference_steps, int)
            or not 2 <= num_inference_steps <= 1000
        ):
            raise ValueError(
                "num_inference_steps must be an integer in [2, 1000]"
            )
        if precision not in ("float16", "float32"):
            raise ValueError("precision must be 'float16' or 'float32'")
        self.device = torch.device(device)
        if self.device.type == "cpu" and precision == "float16":
            raise ValueError("Use precision='float32' on CPU")
        self.seed = seed
        self.eps = eps
        self.dtype = getattr(torch, precision)
        self._method: Callable[..., torch.Tensor] | None = None
        self._loading = dict(
            variant=variant,
            model_id=model_id,
            revision=revision,
            cache_dir=cache_dir,
            local_files_only=local_files_only,
            device=self.device,
            dtype=self.dtype,
            eps=eps,
            step_size=step_size,
            iterations=iterations,
            num_inference_steps=num_inference_steps,
            prompt=prompt,
            objective=objective,
            pixel_norm=pixel_norm,
            reference_rmse=reference_rmse,
            spectral_band_weights=tuple(spectral_band_weights),
            quality_weight=quality_weight,
            latent_scale_weight=latent_scale_weight,
            sign_temperature=sign_temperature,
            alpha=alpha,
        )

    def __call__(self, image: torch.Tensor) -> torch.Tensor:
        """Apply DIA to an image without modifying the input tensor.

        Parameters
        ----------
        image : torch.Tensor
            Finite floating-point RGB pixels in ``[0, 1]``, with shape
            ``(3, 512, 512)``. No resize or crop is performed.

        Returns
        -------
        torch.Tensor
            Detached float32 image on CPU with the same shape and pixels
            in ``[0, 1]``, within ``eps`` of the input image.

        Raises
        ------
        ValueError
            If the input shape, pixel range or dtype is unsupported.
        RuntimeError
            If the attack produces an invalid image.
        """
        if not isinstance(image, torch.Tensor) or image.shape != (3, 512, 512):
            raise ValueError(
                "DIA requires a 3x512x512 RGB tensor; "
                "resize explicitly if needed"
            )
        if not image.is_floating_point() or not torch.isfinite(image).all():
            raise ValueError(
                "DIA requires finite floating-point pixels in [0, 1]"
            )
        if image.min() < 0 or image.max() > 1:
            raise ValueError("DIA requires pixels in [0, 1]")
        original = image.detach().to(device="cpu", dtype=torch.float32)
        if self.eps == 0:
            return original.clone()
        devices = []
        if self.device.type == "cuda":
            devices = [
                self.device.index
                if self.device.index is not None
                else torch.cuda.current_device()
            ]
        rng = (
            torch.random.fork_rng(devices=devices)
            if self.seed is not None
            else nullcontext()
        )
        with rng, torch.enable_grad():
            if self._method is None:
                from .backend import load_method
                self._method = load_method(**self._loading)
            if self.seed is not None:
                torch.random.default_generator.manual_seed(self.seed)
                for index in devices:
                    torch.cuda.default_generators[index].manual_seed(self.seed)
            source = (2 * original.unsqueeze(0) - 1).to(
                self.device, torch.float32 if self.pixel_norm == "l2" else self.dtype
            )
            result = self._method(
                source_latents=source, target_latents=source.clone()
            )
        result = (result.detach().float().cpu().squeeze(0) + 1) / 2
        if result.shape != original.shape or not torch.isfinite(result).all():
            raise RuntimeError("DIA produced an invalid image")
        # Enforce the public budget in fp32 despite fp16 rounding.
        if self.pixel_norm == "l2":
            return (original + project_l2(result - original, self.eps)).clamp(0, 1)
        result = torch.maximum(
            torch.minimum(result, original + self.eps), original - self.eps
        )
        return result.clamp(0, 1)
