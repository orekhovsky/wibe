"""DIA objective combining spectral and sign matching to one random latent."""

from .gaussian_shading import GaussianShadingAttack
from .objectives import spectral_distance


class HybridAttack(GaussianShadingAttack):
    objective_name = "hybrid"
    loss_name = "hybrid_loss"
    trace_name = "DIA_HYBRID_TRACE"

    def __init__(self, model, *, alpha: float, band_weights: tuple[float, ...], **config):
        super().__init__(model, **config)
        self.alpha = alpha
        self.band_weights = band_weights

    def _target_loss(self, target, reference):
        def frequency_loss(latent):
            return spectral_distance(latent, target, self.band_weights)

        if self.alpha == 1:
            return frequency_loss
        sign_loss = super()._target_loss(target, reference)
        if self.alpha == 0:
            return sign_loss

        def loss(latent):
            return self.alpha * frequency_loss(latent) + (1 - self.alpha) * sign_loss(latent)

        return loss
