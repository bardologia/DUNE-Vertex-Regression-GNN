"""Stochastic optical-light augmentation for sensor counts and intensities."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from configuration.data.general import AugmentationConfig


@dataclass(frozen=True)
class _LightNoiseModes:
    """Supported noise injection modes for active sensor channels."""

    additive       : str = "additive"
    multiplicative : str = "multiplicative"


class Augmentation:
    """Applies configurable photon-count and optical-light perturbations.

    Attributes:
        config : Settings controlling which augmentation stages run and their parameters.
    """

    def __init__(self, config: AugmentationConfig) -> None:
        """Initializes the augmentation stage with its configuration."""
        self.config = config

    @property
    def active(self) -> bool:
        """Returns whether augmentation is enabled."""
        return self.config.enabled

    def _photon_thinning(self, counts: np.ndarray, generator: np.random.Generator) -> np.ndarray:
        """Applies binomial survival thinning to integer-rounded photon counts."""
        integer_counts = np.maximum(np.round(counts), 0).astype(np.int64)
        return generator.binomial(integer_counts, self.config.photon_thinning_survival).astype(np.float32)

    def _gain_jitter(self, light: np.ndarray, generator: np.random.Generator) -> np.ndarray:
        """Scales the entire event light vector by a shared Gaussian gain factor."""
        gain = 1.0 + generator.normal(0.0, self.config.gain_jitter_sigma)
        return light * max(gain, 0.0)

    def _light_noise(self, light: np.ndarray, generator: np.random.Generator) -> np.ndarray:
        """Perturbs active sensor channels with additive or multiplicative Gaussian noise.

        Args:
            light     : Per-channel light intensities for one event.
            generator : Random number generator for sampling perturbations.

        Returns:
            Non-negative perturbed light intensities.

        Raises:
            ValueError : If ``config.light_noise_mode`` is neither additive nor multiplicative.
        """
        hit_mask = light > 0.0

        if self.config.light_noise_mode == _LightNoiseModes.additive:
            light = light + np.where(hit_mask, generator.normal(0.0, self.config.light_noise_sigma, size=light.shape), 0.0)
        elif self.config.light_noise_mode == _LightNoiseModes.multiplicative:
            factors = 1.0 + generator.normal(0.0, self.config.light_noise_sigma, size=light.shape)
            light   = np.where(hit_mask, light * factors, light)
        else:
            raise ValueError(f"Unknown light_noise_mode '{self.config.light_noise_mode}'. Expected '{_LightNoiseModes.additive}' or '{_LightNoiseModes.multiplicative}'.")

        return np.maximum(light, 0.0)

    def _sensor_dropout(self, light: np.ndarray, generator: np.random.Generator) -> np.ndarray:
        """Zeroes active sensor channels independently with the configured dropout probability."""
        hit_mask  = light > 0.0
        drop_mask = (generator.random(size=light.shape) < self.config.sensor_dropout_probability) & hit_mask

        light[drop_mask] = 0.0
        return light

    def _spurious_activation(self, light: np.ndarray, generator: np.random.Generator) -> np.ndarray:
        """Activates dark sensor channels with uniform spurious light intensities."""
        dark_mask     = light <= 0.0
        activate_mask = (generator.random(size=light.shape) < self.config.spurious_activation_probability) & dark_mask
        activations   = generator.uniform(0.0, self.config.spurious_activation_max_light, size=light.shape)

        light[activate_mask] = activations[activate_mask]
        return light

    def apply_to_counts(self, counts: np.ndarray, generator: np.random.Generator) -> np.ndarray:
        """Applies count-stage augmentations to photon counts.

        Args:
            counts    : Detected photon counts per sensor channel.
            generator : Random number generator for sampling perturbations.

        Returns:
            Possibly thinned photon counts.
        """
        if self.config.enabled and self.config.photon_thinning_enabled:
            counts = self._photon_thinning(counts, generator)
        return counts

    def apply_to_light(self, light: np.ndarray, generator: np.random.Generator) -> np.ndarray:
        """Applies intensity-stage augmentations to per-channel light values.

        Args:
            light     : Per-channel light intensities for one event.
            generator : Random number generator for sampling perturbations.

        Returns:
            Augmented non-negative float32 light intensities.
        """
        if not self.config.enabled:
            return light

        light = light.astype(np.float32).copy()

        if self.config.gain_jitter_enabled:
            light = self._gain_jitter(light, generator)
        if self.config.light_noise_enabled:
            light = self._light_noise(light, generator)
        if self.config.sensor_dropout_enabled:
            light = self._sensor_dropout(light, generator)
        if self.config.spurious_activation_enabled:
            light = self._spurious_activation(light, generator)

        return np.maximum(light, 0.0)
