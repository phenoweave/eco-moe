import numpy as np
import torch as t
import lightning.pytorch as pl
from .encoder import RobotConvEncoder
from .decoder import RobotConvDecoder


class StarVAE(pl.LightningModule):
    """Star robot VAE used for checkpoint loading and inference.

    The refactored project no longer supports training this VAE in-tree. This
    class intentionally keeps only the inference surface needed by evolution and
    robot-config latent tooling.

    Args:
        e_dim: Latent vector dimension.
        min_num_nodes: Minimum number of robot nodes used by the original
            checkpoint configuration.
        max_num_nodes: Maximum number of robot nodes supported by the decoder.
        grid_size: Cubic voxel grid side length.
        vrn_dim: Voxception network base channel dimension.
        vrn_depth: Number of Voxception residual blocks per stage.
        conv_layers: Number of encoder/decoder downsample or upsample stages.
        beta: Legacy checkpoint hyperparameter retained for load compatibility.
        lr: Legacy checkpoint hyperparameter retained for load compatibility.
        step_size: Legacy checkpoint hyperparameter retained for load
            compatibility.
        gamma: Legacy checkpoint hyperparameter retained for load compatibility.
    """

    def __init__(
        self,
        e_dim: int,
        min_num_nodes: int,
        max_num_nodes: int,
        grid_size: int,
        vrn_dim: int,
        vrn_depth: int,
        conv_layers: int,
        beta: float = 0.1,
        lr: float = 3e-5,
        step_size: int = 4,
        gamma: float = 0.91,
    ):
        super().__init__()
        self.save_hyperparameters()
        self.beta = beta
        self.encoder = RobotConvEncoder(
            f_dim=max_num_nodes + 2,
            e_dim=e_dim,
            grid_size=grid_size,
            vrn_dim=vrn_dim,
            vrn_depth=vrn_depth,
            n_conv_encoder_layers=conv_layers,
        )
        self.decoder = RobotConvDecoder(
            f_dim=max_num_nodes + 2,
            e_dim=e_dim,
            grid_size=grid_size,
            vrn_dim=vrn_dim,
            vrn_depth=vrn_depth,
            n_conv_t_decoder_layers=conv_layers,
        )

    def encode(self, x):
        """Encode a voxel tensor into latent distribution parameters.

        Args:
            x: One-hot voxel tensor with shape
                `[batch, max_num_nodes + 2, grid_size, grid_size, grid_size]`.

        Returns:
            Tuple of latent mean and log variance tensors.
        """
        mu, logvar = self.encoder(x)
        return mu, logvar

    def decode(self, z):
        """Decode latent vectors into voxel logits.

        Args:
            z: Latent tensor with shape `[batch, e_dim]`.

        Returns:
            Voxel logits with shape
            `[batch, max_num_nodes + 2, grid_size, grid_size, grid_size]`.
        """
        x_ = self.decoder(z)
        return x_

    def rsample(self, mu, logvar):
        """Sample latent vectors with the reparameterization trick.

        Args:
            mu: Latent mean tensor.
            logvar: Latent log variance tensor.

        Returns:
            Sampled latent tensor with the same shape as `mu`.
        """
        z_dist = t.distributions.Normal(loc=mu, scale=t.exp(logvar * 0.5))
        return z_dist.rsample()

    def forward(self, x):
        """Encode and decode a voxel tensor.

        Args:
            x: One-hot voxel tensor.

        Returns:
            Reconstructed voxel logits.
        """
        mu, logvar = self.encode(x)
        z = self.rsample(mu, logvar)
        x_ = self.decode(z)
        return x_

    def generate_by_latent(self, latent):
        """Decode latent vectors while disabling gradient tracking.

        Args:
            latent: Tensor-like latent vectors with shape `[batch, e_dim]`.

        Returns:
            Voxel logits decoded from the latent vectors.
        """
        self.decoder.eval()
        with t.no_grad():
            if not isinstance(latent, t.Tensor):
                latent = t.tensor(np.array(latent), dtype=t.float32).to(self.device)
            new_samples = self.decode(latent)
        return new_samples

    def generate(self, batch_size, seed=None, mean=None, var=None):
        """Sample latent vectors and decode them.

        Args:
            batch_size: Number of samples to decode.
            seed: Optional deterministic random seed.
            mean: Optional latent mean for affine normalization.
            var: Optional latent variance or standard deviation multiplier for
                affine normalization.

        Returns:
            Voxel logits decoded from sampled latent vectors.
        """
        if seed is None:
            latent = t.randn([batch_size, self.hparams.e_dim], device=self.device)
        else:
            generator = t.Generator(self.device).manual_seed(seed)
            latent = t.randn(
                [batch_size, self.hparams.e_dim],
                generator=generator,
                device=self.device,
            )
        if mean is not None and var is not None:
            latent = latent * var + mean
        return self.generate_by_latent(latent)

    @staticmethod
    def get_class_weight(target_segmentation):
        """Compute inverse-frequency segmentation weights.

        Args:
            target_segmentation: One-hot segmentation tensor.

        Returns:
            Normalized inverse-frequency class weights.
        """
        seg_num = t.sum(target_segmentation, dim=(0, 2, 3, 4))
        weight = t.where(seg_num > 0, 1 / seg_num, 0)
        return weight / weight.sum()

    def generate_mean_var(self, batch_size):
        """Reject in-tree latent statistics generation.

        Args:
            batch_size: Legacy argument retained for API compatibility.

        Raises:
            RuntimeError: Always. Latent statistics now come from installed
                artifacts instead of synthetic VAE training samples.
        """
        raise RuntimeError(
            "VAE latent mean/variance generation has been removed with VAE "
            "training support. Install data/ckpt/vae/vae_mean_var.data from the project "
            "artifacts before running evolution."
        )
