from typing import Any, Dict

import hydra
import numpy as np
import omegaconf
import torch
import pytorch_lightning as pl
import torch.nn as nn
from torch.nn import functional as F
from torch_scatter import scatter
from tqdm import tqdm

from sasgen.civae.common.utils import PROJECT_ROOT
from sasgen.civae.common.data_utils import (
    EPSILON, cart_to_frac_coords, mard, lengths_angles_to_volume,
    frac_to_cart_coords, min_distance_sqr_pbc)
from sasgen.civae.pl_modules.embeddings import MAX_ATOMIC_NUM
from sasgen.civae.pl_modules.embeddings import KHOT_EMBEDDINGS


def build_mlp(in_dim, hidden_dim, fc_num_layers, out_dim):
    mods = [nn.Linear(in_dim, hidden_dim), nn.ReLU()]
    for i in range(fc_num_layers-1):
        mods += [nn.Linear(hidden_dim, hidden_dim), nn.ReLU()]
    mods += [nn.Linear(hidden_dim, out_dim)]
    return nn.Sequential(*mods)


class BaseModule(pl.LightningModule):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__()
        # populate self.hparams with args and kwargs automagically!
        self.save_hyperparameters()

    def configure_optimizers(self):
        opt = hydra.utils.instantiate(
            self.hparams.optim.optimizer, params=self.parameters(), _convert_="partial"
        )
        if not self.hparams.optim.use_lr_scheduler:
            return [opt]
        scheduler = hydra.utils.instantiate(
            self.hparams.optim.lr_scheduler, optimizer=opt
        )
        return {"optimizer": opt, "lr_scheduler": scheduler, "monitor": "val_loss"}


class CDVAE(BaseModule):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)

        self.encoder = hydra.utils.instantiate(
            self.hparams.encoder, num_targets=self.hparams.latent_dim)
        # self.decoder = hydra.utils.instantiate(self.hparams.decoder)
        self.fc_num_atoms = build_mlp(self.hparams.latent_dim, self.hparams.hidden_dim,
                                      self.hparams.fc_num_layers-2, self.hparams.max_atoms+1)
        self.fc_mu = nn.Linear(self.hparams.latent_dim,
                               self.hparams.latent_dim)
        self.fc_var = nn.Linear(self.hparams.latent_dim,
                                self.hparams.latent_dim)
        self.max_sequence_length = 7
        self.sp_decoder = build_mlp(self.hparams.latent_dim+6, self.hparams.hidden_dim, self.hparams.fc_num_layers, 230)
        self.fc_lattice = build_mlp(self.hparams.latent_dim, self.hparams.hidden_dim,
                                    self.hparams.fc_num_layers, 6)
        self.combined_features_size = self.hparams.latent_dim + 230 + 6
        # self.combined_features_size = self.hparams.latent_dim
        self.gru_hidden_size = self.hparams.hidden_dim * 2
        self.gru_decoder = nn.GRU(self.combined_features_size,
                                  self.gru_hidden_size,
                                  batch_first=True)
        self.atom_type_decoder = nn.Linear(self.gru_hidden_size, self.hparams.vocab_size)
        self.atom_count_decoder = nn.Linear(self.gru_hidden_size, 1)
        # for property prediction.

    def reparameterize(self, mu, logvar):
        """
        Reparameterization trick to sample from N(mu, var) from
        N(0,1).
        :param mu: (Tensor) Mean of the latent Gaussian [B x D]
        :param logvar: (Tensor) Standard deviation of the latent Gaussian [B x D]
        :return: (Tensor) [B x D]
        """
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return eps * std + mu

    def encode(self, batch):
        """
        encode crystal structures to latents.
        """
        hidden = self.encoder(batch)
        mu = self.fc_mu(hidden)
        log_var = self.fc_var(hidden)
        z = self.reparameterize(mu, log_var)
        return mu, log_var, z

    def decode_stats(self, z, gt_num_atoms=None, gt_lengths=None, gt_angles=None,
                     teacher_forcing=False):
        """
        decode key stats from latent embeddings.
        batch is input during training for teach-forcing.
        """
        if gt_num_atoms is not None:
            num_atoms = self.predict_num_atoms(z)
            lengths_and_angles, lengths, angles = (
                self.predict_lattice(z, gt_num_atoms))
            if self.hparams.teacher_forcing_lattice and teacher_forcing:
                lengths = gt_lengths
                angles = gt_angles
        else:
            num_atoms = self.predict_num_atoms(z).argmax(dim=-1)
            lengths_and_angles, lengths, angles = (
                self.predict_lattice(z, num_atoms))
        space_group_prop = self.sp_decoder(torch.cat([z, lengths_and_angles], dim=-1))
        combined_info = torch.cat([z, lengths_and_angles, space_group_prop], dim=-1)
        # combined_info = z
        h0 = torch.zeros(1, z.size(0),
                         self.gru_hidden_size).to(z.device)
        atom_types = []
        atom_counts = []
        for _ in range(self.max_sequence_length):
            gru_output, h0 = self.gru_decoder(combined_info.unsqueeze(1), h0)
            atom_type = self.atom_type_decoder(gru_output.squeeze(1))
            atom_count = self.atom_count_decoder(gru_output.squeeze(1))
            atom_types.append(atom_type)
            atom_counts.append(atom_count)
        atom_types = torch.stack(atom_types, dim=1)
        atom_counts = torch.stack(atom_counts, dim=1)
        return num_atoms, lengths_and_angles, lengths, angles, atom_types,atom_counts,space_group_prop

    def sample(self, num_samples, ld_kwargs):
        z = torch.randn(num_samples, self.hparams.hidden_dim,
                        device=self.device)
        samples = self.langevin_dynamics(z, ld_kwargs)
        return samples

    def forward(self, batch, teacher_forcing, training):
        # hacky way to resolve the NaN issue. Will need more careful debugging later.
        mu, log_var, z = self.encode(batch)
        (pred_num_atoms, pred_lengths_and_angles, pred_lengths, pred_angles, pred_atom_types,pred_atom_counts,pred_space_groups) = self.decode_stats(z, batch.num_atoms, batch.lengths, batch.angles, teacher_forcing)
        # print('pred_atom_types',pred_atom_types)
        # print('pred_atom_types_shape',pred_atom_types.shape)
        torch.save(pred_atom_types, 'pred_atom_types.pt')
        torch.save(batch.atom_species, 'batch_atom_species.pt')
        torch.save(pred_atom_counts, 'pred_atom_counts.pt')
        torch.save(batch.atom_counts, 'batch_atom_counts.pt')
        torch.save(pred_space_groups, 'pred_space_groups.pt')
        torch.save(batch.space_groups, 'batch_space_groups.pt')
        torch.save(pred_lengths_and_angles, 'pred_lengths_and_angles.pt')
        torch.save(batch.lengths, 'batch_lengths.pt')
        torch.save(pred_lengths, 'pred_lengths.pt')
        torch.save(batch.lengths, 'batch_lengths.pt')
        torch.save(pred_angles, 'pred_angles.pt')
        torch.save(batch.angles, 'batch_angles.pt')
        # print('batch.atom_species',batch.atom_species)
        # print('batch.atom_species_shape',batch.atom_species.shape)
        num_atom_loss = self.num_atom_loss(pred_num_atoms, batch)
        lattice_loss = self.lattice_loss(pred_lengths_and_angles, batch)
        count_loss = self.count_loss(pred_atom_counts, batch)
        type_loss = self.type_loss(pred_atom_types, batch)
        sp_loss = self.sp_loss(pred_space_groups, batch)
        kld_loss = self.kld_loss(mu, log_var)
        # print('num_atom_loss',num_atom_loss)
        # print('lattice_loss',lattice_loss)
        # print('count_loss',count_loss)
        # print('type_loss',type_loss)
        # print('sp_loss',sp_loss)
        # print('kld_loss',kld_loss)
        return {
            'num_atom_loss': num_atom_loss,
            'lattice_loss': lattice_loss,
            'count_loss': count_loss,
            'type_loss': type_loss,
            'sp_loss': sp_loss,
            'kld_loss': kld_loss,
            'pred_num_atoms': pred_num_atoms,
            'pred_space_groups': pred_space_groups,
            'pred_lengths_and_angles': pred_lengths_and_angles,
            'pred_lengths': pred_lengths,
            'pred_angles': pred_angles,
            'pred_atom_counts': pred_atom_counts,
            'pred_atom_types': pred_atom_types,
            'z': z,
        }
        # return {
        #     'num_atom_loss': num_atom_loss,
        #     'lattice_loss': lattice_loss,
        #     'composition_loss': composition_loss,
        #     'coord_loss': coord_loss,
        #     'type_loss': type_loss,
        #     'kld_loss': kld_loss,
        #     'property_loss': property_loss,
        #     'pred_num_atoms': pred_num_atoms,
        #     'pred_lengths_and_angles': pred_lengths_and_angles,
        #     'pred_lengths': pred_lengths,
        #     'pred_angles': pred_angles,
        #     'pred_cart_coord_diff': pred_cart_coord_diff,
        #     'pred_atom_types': pred_atom_types,
        #     'pred_composition_per_atom': pred_composition_per_atom,
        #     'target_frac_coords': batch.frac_coords,
        #     'target_atom_types': batch.atom_types,
        #     'rand_frac_coords': noisy_frac_coords,
        #     'rand_atom_types': rand_atom_types,
        #     'z': z,
        # }
    def predict_num_atoms(self, z):
        return self.fc_num_atoms(z)

    def predict_lattice(self, z, num_atoms):
        self.lattice_scaler.match_device(z)
        pred_lengths_and_angles = self.fc_lattice(z)  # (N, 6)
        scaled_preds = self.lattice_scaler.inverse_transform(
            pred_lengths_and_angles)
        pred_lengths = scaled_preds[:, :3]
        pred_angles = scaled_preds[:, 3:]
        if self.hparams.data.lattice_scale_method == 'scale_length':
            pred_lengths = pred_lengths * num_atoms.view(-1, 1).float()**(1/3)
        # <pred_lengths_and_angles> is scaled.
        return pred_lengths_and_angles, pred_lengths, pred_angles
        
    def num_atom_loss(self, pred_num_atoms, batch):
        return F.cross_entropy(pred_num_atoms, batch.num_atoms)

    def lattice_loss(self, pred_lengths_and_angles, batch):
        self.lattice_scaler.match_device(pred_lengths_and_angles)
        if self.hparams.data.lattice_scale_method == 'scale_length':
            target_lengths = batch.lengths / \
                batch.num_atoms.view(-1, 1).float()**(1/3)
        target_lengths_and_angles = torch.cat(
            [target_lengths, batch.angles], dim=-1)
        target_lengths_and_angles = self.lattice_scaler.transform(
            target_lengths_and_angles)
        return F.mse_loss(pred_lengths_and_angles, target_lengths_and_angles)

    def sp_loss(self, pred_space_group, batch):
        return F.cross_entropy(pred_space_group, torch.tensor(batch.space_groups))

    def type_loss(self, pred_atom_types, batch):
        return F.cross_entropy(pred_atom_types.view(-1, self.hparams.vocab_size), batch.atom_species.view(-1))

    # def count_loss(self, pred_atom_counts, batch):
    #     pred_rounded = torch.round(pred_atom_counts.view(-1))
    #     true_rounded = torch.round(batch.atom_counts.view(-1))
    #     mask = true_rounded != 0
    #     pred_filtered = pred_rounded[mask]
    #     true_filtered = true_rounded[mask]
    #     loss = F.mse_loss(pred_filtered, true_filtered)
    #     return loss
    
    def count_loss(self, pred_atom_counts, batch):
        return F.mse_loss(pred_atom_counts.view(-1), batch.atom_counts.view(-1))

    def kld_loss(self, mu, log_var):
        kld_loss = torch.mean(
            -0.5 * torch.sum(1 + log_var - mu**2 - log_var.exp(), dim=1), dim=0)
        return kld_loss

    def training_step(self, batch: Any, batch_idx: int) -> torch.Tensor:
        teacher_forcing = (
            self.current_epoch <= self.hparams.teacher_forcing_max_epoch)
        outputs = self(batch, teacher_forcing, training=True)
        log_dict, loss = self.compute_stats(batch, outputs, prefix='train')
        self.log_dict(
            log_dict,
            on_step=True,
            on_epoch=True,
            prog_bar=True,
        )
        return loss

    def validation_step(self, batch: Any, batch_idx: int) -> torch.Tensor:
        outputs = self(batch, teacher_forcing=False, training=False)
        log_dict, loss = self.compute_stats(batch, outputs, prefix='val')
        self.log_dict(
            log_dict,
            on_step=False,
            on_epoch=True,
            prog_bar=True,
        )
        return loss

    def test_step(self, batch: Any, batch_idx: int) -> torch.Tensor:
        outputs = self(batch, teacher_forcing=False, training=False)
        log_dict, loss = self.compute_stats(batch, outputs, prefix='test')
        self.log_dict(
            log_dict,
        )
        return loss

    def compute_stats(self, batch, outputs, prefix):
        num_atom_loss = outputs['num_atom_loss']
        lattice_loss = outputs['lattice_loss']
        type_loss = outputs['type_loss']
        count_loss = outputs['count_loss']
        sp_loss = outputs['sp_loss']
        kld_loss = outputs['kld_loss']

        loss = (
            self.hparams.cost_natom * num_atom_loss +
            self.hparams.cost_lattice * lattice_loss +
            self.hparams.cost_type * type_loss +
            self.hparams.cost_count * count_loss +
            self.hparams.cost_sp * sp_loss +
            self.hparams.beta * kld_loss)

        log_dict = {
            f'{prefix}_loss': loss,
            f'{prefix}_natom_loss': num_atom_loss,
            f'{prefix}_lattice_loss': lattice_loss,
            f'{prefix}_count_loss': count_loss,
            f'{prefix}_sp_loss': sp_loss,
            f'{prefix}_type_loss': type_loss,
            f'{prefix}_kld_loss': kld_loss,
        }

        if prefix != 'train':
            # validation/test loss only has coord and type
            loss = (
                self.hparams.cost_sp * sp_loss +
                self.hparams.cost_lattice * lattice_loss +
                self.hparams.cost_type * type_loss +
                self.hparams.cost_count * count_loss)

            # evaluate num_atom prediction.
            pred_num_atoms = outputs['pred_num_atoms'].argmax(dim=-1)
            num_atom_accuracy = (
                pred_num_atoms == batch.num_atoms).sum() / batch.num_graphs

            # evalute lattice prediction.
            pred_lengths_and_angles = outputs['pred_lengths_and_angles']
            scaled_preds = self.lattice_scaler.inverse_transform(
                pred_lengths_and_angles)
            pred_lengths = scaled_preds[:, :3]
            pred_angles = scaled_preds[:, 3:]

            if self.hparams.data.lattice_scale_method == 'scale_length':
                pred_lengths = pred_lengths * \
                    batch.num_atoms.view(-1, 1).float()**(1/3)
            lengths_mard = mard(batch.lengths, pred_lengths)
            angles_mae = torch.mean(torch.abs(pred_angles - batch.angles))

            pred_volumes = lengths_angles_to_volume(pred_lengths, pred_angles)
            true_volumes = lengths_angles_to_volume(
                batch.lengths, batch.angles)
            volumes_mard = mard(true_volumes, pred_volumes)

            # evaluate atom type prediction.
            sp_accuracy = len([
                1 for i, j in zip(batch.space_groups,
                                torch.argmax(outputs['pred_space_groups'], dim=1))
                if i == j
            ]) / len(batch.space_groups)
            pred_atom_types_real = torch.argmax(outputs['pred_atom_types'], dim=2)
            type_accuracy = len([
                1 for i, j in zip(batch.atom_species.view(pred_atom_types_real.shape),
                                pred_atom_types_real)
                if i.equal(j)
            ]) / len(batch.atom_species)

            log_dict.update({
                f'{prefix}_loss': loss,
                f'{prefix}_natom_accuracy': num_atom_accuracy,
                f'{prefix}_lengths_mard': lengths_mard,
                f'{prefix}_angles_mae': angles_mae,
                f'{prefix}_volumes_mard': volumes_mard,
                f'{prefix}_sp_accuracy': sp_accuracy,
                f'{prefix}_type_accuracy': type_accuracy,
            })
        # print(log_dict)
        return log_dict, loss


@hydra.main(config_path=str(PROJECT_ROOT / "conf"), config_name="default")
def main(cfg: omegaconf.DictConfig):
    model: pl.LightningModule = hydra.utils.instantiate(
        cfg.model,
        optim=cfg.optim,
        data=cfg.data,
        logging=cfg.logging,
        _recursive_=False,
    )
    return model


if __name__ == "__main__":
    main()
