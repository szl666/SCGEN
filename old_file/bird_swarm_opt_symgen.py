from numpy import *
import numpy as np
from predict_energy1 import *
import warnings
import torch
import os
import re
import time
import json
import pickle
import subprocess
from mendeleev import element
from scipy.stats.mstats import gmean
from pyxtal.symmetry import Group
from pyxtal.lattice import Lattice
from pyxtal import pyxtal
from pymatgen.core import Structure
from pymatgen.core import Lattice as pymatgen_Lattice
from torch.nn import functional as F
from cdvae.common.data_utils import (EPSILON, cart_to_frac_coords, mard,
                                     lengths_angles_to_volume,
                                     frac_to_cart_coords, min_distance_sqr_pbc)
from tqdm import tqdm
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
from train_oqmd import MaterialModel
warnings.filterwarnings('ignore')


class Bird_swarm_opt:
    def __init__(self,
                 opt_matrix,
                 cdvae_model,
                 ld_kwargs,
                 ck_path_ehull,
                 ck_path_gap,
                 ck_path_pbx,
                 min_value=-6,
                 max_value=6,
                 save_traj=False,
                 traj_path='',
                 interval=100):
        self.opt_matrix = opt_matrix
        self.cdvae_model = cdvae_model
        self.ld_kwargs = ld_kwargs
        self.save_traj = save_traj
        self.traj_path = traj_path
        self.pBounds = {}
        self.kwargs = {}
        self.step = -1
        self.min_value = min_value
        self.max_value = max_value
        self.dim, self.lb, self.ub = self.get_lb_ub_dim()
        self.material_model = self.load_material_model('new_model_oqmd.pth')
        self.ehull_model = load_dimenet(ck_path_ehull, 512, 256)
        self.gap_model = load_dimenet(ck_path_gap, 512, 256)
        self.pbx_model = load_dimenet(ck_path_pbx, 256, 192)
        self.interval = interval
        self.all_crystals = []
        self.elements_dict = {i: element(i).symbol for i in range(1, 119)} 
        self.elements_dict_inv = {element(i).symbol: i  for i in range(1, 119)} 

    def load_material_model(self,model_path):
        model = MaterialModel(
            feature_dim=256,           # Replace with appropriate value
            fc_num_layers=3,         # Replace with appropriate value
            hidden_dim=1024,            # Replace with appropriate value
            vocab_size=120,            # Replace with appropriate value
            max_sequence_length=7,   # Replace with appropriate value
        )
        # model.load_state_dict(torch.load(model_path))
        model.load_state_dict(torch.load(model_path, map_location=torch.device('cpu')))
        model.eval()
        return model

    def get_lb_ub_dim(self):
        dim = self.opt_matrix.size(1)
        lb = [self.min_value] * dim
        ub = [self.max_value] * dim
        lb = expand_dims(lb, axis=0)
        ub = expand_dims(ub, axis=0)
        return torch.tensor(dim), torch.tensor(lb), torch.tensor(ub)

    @staticmethod
    def cal_mulliken(ele):
        elem = element(ele)
        ea = elem.electron_affinity
        ea = ea if ea else 0
        ip = elem.ionenergies.get(1, None)
        ip = ip if ip else 0
        return (ea + ip) / 2

    def cal_objective_function(self, structure, band_gap, ehull, ehull_S, Gpbx,
                               Gpbx_S):
        species_en_mulliken = [
            self.cal_mulliken(str(i)) for i in structure.species
        ]
        if band_gap <= 0:
            band_gap = 0
        if ehull <= 0:
            ehull_S = -1.7750069410012883 / 1.3928968647223894
        if Gpbx <= 0:
            Gpbx_S = -1.4296479801859339 / 1.7844662928101613
        if ehull >= 20:
            ehull_S = 2
        if Gpbx >= 20:
            Gpbx_S = 2
        Xs = gmean(species_en_mulliken)
        Ecb = Xs - 4.44 - 0.5 * band_gap
        Evb = Xs - 4.44 + 0.5 * band_gap
        # if 1.3 <= band_gap <= 3.3 and Ecb <= 0 and Evb >= 1.23 and len(
        #         set(structure.species)) <= 4:
        if 1.3 <= band_gap <= 3.3 and Ecb <= 0 and Evb >= 1.23:
            return ehull_S + Gpbx_S
        # elif len(species_en_mulliken) > 4:
        #     return 100
        else:
            return 100

    def get_specie_and_count(self,atom_type):
        elements = [self.elements_dict[num] for num in atom_type]
        count_dict = {}
        for element in elements:
            if element in count_dict:
                count_dict[element] += 1
            else:
                count_dict[element] = 1
        elements_list, counts_list = zip(*count_dict.items())
        return list(elements_list), list(counts_list)
    
    def get_atom_type(self,atom_specie,atom_count):
        atom_type = []
        for i,j in zip(atom_specie,atom_count):
            atom_type += [i]*j
        # atom_type = [self.elements_dict_inv[i] for i in atom_type]
        return atom_type

    # def get_structures(self, atom_types, num_atoms, lengths, angles,space_groups):
    #     location = 0
    #     structures = []
    #     for index, num_atom in enumerate(num_atoms):
    #         num_atom = int(num_atom)
    #         atom_type = atom_types.detach().cpu().numpy()[location:location +
    #                                                     num_atom]
    #         length = lengths.detach().cpu().numpy()[index]
    #         angle = angles.detach().cpu().numpy()[index]
    #         space_group =   space_groups.detach().cpu().numpy()[index]
    #         atom_specie, atom_count = self.get_specie_and_count(atom_type)
    #         structure = self.build_init_struct(atom_type, atom_specie, atom_count, space_group, length,angle)
    #         try:
    #             structure = structure.get_reduced_structure()
    #         except:
    #             print(structure)
    #         structures.append(structure)
    #         location += num_atom
    #     return structures

    def get_structures(self, atom_types, atom_counts, space_group_infos, lengths, angles):
        structures = []
        for atom_specie, atom_count, space_group, length,angle in zip(atom_types, atom_counts, space_group_infos, lengths, angles):
            atom_count = [int(round(float(i))) for i in atom_count if int(i) !=0]
            atom_specie = [int(i) for i in atom_specie if int(i) !=0]
            space_group = int(space_group)
            if len(atom_count) != len(atom_specie):
                atom_count = atom_count[:len(atom_specie)]
            atom_type = self.get_atom_type(atom_specie, atom_count)
            structure = self.build_init_struct(atom_type, atom_specie, atom_count, space_group, length,angle)
            try:
                structure = structure.get_reduced_structure()
            except:
                print(structure)
            structures.append(structure)
        return structures

    # def get_structures(self, atom_types, atom_counts, space_group_infos, lattice_infos):
    #     structures = []
    #     for atom_type, atom_count, space_group, lattice_info in zip(atom_types, atom_counts, space_group_infos, lattice_infos):
    #         length = lattice_info[:3]
    #         angle = lattice_info[3:]
    #         structure = self.build_init_struct(atom_type, atom_count, space_group, length,angle)
    #         try:
    #             structure = structure.get_reduced_structure()
    #         except:
    #             print(structure)
    #         structures.append(structure)
    #     # print(structures)
    #     return structures
    @staticmethod
    def get_norm_sp(sp, std=100):
        samples_float = np.random.normal(loc=sp, scale=std)
        samples_rounded = np.round(samples_float)
        samples_clipped = np.clip(samples_rounded, 1, 230)
        return int(samples_clipped)

    def get_struct_info(self,pred_atom_type, pred_atom_count, pred_space_group):
        # atom_counts = pred_atom_count.view(100,7)
        atom_counts = pred_atom_count.squeeze(2)
        atom_types = torch.argmax(pred_atom_type, dim=2)
        # atom_types = [i for i in torch.argmax(pred_atom_type,dim=2).tolist() if i !=0]
        # # np.save('pred_atom_count.npy', pred_atom_count)
        # atom_counts = [i for i in pred_atom_count.view(-1).round().int().tolist() if i !=0]
        space_group = torch.argmax(pred_space_group, dim=1)
        return atom_types, atom_counts, space_group

    def build_init_struct(self, atom_species, atom_types, atom_counts, space_group, length,angle):
        # print(atom_types, atom_counts, space_group, length,angle)
        a,b,c = length
        alpha,beta,gamma = angle
        lattice = Lattice.from_para(a, b, c, alpha, beta, gamma)
        my_structure = pyxtal()
        success = False
        if Group(space_group).check_compatible(atom_counts)[0]:
            try:
                my_structure.from_random(3, space_group, atom_types, atom_counts, lattice=lattice)
                success = True
            except:
                pass
        else:
            print(space_group, atom_types, atom_counts)
            for i in range(1000):
                sp = np.random.randint(1,231)
                if Group(sp).check_compatible(atom_counts)[0]:
                    try:
                        my_structure.from_random(3, sp, atom_types, atom_counts, lattice=lattice)
                        success = True
                    except:
                        pass
                    break
            # if not success:
            #     for i in range(1000):
            #         sp = np.random.randint(1,231)
            #         if Group(sp).check_compatible(atom_counts)[0]:
            #             try:
            #                 my_structure.from_random(3, sp, atom_types, atom_counts, lattice=lattice)
            #                 success = True
            #             except:
            #                 pass
            #             break
        if success:
            struct = my_structure.to_pymatgen()
        else:
            frac_coords = np.random.rand(len(atom_species), 3)
            lattice = pymatgen_Lattice.from_parameters(length[0], length[1], length[2], angle[0], angle[1], angle[2])
            struct = Structure(lattice=lattice,
                               species=atom_species,
                               coords=frac_coords,
                               coords_are_cartesian=False)
        return struct
    
    def aggregate_json_files(self,ini_structs_path):
        # 等待所有文件都存在
        while True:
            if os.path.exists(f'{ini_structs_path}.log'):
                break  # 文件存在，退出循环
            else:
                time.sleep(1)  # 文件不存在，等待1秒再次检查
        time.sleep(10)
        combined_data = []
        pattern = re.compile(r'^search_structs\d+\.json$')
        file_count = sum(1 for f in os.listdir('.') if pattern.match(f))
        print(file_count)
        for i in range(1, file_count+1):
            filename = f'search_structs{i}.json'
            with open(filename, 'r') as file:
                data = json.load(file)
                combined_data.extend(data)
            os.remove(filename)
            os.remove(f'primitive_wps_res{i}.pkl')
        structs = [Structure.from_dict(d) for d in combined_data]
        return structs
    
    # def aggregate_json_files(self):
    #     combined_data = []
    #     for i in range(1, 41):  # Loop through files 1 to 40
    #         filename = f'search_structs{i}.json'
    #         with open(filename, 'r') as file:
    #             data = json.load(file)
    #             combined_data.extend(data)
    #     structs = [Structure.from_dict(d) for d in combined_data]
    #     return structs

    def get_struct_from_z(self, z):
        # best_structs = []
        num_atoms, lengths_and_angles, lengths, angles, pred_atom_types,pred_atom_counts,pred_space_group_info = self.cdvae_model.decode_stats(z)
        np.save('num_atoms.npy', num_atoms)
        np.save('lengths_and_angles.npy', lengths_and_angles)
        np.save('lengths.npy', lengths)
        np.save('angles.npy', angles)
        np.save('pred_atom_types.npy', pred_atom_types)
        np.save('pred_atom_counts.npy', pred_atom_counts)
        np.save('pred_space_group_info.npy', pred_space_group_info)
        # space_groups = self.cdvae_model.predict_space_groups(z)
        # composition_per_atom = F.softmax(composition_per_atom, dim=-1)
        # atom_types = self.cdvae_model.sample_composition(composition_per_atom, num_atoms)
        # frac_coords = torch.rand((num_atoms.sum(), 3), device=z.device)
        # structs = self.get_structures(atom_types, num_atoms, lengths,angles,space_groups)
        # pred_atom_types, pred_atom_counts, pred_space_group_info, pred_lattice_info = self.material_model(z)
        atom_types, atom_counts, space_group_infos = self.get_struct_info(pred_atom_types, pred_atom_counts, pred_space_group_info)
        np.save('atom_types.npy', atom_types)
        np.save('atom_counts.npy', atom_counts)
        np.save('space_group_infos.npy', space_group_infos)
        # np.save('atom_types.npy', atom_types)
        # np.save('atom_counts.npy', atom_counts)
        # np.save('space_group_infos.npy', space_group_infos)
        # np.save('lattice_infos.npy', lattice_infos)
        structs = self.get_structures(atom_types, atom_counts, space_group_infos, lengths, angles)
        # ini_structs_path = f'structs_rand/structs_{self.step}.npy'
        ini_structs_path = f'structs_rand/structs_{self.step}.pkl'
        with open(ini_structs_path, 'wb') as f:
            pickle.dump(structs, f)
        # np.save(ini_structs_path, structs)
        subprocess.run([f'./run_symgen {ini_structs_path}'], shell=True)
        return self.aggregate_json_files(ini_structs_path)

    @torch.no_grad()
    def get_objective_function(self, z, index, M):
        structs = self.get_struct_from_z(z)
        # if index % self.interval == 0 or index == (M - 1):
        #     self.all_crystals.append(samples)
        # # print('222222222222222222222')
        # structures = get_structures(samples['frac_coords'],
        #                             samples['atom_types'],
        #                             samples['num_atoms'], samples['lengths'],
        #                             samples['angles'])
        objectives = []
        # structs = list(structures.values())
        # print('333333333333333333333')
        _, band_gaps = predict_ene_batch(structs,
                                         self.gap_model,
                                         mean=1.497423233546115,
                                         std=2.3198268552027064)
        ehull_Ss, ehulls = predict_ene_batch(structs,
                                             self.ehull_model,
                                             mean=1.7750069410012883,
                                             std=1.3928968647223894)
        Gpbx_Ss, Gpbxs = predict_ene_batch(structs,
                                           self.pbx_model,
                                           mean=1.4296479801859339,
                                           std=1.7844662928101613)
        # print('444444444444444444444')
        for struct, band_gap, ehull_S, ehull, Gpbx_S, Gpbx in zip(
                structs, band_gaps, ehull_Ss, ehulls, Gpbx_Ss, Gpbxs):
            # print('5555555555555555555555')
            objectives.append(
                self.cal_objective_function(struct, band_gap, ehull, ehull_S,
                                            Gpbx, Gpbx_S))
            gap_str = str(round(float(band_gap), 3)).replace('.', '_')
            ehull_str = str(round(float(ehull), 3)).replace('.', '_')
            Gpbx_str = str(round(float(Gpbx), 3)).replace('.', '_')
            poscar = Poscar(structure=struct)
            file_path = 'opt_poscars_oqmd'
            poscar.write_file(
                f'{file_path}/POSCAR_step{index}({gap_str})({ehull_str})({Gpbx_str})'
            )
        objectives = torch.tensor(objectives)
        return torch.tensor(array(objectives).reshape(len(objectives),
                                                      1))

    def randiTabu(self, minm, maxm, tabu, dim):
        value = ones((dim, 1)) * maxm * 2
        num = 1
        while (num <= dim):
            temp = random.randint(minm, maxm)
            findi = [
                index for (index, values) in enumerate(value) if values != temp
            ]
            if (len(findi) == dim and temp != tabu):
                value[0][num - 1] = temp
                num += 1
        return value

    def Bounds(self, s, lb, ub):
        temp = nan_to_num(s.cpu(), nan=0, posinf=10, neginf=-10)
        try:
            I = [
                index for (index, values) in enumerate(temp)
                if values < lb[0][index]
            ]
            for indexlb in I:
                temp[indexlb] = lb[0][indexlb]
            J = [
                index for (index, values) in enumerate(temp)
                if values > ub[0][index]
            ]
            for indexub in J:
                temp[indexub] = ub[0][indexub]
        except:
            print(temp)
        return torch.tensor(temp)

    def search(self,
               M=100,
               FQ=10,
               c1=0.15,
               c2=0.15,
               a1=1,
               a2=1,
               conti=False,
               conti_iteration=None):
        #############################################################################
        #     Initialization
        if conti:
            # conti_iteration = torch.load("index.pt")
            x = torch.load("x9.pt")
            pop = x.size(0)
            fit = torch.load("fit9.pt")
            pFit = torch.load("pFit9.pt")
            pX = torch.load("pX9.pt")
            fMin = torch.load("fMin9.pt")
            bestIndex = torch.load("bestIndex9.pt")
            bestX = torch.load("bestX9.pt")
            b2 = torch.load("b29.pt")
        else:
            x = self.opt_matrix
            # x.cuda()
            pop = self.opt_matrix.size(0)
            fit = self.get_objective_function(x, -1, M)
            # fit.cuda()
            pFit = fit.clone()
            # pFit.cuda()
            pX = x.clone()
            # pX.cuda()
            fMin = float(min(pFit))
            print(fMin)
            bestIndex = torch.argmin(pFit)
            bestX = pX[bestIndex, :]
            # print(bestX)
            b2 = torch.zeros([M, 1])
            b2[0] = fMin
        #     Start the iteration.
        if conti_iteration:
            inter_start = conti_iteration
        else:
            inter_start = 0
        for index in range(inter_start, M):
            self.step = index
            print(f'Iteration {index}')
            prob = torch.rand(pop, 1) * 0.2 + 0.8
            if (mod(index, FQ) != 0):
                ###############################################################################
                #     Birds forage for food or keep vigilance
                sumPfit = pFit.sum()
                meanP = torch.mean(pX)
                realmin = torch.tensor(finfo(float).tiny)
                for i in range(0, pop):
                    if torch.rand(1) < float(prob[i]):
                        x[i, :] = x[i, :] + c1 * torch.rand(1) * (
                            bestX - x[i, :]) + c2 * torch.rand(1) * (
                                pX[i, :] - x[i, :])
                    else:
                        person = int(self.randiTabu(1, pop, i, 1)[0])
                        x[i, :] = x[i, :] + torch.rand(1) * (
                            meanP - x[i, :]) * a1 * torch.exp(
                                -pFit[i] / (sumPfit + realmin) * pop) + a2 * (
                                    torch.rand(1) * 2 - 1
                                ) * (pX[person, :] - x[i, :]) * torch.exp(
                                    -(pFit[person] - pFit[i]) /
                                    (abs(pFit[person] - pFit[i]) + realmin) *
                                    pFit[person] / (sumPfit + realmin) * pop)
    #                 print(x[i,:])
                    x[i, :] = self.Bounds(x[i, :], self.lb, self.ub)
                    #                 print(x[i,:])
                fit = self.get_objective_function(x, index, M)
    ###############################################################################
            else:
                FL = torch.rand(pop, 1) * 0.4 + 0.5
                ###############################################################################
                #     Divide the bird swarm into two parts: producers and scroungers
                minIndex = torch.argmin(pFit)
                maxIndex = torch.argmax(pFit)
                choose = 0
                if (minIndex < 0.5 * pop and maxIndex < 0.5 * pop):
                    choose = 1
                elif (minIndex > 0.5 * pop and maxIndex < 0.5 * pop):
                    choose = 2
                elif (minIndex < 0.5 * pop and maxIndex > 0.5 * pop):
                    choose = 3
                elif (minIndex > 0.5 * pop and maxIndex > 0.5 * pop):
                    choose = 4
    ###############################################################################
                if choose < 3:
                    for i in range(int(pop / 2 + 1) - 1, pop):
                        x[i, :] = x[i, :] * (1 + torch.randn(1))
                        #                     print(x[i,:])
                        x[i, :] = self.Bounds(x[i, :], self.lb, self.ub)
                    fit[int(pop / 2 + 1) -
                        1:pop] = self.get_objective_function(
                            x[int(pop / 2 + 1) - 1:pop, :], index, M)
                    if choose == 1:
                        x[minIndex, :] = x[minIndex, :] * (
                            1 + torch.randn(1))
                        x[minIndex, :] = self.Bounds(x[minIndex, :], self.lb,
                                                     self.ub)
                        fit[minIndex] = self.get_objective_function(
                            x[minIndex - 1:minIndex, :], index, M)
                    for i in range(0, int(0.5 * pop)):
                        if choose == 2 or minIndex != i:
                            # print(type(pop))
                            person = random.randint(0.5 * pop + 1, pop)
                            # print(person)
                            x[i, :] = x[i, :] + (pX[person, :] -
                                                 x[i, :]) * FL[i]
                            x[i, :] = self.Bounds(x[i, :], self.lb, self.ub)
                    fit[0:int(0.5 * pop)] = self.get_objective_function(
                        x[0:int(0.5 * pop), :], index, M)
                else:
                    for i in range(0, int(0.5 * pop)):
                        x[i, :] = x[i, :] * (1 + torch.randn(1))
                        x[i, :] = self.Bounds(x[i, :], self.lb, self.ub)
                    fit[minIndex] = self.get_objective_function(
                        x[minIndex - 1:minIndex, :], index, M)
                    if choose == 4:
                        x[minIndex, :] = x[minIndex, :] * (
                            1 + torch.randn(1))
                        x[minIndex, :] = self.Bounds(x[minIndex, :], self.lb,
                                                     self.ub)
                        fit[minIndex] = self.get_objective_function(
                            x[minIndex - 1:minIndex, :], index, M)
                    for i in range(int(0.5 * pop), pop):
                        if choose == 3 or minIndex != i:
                            # print(type(pop))
                            person = random.randint(1, 0.5 * pop + 1)
                            # print(person)
                            x[i, :] = x[i, :] + (pX[person, :] -
                                                 x[i, :]) * FL[i]
                            x[i, :] = self.Bounds(x[i, :], self.lb, self.ub)
                    fit[int(0.5 * pop):pop] = self.get_objective_function(
                        x[int(0.5 * pop):pop, :], index, M)

    ###############################################################################
    #     Update the individual's best fitness value and the global best one
            for i in range(0, pop):
                try:
                    if (fit[i] < pFit[i]):
                        pFit[i] = fit[i]
                        pX[i, :] = x[i, :]
                    if (pFit[i] < fMin):
                        fMin = pFit[i]
                except:
                    pass
            fMin = float(min(pFit))
            bestIndex = torch.argmin(pFit)
            bestX = pX[bestIndex, :]
            b2[index] = fMin
            torch.save(x, "x9.pt")
            torch.save(fit, "fit9.pt")
            torch.save(pFit, "pFit9.pt")
            torch.save(pX, "pX9.pt")
            torch.save(fMin, "fMin9.pt")
            torch.save(bestIndex, "bestIndex9.pt")
            torch.save(bestX, "bestX9.pt")
            torch.save(b2, "b29.pt")
            torch.save(index, "index.pt")
        # print(fMin)
        return fMin, bestIndex, bestX, b2
