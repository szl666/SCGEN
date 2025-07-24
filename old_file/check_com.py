import lmdb
import pickle
from p_tqdm import p_map
from pyxtal.symmetry import Group
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
from ocpmodels.datasets import SinglePointLmdbDataset

oqmd_structs = SinglePointLmdbDataset({"src": "/data/home/jlwang/workspace/zlsong/oqmd_structs.lmdb"})
mp_structs = SinglePointLmdbDataset({"src": "/data/home/jlwang/workspace/zlsong/mp_structs.lmdb"})
carolina_matdb_structs = SinglePointLmdbDataset({"src": "/data/home/jlwang/workspace/zlsong/carolina_matdb_structs.lmdb"})
jarvis_structs = SinglePointLmdbDataset({"src": "/data/home/jlwang/workspace/zlsong/jarvis_structs.lmdb"})
icsd_structs = SinglePointLmdbDataset({"src": "/data/home/jlwang/workspace/zlsong/icsd_structs.lmdb"})


def judge_rationality(struct,an_tol=5,lat_tol=0.5):
    try:
        sa = SpacegroupAnalyzer(struct,symprec=0.5,angle_tolerance=10)
        space_group = sa.get_space_group_number()
        struct_con = sa.get_conventional_standard_structure()
    except:
        sa = SpacegroupAnalyzer(struct)
        space_group = sa.get_space_group_number()
        struct_con = sa.get_conventional_standard_structure()
    lengths_and_angles = list(struct_con.lattice.abc)+list(struct_con.lattice.angles)
    atom_counts = list(struct.composition.as_dict().values())
    if Group(space_group).check_compatible(atom_counts)[0]:
        composition_rationality = 0
    else:
        composition_rationality = 10
    lattice_rationality = 10
    if space_group in list(range(3, 15 + 1)):
        if 90 - an_tol <= lengths_and_angles[
                -1] <= 90 + an_tol and 90 - an_tol <= lengths_and_angles[
                    -3] <= 90 + an_tol:
            lattice_rationality = 0
    elif space_group in list(range(16, 74 + 1)):
        if 90 - 1 <= lengths_and_angles[
                -1] <= 90 + an_tol and 90 - an_tol <= lengths_and_angles[
                    -2] <= 90 + an_tol and 90 - an_tol <= lengths_and_angles[
                        -3] <= 90 + 1:
            lattice_rationality = 0
    elif space_group in list(range(75, 142 + 1)):
        if 90 - 1 <= lengths_and_angles[
                -1] <= 90 + an_tol and 90 - an_tol <= lengths_and_angles[
                    -2] <= 90 + an_tol and 90 - an_tol <= lengths_and_angles[
                        -3] <= 90 + an_tol and abs(
                            lengths_and_angles[0] -
                            lengths_and_angles[1]) <= lat_tol:
            lattice_rationality = 0
    elif space_group in list(range(143, 194 + 1)):
        if 90 - 1 <= lengths_and_angles[
                -1] <= 90 + an_tol and 90 - an_tol <= lengths_and_angles[
                    -2] <= 90 + an_tol and 120 - an_tol <= lengths_and_angles[
                        -3] <= 120 + an_tol and abs(
                            lengths_and_angles[0] -
                            lengths_and_angles[1]) <= lat_tol:
            lattice_rationality = 0
    elif space_group in list(range(195, 230 + 1)):
        if 90 - 1 <= lengths_and_angles[
                -1] <= 90 + an_tol and 90 - an_tol <= lengths_and_angles[
                    -2] <= 90 + an_tol and 90 - an_tol <= lengths_and_angles[
                        -3] <= 90 + an_tol and abs(
                            lengths_and_angles[0] - lengths_and_angles[1]
                        ) <= lat_tol and abs(lengths_and_angles[1] -
                                            lengths_and_angles[2]) <= lat_tol:
            lattice_rationality = 0
    if lattice_rationality==0 and composition_rationality==0:
        total_rationality = 0
    else:
        total_rationality = 10
    return lattice_rationality,composition_rationality,total_rationality

def save_lmdb(structs,save_name):
    db = lmdb.open(
        f"{save_name}.lmdb",
        map_size=1099511627776 * 2,
        subdir=False,
        meminit=False,
        map_async=True,
    )
    idx = 0
    for dataobject in structs:
        # try:
        txn = db.begin(write=True)
        txn.put(f"{idx}".encode("ascii"), pickle.dumps(dataobject.as_dict(), protocol=-1))
        txn.commit()
        db.sync()
        idx += 1
    db.close()

structs_screen = []
structs_all = oqmd_structs+mp_structs+carolina_matdb_structs+jarvis_structs+icsd_structs

# for struct in structs_all:
#     lattice_rationality,composition_rationality,total_rationality = judge_rationality(struct)
#     if total_rationality==0:
#         structs_screen.append(struct)

rationalities = p_map(judge_rationality,structs_all)
for struct,rationality in zip(structs_all,rationalities):
    if rationality[2]==0:
        structs_screen.append(struct)
save_lmdb(structs_screen,"screened_structs")
