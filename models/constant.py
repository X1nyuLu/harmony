import numpy as np
import torch
from torch.distributions.categorical import Categorical

from torch import tensor,float32
atom_masses=tensor([0,1.008,  4.002602,  6.94,  9.0121831,  10.81,
                    12.011,  14.007,  15.999,  18.998403163,  20.1797,
                    22.98976928,  24.305,  26.9815385,  28.085,  30.973761998,
                    32.06,  35.45,  39.948,  39.0983,  40.078,
                    44.955908,  47.867,  50.9415,  51.9961,  54.938044,
                    55.845,  58.933194,  58.6934,  63.546,  65.38,
                    69.723,  72.63,  74.921595,  78.971,  79.904,
                    83.798,  85.4678,  87.62,  88.90584,  91.224,
                    92.90637,  95.95,  97.90721,  101.07,  102.9055,
                    106.42,  107.8682,  112.414,  114.818,  118.71,
                    121.76,  127.6,  126.90447,  131.293,  132.90545196,
                    137.327,  138.90547,  140.116,  140.90766,  144.242,
                    144.91276,  150.36,  151.964,  157.25,  158.92535,
                    162.5,  164.93033,  167.259,  168.93422,  173.054,
                    174.9668,  178.49,  180.94788,  183.84,  186.207,
                    190.23,  192.217,  195.084,  196.966569,  200.592,
                    204.38,  207.2,  208.9804,  208.98243,  209.98715,
                    222.01758,  223.01974,  226.02541,  227.02775,  232.0377,
                    231.03588,  238.02891,  237.04817,  244.06421,  243.06138,
                    247.07035,  247.07031,  251.07959,  252.083,  257.09511,
                    258.09843,  259.101,  262.11,  267.122,  268.126,
                    271.134,  270.133,  269.1338,  278.156,  281.165,],
                   dtype=float32)

#atomic energy refrence data for different level of theory

#qm9s b3lyp/tzvp
ref_qm9s_energy=tensor([0,-0.5021542,0,
                                  0, 0, -24.6636882, -37.8592244, -54.6039774, -75.0952568, -99.7690884, 0,
                                  0, 0, -242.3844686, -289.39065, -341.2794682, -398.1299236, -460.1644113, 0,
                                  ],dtype=float32)*27.21138

#qm9 b3lyp/6-31g(2d,f)
qm9_e_ref=tensor([0,-0.500273,0,0,0,0,-37.846772,-54.583861,-75.064579,-99.717314,0],dtype=float32)*27.21138

#qm7x pbe0+mbd
qm7x_e_ref=tensor([0,0,0,0,0,0,-1027.592489146,-1484.274819088,-2039.734879322,
            0,0,0,0,0,0,0,-10828.707468187,-12516.444619523],dtype=float32)

# Planck constant
hp=6.62606896*10e-34 #J/S

# π
pi=3.1415926

# Boltzmann constant
Kb=1.380649 * 10e-23 #J/K

# Avogadro's constant
NA=6.02*10e23#

# Vacuum Permittivity
vac=8.854187817*10e-12#F/m

# Speed of light
c=299792458#m/s

# ev to hatree Unit factor
ev_ha=1/27.21138

# Angstrom to Bohr Unit factor
A_bohr=1/0.529177249

# hatree to ev Unit factor
ha_ev=27.21138

# ev to joule Unit factor
ev_joule=1.6021766208e-19

# Amu to kilogram Unit factor
amu_kg = 1.660539040e-27

# Angstrom to meter Unit factor
A_m=1e-10

N_mD = 1e8

#Frequency unit conversion: centimetres to hertz
cm_hz=2.99792458e10

ir_coff=42.2561#(D**2/A**2*Amu->KM/MOL)

raman_coff=0.021958718449#(Bohr^6/A^2/Amu->A^4/Amu)

wlmax=1239.85

dipole_au_D=2.541746

hess_t=ev_joule/((A_m**2)*amu_kg)

hessian_to_fc=ev_joule*N_mD/A_m


# qme14s_with_h = {
#     'name': 'qme14s',
#     'atom_encoder': {'H': 0, 'C': 1, 'N': 2, 'O': 3, 'F': 4},
#     'atom_decoder': ['H', 'C', 'N', 'O', 'F'],
#     'n_nodes': {22: 3393, 17: 13025, 23: 4848, 21: 9970, 19: 13832, 20: 9482, 16: 10644, 13: 3060,
#                 15: 7796, 25: 1506, 18: 13364, 12: 1689, 11: 807, 24: 539, 14: 5136, 26: 48, 7: 16, 10: 362,
#                 8: 49, 9: 124, 27: 266, 4: 4, 29: 25, 6: 9, 5: 5, 3: 1},
#     'max_n_nodes': 29,
#     'atom_types': {1: 635559, 2: 101476, 0: 923537, 3: 140202, 4: 2323},
#     'distances': [903054, 307308, 111994, 57474, 40384, 29170, 47152, 414344, 2202212, 573726,
#                   1490786, 2970978, 756818, 969276, 489242, 1265402, 4587994, 3187130, 2454868, 2647422,
#                   2098884,
#                   2001974, 1625206, 1754172, 1620830, 1710042, 2133746, 1852492, 1415318, 1421064, 1223156,
#                   1322256,
#                   1380656, 1239244, 1084358, 981076, 896904, 762008, 659298, 604676, 523580, 437464, 413974,
#                   352372,
#                   291886, 271948, 231328, 188484, 160026, 136322, 117850, 103546, 87192, 76562, 61840,
#                   49666, 43100,
#                   33876, 26686, 22402, 18358, 15518, 13600, 12128, 9480, 7458, 5088, 4726, 3696, 3362, 3396,
#                   2484,
#                   1988, 1490, 984, 734, 600, 456, 482, 378, 362, 168, 124, 94, 88, 52, 44, 40, 18, 16, 8, 6,
#                   2,
#                   0, 0, 0, 0,
#                   0,
#                   0, 0],
#     'colors_dic': ['#FFFFFF99', 'C7', 'C0', 'C3', 'C1'],
#     'radius_dic': [0.46, 0.77, 0.77, 0.77, 0.77],
#     'with_h': True}


# class DistributionNodes:
#     def __init__(self, histogram):

#         self.n_nodes = []
#         prob = []
#         self.keys = {}
#         for i, nodes in enumerate(histogram):
#             self.n_nodes.append(nodes)
#             self.keys[nodes] = i
#             prob.append(histogram[nodes])
#         self.n_nodes = torch.tensor(self.n_nodes)
#         prob = np.array(prob)
#         prob = prob/np.sum(prob)

#         self.prob = torch.from_numpy(prob).float()

#         entropy = torch.sum(self.prob * torch.log(self.prob + 1e-30))
#         print("Entropy of n_nodes: H[N]", entropy.item())

#         self.m = Categorical(torch.tensor(prob))

#     def sample(self, n_samples=1):
#         idx = self.m.sample((n_samples,))
#         return self.n_nodes[idx]

#     def log_prob(self, batch_n_nodes):
#         assert len(batch_n_nodes.size()) == 1

#         idcs = [self.keys[i.item()] for i in batch_n_nodes]
#         idcs = torch.tensor(idcs).to(batch_n_nodes.device)

#         log_p = torch.log(self.prob + 1e-30)

#         log_p = log_p.to(batch_n_nodes.device)

#         log_probs = log_p[idcs]

#         return log_probs

# qm9_dist = DistributionNodes(qm9_with_h['n_nodes'])
