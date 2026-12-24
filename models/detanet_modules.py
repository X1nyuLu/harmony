import numpy as np
from e3nn import o3
from e3nn.nn import Activation

import torch
from torch import nn
from torch.nn import functional as F
from torch import nn,device,tensor,float32

from torch_scatter import scatter


class Swish(nn.Module):
    '''Sigmoid Linear Unit(SiLU) activation function with weights(also known as swish),
    from SpookyNet:https://doi.org/10.1038/s41467-021-27504-0'''
    def __init__(self,num_features,inital_alpha=1.00,inital_beta=1.702):
        super(Swish, self).__init__()
        self.initial_alpha = inital_alpha
        self.initial_beta = inital_beta
        self.register_parameter("alpha", nn.Parameter(torch.Tensor(num_features)))
        self.register_parameter("beta", nn.Parameter(torch.Tensor(num_features)))
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.constant_(self.alpha, self.initial_alpha)
        nn.init.constant_(self.beta, self.initial_beta)

    def forward(self,x):
        return x*self.alpha*torch.sigmoid(self.beta*x)


class HardSwish(nn.Module):
    '''hardswish activation'''
    def __init__(self,inplace=False):
        super(HardSwish, self).__init__()
        self.inplace = inplace

    def forward(self, x):
        return x * F.relu6(x + 3., inplace=self.inplace) / 6.

class ShiftedSoftplus(nn.Module):
    '''ShiftedSoftplus activation from SchNet:https://doi.org/10.1063/1.5019779'''
    def __init__(self):
        super(ShiftedSoftplus, self).__init__()
        self.shift = torch.log(torch.tensor(2.0)).item()
    def forward(self, x):
        return F.softplus(x) - self.shift

def activations(type,num_features=128):
    '''get activations'''
    act = {'swish': Swish(num_features=num_features),
       'hardswish': HardSwish(inplace=False),
       'shiftedsoftplus': ShiftedSoftplus(),
        'softmax':nn.Softmax(dim=-1),
        'silu':nn.SiLU(),
        'relu':nn.ReLU(),
        'sigmoid':nn.Sigmoid(),
        'tanh':nn.Tanh()
        }
    return act[type]


class Interaction_Block(nn.Module):
    '''Interaction layers, each consisting of a message layer and an update layer.'''
    def __init__(self,
                 num_features,
                 act,
                 head,
                 num_radial,
                 irreps_sh,
                 irreps_T,
                 dropout
                 ):
        super(Interaction_Block,self).__init__()
        self.message=Message(head=head,num_radial=num_radial,act=act,
                             num_features=num_features,irreps_sh=irreps_sh)
        self.update=Update(num_features=num_features,act=act,irreps_mout=self.message.tp.irreps_out,
                           irreps_T=irreps_T,dropout=dropout)

    def forward(self,S,T,rbf,sh,index):
        mijt,mijs=self.message(S=S,rbf=rbf,sh=sh,index=index)
        T,S=self.update(T=T,S=S,mijt=mijt,mijs=mijs,index=index)
        return S,T


class Edge_Attention(nn.Module):
    '''Radial attention module'''
    def __init__(self,num_radial,num_features,act,head=8):
        super(Edge_Attention,self).__init__()
        self.head=head
        self.actq = activations(act,num_features=num_features)
        self.actk = activations(act, num_features=num_features)
        self.actv = activations(act, num_features=2*num_features)
        self.acta = activations(act, num_features=2*num_features)
        self.softmax=activations('softmax')
        self.lq=nn.Linear(num_features,num_features)
        self.lk=nn.Linear(num_features,num_features)
        self.lv=nn.Linear(num_features,2*num_features)
        self.la=nn.Linear(2*num_features,2*num_features)
        self.lrbf=nn.Linear(num_radial,num_features,bias=False)
        self.lkrbf=nn.Linear(num_features,num_features,bias=False)
        self.lvrbf=nn.Linear(num_features,2*num_features,bias=False)
        self.feature=num_features
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.lq.weight)
        self.lq.bias.data.fill_(0)
        nn.init.xavier_uniform_(self.lk.weight)
        self.lk.bias.data.fill_(0)
        nn.init.xavier_uniform_(self.lv.weight)
        self.lv.bias.data.fill_(0)
        nn.init.xavier_uniform_(self.lrbf.weight)
        nn.init.xavier_uniform_(self.lkrbf.weight)
        nn.init.xavier_uniform_(self.lvrbf.weight)
        nn.init.xavier_uniform_(self.la.weight)
        self.la.bias.data.fill_(0)


    def resize(self,x):
        return x.reshape(x.shape[0],self.head,-1)

    def attention(self, Q, K, V):
        d = Q.shape[-1]
        dot = Q @ K.permute(0, 2, 1)
        A = self.softmax(dot / (d**0.5))
        return (A @ V).reshape(-1, 2 * self.feature)

    def forward(self,S,rbf,index):
        i,j=index
        #The invariant feature S through 3 different linear layers to obtain query,key and value node feature
        sq=self.actq(self.lq(S))
        sk=self.actk(self.lk(S))
        sv=self.actv(self.lv(S))
        #The radial baseline is passed through a weight matrix
        #and then through two different weight matrices to obtain the radial weights of key and value
        rbf=self.lrbf(rbf)
        rk=self.lkrbf(rbf)
        rv=self.lvrbf(rbf)
        q=sq[i]
        k=sk[j]*rk
        v=sv[j]*rv
        #Finally an attention mechanism is performed and then a linear layer is output.
        #q is the feature of atom i,and k and v are the products of the features of atom j and the radial weights.
        return self.acta(self.la(self.attention(Q=self.resize(q),K=self.resize(k),V=self.resize(v))))


def get_elec_feature(max_atomic_number):
    '''
    Electronic feature of the first 4 periodic elements.
     The number of single and paired electrons in an orbital.
     Also indicates the filled and half-filled state of the orbitals.
      '''
    elec_feature = tensor(
        # P:Pair electron
        # S:Single electron
        #|  1s |  2s |  2p |  3s |  3p |  4s |  3d |  4p |
        # P  S  P  S  P  S  P  S  P  S  P  S  P  S  P  S
        [[0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, ],  # 0 None
         [0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, ],  # 1 H
         [2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, ],  # 2 He
         [2, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, ],  # 3 Li
         [2, 0, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, ],  # 4 Be
         [2, 0, 2, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, ],  # 5 B
         [2, 0, 2, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, ],  # 6 C
         [2, 0, 2, 0, 0, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, ],  # 7 N
         [2, 0, 2, 0, 2, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, ],  # 8 O
         [2, 0, 2, 0, 4, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, ],  # 9 F
         [2, 0, 2, 0, 6, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, ],  # 10 Ne
         [2, 0, 2, 0, 6, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, ],  # 11 Na
         [2, 0, 2, 0, 6, 0, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, ],  # 12 Me
         [2, 0, 2, 0, 6, 0, 2, 0, 0, 1, 0, 0, 0, 0, 0, 0, ],  # 13 Al
         [2, 0, 2, 0, 6, 0, 2, 0, 0, 2, 0, 0, 0, 0, 0, 0, ],  # 14 Si
         [2, 0, 2, 0, 6, 0, 2, 0, 0, 3, 0, 0, 0, 0, 0, 0, ],  # 15 P
         [2, 0, 2, 0, 6, 0, 2, 0, 2, 2, 0, 0, 0, 0, 0, 0, ],  # 16 S
         [2, 0, 2, 0, 6, 0, 2, 0, 4, 1, 0, 0, 0, 0, 0, 0, ],  # 17 Cl
         [2, 0, 2, 0, 6, 0, 2, 0, 6, 0, 0, 0, 0, 0, 0, 0, ],  # 18 Ar
         [2, 0, 2, 0, 6, 0, 2, 0, 6, 0, 0, 1, 0, 0, 0, 0, ],  # 19 K
         [2, 0, 2, 0, 6, 0, 2, 0, 6, 0, 2, 0, 0, 0, 0, 0, ],  # 20 Ca
         [2, 0, 2, 0, 6, 0, 2, 0, 6, 0, 2, 0, 0, 1, 0, 0, ],  # 21 Sc
         [2, 0, 2, 0, 6, 0, 2, 0, 6, 0, 2, 0, 0, 2, 0, 0, ],  # 22 Ti
         [2, 0, 2, 0, 6, 0, 2, 0, 6, 0, 2, 0, 0, 3, 0, 0, ],  # 23 V
         [2, 0, 2, 0, 6, 0, 2, 0, 6, 0, 0, 1, 0, 5, 0, 0, ],  # 24 Cr
         [2, 0, 2, 0, 6, 0, 2, 0, 6, 0, 2, 0, 0, 5, 0, 0, ],  # 25 Mn
         [2, 0, 2, 0, 6, 0, 2, 0, 6, 0, 2, 0, 2, 4, 0, 0, ],  # 26 Fe
         [2, 0, 2, 0, 6, 0, 2, 0, 6, 0, 2, 0, 4, 3, 0, 0, ],  # 27 Co
         [2, 0, 2, 0, 6, 0, 2, 0, 6, 0, 2, 0, 6, 2, 0, 0, ],  # 28 Ni
         [2, 0, 2, 0, 6, 0, 2, 0, 6, 0, 0, 1,10, 0, 0, 0, ],  # 29 Cu
         [2, 0, 2, 0, 6, 0, 2, 0, 6, 0, 2, 0,10, 0, 0, 0, ],  # 30 Zn
         [2, 0, 2, 0, 6, 0, 2, 0, 6, 0, 2, 0,10, 0, 0, 1, ],  # 31 Ga
         [2, 0, 2, 0, 6, 0, 2, 0, 6, 0, 2, 0,10, 0, 0, 2, ],  # 32 Ge
         [2, 0, 2, 0, 6, 0, 2, 0, 6, 0, 2, 0,10, 0, 0, 3, ],  # 33 As
         [2, 0, 2, 0, 6, 0, 2, 0, 6, 0, 2, 0,10, 0, 2, 2, ],  # 34 Se
         [2, 0, 2, 0, 6, 0, 2, 0, 6, 0, 2, 0,10, 0, 4, 1, ],  # 35 Br
         [2, 0, 2, 0, 6, 0, 2, 0, 6, 0, 2, 0,10, 0, 6, 0, ],  # 36 Kr
         ], dtype=float32)
    elec=elec_feature[0:max_atomic_number+1]
    return (elec/elec.max())


class Embedding(nn.Module):
    def __init__(self,num_features,act,max_atomic_number=9):
        super(Embedding,self).__init__()
        self.elec=get_elec_feature(max_atomic_number=max_atomic_number)
        self.act=activations(type=act,num_features=num_features)
        self.elec_emb = nn.Linear(16, num_features, bias=False)
        self.nuclare_emb = nn.Embedding(max_atomic_number+1, num_features)
        self.ls = nn.Linear(num_features, num_features)
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.ls.weight)
        self.ls.bias.data.fill_(0)
        self.nuclare_emb.reset_parameters()
        nn.init.xavier_uniform_(self.elec_emb.weight)

    def forward(self,z):
        '''
        The initial invariant feature of an atom consists of a mixture of nuclear one-hot and electronic features
        S0=ls(ln(O(z))+lq(Q(z)))
        '''
        self.elec = self.elec.to(device=z.device, dtype=self.elec_emb.weight.dtype)
        return self.act(self.ls(self.nuclare_emb(z)+self.elec_emb(self.elec[z,:])))


class Message(nn.Module):
    '''Message Module'''
    def __init__(self,head,num_radial,num_features,irreps_sh,act):
        super(Message,self).__init__()
        self.feature=num_features
        self.Attention=Edge_Attention(head=head,num_radial=num_radial,num_features=num_features,act=act)
        irreps_mout = []
        instructions = []
        # Tensor product of irrep tensor features generated from scalar features and irrep tensor
        # Taking a scalar of 128 dimensions and a tensor of l=1,2,3,
        # each feature in the scalar is multiplied by the irrep tensor of '1o+2e+3o'.
        # The final result is '128x1o+128x2e+128x3o'
        # It is worth mentioning that each tensor product here is given a learnable weight.
        for i, (_, ir_sh) in enumerate(irreps_sh):
            for ir_out in o3.Irrep('0e') * ir_sh:
                k = len(irreps_mout)
                irreps_mout.append((num_features, ir_out))
                instructions.append((0, i, k, "uvu", True))
        self.tp = o3.TensorProduct(irreps_in1=o3.Irreps([(num_features, (0, 1))]), irreps_in2=irreps_sh,
                                   irreps_out=irreps_mout, instructions=instructions, shared_weights=True,
                                   internal_weights=True)

    def forward(self,S,rbf,sh,index):
        # First invariant features and radial features generate edge features(eij) by attention mechanism
        eij=self.Attention(S=S,rbf=rbf,index=index)
        # Then edge feature eij is divided into 2 parts,
        # one as the output of the invariant feature
        # and another tensor product with the irrep tensor generated by the spherical harmonic function
        # to output equivariant irreps feature
        mijs2,mijs=torch.split(eij,split_size_or_sections=[self.feature, self.feature],dim=-1)
        mijt=self.tp(mijs2,sh)
        return mijt,mijs


class MLP(nn.Module):
    '''Invariant MLP, which can only act on scalar features'''
    def __init__(self,size,act,bias=True,last_act=False,dropout=0.0):
        super(MLP,self).__init__()
        assert len(size)>1,'Multilayer perceptrons must be larger than one layer'

        mlp=[]
        for si in range(0,len(size)-1):

            l=nn.Linear(size[si], size[si + 1], bias=bias)
            nn.init.xavier_uniform_(l.weight)
            l.bias.data.fill_(0)
            mlp.append(l)
            activation = activations(act, num_features=size[si + 1])
            if last_act is False:
                if (si!=len(size)-2):

                    mlp.append(activation)
                    mlp.append(nn.Dropout(p=dropout))
            else:
                mlp.append(activation)
                mlp.append(nn.Dropout(p=dropout))
        self.mlp=nn.Sequential(*mlp)

    def forward(self,x):
        for f in self.mlp:
            x=f(x)
        return x


class Equivariant_Multilayer(nn.Module):
    '''Equivariant MLP, which can only act on all features'''
    def __init__(self,irreps_list,act,last_act=False):
        super(Equivariant_Multilayer, self).__init__()
        e_mlp=[]
        for ei in range(0,len(irreps_list)-1):
            acts = []
            irreps_in=irreps_list[ei]
            irreps_out=irreps_list[ei+1]
            l=o3.Linear(irreps_in=irreps_in,irreps_out=irreps_out)
            for irr in o3.Irreps(irreps_out):
                if o3.Irrep('0e') in irr:
                    activation = nn.SiLU()
                    acts.append(activation)
                else:
                    acts.append(None)
            e_act=Activation(irreps_in=irreps_out,acts=acts)
            e_mlp.append(l)
            if last_act is False:
                if (ei != len(irreps_list) - 2):
                    e_mlp.append(e_act)
            else:
                e_mlp.append(e_act)
        self.e_mlp = nn.Sequential(*e_mlp)

    def forward(self,x):
        for f in self.e_mlp:
            x=f(x)
        return x


def cosine_cutoff(r,rc):
    '''Traditional cosine cut-off function.'''
    zeros = torch.zeros_like(r)
    rc = torch.where(r < rc, r, zeros)
    out=torch.cos(r/rc)
    return torch.where(r<rc,out,zeros)

def softplus_inverse(x):
    if not isinstance(x, torch.Tensor):
        x = torch.tensor(x)
    return x + torch.log(-torch.expm1(-x))

class Bessel_Function(nn.Module):
    '''bessel radial basis, first proposed by DimeNet: arXiv:2003.03123v1 [cs.LG] 6 Mar 2020
    We have made certain changes to it,Added learnable weighting'''
    def __init__(self,num_radial,rc,weighting=True,inital_beta=2.0):
        super(Bessel_Function,self).__init__()
        assert rc !=0
        if weighting:
            self.register_parameter('alpha',
                                    nn.Parameter(torch.arange(0,num_radial,dtype=torch.float32).view(1,num_radial)))
            self.register_parameter('beta',nn.Parameter(torch.Tensor(1,num_radial)))
            nn.init.constant_(self.beta,inital_beta)

        else:
            self.register_buffer("alpha", torch.arange(1,num_radial+1,dtype=torch.float32).view(1,num_radial))
            self.beta = 1.0
        self.rc=rc
        self.prefactor=(2 /rc) ** 0.5

    def forward(self,r,cutoff=None):
        r = r.view(-1, 1)
        rbf = self.prefactor * torch.sin(self.alpha*torch.pi * r / self.rc) /(self.beta*r)
        if cutoff is not None:
            rbf=rbf*cutoff.view(-1,1)
        return rbf


class Exp_Gaussian_function(nn.Module):
    '''Learnable gaussian radial basis proposed by physnet:DOI: 10.1021/acs.jctc.9b00181'''
    def __init__(self,num_radial,init_alpha=0.95,no_inf=False,exp_weighting=False):
        super(Exp_Gaussian_function,self).__init__()
        self.init_alpha=init_alpha
        self.exp_weighting=exp_weighting
        if no_inf:
            self.register_buffer(
                "center",
                torch.linspace(1, 0, num_radial + 1, dtype=torch.float32)[:-1],
            )
            self.register_buffer(
                "width",
                torch.tensor(1.0 * (num_radial + 1), dtype=torch.float32),
            )
        else:
            self.register_buffer(
                "center", torch.linspace(1, 0, num_radial, dtype=torch.float32)
            )
            self.register_buffer(
                "width", torch.tensor(1.0 * num_radial, dtype=torch.float32)
            )
        self.register_parameter(
            "_alpha", nn.Parameter(torch.tensor(1.0, dtype=torch.float32))
        )
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.constant_(self._alpha, softplus_inverse(self.init_alpha))

    def forward(self, r, cutoff=None):
        expalphar = torch.exp(-F.softplus(self._alpha) * r.view(-1, 1))
        rbf =torch.exp(-self.width * (expalphar - self.center) ** 2)
        if cutoff is not None:
            rbf=cutoff.view(-1,1)*rbf
        if self.exp_weighting:
            return rbf * expalphar
        else:
            return rbf


class Radial_Basis(nn.Module):
    '''Radial basis functions with 4 functions, and cosine cut-off radius'''
    def __init__(self,radial_type='bessel',cut_function=cosine_cutoff,num_radial=32,rc=5.0,use_cutoff=False):
        super(Radial_Basis,self).__init__()
        self.rc=rc
        self.radial_type=radial_type
        self.cut=cut_function
        self.use_cutoff = use_cutoff
        radials={'gaussian':Exp_Gaussian_function(num_radial=num_radial,exp_weighting=False),
                 'exp_gaussian':Exp_Gaussian_function(num_radial=num_radial,exp_weighting=True),
                 'bessel':Bessel_Function(num_radial=num_radial,rc=rc,weighting=False),
                 'trainable_bessel':Bessel_Function(num_radial=num_radial,rc=rc,weighting=True),
        }
        self.radial=radials[radial_type]


    def forward(self,r):
        if self.use_cutoff:
            cutoff=self.cut(r=r,rc=self.rc)
        else:
            cutoff=None
        return self.radial(r,cutoff)


class Tensorproduct_Attention(nn.Module):
    def __init__(self,num_features,irreps_T,act,):
        super(Tensorproduct_Attention, self).__init__()
        self.feature=num_features
        self.lq=o3.Linear(irreps_T,irreps_T, internal_weights=True,shared_weights=True)
        self.lk=o3.Linear(irreps_T,irreps_T, internal_weights=True,shared_weights=True)
        self.lv=o3.Linear(irreps_T,irreps_T, internal_weights=True,shared_weights=True)
        self.ls=nn.Linear(num_features,2*num_features)
        self.lvs=nn.Linear(num_features,num_features)
        irreps_scalar = o3.Irreps([(num_features, (0, 1))])
        intp1=[]
        intp2=[]
        # 'uuu' is the feature-wise tensor product
        # That is, a tensor product is performed for each irrep tensor feature in each set of irrep tensor features.
        # For example, two 128-dimensional '1o' features are multiplied 'uuuu'
        # each of the 128 features are multiplied to produce a set of '0e+1o+2e', resulting in '128x0e+128x1o+128x2e'
        for i, (_, _) in enumerate(o3.Irreps(irreps_T)):
                intp1.append((i,i,0,'uuu',False))
                intp2.append((0,i,i,'uuu',True))
        self.tp1=o3.TensorProduct(irreps_T,irreps_T,irreps_scalar,instructions=intp1)
        self.tp2=o3.TensorProduct(irreps_scalar,irreps_T,irreps_T,instructions=intp2)
        self.softmax=activations('softmax')
        self.actlvs=activations(act, num_features=num_features)
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.ls.weight)
        self.ls.bias.data.fill_(0)
        nn.init.xavier_uniform_(self.lvs.weight)
        self.lvs.bias.data.fill_(0)

    def forward(self,T,S):
        # First, the feature-wise tensor product is performed on the query and key of the irrep tensor feature,
        # and the attention feature is generated
        s=self.tp1(self.lq(T),self.lk(T))
        # The generated attention feature is passed through a linear layer and a softmax function
        # and is divided into 2 parts
        su,sd=torch.split(self.softmax(self.ls(s)),split_size_or_sections=[self.feature,self.feature],dim=-1)
        #The value of final scalar and irrep tensor features are multiplied by attention feature to generate the result
        tu=self.tp2(sd,self.lv(T))
        return tu,su*self.actlvs(self.lvs(S))

class Update(nn.Module):
    def __init__(self,num_features,act,irreps_mout,irreps_T,dropout=0.0):
        super(Update, self).__init__()
        self.actu=activations(act,num_features=num_features)
        self.drop=nn.Dropout(dropout)
        self.outt = o3.Linear(irreps_in=irreps_mout, irreps_out=irreps_T, internal_weights=True,
                                shared_weights=True)
        self.outs=nn.Linear(num_features,num_features)

        self.uattn=Tensorproduct_Attention(num_features=num_features,irreps_T=irreps_T,act=act)
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.outs.weight)
        self.outs.bias.data.fill_(0)
    def forward(self,T,S,mijt,mijs,index):
        # Update by resnet_style, adding first the results of message
        # and then the results of the tensor product attention module.
        j=index[1]
        ut=self.outt(scatter(src=mijt,index=j,dim=0,dim_size=T.shape[0]))
        us=self.actu(self.outs(scatter(src=mijs,index=j,dim=0,dim_size=S.shape[0])))
        T=T+ut
        S=S+self.drop(us)
        ut2,us2=self.uattn(T=T,S=S)
        T=T+ut2
        S=S+self.drop(us2)
        return T,S


class DirectEdgeHead(nn.Module):
    def __init__(self, num_features, irreps_T, num_radial, act='swish', tp_mult=4):
        super().__init__()

        self.edge_mlp = MLP(
            (num_features * 2 + num_radial, num_features, num_features),
            act, last_act=True
        )

        mul_small = tp_mult
        irreps_T_small = o3.Irreps([
            (mul_small, (1, -1)),
            (mul_small, (2,  1)),
            (mul_small, (3, -1)),
        ])
        self.t_compress = o3.Linear(irreps_T, irreps_T_small)

        irreps_mid = o3.Irreps([
            (mul_small, (0,  1)),   # 0  0e from 1⊗1
            (mul_small, (1, -1)),   # 1  1o from 1⊗2  (1o⊗2e → p=-1)
            (mul_small, (2,  1)),   # 2  2e from 1⊗1
            (mul_small, (2,  1)),   # 3  2e from 1⊗3
        ])

        instructions = [
             (0, 0, 0, 'uvu', True),  # 1o⊗1o → 0e: (-1)*(-1)=+1 ✓
             (0, 0, 2, 'uvu', True),  # 1o⊗1o → 2e: (-1)*(-1)=+1 ✓
             (0, 1, 1, 'uvu', True),  # 1o⊗2e → 1o: (-1)*(+1)=-1 ✓
             (0, 2, 3, 'uvu', True),  # 1o⊗3o → 2e: (-1)*(-1)=+1 ✓
        ]

        self.tp = o3.TensorProduct(
            irreps_T_small, irreps_T_small, irreps_mid,
            instructions=instructions,
            shared_weights=False,
            internal_weights=False,
        )
        self.tp_weight_mlp = MLP(
            (num_features, num_features, self.tp.weight_numel),
            act, last_act=False
        )

        # 预计算各 l 的 slice
        _slices = {0: [None, None], 1: [None, None], 2: [None, None]}
        _off = 0
        for _mul, (_l, _p) in irreps_mid:
            _dim = _mul * (2 * _l + 1)
            if _l in _slices:
                if _slices[_l][0] is None:
                    _slices[_l][0] = _off
                _slices[_l][1] = _off + _dim
            _off += _dim
        assert _off == irreps_mid.dim
        self._sl = {l: slice(s[0], s[1]) for l, s in _slices.items()}

        # 等变门控：每个 channel 一个标量门，广播到对应的 2l+1 个分量
        total_channels = sum(mul for mul, _ in irreps_mid)
        self.gate_mlp = nn.Sequential(
            nn.Linear(num_features, total_channels),
            nn.Sigmoid(),
        )
        self._irreps_mid_shape = [(mul, 2 * l + 1) for mul, (l, _) in irreps_mid]

        # 等变 refinement
        # 0e: s_edge(num_features) + 0e_tp(mul_small)
        # 1o: 两路 1o，共 2*mul_small 个 channel
        # 2e: 两路 2e，共 2*mul_small 个 channel

        irreps_refine_in = o3.Irreps([
            (num_features + mul_small, (0,  1)),   # s_edge + 0e_tp
            (mul_small,                (1, -1)),   # 1o: 只剩一路
            (mul_small * 2,            (2,  1)),   # 2e: 两路
        ])

        irreps_hidden = o3.Irreps([
            (num_features // 2, (0,  1)),
            (num_features // 2, (1, -1)),
            (num_features // 2, (2,  1)),
        ])
        self.refine = Equivariant_Multilayer(
            irreps_list=[irreps_refine_in, irreps_hidden, o3.Irreps('1x0e+1x1o+1x2e')],
            act=act, last_act=False,
        )

    def forward(self, S, T, rbf, index):
        i, j = index

        s_edge = self.edge_mlp(torch.cat([S[i], S[j], rbf], dim=-1))  # (E, F)

        T_small = self.t_compress(T)
        tp_w    = self.tp_weight_mlp(s_edge)
        tp_out  = self.tp(T_small[i], T_small[j], tp_w)               # (E, tp_dim)

        # 等变门控
        gates = self.gate_mlp(s_edge)                                  # (E, total_channels)
        gated_parts = []
        ch_offset   = 0
        feat_offset = 0
        for mul, ir_dim in self._irreps_mid_shape:
            g = gates[:, ch_offset:ch_offset + mul]                    # (E, mul)
            f = tp_out[:, feat_offset:feat_offset + mul * ir_dim]      # (E, mul*ir_dim)
            f = f.view(-1, mul, ir_dim) * g.unsqueeze(-1)              # (E, mul, ir_dim)
            gated_parts.append(f.view(-1, mul * ir_dim))
            ch_offset   += mul
            feat_offset += mul * ir_dim
        tp_out = torch.cat(gated_parts, dim=-1)

        sl = self._sl
        fused = torch.cat([
            s_edge,                   # 0e: (E, num_features)
            tp_out[:, sl[0]],         # 0e from TP: (E, mul_small)
            tp_out[:, sl[1]],         # 1o: (E, 2*mul_small*3)
            tp_out[:, sl[2]],         # 2e: (E, 2*mul_small*5)
        ], dim=-1)

        return self.refine(fused)     # (E, 9)
