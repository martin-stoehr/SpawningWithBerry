# import numpy as np
import os
import numpy as np
from aims_berry import (
    CallableProvider,
    ElectronicStructureResult,
    ProviderCapabilities,
    load_config,
    run,
)

import torch
import seqm
from seqm.ElectronicStructure import ElectronicStructure
from seqm.Molecule import Molecule
from seqm.seqm_functions.constants import Constants

# LUSH settings:
nstates = 3
states = [0, 1, 2]
ev2au = 0.036749
bohr2ang = 0.529177

FORCE_TO_GRADIENT = - (ev2au*bohr2ang)


seqm_parameters = {
    "method": "OM3", "scf_eps": 1e-10, "scf_converger": [4, {}], "elements": [0, 1, 6, 7], "learned": [],
    "parameter_file_dir": os.path.join(os.path.dirname(seqm.__file__), "params", ""),
    "cvx_info": {"n_states": 3, "gradients": "analytic"},
}

es = ElectronicStructure(seqm_parameters, warm_start=True)

def evaluate(atomic_numbers,positions_bohr,states):

    xyz = torch.as_tensor([positions_bohr*bohr2ang], dtype=torch.float64)
    elements = torch.as_tensor([atomic_numbers], dtype=torch.long)

    molecule = Molecule(Constants(), seqm_parameters, xyz, elements)

    result = es.compute(molecule, states=[0,1,2], nac_pairs=[[0, 1], [0, 2], [1, 2]], overlaps=True)

    energies = ev2au * result.results['exc_data']['total_energy'].detach().cpu().numpy()[0]
    gradients = FORCE_TO_GRADIENT * result.forces.detach().cpu().numpy()[0,states]
    nacs_raw = bohr2ang * result.results['exc_data']['nac_vectors'].detach().cpu().numpy()[0]
    
    nacs = np.zeros((nstates,nstates,len(atomic_numbers),3))
    nacs[0,1] = nacs_raw[0]   
    nacs[1,0] = -nacs_raw[0]
    nacs[0,2] = nacs_raw[1]
    nacs[2,0] = -nacs_raw[1]
    nacs[1,2] = nacs_raw[2]
    nacs[2,1] = -nacs_raw[2] 

    return energies, gradients, nacs

def calculate(request):

    energies, gradients, nacs = evaluate(
        atomic_numbers=request.atomic_numbers,
        positions_bohr=request.geometry,
        states=request.states,
    )

    # Convert the engine's native units and force convention here.
    return ElectronicStructureResult(
        energies=energies,
        gradients=gradients,
        nacs=nacs,
    )

provider = CallableProvider(
    calculate,
    capabilities=ProviderCapabilities(
        energies=True,
        gradients=True,
        nacs=True,
        complex_values=False,
    ),
)
config = load_config("aims.in")
result = run(config, provider=provider)
print(result.history)