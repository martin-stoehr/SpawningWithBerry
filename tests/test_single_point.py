"""The electronic section on its own: `aims-berry single-point` gives what PySEQM gives when run
standalone with ``electronic.seqm`` (plus only the molecule's elements and the number of states)."""

import json
import os
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("seqm")

import torch

from aims_berry.cli import main
from aims_berry.config import load_config
from aims_berry.single_point import single_point

HARTREE_EV = 27.211386245988
ETHYLENE = "6\nethylene\nC 0.0 0.0 0.667\nC 0.0 0.0 -0.667\nH 0.0 0.923 1.238\nH 0.0 -0.923 1.238\nH 0.05 0.923 -1.238\nH 0.0 -0.923 -1.238\n"
SEQM = {
    "casci": {
        "method": "OM3",
        "scf_eps": 1.0e-10,
        "scf_converger": [0, 0.2],
        "casci_info": {"active_mo_indices": "homo:lumo", "mult_target": 1},
    },
    "cvx": {"method": "OM3", "scf_eps": 1.0e-10, "scf_converger": [0, 0.2], "cvx_info": {}},
}


def _input(tmp_path, method):
    import yaml

    (tmp_path / "ethylene.xyz").write_text(ETHYLENE)
    data = {
        "system": {"geometry": "ethylene.xyz"},
        "electronic": {"provider": "seqm", "states": 3, "seqm": SEQM[method]},
        "initial_conditions": {"state": 1},
    }
    path = tmp_path / f"{method}.yaml"
    path.write_text(yaml.safe_dump(data))
    return path


def _standalone(parameters, xyz_text, states):
    """PySEQM on its own with the input's ``electronic.seqm``."""
    import seqm
    from seqm.ElectronicStructure import ElectronicStructure
    from seqm.Molecule import Molecule
    from seqm.seqm_functions.constants import Constants

    rows = [line.split() for line in xyz_text.splitlines()[2:]]
    numbers = {"H": 1, "C": 6}
    order = sorted(range(len(rows)), key=lambda i: -numbers[rows[i][0]])
    species = torch.tensor([[numbers[rows[i][0]] for i in order]])
    xyz = torch.tensor([[[float(v) for v in rows[i][1:]] for i in order]], dtype=torch.float64)
    parameters = json.loads(json.dumps(parameters))
    block = next(key for key in parameters if key.endswith("_info"))
    parameters[block]["n_states"] = states
    parameters.update(
        elements=[0, 1, 6],
        learned=[],
        parameter_file_dir=os.path.join(os.path.dirname(seqm.__file__), "params", ""),
    )
    molecule = Molecule(Constants(), parameters, xyz, species)
    data = ElectronicStructure(parameters).compute(molecule, forces=False).exc_data
    return data["total_energy"][0, :states].detach().numpy() / HARTREE_EV


@pytest.mark.parametrize("method", ["casci", "cvx"])
def test_the_electronic_section_runs_as_pyseqm_on_its_own(tmp_path, method):
    config = load_config(_input(tmp_path, method))
    point = single_point(config)
    standalone = _standalone(SEQM[method], ETHYLENE, 3)
    np.testing.assert_allclose(point["energies_hartree"], standalone, atol=1e-10, rtol=0)
    assert point["gradient_state"] == 1 and np.isfinite(point["gradient_norm"])


def test_the_single_point_command(tmp_path, capsys):
    path = _input(tmp_path, "cvx")
    assert main(["single-point", str(path)]) == 0
    report = json.loads(capsys.readouterr().out)
    assert len(report["energies_hartree"]) == 3 and report["metadata"]["cvx"]["reference_converged"]
    shifted = tmp_path / "shifted.xyz"
    shifted.write_text(ETHYLENE.replace("C 0.0 0.0 0.667", "C 0.0 0.0 0.700"))
    assert main(["single-point", str(path), "--geometry", str(shifted)]) == 0
    moved = json.loads(capsys.readouterr().out)
    assert moved["geometry"] == str(shifted)
    assert moved["energies_hartree"] != report["energies_hartree"]
    assert Path(report["geometry"]).name == "ethylene.xyz"
