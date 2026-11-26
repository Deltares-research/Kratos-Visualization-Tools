import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from insert_master_slave import _retarget_import_mdpa_input_filenames
from kratos_visualization_tools.mdpa_reader import MdpaReader


class RetargetImportMdpaTest(unittest.TestCase):
    def test_retargets_registered_and_module_modeler_names(self):
        modelers = [
            {
                "name": "Modelers.KratosMultiphysics.ImportMDPAModeler",
                "Parameters": {"input_filename": "old"},
            },
            {
                "name": "KratosMultiphysics.modelers.import_mdpa_modeler",
                "Parameters": {"input_filename": "old"},
            },
            {"name": "OtherModeler", "Parameters": {"input_filename": "keep"}},
        ]
        project = {"stages": {"first": {"stage_preprocess": {"modelers": modelers}}}}

        self.assertEqual(_retarget_import_mdpa_input_filenames(project, "new"), 2)
        self.assertEqual(
            [modeler["Parameters"]["input_filename"] for modeler in modelers],
            ["new", "new", "keep"],
        )
        self.assertEqual(_retarget_import_mdpa_input_filenames(project, "new"), 0)

    def test_standalone_runner_creates_mesh_and_staged_constraints(self):
        mesh_text = """Begin Nodes
1 0 0 0
2 0 0 0
3 0 1 0
4 0 1 0
End Nodes
Begin SubModelPart Left
Begin SubModelPartNodes
1
3
End SubModelPartNodes
End SubModelPart
Begin SubModelPart Right
Begin SubModelPartNodes
2
4
End SubModelPartNodes
End SubModelPart
"""
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            (directory / "mesh.mdpa").write_text(mesh_text, encoding="utf-8")
            project = {
                "modelers": [{"name": "ImportMDPAModeler",
                              "Parameters": {"input_filename": "mesh"}}],
                "stages": {
                    "first": {"stage_settings": {}},
                    "second": {"stage_settings": {}},
                },
            }
            project_path = directory / "project.json"
            project_path.write_text(json.dumps(project), encoding="utf-8")
            config = {
                "mesh_file": "mesh.mdpa",
                "project_files": ["project.json"],
                "search_radius": 0.01,
                "constraint_groups": [
                    {"master_model_parts": ["Left"], "slave_model_parts": ["Right"],
                     "stages": [stage]}
                    for stage in ("first", "second")
                ],
            }
            config_path = directory / "config.json"
            config_path.write_text(json.dumps(config), encoding="utf-8")
            script = Path(__file__).with_name("insert_master_slave.py")
            result = subprocess.run(
                [sys.executable, "-I", "-S", "-B", str(script), str(config_path)],
                cwd=directory, text=True, capture_output=True,
            )
            self.assertEqual(result.returncode, 0, result.stderr)

            output_mesh = MdpaReader().read_mesh(
                (directory / "out_mesh.mdpa").read_text(encoding="utf-8").splitlines()
            )
            for index in (1, 2):
                self.assertEqual(set(output_mesh.GetSubModelPart(f"Master_side_{index}").nodes), {1, 3})
                self.assertEqual(set(output_mesh.GetSubModelPart(f"Slave_side_{index}").nodes), {2, 4})
            output = json.loads((directory / "out_project.json").read_text(encoding="utf-8"))
            self.assertEqual(output["modelers"][0]["Parameters"]["input_filename"], "out_mesh")
            for index, stage in enumerate(("first", "second"), start=1):
                processes = output["stages"][stage]["stage_settings"]["processes"]["constraints_process_list"]
                self.assertEqual(len(processes), 1)
                self.assertEqual(processes[0]["Parameters"]["master_model_part_name"], f"PorousDomain.Master_side_{index}")
                self.assertEqual(processes[0]["Parameters"]["search_radius"], 0.01)
            self.assertEqual((directory / "mesh.mdpa").read_text(encoding="utf-8"), mesh_text)
            self.assertEqual(json.loads(project_path.read_text(encoding="utf-8")), project)

    def test_explicit_module_dir_loads_custom_modules(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            (directory / "config.json").write_text("{}", encoding="utf-8")
            (directory / "master_slave_inserter.py").write_text(
                "raise RuntimeError('custom module loaded')\n", encoding="utf-8"
            )
            script = Path(__file__).with_name("insert_master_slave.py")
            result = subprocess.run(
                [sys.executable, "-I", "-S", "-B", str(script),
                 str(directory / "config.json"), "--module-dir", str(directory)],
                cwd=directory, text=True, capture_output=True,
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("custom module loaded", result.stderr)
