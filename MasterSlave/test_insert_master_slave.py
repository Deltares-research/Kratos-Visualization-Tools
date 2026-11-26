import json
import os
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
                "Parameters": {"input_filename": "meshes/old"},
            },
            {
                "name": "KratosMultiphysics.modelers.import_mdpa_modeler",
                "Parameters": {"input_filename": "meshes/old.mdpa"},
            },
            {"name": "ImportMDPAModeler", "Parameters": {"input_filename": "meshes/other"}},
            {"name": "OtherModeler", "Parameters": {"input_filename": "meshes/old"}},
        ]
        project = {"stages": {"first": {"stage_preprocess": {"modelers": modelers}}}}
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            source = base / "meshes" / "old.mdpa"
            target = base / "meshes" / "new.mdpa"
            self.assertEqual(_retarget_import_mdpa_input_filenames(project, source, target, base), (2, 2, 3))
            self.assertEqual(
                [modeler["Parameters"]["input_filename"] for modeler in modelers],
                [str(Path("meshes") / "new"), str(Path("meshes") / "new.mdpa"),
                 "meshes/other", "meshes/old"],
            )
            self.assertEqual(_retarget_import_mdpa_input_filenames(project, source, target, base), (0, 2, 3))

    def test_retargets_absolute_dotted_mesh_without_touching_same_name_elsewhere(self):
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            source = base / "input" / "mesh.v1.mdpa"
            target = base / "input" / "out_mesh.v1.mdpa"
            unrelated = base / "other" / "mesh.v1.mdpa"
            modelers = [
                {"name": "ImportMDPAModeler", "Parameters": {"input_filename": str(source.with_suffix(""))}},
                {"name": "ImportMDPAModeler", "Parameters": {"input_filename": str(unrelated)}},
            ]
            self.assertEqual(_retarget_import_mdpa_input_filenames(modelers, source, target, base), (1, 1, 2))
            self.assertEqual(modelers[0]["Parameters"]["input_filename"], str(target.with_suffix("")))
            self.assertEqual(modelers[1]["Parameters"]["input_filename"], str(unrelated))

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


class RunnerSafetyTest(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.directory = Path(self.temporary.name)
        self.mesh = self.directory / "mesh.mdpa"
        self.mesh.write_text(
            "Begin Nodes\n1 0 0 0\n2 0 0 0\nEnd Nodes\n"
            "Begin SubModelPart Left\nBegin SubModelPartNodes\n1\n"
            "End SubModelPartNodes\nEnd SubModelPart\n"
            "Begin SubModelPart Right\nBegin SubModelPartNodes\n2\n"
            "End SubModelPartNodes\nEnd SubModelPart\n", encoding="utf-8"
        )
        self.project = self.directory / "project.json"
        self.project.write_text(json.dumps({
            "modelers": [{"name": "ImportMDPAModeler",
                          "Parameters": {"input_filename": "mesh"}}]
        }), encoding="utf-8")
        self.config = {
            "mesh_file": "mesh.mdpa", "project_files": ["project.json"],
            "master_model_parts": ["Left"], "slave_model_parts": ["Right"],
        }

    def run_script(self, *args):
        config_path = self.directory / "config.json"
        config_path.write_text(json.dumps(self.config), encoding="utf-8")
        script = Path(__file__).with_name("insert_master_slave.py")
        return subprocess.run(
            [sys.executable, "-I", "-S", "-B", str(script), str(config_path), *args],
            cwd=self.directory, text=True, capture_output=True,
        )

    def test_existing_output_or_empty_prefix_does_not_overwrite(self):
        output = self.directory / "out_project.json"
        output.write_text("existing", encoding="utf-8")
        result = self.run_script()
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(output.read_text(encoding="utf-8"), "existing")
        self.assertFalse((self.directory / "out_mesh.mdpa").exists())
        output.unlink()
        original = self.mesh.read_text(encoding="utf-8")
        self.config["output_prefix"] = ""
        result = self.run_script()
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(self.mesh.read_text(encoding="utf-8"), original)

    def test_invalid_project_does_not_write_any_output(self):
        (self.directory / "invalid.json").write_text("{", encoding="utf-8")
        self.config["project_files"].append("invalid.json")
        result = self.run_script()
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse((self.directory / "out_mesh.mdpa").exists())
        self.assertFalse((self.directory / "out_project.json").exists())

    def test_overwrite_with_invalid_project_preserves_input_mesh(self):
        original_mesh = self.mesh.read_text(encoding="utf-8")
        self.project.write_text("{", encoding="utf-8")
        output = self.directory / "out_mesh.mdpa"
        output.write_text("existing", encoding="utf-8")
        result = self.run_script("--overwrite")
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(self.mesh.read_text(encoding="utf-8"), original_mesh)
        self.assertEqual(self.project.read_text(encoding="utf-8"), "{")
        self.assertEqual(output.read_text(encoding="utf-8"), "existing")

    def test_invalid_stage_processing_does_not_write_outputs(self):
        self.project.write_text(json.dumps({
            "modelers": [{"name": "ImportMDPAModeler",
                          "Parameters": {"input_filename": "mesh"}}],
            "stages": {"first": {"stage_settings": {"processes": []}}},
        }), encoding="utf-8")
        result = self.run_script()
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse((self.directory / "out_mesh.mdpa").exists())
        self.assertFalse((self.directory / "out_project.json").exists())

    def test_invalid_configuration_values_are_rejected(self):
        for key, value in (("overwrite", "false"), ("search_radius", -0.05),
                           ("search_radius", "nan"), ("search_radius", "inf"),
                           ("search_radius", True)):
            with self.subTest(key=key, value=value):
                self.config[key] = value
                result = self.run_script()
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(key, result.stderr)
                self.assertFalse((self.directory / "out_mesh.mdpa").exists())
                del self.config[key]

    def test_unrelated_modeler_causes_error_without_writing(self):
        self.project.write_text(json.dumps({
            "modelers": [{"name": "ImportMDPAModeler",
                          "Parameters": {"input_filename": "different_mesh"}}]
        }), encoding="utf-8")
        result = self.run_script()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("ImportMDPAModeler", result.stderr)
        self.assertFalse((self.directory / "out_mesh.mdpa").exists())

    def test_missing_modeler_filename_causes_error_without_writing(self):
        for parameters in ({}, {"input_filename": 42}):
            with self.subTest(parameters=parameters):
                self.project.write_text(json.dumps({
                    "modelers": [{"name": "ImportMDPAModeler", "Parameters": parameters}]
                }), encoding="utf-8")
                result = self.run_script()
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("input_filename", result.stderr)
                self.assertFalse((self.directory / "out_mesh.mdpa").exists())

    def test_project_in_another_directory_retargets_only_matching_modeler(self):
        project_dir = self.directory / "projects"
        project_dir.mkdir()
        project_path = project_dir / "project.json"
        project_path.write_text(json.dumps({
            "modelers": [
                {"name": "ImportMDPAModeler",
                 "Parameters": {"input_filename": "../mesh"}},
                {"name": "ImportMDPAModeler",
                 "Parameters": {"input_filename": "other"}},
            ]
        }), encoding="utf-8")
        self.config["project_files"] = ["projects/project.json"]
        result = self.run_script()
        self.assertEqual(result.returncode, 0, result.stderr)
        project = json.loads((project_dir / "out_project.json").read_text(encoding="utf-8"))
        filenames = [modeler["Parameters"]["input_filename"] for modeler in project["modelers"]]
        self.assertEqual(filenames, [str(Path("..") / "out_mesh"), "other"])

    def test_modeler_already_pointing_to_output_is_valid(self):
        self.project.write_text(json.dumps({
            "modelers": [{"name": "ImportMDPAModeler",
                          "Parameters": {"input_filename": "out_mesh"}}]
        }), encoding="utf-8")
        result = self.run_script()
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_overwrite_flag_replaces_prefixed_outputs_and_preserves_inputs(self):
        original_mesh = self.mesh.read_text(encoding="utf-8")
        original_project = self.project.read_text(encoding="utf-8")
        output_mesh = self.directory / "out_mesh.mdpa"
        output_project = self.directory / "out_project.json"
        output_mesh.write_text("old mesh", encoding="utf-8")
        output_project.write_text("old project", encoding="utf-8")
        result = self.run_script("--overwrite")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("Master_side_1", output_mesh.read_text(encoding="utf-8"))
        output = json.loads(output_project.read_text(encoding="utf-8"))
        self.assertEqual(output["modelers"][0]["Parameters"]["input_filename"], "out_mesh")
        self.assertEqual(self.mesh.read_text(encoding="utf-8"), original_mesh)
        self.assertEqual(self.project.read_text(encoding="utf-8"), original_project)

    def test_json_overwrite_still_updates_originals(self):
        self.config["overwrite"] = True
        result = self.run_script()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("Master_side_1", self.mesh.read_text(encoding="utf-8"))
        self.assertFalse((self.directory / "out_mesh.mdpa").exists())

    def test_prefixed_output_cannot_alias_input_even_with_overwrite_flag(self):
        self.config["output_prefix"] = ".." + os.sep
        self.config["mesh_file"] = str(Path("case") / "mesh.mdpa")
        self.config["project_files"] = ["mesh.mdpa"]
        (self.directory / "case").mkdir()
        original_mesh = self.mesh.read_text(encoding="utf-8")
        (self.directory / "case" / "mesh.mdpa").write_text(original_mesh, encoding="utf-8")
        result = self.run_script("--overwrite")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("must not overwrite input files", result.stderr)
        self.assertEqual(self.mesh.read_text(encoding="utf-8"), original_mesh)
