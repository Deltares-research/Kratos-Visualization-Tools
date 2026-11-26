# Master-slave constraints

Create master/slave SubModelParts and add constraint processes to project files:

```text
python insert_master_slave.py master_slave_constraints_input.json
```

The script uses the shared MDPA parser and mesh model in
`src/kratos_visualization_tools`, without needing the FEA-Tools repository or
the visualization dependencies.

The JSON specifies `mesh_file`, `project_files`, `search_radius`, and either
`master_model_parts`/`slave_model_parts` or a `constraint_groups` list. Each
group may specify `stages` for multi-stage project files. Paths are relative to
the JSON file. For example:

```json
{
  "mesh_file": "mesh.mdpa",
  "project_files": ["project.json"],
  "constraint_groups": [
    {
      "master_model_parts": ["Left"],
      "slave_model_parts": ["Right"],
      "stages": ["Initial"]
    }
  ],
  "search_radius": 0.05,
  "overwrite": false,
  "output_prefix": "out_"
}
```

`search_radius` must be finite and non-negative, and uses mesh coordinate
units. Shared node IDs are excluded; only distinct nodes within the radius are
considered. Choose the radius carefully and inspect the resulting SubModelParts.

By default, output filenames use a non-empty `output_prefix` (default `out_`).
The command refuses to overwrite existing prefixed output files; use a different
prefix or remove the old outputs first. Set the JSON boolean `overwrite` to
`true` or pass `--overwrite` to replace the input files.

The runner updates only MDPA modelers referencing the input mesh; references to
unrelated meshes are left unchanged. Relative modeler paths are resolved
against the project file's directory. If a project has MDPA modelers but none
references the input or output mesh, the command stops before writing. Projects
without MDPA modelers are not checked for mesh references. Configuration and
all project files are read and processed before output files are written;
an I/O failure during writing can still leave partial outputs.

The shared MDPA reader does not support nested SubModelParts, and rejects
nonempty unsupported MDPA data blocks instead of discarding them.

The optional `--module-dir` selects custom inserter, reader and writer modules;
it is not needed for standalone use.

Run the included tests from the project root with:

```text
python -m unittest discover -s MasterSlave
```
