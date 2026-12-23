====================================================================

⚠️  AI-ASSISTED PROTOTYPE — PROVENANCE & VALIDATION NOTICE

====================================================================

Author: Gennady Markelov

This contribution (scripts and documentation) was generated with AI assistance and reviewed on selected internal test cases. It is provided as a prototype and should not be considered production-ready.
Please perform independent review, validation, and testing before use.
 
====================================================================

# msh_to_mdpa.py

`msh_to_mdpa.py` converts a Gmsh v4.x ASCII `.msh` mesh into a Kratos `.mdpa` file. A detailed description of the mesh format is given in the [Gmsh MSH file format documentation](https://gmsh.info/doc/texinfo/#MSH-file-format).

The CLI and Python `convert` entry point remain in `msh_to_mdpa.py`. The
`msh_parser.py`, `orientation.py`, `conversion_config.py`, and `mdpa_writer.py`
modules implement parsing, orientation, configuration, and output respectively;
keep these files and `__init__.py` together when copying the converter.

The script is intended for 2D (and 3D, not checked yet) meshes and saves the mesh structure in a Kratos mdpa format:

- Gmsh line elements become Kratos `Conditions`
- Gmsh surface and volume elements become Kratos `Elements`
- Gmsh physical groups become `SubModelPart` entries

## What the script does

The converter reads the Gmsh sections it needs from the mesh file:

- `MeshFormat` to verify that the file is Gmsh 4.x ASCII
- `PhysicalNames` to map tags to human-readable names
- `Entities` to determine which physical groups belong to each entity
- `Nodes` to extract node coordinates
- `Elements` to extract connectivity and split the mesh into conditions and elements'

In addition it
- re-orders nodes of a 2D element of it has a negative area,
- fixes corner-midside-corner order to corner-corner-midside for conditions,
- converts 9-node quads into 8-node quads by default, with an option to keep them,
- checks condition orientation and flips if it is requested by the user,
- makes the node order of line elements and conditions consistent per physical group and, if configured, aligns their average normal with a direction or point (see [Line orientation](#line-orientation)).


It then writes a Kratos `.mdpa` file containing:

- `Begin Properties 0`
- `Begin Nodes`
- one or more `Begin Elements ...` blocks
- one or more `Begin Conditions ...` blocks
- one `Begin SubModelPart ...` block for each physical group found in the mesh

## Input mesh requirements

- The mesh must be an ASCII `.msh` file
- The mesh must use Gmsh 4.x format
- The script is focused on 2D models
- Complete cubic T10 (Gmsh type 21) and quartic T15 (type 23) triangles are
  supported with `small_strain_diff_order`. Their Gmsh node ordering matches
  Kratos, including T15's three interior nodes. Clockwise triangles are
  reflected with all edge and interior nodes, and reversing L4/L5 conditions
  also reverses their interior edge nodes.

## Command line usage

```bash
python msh_to_mdpa.py [input_msh] [output_mdpa] [--soil-element-family ...] [--config-json ...] [--keep-quad9]
```

### Arguments

- `input_msh`: input `.msh` file, default `input.msh`
- `output_mdpa`: output `.mdpa` file, default `output.mdpa`
- `--soil-element-family`: chooses the Kratos element family for domain elements
  - `small_strain_diff_order` produces `SmallStrainUPwDiffOrderElement...`
  - `upw_small_strain` produces `UPwSmallStrainElement...`
- `--config-json`: optional JSON configuration file
- `--keep-quad9`: retain 2D 9-node quadrilaterals and their center nodes; without
  this option they are converted to 8-node quadrilaterals. Ensure any explicit
  element-name overrides in the JSON support 9-node connectivity. Names ending
  in a conflicting node count (such as `2D8N`) are rejected.
- `--check-condition-orientation` and `--fix-condition-orientation` are condition-orientation checking runs unconditionally and may print a summary even when the user did not request it. 
  - `--fail-on-orientation-issues` and `--max-orientation-report` are extra options for the orientation management.

After a successful conversion, the script prints the number of nodes, elements and conditions
written to the MDPA. The element total includes both domain elements and configured structural
line elements, which are also reported separately. Nodes removed during conversion are not counted.
It also prints the minimum and median area-equivalent sizes of 2D domain triangles and
quadrilaterals separately, excluding structural lines and conditions. Triangle size is the side
length of an equilateral triangle of the same area, `sqrt(4 * area / sqrt(3))`; quadrilateral size
is the side length of a square of the same area, `sqrt(area)`. Areas use corner coordinates projected
onto the XY plane, so curved midsides are not included. Values use the mesh coordinate units.
Unsupported domain element types, including 3D volumes, are reported separately and excluded.

## JSON configuration file

The JSON file controls how the script names Kratos elements, conditions, and node-only boundary submodel parts.

### Top-level keys

- `dimension`: expected model dimension, `2` or `3`
- `elements`: configuration for domain elements
- `conditions`: configuration for boundary conditions
- `boundaries_nodes_only`: physical groups that should be written as node-only submodel parts

## JSON schema overview

### `dimension`

Sets the expected model dimension.

```json
"dimension": 2
```

If present, the script verifies that the mesh domain elements match this dimension.

### `elements`

Controls Kratos element types for domain elements and configured 1D structural line elements.

Supported keys:

- `default`: default element name template or base name
- `by_physical_name`: override by physical group name. The value is either a
  name string or an object `{"name": ..., "orientation": {...}}`, see
  [Line orientation](#line-orientation).

`by_physical_tag` is no longer supported. During the transition period, including this
key in the config raises `ValueError`; use `by_physical_name` instead.

Example:

```json
"elements": {
  "default": "SmallStrainUPwDiffOrderElement",
  "by_physical_name": {
    "sheetpile_1_8": {
      "name": "LinearTimoshenkoCurvedBeamElement2D3N",
      "orientation": { "type": "reference_normal_direction", "value": [1, 0, 0] }
    },
    "sheetpile_9": "LinearTimoshenkoCurvedBeamElement2D3N"
  }
}
```

### `conditions`

Controls the Kratos condition name used for boundary line elements.

Supported keys:

- `default`: default condition name template or base name
- `by_physical_name`: override by physical group name; a name string or an
  object `{"name": ..., "orientation": {...}}`, see [Line orientation](#line-orientation)
- `line3_input_order`: optional orientation rule for 3-node line conditions
- `reverse_orientation_by_physical_name`: list of physical group names whose
  line conditions get their endpoints swapped and interior nodes reversed, applied after
  condition-orientation checking/fixing. Use this to force a specific node
  order for a boundary (e.g. to match an externally supplied reference
  `.mdpa`'s convention) even when the connectivity already matches its
  adjacent domain element edge. A group listed here must not also have an
  explicit `direction`/`point` orientation.

Example:

```json
"conditions": {
  "default": "LineCondition{dim}{nn}N",
  "by_physical_name": {
    "kraan_load_p1": "LineLoadDiffOrderCondition2D3N",
    "kraan_load_p2": "LineLoadDiffOrderCondition2D3N",
    "crest_loads": "LineLoadDiffOrderCondition2D3N",
    "water_pressure_boundary": "LineNormalLoadDiffOrderCondition2D3N"
  }
}
```

The template tokens are:

- `{dim}`: model dimension token, such as `2D` or `3D`
- `{nn}`: number of nodes in the connectivity

### Line orientation

Line elements (sheet piles, walls) and line conditions drawn by hand often have
mixed node orders, so their normals flip from segment to segment. The
converter fixes this per physical group, for every 1D line group.

The normal of a line `n0 -> n1` is `n = (-t_y, t_x)` with `t = x(n1) - x(n0)`
(left of the travel direction; inward for a counter-clockwise domain). A line
is flipped by swapping its first two node IDs; the midside node of a 3-node
line stays last.

The orientation is set inside a `by_physical_name` entry:

```json
"conditions": {
  "by_physical_name": {
    "water_pressure_boundary": {
      "name": "LineNormalLoadDiffOrderCondition2D3N",
      "orientation": { "type": "point", "value": [10, 5, 0] }
    },
    "crest_loads": "LineLoadDiffOrderCondition2D3N"
  }
}
```

Supported `orientation.type` values:

- `automatic` (default, also used when `orientation` is omitted, the entry is a
  plain string, or the group is not listed at all): each connected chain of the
  group is made head-to-tail consistent, keeping the orientation of its
  lowest-ID segment.
- `reference_normal_direction`: after making the chain consistent, the chain is flipped if its
  length-weighted average normal points against `value`.
- `normal_quide_point`: after making the chain consistent, the chain is flipped so that its
  average normal points towards the point `value` (seen from the chain's
  centroid).

`value` is a list of 2 or 3 numbers. Currently, the script considers only 2D case for  `reference_normal_direction` and `normal_quide_point`; therefore z coordinate is ignored and can be omitted in the definition. Notes:

- `reference_normal_direction` and `normal_quide_point` are 2D only; `automatic` also works in 3D.
- A group with several disconnected chains has each chain oriented separately.
- The conversion fails if the average normal vanishes (e.g. a closed loop) or the
  requested direction/point is perpendicular to it; use `automatic` there.
- A warning is printed when a group branches (a node shared by more than two
  segments).
- A line belonging to two groups with different explicit orientations is rejected.
- Orientation is applied after `--fix-condition-orientation` and
  `reverse_orientation_by_physical_name`.

**Migration**: sheet piles are no longer sorted by ascending y. To keep that
node order for a vertical sheet pile (bottom to top), use
`{"type": "reference_normal_direction", "value": [-1, 0]}`.

### `boundaries_nodes_only`

Marks physical groups that should contribute only nodes to the submodel part,
not conditions or elements. Curve groups suppress their line conditions.
Surface and volume groups collect all their element nodes, including high-order
edge and interior nodes, without suppressing the domain elements themselves.
Other physical groups on the same surface or volume retain their elements.

Supported keys:

- `physical_names`: list of physical names

Example:

```json
"boundaries_nodes_only": {
  "physical_names": [
    "ground_left_boundary",
    "ground_right_boundary",
    "Bottom",
    "Slag_1_boundary",
    "Slag_2_boundary",
    "Slag_3_boundary",
    "Slag_4_boundary",
    "Slag_5_boundary",
    "Slag_6_boundary"
  ]
}
```

## Behavior notes

- Physical group names referenced in the JSON must exist in the mesh and are case-sensitive.
- Kratos `Elements` represent domain or structural behavior and use an element
  type. Gmsh surface and volume elements are written as Kratos `Elements`.
- Kratos `Conditions` represent boundary interactions, such as loads or
  constraints. Gmsh line elements are written as `Conditions` by default.
- To represent a line group as a structural member, map its name in
  `elements.by_physical_name`; the converter writes those lines as `Elements`
  instead of their default `Conditions`.
- If the same geometric line needs both roles, assign it two distinct named
  physical groups and map one under `elements` and the other under
  `conditions`. Each group's `SubModelPart` then lists its corresponding entity
  type. Avoid mapping the same physical group name in both sections: although
  both entity types are emitted, that group's `SubModelPart` lists only the
  `Element`.
- `by_physical_tag` is no longer supported. During the transition period, either key raises `ValueError`; use the corresponding `by_physical_name` mapping instead.
- The script can reorder 2D element connectivity to keep counter-clockwise orientation
- Second-order line conditions can be interpreted in `CCM` or `CMC` order depending on configuration

**Migration**: Line groups whose names contain sheetpile are no longer promoted to Elements automatically. To emit one as an Element, list it explicitly in elements.by_physical_name (see the example above). Otherwise, it is written as a Condition without a warning.

## Example files

### Green levee: T10 and T15

`green_levee.geo` reproduces the domain outline and submodel-part roles of
`Green-Levee-with-C-Phi-Reduction/kratos_slope_c-phi/plxMesh.mdpa`:

- The outline is `(0,0), (20,0), (20,10), (10,10), (4,4), (0,4)` in metres.
- `Main` and `Material_1` contain all nodes and domain elements.
- `All_Nodes` contains every domain node, but no elements or conditions.
- `Base_Nodes` contains the bottom edge (`y = 0`).
- `Side_Nodes` contains the vertical edges (`x = 0` and `x = 20`).
- No conditions are emitted, matching the original model.

Run these commands from this folder:

```powershell
gmsh -2 green_levee.geo -setnumber order 3 -o green_levee_T10.msh
python msh_to_mdpa.py green_levee_T10.msh green_levee_T10.mdpa --config-json green_levee_msh_to_mdpa.json

gmsh -2 green_levee.geo -setnumber order 4 -o green_levee_T15.msh
python msh_to_mdpa.py green_levee_T15.msh green_levee_T15.mdpa --config-json green_levee_msh_to_mdpa.json
```

Order 3 produces `SmallStrainUPwDiffOrderElement2D10N`; order 4 produces
`SmallStrainUPwDiffOrderElement2D15N`. Use a Kratos build registering these
elements. Order 2 is also available for a T6 different-order comparison.
The original model uses equal-order `UPwSmallStrainElement2D6N`, so T6
different-order is not the identical baseline formulation.

The default corner-node spacing is `0.9` m, comparable to the source mesh.
Override it with `-setnumber mesh_size 0.6`, for example. Both orders use the
same underlying linear triangulation for a fixed mesh size and Gmsh version,
but neither reproduces the original node IDs or exact triangulation.
The complete 15-node triangle is required, not the incomplete 12-node triangle.

For each trial, copy the generated MDPA into a separate copy of the stage model
and set `solver_settings.model_import_settings.input_filename` to its basename
(without `.mdpa`) in the stages that import a mesh. Alternatively, name it
`plxMesh.mdpa` in the trial directory. Leave the existing model untouched.
The material JSON may retain `properties_id: 1`: the MDPA uses placeholder
properties 0, and material import reassigns the `Material_1` elements.
Mesh generation and import checks do not establish C-phi convergence or
stability-factor accuracy; validate the stages and mesh convergence separately.

### Other examples

For the default run in this folder, the script expects:

- `eemdijk.msh` as input
- `eemdijk.mdpa` as output
- `eemdijk_msh_to_mdpa_input.json` as the config file

## Output summary

The generated `.mdpa` file contains:

- nodes written with coordinates
- domain elements grouped by Kratos element name
- boundary conditions grouped by Kratos condition name
- submodel parts created from the Gmsh physical groups
