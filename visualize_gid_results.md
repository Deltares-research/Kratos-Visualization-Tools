# `visualize_gid_results.py`

Standalone viewer and extractor for Kratos simulation results stored in GiD format.
The script reads a GiD `.post.msh` mesh together with a matching `.post.res` result
file and can:

- list available result names, locations and steps;
- display scalar, vector or matrix results on the mesh;
- compare two solutions with different meshes;
- show a vertical profile through the mesh;
- save a static plot or open an interactive viewer;
- export values sampled along an arbitrary line to CSV.

The default script needs `numpy`, `scipy` and `matplotlib`; it does not run a Kratos
simulation. The optional desktop interface additionally requires `PySide6`.

After installation, `kratos-visualize-gid` accepts the same arguments as
`python visualize_gid_results.py`. The implementation lives in
`kratos_visualization_tools.gid`; the root module retains its existing import API.

## Optional desktop interface

Install the optional GUI dependencies from the repository root:

```powershell
python -m pip install -e ".[gui]"

# Open one solution with visible desktop controls
python visualize_gid_results.py path\to\case --gui

# Open the workflow chooser and select an input through file dialogs
python visualize_gid_results.py --gui

# Browse the solutions in a folder
python visualize_gid_results.py --folder path\to\results --gui

# Compare two solutions with visible desktop controls
python visualize_gid_results.py path\to\first --compare path\to\second --gui

# Reopen saved comparison settings in the desktop interface
python visualize_gid_results.py --settings comparison_PRESSURE_settings.json --gui
```

After installation, `kratos-visualize-gid` also accepts `--gui`.
The PySide6 window embeds the Matplotlib plot with a navigation toolbar and a
control sidebar. Result, step, location, and component selectors replace
keyboard-only browsing. Display controls expose mesh, gradients, isolines,
labels, profiles, and displacement deformation. Image/settings and CSV exports
are available through visible controls, and coordinate inspection displays a
desktop report. **Previous step** and **Next step** browse time steps.

In the single/folder desktop viewer, enable **Show walls** to overlay all GiD
`Linear` mesh blocks as bold black lines above the field. This uses the original
wall geometry, including midside nodes, even when walls have no values for the
selected result. It does not open a profile panel or enable mesh lines, and it
remains independent of the selected field and deformation display. The checkbox
is disabled when the current mesh has no line elements. Its state is saved and
restored through **Settings…** and included in saved images. Older settings
without this option leave walls hidden.

In the single-solution desktop viewer, enable **Mesh** and use **Mesh display**
to choose the usual result field with mesh lines, or color surface elements by
element size, aspect ratio, skewness, scaled Jacobian, warpage, minimum/maximum
angle, element quality, orthogonality, smoothness, or alignment. The colorbar reports the median of the finite
values in the active-filtered mesh (or section), independent of zoom. Clear
**Quality mesh lines** to hide element outlines on quality plots; this does not
affect mesh lines on the result field. Size is the square root of the element
area, in model length units. The measures follow the mesh-quality analyzer's
definitions; aspect ratio uses the longest and shortest distances between corners, including
quad diagonals. Quadratic triangles and 8-node quads use their corners for the
calculation; 9-node quads use eight triangles around the center, as in the
analyzer. For 9-node quads, warpage is normalized midside edge curvature.
Missing nodes and unsupported topologies are reported as errors.
Degenerate elements with undefined values are omitted for those measures.
Line elements are not included. In a tetrahedral section, each polygon shows
the quality of its original 3D tetrahedron; size is the cube root of its
volume. The analyzer's angle, warpage, orthogonality and smoothness formulas
use the tetrahedron's ordered nodes and are not standard tetrahedral measures.
In quality mode the plot shows the original mesh geometry; result-field overlays
are hidden. Profiles and coordinate inspection still refer to the selected
simulation result. Mesh quality selection is session-only and is not available
in comparison mode.

In the single/folder viewer, enter **Plot title** and click **Apply title** (or
press Enter) to replace the entire heading above the picture with your text.
The custom title stays unchanged when switching fields, steps or folder stages,
including during playback and mesh-quality display. Clear the entry and apply
to restore the automatic result/step or mesh-quality title. Titles are treated
as literal text, included in saved images, and preserved by **Save settings…**.
They do not change result names or source files.

Open **Settings…** in the single/folder viewer for **Save settings…**,
**Load settings…** and **Close**. Loading applies the saved visualization to
the current case without reopening it or switching mesh/result files. It restores
the selected field/step, calculated fields, title, colors, isoline count,
profile/deformation options and view limits. Incompatible fields, steps or
settings are reported; a failed load leaves the current picture unchanged.
Comparison settings cannot be loaded into this single-view popup. The current
section is retained; a saved active-submodelpart filter must already be active
in the current case. Successful loading stops playback.

Settings Save/Load dialogs start in `~/KratosVisualizationTools/settings`
(`C:\Users\<user>\KratosVisualizationTools\settings` on Windows), created as
needed beside the formula library. Both dialogs remember the last successfully
used settings folder across sessions, separately from the formula folder.
If that folder is no longer available, they return to the home settings library.
Existing settings files are not moved.

**Save settings…** also records the main picture's current X/Y axis limits,
including toolbar zoom, pan and **Customize** edits. Reuse those settings with
another case to get exactly the same coordinate window:

```powershell
python visualize_gid_results.py "C:\path\to\other_case.post.msh" --gui --settings "C:\path\to\view_settings.json"
```

Alternatively, open another case and use **Settings… → Load settings…**.
Omit the case path to choose a new case in the start window, or use `--folder`
to browse a different results folder. The explicit new case is used; single-view
settings do not bind the view to the original results file. The selected field
and requested step must also exist in the new case. Zoom is retained when
switching folder stages with the same displayed axes. Section-axis changes
reset the view. Old settings without `xlim`/`ylim` retain automatic bounds;
remove those entries to restore automatic bounds in a saved file.
Use the same window size and profile-panel visibility for matching picture sizes.

The window title keeps only the filename. **Model summary** opens a selectable,
read-only report with full mesh/result paths, node and element counts, available
result fields, locations, and the time-step count/range. Counts describe the
loaded mesh, not just the visible or active-filtered region; line elements are
listed separately and included in the total. For tetrahedral models, original
mesh counts and displayed-section counts are distinguished. The report follows
folder solution changes; comparison mode includes both solutions.
In folder mode, reaching a stage boundary moves to the previous stage's last
step or the next stage's first step. Navigation wraps between the folder's
first and last stages. With a single solution, it cycles through that file's
steps. The **Solution** dropdown still allows switching stages directly.
Playback also supports browsing time steps across folder solutions.
During playback, the field color scale is shared across all playback frames,
including folder stages and calculated fields. Starting playback scans those
frames to determine the range, which can take time for large results. Pausing
or changing the selected field, component, gradient or section restores the
automatic per-step scale. Playback reports an error if the selected result is
unavailable in a stage rather than mixing different fields on one scale.

#### Calculated fields

In the single-solution, folder, or comparison desktop viewer, click **New field…** to open
the **Calculated field** popup. Enter a unique **Display name** and a formula.
The display name is the plot/result label, not a formula variable: spaces and
punctuation are allowed, for example
`Combined indicator max(H/median H, C/median C)`. Names must be non-empty,
single-line text and cannot conflict with original fields, `X`, `Y`, or function
names. Intermediate formula variables still require valid identifiers.
Original GiD results files are never modified.
Use the input/component selectors and **Insert input**, or type directly.
The editor accepts one expression or several assignments on separate lines.
**Apply** evaluates them in order and selects the last line's value as the new
scalar result, displayed under **Display name**. Intermediate variables remain
local to that formula.
To edit a definition, select its name in the popup.
Reopening the popup restores the last field name and formula, including failed
or unapplied formulas, for correction. Changing to a new name retains the
formula so it can be adapted as a copy. Drafts last only for the current viewer
session; **Save settings…** persists successfully applied definitions.
Use **Save formula...** to save the current name and formula to a JSON file,
and **Load formula...** to restore them into the editor. Both dialogs initially
use `KratosVisualizationTools\formulas` under your home directory
(`%USERPROFILE%\KratosVisualizationTools\formulas` on Windows), creating it
when needed. You can choose any location; the last successfully saved or loaded
formula folder is remembered across viewer sessions, separately from the
mesh/results folder. If that folder no longer exists, the dialogs return to the
home formula folder. Existing JSON files are not moved automatically.
JSON files and saved settings retain the full display name; suggested JSON
filenames replace unsafe characters without changing the displayed text.
Loading does not
change the active result until **Apply** is clicked; this also lets you edit a
formula that refers to fields from another solution. The JSON format is:

```json
{"name": "DISPLACEMENT_MAGNITUDE", "formula": "mag(DISPLACEMENT)"}
```

Examples (use result names actually present in your GiD files):

```text
abs(WATER_PRESSURE)
STRESS.xx + STRESS.yy
STRESS.trace - WATER_PRESSURE
max(WATER_PRESSURE, 0)
min(abs(WATER_PRESSURE), 100)
sqrt(abs(WATER_PRESSURE))
grad(WATER_PRESSURE)
grad_x(STRESS.xx) + grad_y(STRESS.yy)
abs(DISPLACEMENT)
X + 2 * Y
```

For example, enter `IND` as **Display name** and use this multiline formula
(replace the input names with those in your files):

```text
HESS_S = (grad(grad_x(CAUCHY_STRESS_TENSOR.xx))
          + grad(grad_y(CAUCHY_STRESS_TENSOR.xx))
          + grad(grad_x(CAUCHY_STRESS_TENSOR.yy))
          + grad(grad_y(CAUCHY_STRESS_TENSOR.yy))
          + grad(grad_x(CAUCHY_STRESS_TENSOR.xy))
          + grad(grad_y(CAUCHY_STRESS_TENSOR.xy)))
WALL_C = 1/(WALL_DISTANCE+0.25)
IND = max(HESS_S/median(HESS_S), WALL_C/median(WALL_C))
```

Assignments can use previously defined variables, not forward references.
Variable names are case-insensitive, must be unique, and cannot replace original
result fields, `X`, `Y`, or function names. The last line can also be a bare
expression. Parentheses allow a long expression to span several lines.
JSON formula files and saved settings preserve the complete multiline text.

Supported operations are `+`, `-`, `*`, `/`, unary signs and parentheses.
`abs` and `mag` return scalar absolute value or vector magnitude.
`sqrt` returns the square root of a scalar; negative inputs produce an error.
`min(a,b)` and `max(a,b)` operate pointwise, not over the whole mesh.
`median(expr)` computes one median over the common valid input nodes with finite
expression values and broadcasts it to all valid nodes. It is recomputed for
each step and mesh/stage, not over the playback timeline. No finite samples or
division by a zero median produces an error.
`grad` returns the gradient magnitude; `grad_x` and `grad_y` return its
components using the existing nodal-gradient calculation.
Vector components are `.x`, `.y`, `.z`, `.magnitude`; tensors support
`.xx`, `.yy`, `.xy`, `.yx`, `.zz`, `.yz`, `.zy`, `.xz`, `.zx`,
`.trace` and `.magnitude`. Component availability depends on the stored data.
Bare tensor fields require an explicit component/reduction; vector arithmetic
requires a component or magnitude. Result names are case-insensitive.
`X` and `Y` are the original, undeformed nodal x/y coordinates, also available
in the input selector. They can be used without a result field; coordinate-only
formulas are available at all original result steps. In 3D sections they still
refer to the original x/y coordinates, not necessarily the displayed axes.

Inputs are aligned by node ID and evaluated at the same time step.
Nodal input is preferred; Gauss-point fields are projected to nodes with the
existing projection before combining them. Only common input steps appear.

For six-node triangles (T6) with the standard three-point triangle Gauss rule,
projection recovers a linear field at the three corners and evaluates that
field at the three midside nodes (edge-endpoint averages). Contributions from
neighbouring elements are then averaged at shared node IDs, component by
component. This avoids replacing every T6 node with its element mean; recovered
corner values can lie outside the range of the Gauss-point samples. The rule
assumes the standard Kratos Gauss-point ordering, as for three-node triangles.
Other unsupported element/integration-point combinations retain the element-mean
fallback. This is linear field recovery, not reconstruction of a general
quadratic stress field from only three samples.

Triangles with the Kratos 4-, 6- and 12-point Gauss-Legendre rules (for example
the 6-point `tri6_element_gp` of 10-node triangles) are projected by fitting the
highest complete polynomial those points determine (up to the element order;
quadratic for six points) and evaluating it at every element node.
Missing nodal samples are excluded; division by zero, invalid formulas and
unusable gradients produce an error. Units are not checked or converted.
Formulas reference original GiD fields, coordinates and their own intermediate
variables, not other calculated fields.

Calculated fields support profiles, isolines, inspection, gradient display,
CSV profile exports and **Open in plotter**. Definitions persist across folder
stages and are saved by **Save settings…**; reopen with `--settings … --gui`.
A definition whose inputs are absent or have no common steps in a stage is
unavailable there (reported in the status bar/result tooltip); attempting to
switch stages while it is selected reports an error and retains the previous
stage. Choose an original result first to browse such a stage.
Profile bundles record the formula in their metadata.
In comparison mode the same formula is evaluated independently on each
solution's mesh, using that solution's fields, coordinates and statistics
(including its own median). The input list contains fields common to both
solutions. Each formula must have available input steps within each solution.
`latest` selects the latest available formula step independently for each
solution; explicit step choices are common to both. The existing difference
style compares the two evaluated fields as solution 2 minus solution 1.
Comparison settings save the definitions and can be reopened with `--settings`,
including for static `--save` exports. Single-solution calculated-field settings
require interactive rendering.

Both viewing modes use a compact 240-pixel control sidebar with labels above
their fields and vertical scrolling, leaving more space for the plot.
When browsing a folder, the Solution dropdown lists all matching solution
filenames and its label shows their count. Full paths are available as tooltips.
Opening a profile in the plotter leaves the complete solution list available.
**Apply profile** applies the profile x/path and shows the profile panel
automatically. The Profile/Profiles checkbox can hide it again.

For wall forces such as `AXIAL_FORCE`, `BENDING_MOMENT` and `SHEAR_FORCE`,
select the result and choose a **Profile wall** from the GiD `Linear` mesh
blocks. If a line mesh contains two disconnected walls, selecting that mesh
shows both curves together, with distinct colours and a legend. Each connected
wall is highlighted on the model in the same colour as its profile; walls are
numbered from left to right. Selecting a wall mesh opens the profile panel.
If your walls appear as separate entries (for example, `[line mesh 1]` and
`[line mesh 2]`), choose **All line meshes (all walls)** in **Profile wall** to
overlay them. This option includes every line mesh, with the mesh names and
indices shown in the legend; separate meshes are never merged into one curve.
**Profile values** defaults to **Wall element values**, read by exact wall
node/element IDs. To display a soil stress or strain field along both walls,
select **Soil field along walls** instead. This explicitly interpolates the
surface field at the connected wall-node coordinates, including midside
nodes; Gauss-point inputs are projected using soil elements only. Curves and
plotter metadata identify them as soil samples, not wall-element results.
Missing soil regions and points outside the soil mesh leave gaps. At a
discontinuous soil interface the containing interpolation triangle determines
the sampled side; the viewer does not infer a wall stress or average both sides.
For example, stage 12's `ENGINEERING_STRAIN_TENSOR` contains soil results but
its line-element result block is empty: use soil sampling for that field.
Values are read by exact wall node ID, not interpolated
through soil triangles, so coincident soil nodes do not replace wall values.
If all walls are vertical, profiles are plotted against y elevation; otherwise
all curves use distance along each connected wall, starting at its lower endpoint. Select a
signed vector component rather than magnitude when sign is important.
Zeros are retained; missing or inactive samples leave gaps.
Walls without any finite values for the selected field/step are skipped and
listed in the status bar. If no selected walls have results, the soil plot
remains visible, the profile panel reports that no wall results are available,
and profile export is disabled. Selecting another field or step restores any
wall curves for which results become available.
Surface colour plots and geometric profiles omit triangles with missing
nodal results rather than substituting mean values. Valid zero values are
still displayed; zero is not treated as missing data.
Two- and three-node lines are supported for both nodal and Gauss-point results.
Gauss-point projection uses only the selected wall elements, including midside
nodes. Three-node walls with three standard Gauss points use quadratic
extrapolation; with two standard Gauss points they use linear extrapolation
and a midpoint value (two samples cannot determine a quadratic field).
One-point/element-averaged output is constant across the element. Other
point counts retain the existing element-mean approximation. Shared wall
nodes average contributions from incident wall elements.
Each connected wall must be open and unbranched; branched or closed walls
report an error rather than inventing a traversal. Connectivity uses node IDs,
so coincident nodes belonging to separate walls remain separate.
Wall profiles support step navigation, **Profile CSV…** and **Open in plotter**,
including every displayed curve and wall-coordinate metadata in plotter bundles.
CSV exports with multiple walls include a `wall` column identifying each curve.
Gradient display is
disabled in wall mode. Choose **None (geometric profile)** to restore the normal
Profile x/path controls. Wall selection and the Profile values source are session-only (not saved by
**Save settings…**) and follows mesh name/occurrence across folder stages;
an unavailable wall reports an error and retains the previous solution.

Existing initial-view options, such as `--result`, `--component`, `--profile`,
`--profile-path`, and `--settings`, can be used with `--gui`.
The GUI is opt-in for single solutions, folder browsing, and two-solution
comparison. Run `python visualize_gid_results.py --gui` without an input to
open the workflow chooser: **View one solution**, **Compare two solutions**,
or **Browse a results folder**. The first two workflows let you select matching
GiD mesh/result files through file dialogs. `--comparison` is an alias for
`--compare`. The start window remembers the last selected directory across
application restarts and shares it between solution, comparison, and folder
pickers. Canceling a picker leaves it unchanged. If that directory no longer
exists, the picker starts in the current working directory instead.
Without `--gui`, the
existing keyboard-driven viewers remain the default. Listing, batch extraction,
and static exports remain available without PySide6. `--gui` cannot be combined
with `--list`, `--extract-json`, or static `--save` (unless `--interactive` is
also supplied); use the desktop Save image button for interactive exports.
Folder browsing cannot be combined with comparison.

The comparison sidebar provides:

- common result and location selectors, vector components and tensor reductions;
- **New field…** to define a formula evaluated separately on both solutions;
- `latest` (resolved independently for each solution), common numeric steps,
  a step slider, and Previous/Next step buttons;
- all five comparison styles, colormap, contour levels, isolines and labels;
- mesh, domain-edge, and profile toggles, with editable profile x/path;
- an editable shared color range with Apply range and Auto range buttons;
- **Inspect nearest** and **Inspect interpolated** buttons for typed `x,y`;
  clicking the plot uses the last selected inspection method;
- image and comparison-settings saves.

Interpolated inspection uses inverse-distance weighting (IDW). Both inspection
methods report **Outside computational domain** instead of a value when the
coordinate lies outside a solution's surface mesh. Reports identify each mesh
by its immediate parent folder and filename.

The comparison window uses the same field loading, interpolation, difference,
profile, and inspection calculations as the existing comparison viewer.
Isolines are enabled initially in comparison mode, including from the workflow
chooser; `--isolines` controls their initial visibility for single solutions.
Its Matplotlib toolbar supplies pan/zoom without triggering coordinate inspection.
Single-solution color ranges remain automatic outside playback; `--vmin` and
`--vmax` are accepted with `--gui` only in comparison mode.

Both desktop viewers provide a **Color scale** selector: `linear` (default) or
`symlog` (symmetric logarithmic). The latter supports negative values and zero.
Its **Linear threshold** sets the positive half-width of the linear region
around zero; leave it blank and click **Apply threshold** for an automatic
threshold of 1% of the largest absolute color-range limit. The range is shared
during playback and between comparison solutions.
The scale and threshold are saved in visualization settings. Isoline levels
remain evenly spaced in the original result units.

For command-line and static plots, use `--color-scale symlog` and optionally
`--color-linthresh 0.01`. Omitting the threshold uses the automatic value.

## Input files

The script accepts a base path, a mesh path or a result path. It recognizes these pairs:

| Input | Matching files |
|---|---|
| `case` | `case.post.msh` and `case.post.res` (preferred), or `case.msh` and `case.res` |
| `case.post.msh` | `case.post.msh` and `case.post.res` |
| `case.post.res` | `case.post.msh` and `case.post.res` |

Mesh blocks with `Triangle` and `Quadrilateral` elements are used for the surface plot.
Eight- and nine-node quadrilaterals and 10- and 15-node triangles use all their
nodes in a piecewise linear triangulation, including for profile sampling.
Kratos writes 10- and 15-node triangles (`...2D10N`, `...2D15N`) to GiD as
three- and six-node triangles and keeps the remaining nodes only in
`Coordinates`; the reader restores the full element from those unreferenced
nodes when they lie on the element's lattice positions (within 10% of the
lattice spacing, which tolerates GiD's rounded coordinates).
Mesh and deformed-mesh overlays show element boundaries rather than the
internal interpolation triangles; six-node triangles and eight- and nine-node
quadrilateral edges pass through midside nodes.
`Linear` mesh blocks are used to detect vertical profile lines and to locate line-based
Gauss-point results.

For a mesh of four-node tetrahedra, the viewer cuts an XY section at the minimum
z coordinate by default (the front face of the semi-Muskat column). In the
desktop viewer (`--gui`), choose the normal direction under **Section axis**,
enter a coordinate and click **Apply section**. The horizontal/vertical plot
axes are Y/Z for X sections, X/Z for Y sections, and X/Y for Z sections. Profile and
inspection coordinates use the displayed axes; vector arrows and deformation
use their corresponding components. Gradient CSV coordinates remain in the
original 3D system and gradient columns use the displayed axis names. In
calculated fields, `grad_x` and `grad_y` refer to the horizontal and vertical
plot directions, respectively.
For the 1 m deep column, use `0`, `0.5`, and `1` for the
front, middle, and back. Other positions inside the mesh are supported. Nodal
fields are linearly interpolated along tetrahedron edges. Gauss-point fields
are displayed approximately: each intersected element's Gauss-point values are
averaged, then averaged at shared section vertices. Only four-node tetrahedra
are supported for this section view; line meshes and `--active` filtering are
not supported on it. The comparison and keyboard viewers show the default front
section but do not offer the section controls.

## Usage

On Windows, drag a mesh or results file onto `visualize_gid_results.bat`, or
double-click the launcher and supply the file at its prompt. It also accepts
the same arguments as the Python script, including `--gui`.
See [Windows launchers](./README.md#windows-launchers) for details.

Run these commands from this directory, or provide paths relative to the current directory:

```powershell
# List result blocks and available steps
python visualize_gid_results.py path\to\case --list

# Open the interactive viewer for the latest water pressure result
python visualize_gid_results.py path\to\case --result WATER_PRESSURE --step latest

# Save a static plot instead of opening the viewer
python visualize_gid_results.py path\to\case `
    --result REACTION --component magnitude --step latest `
    --save figures\reaction.png

# Save a scalar field with solid isolines over the filled field
python visualize_gid_results.py path\to\case `
  --result WATER_PRESSURE --isolines --isoline-labels --contour-levels 20 `
  --save figures\water_pressure_isolines.png

# Include the vertical profile panel
python visualize_gid_results.py path\to\case `
  --result WATER_PRESSURE --profile `
  --save figures\water_pressure_with_profile.png
```

When `--save` is omitted, the interactive viewer is used. The viewer supports changing
results and steps, vector components, tensor reductions, color maps, mesh visibility,
zooming, panning, solid isolines and CSV export through its keyboard and mouse controls.
Use `--isolines` to enable isolines initially; press `l` in the interactive viewer to
toggle them. Isolines are drawn with explicit solid black lines over triangulated scalar
or reduced matrix fields. Use `--contour-levels` to change the number of levels; the
default is 12 and the minimum is 2. Use `--isoline-labels` to show compact inline values
on the isolines; press `L` interactively to toggle them. Press `c` to cycle the colormap, `s` to save the current
interactive figure as a PNG, and `S`/`Shift+S` to save the current visualization settings
as JSON. The `p` key remains available for the previous-result action. The script
disables Matplotlib's native `s` save-dialog and `l` logarithmic-Y shortcuts to avoid
conflicts. The keyboard and state menu panels can be dragged to other locations with
the mouse.

The profile panel is hidden by default so the field plot uses the available window area.
Use `--profile` to enable the vertical profile panel in either single-solution or
comparison mode. In comparison mode, the profile layout contains the two solution
profiles and a separate profile-difference subplot. The difference is calculated as
solution 2 minus solution 1 over their overlapping profile coordinates.

## Comparing two solutions

Pass the first solution as the positional argument and the second with `--compare`:

```powershell
python visualize_gid_results.py path\to\solution_1 `
  --compare path\to\solution_2 `
  --result WATER_PRESSURE

# Save a comparison image with an explicit common scale
python visualize_gid_results.py path\to\solution_1 `
  --compare path\to\solution_2 `
  --comparison-style background+isolines `
  --inspection-method idw `
  --colormap cividis `
  --vmin -10000 --vmax 50000 `
  --save figures\water_pressure_comparison.png
```

Each solution is loaded using its own mesh and result file. At startup and in the viewer
menu, the script reports:

- variables available in both solutions, which are the only variables offered for comparison;
- variables unique to the first solution, which are not shown;
- variables unique to the second solution, which are not shown.

The result selected by `--result` must be common to both solutions. If it is not, the
first common result is selected and reported. With `--step latest`, each solution uses
its own latest available step. If the selected result is stored at different locations,
each solution uses the location available for that solution.

### Overlay styles

Use `--comparison-style` to select the initial overlay:

| Style | First solution | Second solution |
|---|---|---|
| `background+isolines` | filled colors in the background | black isolines on top |
| `isolines+background` | black isolines | filled colors in the background |
| `both-filled` | translucent filled colors | translucent filled colors |
| `both-isolines` | solid blue isolines | dashed red isolines |
| `difference` | interpolated onto solution 2 mesh | `solution 2 - solution 1` |

Press `o` in the interactive viewer to cycle through these styles. All styles use one
shared color scale calculated from finite values in both solutions. Difference mode instead
interpolates solution 1 onto solution 2's mesh using inverse-distance weighting and plots
`solution 2 - solution 1` on solution 2's mesh. Its automatic scale is centered on zero,
so red and blue show opposite-signed differences. Set `--vmin` and `--vmax` to define the
scale explicitly. Interpolation uses a spatial index but does not distinguish coincident
interface sides, and it can extrapolate outside the source mesh. In interactive mode, press `[` or `]` to narrow or
widen the shared range and `a` to restore automatic scaling. Press `m` to show or hide
both meshes; solution 1 uses solid blue lines and solution 2 uses dashed red lines.
Press `v` to enter explicit shared limits as `vmin,vmax`; the values must be finite and
`vmin < vmax`. The limits are applied immediately to the comparison plot.
The outer domain boundaries are shown in grey by default: solution 1 is solid grey and
solution 2 is dashed grey. Press `b` to toggle these boundaries independently of the
full mesh. For saved comparison plots, use `--no-domain-edge` to hide them.
In `both-isolines` mode, the legend identifies each solution by its mesh filename
and immediate parent folder; its line styles match the domain boundaries.
Use `--colormap` to select a comparison color map. The available maps are `viridis`,
`plasma`, `inferno`, `magma`, `cividis`, `YlGnBu`, `YlOrRd`, `coolwarm`, `RdBu_r`,
`seismic`, `Spectral` and `turbo`. Difference mode defaults to `RdBu_r`; other filled
comparison modes default to `viridis`. Press `c` interactively to cycle through them.
Press `s` to save the current comparison figure as a PNG, and `S`/`Shift+S` to save
the comparison settings as JSON; `p` remains the previous-result action.
Left-click the plotting area
to open a comparison table. The table finds the nearest node independently on each mesh
and reports each variable's value, node ID, step and location for both solutions. A `-`
marks a variable that is unavailable in that solution. Press `i` to enter an `x,y`
coordinate instead of clicking; the same comparison table is opened for that coordinate.
By default, each solution reports the value at its nearest node. Use
`--inspection-method idw` to use inverse-distance weighting of up to eight nearby valid
nodes instead. Exact node coordinates still return the node's exact value. Press `w` in
the interactive viewer to switch between `nearest` and `idw`. Both methods
report coordinates outside each solution's surface mesh as outside the
computational domain, rather than extrapolating a value.

## Visualization options

| Option | Default | Meaning |
|---|---|---|
| `--result` | `WATER_PRESSURE` | Result block to display |
| `--step` | `latest` | Numeric step or the latest available step |
| `--location` | automatic | `OnNodes` or `OnGaussPoints` |
| `--component` | `magnitude` | Vector component: `x`, `y`, `z` or `magnitude` |
| `--tensor-component` | `trace` | Matrix reduction: `xx`, `xy`, `yx`, `yy`, `trace` or `magnitude` |
| `--profile-x` | `18.0` | X coordinate used by profile fallback detection |
| `--x-tol` | `0.35` | Tolerance used for vertical-line/profile detection |
| `--profile` | off | Show the vertical profile panel |
| `--active` | empty | SubModelPart to display exclusively |
| `--mdpa` | automatic | `.mdpa` file used with `--active` |
| `--save` | empty | Static image output path; enables non-interactive mode |
| `--interactive` | false | Force interactive mode even when `--save` is supplied |
| `--colormap` | automatic | Comparison color map; difference defaults to `RdBu_r` |
| `--no-domain-edge` | off | Hide grey comparison-domain boundaries |

For `--active`, the script reads node, element and condition IDs from the selected MDPA
SubModelPart. Supply `--mdpa` when the file cannot be found automatically next to the
requested case.

## Line extraction

Use `--extract-json` to sample one or more result files along a line and write a CSV:

```powershell
python visualize_gid_results.py `
    --extract-json extract_pressure.json `
    --csv-out output\pressure_profile.csv
```

The JSON must contain a non-empty `files` array and line coordinates. It may be either a
top-level configuration object or an object with an `extract` object:

```json
{
  "files": ["case_01", "case_02.post.msh"],
  "result": "WATER_PRESSURE",
  "step": "latest",
  "location": "auto",
  "component": "magnitude",
  "line": {
    "start": [18.0, -12.0],
    "end": [18.0, 4.0],
    "samples": 200
  },
  "output_csv": "pressure_profile.csv"
}
```

`line_points: [[x0, y0], [x1, y1]]` may be used instead of `line.start` and `line.end`.
The sample count can also be specified as the top-level `line_samples`. Relative file
paths and `output_csv` paths are resolved relative to the JSON file.

For `OnGaussPoints` data, element values are projected to nodes before line sampling.
Sampling uses inverse-distance weighting and preserves exact values when a sample lands
on a node.

The generated CSV contains these columns:

| Column | Meaning |
|---|---|
| `file_base` | Input entry from `files` |
| `result`, `step`, `location`, `component` | Selection used for that file |
| `sample_index` | Zero-based sample number |
| `t`, `s` | Normalized position and distance along the line |
| `x`, `y` | Sample coordinates |
| `value` | Interpolated result value |
| `gradient` | Finite-difference derivative with respect to `s` |

### Plotting the extracted CSV

#### Send the current GUI profile to the plotter

In the single-solution desktop viewer, enable **Profile**, select the result,
component/reduction and step, and click **Open in plotter**. Choose a parent
folder for the generated bundle. The displayed profile values are exported
without reloading or re-extracting the GiD data.

In comparison mode, **Open in plotter** opens both solution profiles in one
figure. **Plot + diff** additionally opens a difference figure using
solution 2 minus solution 1 over their overlapping profile coordinates. Choose
a usable profile x/path first; missing profiles or no overlap produce an error
instead of an empty successful export.

Each action creates a new, uniquely named folder:

```text
profile_YYYYMMDD_HHMMSS_unique\
    profile.csv
    plot_config.json
```

The generated configuration contains relative CSV/output paths, series filters,
labels, and axes. Its `metadata` records source mesh/results paths, actual steps
and locations for each solution, result, component, tensor reduction, gradient
mode, and profile coordinates. Source paths are informational: the exported
data is sufficient to reopen the plot without the original GiD files.

Move or share the whole folder, edit the configuration to customize styling,
and reopen it with:

```powershell
python plot_saved_results.py "path\to\bundle\plot_config.json" --show
# Or save figures into the bundle's plots folder:
python plot_saved_results.py "path\to\bundle\plot_config.json"
```

The plotter runs in a separate Python process so its Matplotlib backend does
not change the GiD Qt viewer. Launch errors are shown in the GiD window; the
saved bundle remains available for reopening.
If a plotter window is already open, **Open in plotter** sends the new profiles
to it instead of opening another window. Profiles with matching axis labels
are added to the existing graph; different quantities and differences appear
as separate graphs in that window. The plotter's **Add profile…** button also
imports previously saved CSVs into a selected single-axis graph.

#### Command-line extraction and plotting

Add `--plot-config` to plot the CSV with `plot_saved_results.py` right after it is
written; add `--plot-show` to open its viewer window instead of saving the figures:

```powershell
python visualize_gid_results.py `
    --extract-json extract_pressure.json `
    --plot-config plot_pressure.json --plot-show
```

Use the CSV `filter` option to draw one line per solution:

```json
{
  "figures": [
    {
      "name": "pressure_profile.svg",
      "type": "single",
      "xlabel": "Water pressure",
      "ylabel": "y [m]",
      "series": [
        {"source": "csv", "file": "pressure_profile.csv", "x_column": "value",
         "y_column": "y", "filter": {"file_base": "case_01"}, "label": "case_01"},
        {"source": "csv", "file": "pressure_profile.csv", "x_column": "value",
         "y_column": "y", "filter": {"file_base": "case_02.post.msh"}, "label": "case_02"}
      ]
    }
  ]
}
```

## Tests

The parser and extraction helpers are covered without requiring a Kratos simulation:

```powershell
python -m pytest test_visualize_gid_results.py -q
```