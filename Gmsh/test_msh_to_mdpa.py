#!/usr/bin/env python3
"""
====================================================================

⚠️  AI-ASSISTED PROTOTYPE — PROVENANCE & VALIDATION NOTICE

====================================================================

Author: Gennady Markelov

This contribution (scripts and documentation) was generated with AI assistance and reviewed on selected internal test cases. It is provided as a prototype and should not be considered production-ready.
Please perform independent review, validation, and testing before use.

====================================================================

tests for the msh_to_mdpa conversion function.
"""

import json
import math
import re
import subprocess
import sys
from pathlib import Path

import pytest

from Gmsh.msh_to_mdpa import (
    ElemRecord,
    _apply_line_orientations,
    _check_and_optionally_fix_condition_orientation,
    _config_section,
    _configured_line_tags,
    _detach_line_elements_from_domain,
    _element_oriented_edges,
    _get_expected_model_dimension,
    _get_node_only_boundary_tags,
    _load_conversion_config,
    _map_quad_conn_to_ccw,
    _normalize_condition_line3_order,
    _orient_elements_for_output,
    _parse_elements,
    _parse_entities,
    _parse_nodes,
    _parse_mesh_format,
    _pick_name_override,
    _print_element_sizes,
    _promote_line_conditions_to_elements,
    _reduce_line_elements_to_declared_node_count,
    _reverse_configured_condition_orientations,
    _render_name,
    _safe_name,
    _validate_config_physical_name_references,
    _write_mdpa,
    convert,
    main,
)

# Minimal Gmsh 4.1 ASCII fixture used by several conversion tests:
# - PhysicalNames declares two line groups and one surface group.
# - Entities maps the geometric entities to those physical-group tags.
# - Nodes contains the four coordinates used by the elements below.
# - Elements contains a configurable boundary line, a nodes-only line, and
#   one triangular domain element. `boundary_conn` changes only the first line.
MESH_TEMPLATE = """$MeshFormat
4.1 0 8
$EndMeshFormat
$PhysicalNames
3
1 1 "boundary"
1 2 "nodes_only"
2 3 "domain"
$EndPhysicalNames
$Entities
0 2 1 0
1 0 0 0 1 0 0 1 1 2 1 2
2 0 0 0 0 1 0 1 2 2 3 1 3
1 0 0 0 1 1 0 1 3 1 2
$EndEntities
$Nodes
1 4 1 4
2 1 0 4
1 2 3 4
0 0 0 1 0 0 1 1 0 0 1 0
$EndNodes
$Elements
3 3 1 3
1 1 1 1
1 {boundary_conn}
1 2 1 1
2 2 3
2 1 3 1
3 1 2 3 4
$EndElements
"""


def write_mesh(tmp_path: Path, boundary_conn: str = "2 1") -> Path:
    mesh_path = tmp_path / "input.msh"
    mesh_path.write_text(
        MESH_TEMPLATE.format(boundary_conn=boundary_conn), encoding="utf-8"
    )
    return mesh_path


def write_overlap_mesh(tmp_path: Path, name: str = "overlap.msh") -> Path:
    """Write a mesh with a sheetpile line overlapping a wall_load boundary."""
    mesh_path = tmp_path / name
    mesh_path.write_text(
        MESH_TEMPLATE.replace(
            '3\n1 1 "boundary"\n1 2 "nodes_only"\n2 3 "domain"',
            '4\n1 1 "wall_load"\n1 2 "nodes_only"\n2 3 "domain"\n1 4 "sheetpile"',
        )
        .replace(
            "1 0 0 0 1 0 0 1 1 2 1 2",
            "1 0 0 0 1 0 0 2 1 4 1 2",
        )
        .format(boundary_conn="2 1"),
        encoding="utf-8",
    )
    return mesh_path


def test_convert_writes_domain_condition_and_submodel_parts(tmp_path):
    # Smoke-test the main conversion path and its three output group types.
    output_path = tmp_path / "output.mdpa"

    convert(write_mesh(tmp_path), output_path)

    output = output_path.read_text(encoding="utf-8")
    assert "Begin Nodes" in output
    assert "Begin Elements SmallStrainUPwDiffOrderElement2D4N" in output
    assert "  3 0 1 2 3 4" in output
    assert "Begin Conditions LineCondition2D2N" in output
    assert "  1 0 2 1" in output
    assert "Begin SubModelPart boundary" in output
    assert "Begin SubModelPart domain" in output


def test_fix_condition_orientation_flips_reversed_edge(tmp_path, capsys):
    output_path = tmp_path / "output.mdpa"

    convert(
        write_mesh(tmp_path, boundary_conn="2 1"),
        output_path,
        fix_condition_orientation=True,
    )

    output = output_path.read_text(encoding="utf-8")
    assert "  1 0 1 2" in output


def test_fail_on_orientation_issues_rejects_unconnected_condition(tmp_path):
    output_path = tmp_path / "output.mdpa"
    mesh_path = write_mesh(tmp_path, boundary_conn="1 3")

    with pytest.raises(ValueError, match="Condition orientation issues found"):
        convert(
            mesh_path,
            output_path,
            fail_on_orientation_issues=True,
        )


def test_config_controls_names_and_node_only_boundary(tmp_path):
    output_path = tmp_path / "output.mdpa"
    config_path = tmp_path / "config.json"
    config_path.write_text(
        json.dumps(
            {
                "dimension": 2,
                "elements": {"default": "CustomElement"},
                "conditions": {"default": "CustomCondition"},
                "boundaries_nodes_only": {"physical_names": ["nodes_only"]},
            }
        ),
        encoding="utf-8",
    )

    convert(write_mesh(tmp_path), output_path, config_path=config_path)

    output = output_path.read_text(encoding="utf-8")
    assert "Begin Elements CustomElement2D4N" in output
    assert "Begin Conditions CustomCondition2D2N" in output
    nodes_only_part = output.split("Begin SubModelPart nodes_only", 1)[1].split(
        "End SubModelPart", 1
    )[0]
    assert "Begin SubModelPartConditions" not in nodes_only_part


def test_invalid_config_physical_name_reports_available_names(tmp_path):
    output_path = tmp_path / "output.mdpa"
    config_path = tmp_path / "config.json"
    config_path.write_text(
        json.dumps({"elements": {"by_physical_name": {"domian": "CustomElement"}}}),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="did you mean: 'domain'"):
        convert(write_mesh(tmp_path), output_path, config_path=config_path)


@pytest.mark.parametrize(
    ("section", "tag"),
    [("elements", "1"), ("elements", "3"), ("conditions", "1")],
)
def test_numeric_physical_tag_mappings_are_rejected(tmp_path, section, tag):
    config_path = tmp_path / "config.json"
    config_path.write_text(
        json.dumps({section: {"by_physical_tag": {tag: "CustomType"}}}),
        encoding="utf-8",
    )

    with pytest.raises(
        ValueError,
        match=re.escape(f"Config '{section}.by_physical_tag' is no longer supported"),
    ):
        convert(write_mesh(tmp_path), tmp_path / "output.mdpa", config_path=config_path)


def write_quad9_mesh(tmp_path, clockwise=False):
    mesh = write_mesh(tmp_path)
    mesh_text = mesh.read_text(encoding="utf-8")
    linear_node_block = "1 4 1 4\n" "2 1 0 4\n" "1 2 3 4\n" "0 0 0 1 0 0 1 1 0 0 1 0"
    quadratic_node_block = (
        "1 9 1 9\n"
        "2 1 0 9\n"
        "1 2 3 4 5 6 7 8 9\n"
        "0 0 0 1 0 0 1 1 0 0 1 0 "
        "0.5 0 0 1 0.5 0 0.5 1 0 0 0.5 0 "
        "0.5 0.5 0"
    )
    mesh_text = mesh_text.replace(linear_node_block, quadratic_node_block)
    linear_element_block = "2 1 3 1\n3 1 2 3 4"
    connectivity = "1 4 3 2 8 7 6 5 9" if clockwise else "1 2 3 4 5 6 7 8 9"
    quadratic_element_block = f"2 1 10 1\n3 {connectivity}"
    mesh_text = mesh_text.replace(
        linear_element_block,
        quadratic_element_block,
    )
    mesh.write_text(mesh_text, encoding="utf-8")
    return mesh


def test_quad9_is_reduced_to_quad8_and_center_node_is_pruned(tmp_path):
    mesh = write_quad9_mesh(tmp_path)
    output_path = tmp_path / "output.mdpa"

    convert(mesh, output_path)

    output = output_path.read_text(encoding="utf-8")
    assert "Begin Elements SmallStrainUPwDiffOrderElement2D8N" in output
    assert "  3 0 1 2 3 4 5 6 7 8" in output
    assert "  9 " not in output


@pytest.mark.parametrize(("keep_quad9", "expected_nodes"), [(False, 8), (True, 9)])
def test_conversion_summary_counts_written_nodes_and_elements(tmp_path, capsys, keep_quad9, expected_nodes):
    mesh = write_quad9_mesh(tmp_path)
    convert(mesh, tmp_path / "output.mdpa", keep_quad9=keep_quad9)

    summary = capsys.readouterr().out
    assert f"Nodes: {expected_nodes}" in summary
    assert "Elements: 1 (domain: 1, structural lines: 0)" in summary
    assert "Conditions: 2" in summary
    assert "Quadrilaterals area-equivalent size: minimum 1, median 1" in summary


def test_conversion_summary_includes_promoted_line_elements(tmp_path, capsys):
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps({
        "elements": {"by_physical_name": {"sheetpile": "LinearTimoshenkoCurvedBeamElement2D2N"}},
        "conditions": {"by_physical_name": {"wall_load": "LineCondition2D2N"}},
    }), encoding="utf-8")
    convert(write_overlap_mesh(tmp_path), tmp_path / "output.mdpa", config_path=config_path)

    summary = capsys.readouterr().out
    assert "Nodes: 4" in summary
    assert "Elements: 2 (domain: 1, structural lines: 1)" in summary
    assert "Conditions: 2" in summary


def test_triangle_size_summary_uses_corners_and_excludes_lines(capsys):
    nodes = {
        1: (0.0, 0.0, 0.0), 2: (1.0, 0.0, 0.0), 3: (0.0, 1.0, 0.0),
        4: (2.0, 0.0, 0.0), 5: (0.0, 2.0, 0.0),
        6: (0.5, 0.0, 0.0), 7: (0.5, 0.5, 0.0), 8: (0.0, 0.5, 0.0),
    }
    elements = [
        ElemRecord(1, 0, (1, 2, 3, 6, 7, 8), (), elem_type=9, entity_dim=2),
        ElemRecord(2, 0, (1, 5, 4), (), elem_type=2, entity_dim=2),
        ElemRecord(3, 0, (1, 6), (), elem_type=1, entity_dim=1),
    ]
    _print_element_sizes(nodes, elements)

    size = math.sqrt(2.0 / math.sqrt(3.0))
    summary = capsys.readouterr().out
    assert f"Triangles area-equivalent size: minimum {size:.6g}, median {1.5 * size:.6g}" in summary
    assert "Quadrilaterals" not in summary


def test_size_summary_reports_unsupported_domains(capsys):
    _print_element_sizes({}, [ElemRecord(1, 0, (), (), elem_type=4, entity_dim=3)])
    assert "Size statistics unavailable for 1 unsupported domain elements" in capsys.readouterr().out


def test_size_summary_reports_no_domain(capsys):
    _print_element_sizes({}, [])
    assert "Size statistics unavailable: no 2D domain elements" in capsys.readouterr().out


def test_standalone_cli_default_matches_package_conversion(tmp_path):
    mesh = write_quad9_mesh(tmp_path)
    package_output = tmp_path / "package.mdpa"
    standalone_output = tmp_path / "standalone.mdpa"
    convert(mesh, package_output)

    script = Path(__file__).with_name("msh_to_mdpa.py")
    result = subprocess.run(
        [sys.executable, "-I", "-S", "-B", str(script), str(mesh), str(standalone_output)],
        cwd=tmp_path, text=True, capture_output=True,
    )
    assert result.returncode == 0, result.stderr
    assert standalone_output.read_bytes() == package_output.read_bytes()


@pytest.mark.parametrize("clockwise", [False, True])
def test_cli_keep_quad9_preserves_center_and_orients_elements(tmp_path, clockwise):
    mesh = write_quad9_mesh(tmp_path, clockwise=clockwise)
    output_path = tmp_path / "kept.mdpa"
    script = Path(__file__).with_name("msh_to_mdpa.py")
    result = subprocess.run(
        [sys.executable, "-I", "-S", "-B", str(script), str(mesh), str(output_path),
         "--keep-quad9", "--fix-condition-orientation"],
        cwd=tmp_path, text=True, capture_output=True,
    )
    assert result.returncode == 0, result.stderr
    output = output_path.read_text(encoding="utf-8")
    assert "Begin Elements SmallStrainUPwDiffOrderElement2D9N" in output
    assert "  3 0 1 2 3 4 5 6 7 8 9\n" in output
    assert "  9 0.5 0.5 0.0\n" in output
    assert "  1 0 1 2\n" in output
    domain = output.split("Begin SubModelPart domain", 1)[1].split("End SubModelPart", 1)[0]
    assert re.search(r"^\s+9$", domain, re.MULTILINE)


def test_keep_quad9_rejects_an_explicit_eight_node_element_name(tmp_path):
    mesh = write_quad9_mesh(tmp_path)
    config = tmp_path / "config.json"
    config.write_text(json.dumps({
        "elements": {"default": "SmallStrainUPwDiffOrderElement2D8N"}
    }), encoding="utf-8")
    output = tmp_path / "output.mdpa"

    with pytest.raises(ValueError, match="has 9 nodes.*declares 8"):
        convert(mesh, output, config_path=config, keep_quad9=True)
    assert not output.exists()


def test_keep_quad9_does_not_change_other_elements(tmp_path):
    mesh = write_mesh(tmp_path)
    default_output = tmp_path / "default.mdpa"
    keep_output = tmp_path / "keep.mdpa"

    convert(mesh, default_output)
    convert(mesh, keep_output, keep_quad9=True)

    assert default_output.read_bytes() == keep_output.read_bytes()


@pytest.mark.parametrize(
    ("header", "message"),
    [
        ([], "Missing $MeshFormat"),
        (["4.1 0"], "Invalid $MeshFormat header"),
        (["4.1 1 8"], "Only ASCII"),
        (["3.0 0 8"], "Only Gmsh 4.x"),
    ],
)
def test_mesh_format_validation_rejects_unsupported_headers(header, message):
    with pytest.raises(ValueError, match=re.escape(message)):
        _parse_mesh_format(header)


def test_parametric_nodes_are_parsed_with_only_xyz_coordinates():
    nodes = _parse_nodes(
        [
            "1 2 1 2",
            "1 7 1 2",
            "10 11",
            "0 0 0 0.25 0.25 0.5 0.0 1.5",
        ]
    )

    assert nodes == {10: (0.0, 0.0, 0.0), 11: (0.25, 0.5, 0.0)}


def test_oriented_edges_support_triangle_and_quadratic_quad_connectivity():
    assert _element_oriented_edges((1, 2, 3)) == [(1, 2), (2, 3), (3, 1)]
    assert _element_oriented_edges((1, 2, 3, 4, 5, 6, 7, 8)) == [
        (1, 2),
        (2, 3),
        (3, 4),
        (4, 1),
    ]
    assert _element_oriented_edges((1, 2)) == []


def test_orientation_fixes_triangle6_connectivity():
    nodes = {
        1: (0.0, 0.0, 0.0),
        2: (1.0, 0.0, 0.0),
        3: (0.0, 1.0, 0.0),
        4: (0.5, 0.0, 0.0),
        5: (0.5, 0.5, 0.0),
        6: (0.0, 0.5, 0.0),
    }
    triangle = ElemRecord(1, 0, (1, 3, 2, 6, 5, 4), (), entity_dim=2)
    oriented = _orient_elements_for_output(nodes, [triangle])
    assert oriented[0].conn == (1, 2, 3, 4, 5, 6)


def test_orientation_fixes_linear_triangle_connectivity():
    nodes = {
        1: (0.0, 0.0, 0.0),
        2: (1.0, 0.0, 0.0),
        3: (0.0, 1.0, 0.0),
    }
    linear_triangle = ElemRecord(2, 0, (1, 3, 2), (), entity_dim=2)
    oriented = _orient_elements_for_output(nodes, [linear_triangle])
    assert oriented[0].conn == (1, 2, 3)


@pytest.mark.parametrize(
    "element_type, line_type, points, reflected",
    [
        (
            21, 26,
            [(0, 0), (1, 0), (0, 1), (1/3, 0), (2/3, 0),
             (2/3, 1/3), (1/3, 2/3), (0, 2/3), (0, 1/3), (1/3, 1/3)],
            (0, 2, 1, 8, 7, 6, 5, 4, 3, 9),
        ),
        (
            23, 27,
            [(0, 0), (1, 0), (0, 1), (0.25, 0), (0.5, 0), (0.75, 0),
             (0.75, 0.25), (0.5, 0.5), (0.25, 0.75), (0, 0.75), (0, 0.5),
             (0, 0.25), (0.25, 0.25), (0.5, 0.25), (0.25, 0.5)],
            (0, 2, 1, 11, 10, 9, 8, 7, 6, 5, 4, 3, 12, 14, 13),
        ),
    ],
)
@pytest.mark.parametrize("clockwise", [False, True])
def test_convert_complete_high_order_triangles(
    tmp_path, capsys, element_type, line_type, points, reflected, clockwise,
):
    node_count = len(points)
    node_ids = tuple(range(1, node_count + 1))
    triangle = tuple(node_ids[i] for i in reflected) if clockwise else node_ids
    bottom_nodes = tuple(i for i, (_x, y) in enumerate(points, 1) if y == 0)
    reversed_bottom = (2, 1, *reversed(bottom_nodes[2:]))
    side_nodes = (3, 1, *(i for i, (x, y) in enumerate(points, 1) if x == 0 and 0 < y < 1))
    coordinates = "\n".join(f"{x} {y} 0" for x, y in points)
    mesh_path = tmp_path / "high_order.msh"
    mesh_path.write_text(
        f"""$MeshFormat
4.1 0 8
$EndMeshFormat
$PhysicalNames
5
1 1 "load"
1 2 "side"
2 3 "Main"
2 4 "Material_1"
2 5 "All_Nodes"
$EndPhysicalNames
$Entities
0 2 1 0
1 0 0 0 1 0 0 1 1 2 1 2
2 0 0 0 0 1 0 1 2 2 3 1
1 0 0 0 1 1 0 3 3 4 5 2 1 2
$EndEntities
$Nodes
1 {node_count} 1 {node_count}
2 1 0 {node_count}
{' '.join(map(str, node_ids))}
{coordinates}
$EndNodes
$Elements
3 3 1 3
1 1 {line_type} 1
1 {' '.join(map(str, reversed_bottom))}
1 2 {line_type} 1
2 {' '.join(map(str, side_nodes))}
2 1 {element_type} 1
3 {' '.join(map(str, triangle))}
$EndElements
""",
        encoding="utf-8",
    )
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps({
        "conditions": {"default": "LineNormalFluidFluxDiffOrderCondition"},
        "boundaries_nodes_only": {"physical_names": ["side", "All_Nodes"]},
    }), encoding="utf-8")
    output_path = tmp_path / "output.mdpa"

    convert(mesh_path, output_path, config_path=config_path, fix_condition_orientation=True)

    output = output_path.read_text(encoding="utf-8")
    assert f"Begin Elements SmallStrainUPwDiffOrderElement2D{node_count}N" in output
    assert f"  3 0 {' '.join(map(str, node_ids))}" in output
    assert f"  1 0 {' '.join(map(str, bottom_nodes))}" in output
    assert f"Begin Conditions LineNormalFluidFluxDiffOrderCondition2D{len(bottom_nodes)}N" in output
    for name in ("Main", "Material_1"):
        block = output.split(f"Begin SubModelPart {name}\n")[1].split("End SubModelPart\n")[0]
        assert "Begin SubModelPartElements\n    3\n" in block
    for name, expected_nodes in (("All_Nodes", node_ids), ("side", side_nodes)):
        block = output.split(f"Begin SubModelPart {name}\n")[1].split("End SubModelPart\n")[0]
        assert "SubModelPartElements" not in block
        assert "SubModelPartConditions" not in block
        actual_nodes = block.split("Begin SubModelPartNodes\n")[1].split("End SubModelPartNodes")[0]
        assert set(map(int, actual_nodes.split())) == set(expected_nodes)
    summary = capsys.readouterr().out
    assert "Triangles area-equivalent size:" in summary
    assert "NO_ADJACENT (no matching element edge in either direction): 0" in summary


def test_orientation_fixes_quad8_connectivity():
    nodes = {
        1: (0.0, 0.0, 0.0),
        2: (1.0, 0.0, 0.0),
        3: (0.0, 1.0, 0.0),
        4: (0.5, 0.0, 0.0),
        5: (0.5, 0.5, 0.0),
        6: (0.0, 0.5, 0.0),
        7: (1.0, 1.0, 0.0),
    }
    quad = ElemRecord(
        3,
        0,
        (1, 3, 7, 2),
        (),
        entity_dim=2,
    )
    quad_nodes = dict(nodes)
    oriented = _orient_elements_for_output(quad_nodes, [quad])
    assert oriented[0].conn == (1, 2, 7, 3)


def test_orientation_keeps_unresolved_element_connectivity():
    nodes = {
        1: (0.0, 0.0, 0.0),
        2: (1.0, 0.0),
        3: (0.0, 1.0, 0.0),
    }
    linear_triangle = ElemRecord(2, 0, (1, 3, 2), (), entity_dim=2)
    malformed_nodes = dict(nodes)
    unresolved = _orient_elements_for_output(malformed_nodes, [linear_triangle])
    assert unresolved[0].conn == linear_triangle.conn


def test_map_quad_connectivity_to_counterclockwise_order():
    assert _map_quad_conn_to_ccw([1, 2, 3, 4, 5, 6, 7, 8]) == [
        1,
        4,
        3,
        2,
        8,
        7,
        6,
        5,
    ]

    assert _map_quad_conn_to_ccw([1, 2, 3, 4]) == [1, 4, 3, 2]

    # connectivity lengths other than 4 or 8 are passed through unchanged
    assert _map_quad_conn_to_ccw([1, 2, 3]) == [1, 2, 3]


def test_orientation_summary_reports_ok_flipped_unconnected_and_unresolved():
    element = ElemRecord(10, 0, (1, 2, 3), (), entity_dim=2)
    conditions = [
        ElemRecord(1, 0, (1, 2), (), entity_dim=1),
        ElemRecord(2, 0, (2, 1), (), entity_dim=1),
        ElemRecord(3, 0, (4, 5), (), entity_dim=1),
        ElemRecord(4, 0, (1,), (), entity_dim=1),
    ]

    updated, summary = _check_and_optionally_fix_condition_orientation(
        conditions, [element], apply_fix=True
    )

    assert summary == {
        "ok": [1],
        "flipped": [2],
        "no_adjacent": [3],
        "unresolved": [4],
    }
    assert updated[1].conn == (1, 2)


def test_3d_output_and_alternate_soil_element_family(tmp_path):
    output_path = tmp_path / "output.mdpa"
    nodes = {
        1: (0.0, 0.0, 0.0),
        2: (1.0, 0.0, 0.0),
        3: (0.0, 1.0, 0.0),
        4: (0.0, 0.0, 1.0),
    }
    elements = [ElemRecord(1, 0, (1, 2, 3, 4), (3,), entity_dim=3)]
    _write_mdpa(
        output_path,
        nodes,
        [],
        elements,
        {3: (3, "domain")},
        "upw_small_strain",
        {},
        3,
        {},
        set(),
    )

    output = output_path.read_text(encoding="utf-8")
    assert "Begin Elements UPwSmallStrainElement3D4N" in output


def test_name_rendering_and_safe_name_edge_cases():
    assert _render_name("LineCondition", "2D", 3) == "LineCondition2D3N"
    assert _render_name("LineCondition{dim}{nn}N", "3D", 6) == "LineCondition3D6N"
    assert _safe_name(" 9 wall/load ", 4) == "G_9_wall_load"
    assert _safe_name("___", 4) == "Group_4"


def test_configured_line_promotion_can_retain_overlapping_condition():
    condition = ElemRecord(7, 0, (1, 2), (10, 20), entity_dim=1)
    kept_conditions, elements = _promote_line_conditions_to_elements(
        [condition], [], {10}, {20}
    )

    assert kept_conditions == [condition]
    assert elements[0].entity_dim == 1
    assert elements[0].conn == condition.conn


def test_line_element_node_count_is_reduced_from_configured_name():
    line = ElemRecord(5, 0, (1, 2, 3), (10,), entity_dim=1)
    reduced = _reduce_line_elements_to_declared_node_count(
        [line],
        {10: (1, "anchor")},
        {"elements": {"by_physical_name": {"anchor": "Truss2D2N"}}},
    )

    assert reduced[0].conn == (1, 2)


def test_detached_line_duplicates_domain_nodes_and_creates_support_group():
    # Detached support lines must receive duplicate nodes instead of sharing domain nodes.
    nodes = {1: (0.0, 0.0, 0.0), 2: (1.0, 0.0, 0.0), 3: (0.0, 1.0, 0.0)}
    domain = ElemRecord(1, 0, (1, 2, 3), (30,), entity_dim=2)
    anchor = ElemRecord(2, 0, (1, 2), (10,), entity_dim=1)
    physical_names = {10: (1, "anchor"), 30: (2, "domain")}

    detached_nodes, detached_elements, support_groups = (
        _detach_line_elements_from_domain(
            nodes,
            [domain, anchor],
            physical_names,
            {"detached_lines": {"anchor": "anchor_support"}},
        )
    )

    assert detached_elements[1].conn == (4, 5)
    assert detached_nodes[4] == nodes[1]
    assert detached_nodes[5] == nodes[2]
    assert len(support_groups) == 1
    assert next(iter(support_groups.values())) == {4, 5}


def test_detached_line_preserves_node_shared_with_structural_line():
    nodes = {
        1: (0.0, 0.0, 0.0),
        2: (1.0, 0.0, 0.0),
        3: (0.0, 1.0, 0.0),
        5: (2.0, 0.0, 0.0),
    }
    domain = ElemRecord(1, 0, (1, 2, 3), (30,), entity_dim=2)
    anchor = ElemRecord(2, 0, (1, 2), (10,), entity_dim=1)
    sheetpile = ElemRecord(3, 0, (2, 5), (20,), entity_dim=1)
    physical_names = {
        10: (1, "anchor"),
        20: (1, "sheetpile"),
        30: (2, "domain"),
    }

    detached_nodes, detached_elements, support_groups = (
        _detach_line_elements_from_domain(
            nodes,
            [domain, anchor, sheetpile],
            physical_names,
            {"detached_lines": {"anchor": "anchor_support"}},
        )
    )

    assert detached_elements[1].conn == (6, 2)
    assert detached_nodes[6] == nodes[1]
    assert detached_elements[2].conn == sheetpile.conn
    assert next(iter(support_groups.values())) == {6}


def test_invalid_dimension_configuration_is_rejected():
    with pytest.raises(ValueError):
        _get_expected_model_dimension({"dimension": 4})


def test_node_only_boundary_tags_resolve_physical_names():
    physical_names = {10: (1, "boundary"), 11: (1, "other")}
    tags = _get_node_only_boundary_tags(
        {"boundaries_nodes_only": {"physical_names": ["boundary"]}},
        physical_names,
    )
    assert tags == {10}


def test_node_only_boundary_tags_match_physical_names_case_sensitively():
    physical_names = {10: (1, "Bottom_Boundary")}

    def tags_for(name):
        return _get_node_only_boundary_tags(
            {"boundaries_nodes_only": {"physical_names": [name]}}, physical_names
        )

    assert tags_for("Bottom_Boundary") == {10}
    assert tags_for("bottom_boundary") == set()


def test_invalid_configuration_section_shape_is_rejected():
    with pytest.raises(ValueError, match="must be an object"):
        _config_section({"elements": []}, "elements")


def test_write_mdpa_applies_condition_name_and_cmc_order(tmp_path):
    output_path = tmp_path / "output.mdpa"
    condition = ElemRecord(8, 0, (1, 3, 2), (10,), entity_dim=1)
    nodes = {
        1: (0.0, 0.0, 0.0),
        2: (1.0, 0.0, 0.0),
        3: (0.5, 0.0, 0.0),
    }
    physical_names = {10: (1, "load")}
    config = {
        "conditions": {
            "by_physical_name": {"load": "CustomCondition"},
            "line3_input_order": "cmc",
        }
    }
    normalized_conditions = _normalize_condition_line3_order([condition], config)
    assert normalized_conditions[0].conn == (1, 2, 3)

    _write_mdpa(
        output_path,
        nodes,
        normalized_conditions,
        [],
        physical_names,
        "small_strain_diff_order",
        config,
        2,
        {},
        set(),
    )

    output = output_path.read_text(encoding="utf-8")
    assert "Begin Conditions CustomCondition2D3N" in output
    assert "  8 0 1 2 3" in output


def test_reverse_configured_condition_orientations_by_physical_name():
    conditions = [
        ElemRecord(8, 0, (1, 2, 3), (10,), entity_dim=1),
        ElemRecord(9, 0, (4, 5), (11,), entity_dim=1),
    ]
    physical_names = {10: (1, "load"), 11: (1, "other")}
    config = {"conditions": {"reverse_orientation_by_physical_name": ["load"]}}

    reversed_conditions = _reverse_configured_condition_orientations(
        conditions,
        physical_names,
        config,
    )
    assert reversed_conditions[0].conn == (2, 1, 3)
    # conditions outside the configured physical names are left untouched
    assert reversed_conditions[1].conn == (4, 5)


def test_reverse_configured_condition_orientations_is_case_sensitive():
    conditions = [ElemRecord(8, 0, (1, 2), (10,), entity_dim=1)]
    physical_names = {10: (1, "Wall_Load")}

    exact = _reverse_configured_condition_orientations(
        conditions,
        physical_names,
        {"conditions": {"reverse_orientation_by_physical_name": ["Wall_Load"]}},
    )
    assert exact[0].conn == (2, 1)

    different_case = _reverse_configured_condition_orientations(
        conditions,
        physical_names,
        {"conditions": {"reverse_orientation_by_physical_name": ["wall_load"]}},
    )
    assert different_case[0].conn == (1, 2)


def test_line_element_promotion_is_configuration_based():
    physical_names = {10: (1, "SheetPile_wall"), 11: (1, "ordinary_wall")}
    config = {"elements": {"by_physical_name": {"SheetPile_wall": "LineBeam2D2N"}}}

    assert _configured_line_tags(
        {"elements": {"by_physical_name": {"wall": "X", "soil": "Y"}}},
        {10: (1, "wall"), 12: (2, "soil")}, "elements"
    ) == {10}
    assert _configured_line_tags({}, physical_names, "elements") == set()
    assert _configured_line_tags(config, physical_names, "elements") == {10}

    condition = ElemRecord(5, 0, (1, 2), (10,), entity_dim=1)
    kept_conditions, elements = _promote_line_conditions_to_elements(
        [condition], [], _configured_line_tags(config, physical_names, "elements"), set()
    )
    assert kept_conditions == []
    assert elements[0].conn == (1, 2)


def test_submodel_part_names_are_disambiguated_after_sanitization(tmp_path):
    output_path = tmp_path / "output.mdpa"
    conditions = [
        ElemRecord(1, 0, (1, 2), (10,), entity_dim=1),
        ElemRecord(2, 0, (2, 3), (11,), entity_dim=1),
    ]
    _write_mdpa(
        output_path,
        {1: (0.0, 0.0, 0.0), 2: (1.0, 0.0, 0.0), 3: (2.0, 0.0, 0.0)},
        conditions,
        [],
        {10: (1, "left-wall"), 11: (1, "left_wall")},
        "small_strain_diff_order",
        {},
        2,
        {},
        set(),
    )

    output = output_path.read_text(encoding="utf-8")
    assert "Begin SubModelPart left_wall" in output
    assert "Begin SubModelPart left_wall_11" in output


def test_true_3d_gmsh_mesh_converts_end_to_end(tmp_path):
    mesh_path = tmp_path / "tetra.msh"
    mesh_path.write_text(
        """$MeshFormat
4.1 0 8
$EndMeshFormat
$PhysicalNames
1
3 1 "volume"
$EndPhysicalNames
$Entities
0 0 0 1
1 0 0 0 1 1 1 1 1 0
$EndEntities
$Nodes
1 4 1 4
3 1 0 4
1 2 3 4
0 0 0 1 0 0 0 1 0 0 0 1
$EndNodes
$Elements
1 1 1 1
3 1 4 1
1 1 2 3 4
$EndElements
""",
        encoding="utf-8",
    )
    output_path = tmp_path / "tetra.mdpa"

    convert(mesh_path, output_path, config_path=None)

    output = output_path.read_text(encoding="utf-8")
    assert "Begin Nodes" in output
    assert "  1 0.0 0.0 0.0" in output
    assert "  2 1.0 0.0 0.0" in output
    assert "  3 0.0 1.0 0.0" in output
    assert "  4 0.0 0.0 1.0" in output
    assert "Begin Elements SmallStrainUPwDiffOrderElement3D4N" in output
    assert "  1 0 1 2 3 4" in output
    assert "Begin SubModelPart volume" in output
    volume_part = output.split("Begin SubModelPart volume", 1)[1].split(
        "\nEnd SubModelPart\n", 1
    )[0]
    assert "Begin SubModelPartElements" in volume_part
    assert "    1" in volume_part


def test_multiple_node_and_element_blocks_are_parsed():
    # Each block maps to a different entity and physical-tag association.
    nodes = _parse_nodes(
        [
            "2 4 1 4",
            "2 1 0 2",
            "1 2",
            "0 0 0 1 0 0",
            "2 2 0 2",
            "3 4",
            "0 1 0 1 1 0",
        ]
    )
    conditions, elements = _parse_elements(
        [
            "2 2 1 2",
            "1 1 1 1",
            "10 1 2",
            "2 1 2 1",
            "20 1 2 3 4",
        ],
        {(1, 1): (5,), (2, 1): (6,)},
    )

    assert set(nodes) == {1, 2, 3, 4}
    assert conditions[0].physical_ids == (5,)
    assert elements[0].physical_ids == (6,)


def test_entities_preserve_multiple_physical_tags():
    entities = _parse_entities(
        [
            "1 0 0 0",
            "1 0 0 0 2 10 11",
        ]
    )

    assert entities == {(0, 1): (10, 11)}


def test_mixed_domain_dimensions_are_rejected(tmp_path):
    mesh_path = tmp_path / "mixed.msh"
    mesh_path.write_text(
        """$MeshFormat
4.1 0 8
$EndMeshFormat
$Entities
0 0 1 1
1 0 0 0 1 1 0 0 0
2 0 0 0 1 1 1 0 0
$EndEntities
$Nodes
1 4 1 4
3 1 0 4
1 2 3 4
0 0 0 1 0 0 0 1 0 0 0 1
$EndNodes
$Elements
2 2 1 2
2 1 2 1
1 1 2 3
3 1 4 1
2 1 2 3 4
$EndElements
""",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="Mixed domain element dimensions"):
        convert(mesh_path, tmp_path / "mixed.mdpa")


@pytest.mark.parametrize(
    ("loader", "lines"),
    [
        (_parse_nodes, ["1 1 1 1", "2 1 0 1", "1"]),
        (_parse_elements, ["1 1 1"]),
        (_parse_entities, ["1 0"]),
    ],
)
def test_truncated_gmsh_sections_fail(loader, lines):
    with pytest.raises((IndexError, ValueError)):
        if loader is _parse_elements:
            loader(lines, {})
        else:
            loader(lines)


def test_invalid_json_configuration_is_rejected(tmp_path):
    config_path = tmp_path / "invalid.json"
    config_path.write_text("{not-json", encoding="utf-8")

    with pytest.raises(json.JSONDecodeError):
        _load_conversion_config(config_path)


def test_physical_name_override_is_case_sensitive():
    record = ElemRecord(1, 0, (1, 2), (10,), entity_dim=1)

    assert (
        _pick_name_override(record, {10: (1, "Wall_Load")}, {"Wall_Load": "Custom"})
        == "Custom"
    )
    assert _pick_name_override(record, {10: (1, "Wall_Load")}, {"wall_load": "Custom"}) is None


def _configured_element_line_tags(name):
    return _configured_line_tags(
        {"elements": {"by_physical_name": {name: "LineBeam2D2N"}}},
        {10: (1, "Anchor_Line")},
        "elements",
    )


def _detached_line_tags(name):
    _, elements, _ = _detach_line_elements_from_domain(
        {1: (0.0, 0.0, 0.0), 2: (1.0, 0.0, 0.0), 3: (0.0, 1.0, 0.0)},
        [
            ElemRecord(1, 0, (1, 2, 3), (30,), entity_dim=2),
            ElemRecord(2, 0, (1, 2), (10,), entity_dim=1),
        ],
        {10: (1, "Anchor_Line"), 30: (2, "domain")},
        {"detached_lines": {name: "anchor_support"}},
    )
    return {10} if elements[1].conn != (1, 2) else set()


@pytest.mark.parametrize(
    "matched_line_tags", [_configured_element_line_tags, _detached_line_tags]
)
def test_line_group_lookup_is_case_sensitive(matched_line_tags):
    assert matched_line_tags("Anchor_Line") == {10}
    assert matched_line_tags("anchor_line") == set()

def test_reverse_configured_condition_orientations_is_case_sensitive():
    conditions = [ElemRecord(8, 0, (1, 2), (10,), entity_dim=1)]
    physical_names = {10: (1, "Wall_Load")}

    exact = _reverse_configured_condition_orientations(
        conditions,
        physical_names,
        {"conditions": {"reverse_orientation_by_physical_name": ["Wall_Load"]}},
    )
    assert exact[0].conn == (2, 1)

    different_case = _reverse_configured_condition_orientations(
        conditions,
        physical_names,
        {"conditions": {"reverse_orientation_by_physical_name": ["wall_load"]}},
    )
    assert different_case[0].conn == (1, 2)

def test_detached_line_keeps_nodes_shared_with_other_structural_lines():
    nodes = {1: (0.0, 0.0, 0.0), 2: (1.0, 0.0, 0.0)}
    anchor = ElemRecord(1, 0, (1, 2), (10,), entity_dim=1)
    sheetpile = ElemRecord(2, 0, (1, 2), (20,), entity_dim=1)
    physical_names = {10: (1, "anchor"), 20: (1, "sheetpile")}

    detached_nodes, detached_elements, support_groups = (
        _detach_line_elements_from_domain(
            nodes,
            [anchor, sheetpile],
            physical_names,
            {"detached_lines": {"anchor": "anchor_support"}},
        )
    )

    assert detached_nodes == nodes
    assert detached_elements[0].conn == (1, 2)
    assert support_groups == {}


def test_invalid_line_order_configuration_is_rejected(tmp_path):
    output_path = tmp_path / "output.mdpa"
    condition = ElemRecord(1, 0, (1, 2, 3), (), entity_dim=1)

    with pytest.raises(ValueError, match="line3_input_order"):
        _write_mdpa(
            output_path,
            {1: (0.0, 0.0, 0.0), 2: (1.0, 0.0, 0.0), 3: (0.5, 0.0, 0.0)},
            [condition],
            [],
            {},
            "small_strain_diff_order",
            {"conditions": {"line3_input_order": "invalid"}},
            2,
            {},
            set(),
        )


@pytest.mark.parametrize(
    "config",
    [
        {"elements": {"by_physical_name": ["load"]}},
        {"conditions": {"by_physical_name": ["load"]}},
    ],
)
def test_invalid_name_mapping_types_are_rejected(tmp_path, config):
    with pytest.raises(ValueError, match="must be an object"):
        _write_mdpa(
            tmp_path / "output.mdpa",
            {1: (0.0, 0.0, 0.0), 2: (1.0, 0.0, 0.0)},
            [ElemRecord(1, 0, (1, 2), (), entity_dim=1)],
            [],
            {},
            "small_strain_diff_order",
            config,
            2,
            {},
            set(),
        )


def test_overlapping_sheetpile_and_load_groups_are_emitted_as_element_and_condition(
    tmp_path,
):
    # The same line represents both a structural sheet pile and a wall load.
    # Configuration selects an Element for the former and a Condition for the latter.
    mesh_path = write_overlap_mesh(tmp_path)
    config_path = tmp_path / "overlap.json"
    config_path.write_text(
        json.dumps(
            {
                "elements": {"by_physical_name": {"sheetpile": "LineBeam2D2N"}},
                "conditions": {"by_physical_name": {"wall_load": "LineLoadCondition"}},
            }
        ),
        encoding="utf-8",
    )

    output_path = tmp_path / "overlap.mdpa"
    convert(mesh_path, output_path, config_path=config_path)

    output = output_path.read_text(encoding="utf-8")
    # Both output block types must be present because the physical groups overlap.
    assert "Begin Elements LineBeam2D2N" in output
    assert "Begin Conditions LineLoadCondition2D2N" in output
    sheetpile_part = output.split("Begin SubModelPart sheetpile", 1)[1].split(
        "\nEnd SubModelPart\n", 1
    )[0]
    wall_load_part = output.split("Begin SubModelPart wall_load", 1)[1].split(
        "\nEnd SubModelPart\n", 1
    )[0]
    # Each submodel part must contain only the role assigned to its physical group.
    assert "Begin SubModelPartElements" in sheetpile_part
    assert "Begin SubModelPartConditions" in wall_load_part


def test_detached_sheetpile_nodes_are_merged_into_node_only_support_group(tmp_path):
    mesh_path = write_overlap_mesh(tmp_path, name="detached.msh")
    config_path = tmp_path / "detached.json"
    config_path.write_text(
        json.dumps(
            {
                "elements": {"by_physical_name": {"sheetpile": "LineBeam2D2N"}},
                "detached_lines": {"sheetpile": "sheetpile_support"},
            }
        ),
        encoding="utf-8",
    )

    output_path = tmp_path / "detached.mdpa"
    convert(mesh_path, output_path, config_path=config_path)

    output = output_path.read_text(encoding="utf-8")
    support_part = output.split("Begin SubModelPart sheetpile_support", 1)[1].split(
        "\nEnd SubModelPart\n", 1
    )[0]
    assert "Begin SubModelPartNodes" in support_part
    assert "Begin SubModelPartElements" not in support_part


def test_simple_condition_output_matches_known_mdpa_reference(tmp_path):
    output_path = tmp_path / "reference.mdpa"
    _write_mdpa(
        output_path,
        {1: (0.0, 0.0, 0.0), 2: (1.0, 0.0, 0.0)},
        [ElemRecord(7, 0, (1, 2), (10,), entity_dim=1)],
        [],
        {10: (1, "boundary")},
        "small_strain_diff_order",
        {},
        2,
        {},
        set(),
    )

    expected = (
        "\n".join(
            [
                "Begin Properties 0",
                "End Properties",
                "",
                "Begin Nodes",
                "  1 0.0 0.0 0.0",
                "  2 1.0 0.0 0.0",
                "End Nodes",
                "",
                "Begin Conditions LineCondition2D2N",
                "  7 0 1 2",
                "End Conditions",
                "",
                "Begin SubModelPart boundary",
                "  Begin SubModelPartNodes",
                "    1",
                "    2",
                "  End SubModelPartNodes",
                "  Begin SubModelPartConditions",
                "    7",
                "  End SubModelPartConditions",
                "End SubModelPart",
                "",
            ]
        )
        + "\n"
    )
    assert output_path.read_text(encoding="utf-8") == expected


def test_cli_reports_missing_input_file(monkeypatch):
    monkeypatch.setattr("sys.argv", ["msh_to_mdpa.py", "missing.msh"])

    with pytest.raises(FileNotFoundError, match="Input mesh not found"):
        main()


def test_cli_successfully_writes_requested_output(tmp_path, monkeypatch, capsys):
    input_path = write_mesh(tmp_path)
    output_path = tmp_path / "cli-output.mdpa"
    monkeypatch.setattr(
        "sys.argv", ["msh_to_mdpa.py", str(input_path), str(output_path)]
    )

    main()

    assert output_path.exists()
    assert f"Wrote: {output_path.resolve()}" in capsys.readouterr().out


def test_cli_rejects_invalid_option(monkeypatch):
    monkeypatch.setattr("sys.argv", ["msh_to_mdpa.py", "--not-an-option"])

    with pytest.raises(SystemExit):
        main()


def test_missing_config_file_is_rejected_by_cli(tmp_path, monkeypatch):
    input_path = write_mesh(tmp_path)
    missing_config = tmp_path / "missing.json"
    monkeypatch.setattr(
        "sys.argv",
        [
            "msh_to_mdpa.py",
            str(input_path),
            "output.mdpa",
            "--config-json",
            str(missing_config),
        ],
    )

    with pytest.raises(FileNotFoundError, match="Config JSON not found"):
        main()


def test_cli_combines_orientation_flags_and_max_report(tmp_path, monkeypatch, capsys):
    input_path = write_mesh(tmp_path, boundary_conn="2 1")
    output_path = tmp_path / "flags.mdpa"
    monkeypatch.setattr(
        "sys.argv",
        [
            "msh_to_mdpa.py",
            str(input_path),
            str(output_path),
            "--check-condition-orientation",
            "--fix-condition-orientation",
            "--max-orientation-report",
            "1",
        ],
    )

    main()

    assert "FLIPPED (auto-fixed reversed edge): 1 ->" in capsys.readouterr().out
    assert "  1 0 1 2" in output_path.read_text(encoding="utf-8")


# Straight chain along +x: 1(0,0) - 2(1,0) - 3(2,0) - 4(3,0); node 5 is a midside.
LINE_NODES = {
    1: (0.0, 0.0, 0.0),
    2: (1.0, 0.0, 0.0),
    3: (2.0, 0.0, 0.0),
    4: (3.0, 0.0, 0.0),
    5: (0.5, 0.0, 0.0),
    6: (0.0, 5.0, 0.0),
    7: (1.0, 5.0, 0.0),
    8: (2.0, 5.0, 0.0),
}
LINE_NAMES = {10: (1, "wall"), 11: (1, "other")}


def _mixed_chain():
    return [
        ElemRecord(1, 0, (1, 2), (10,), entity_dim=1),
        ElemRecord(2, 0, (3, 2), (10,), entity_dim=1),
        ElemRecord(3, 0, (3, 4), (10,), entity_dim=1),
    ]


def _orient(records, by_name, model_dimension=2, physical_names=LINE_NAMES):
    return [
        rec.conn
        for rec in _apply_line_orientations(
            records, LINE_NODES, physical_names, by_name, "elements", model_dimension
        )
    ]


def test_automatic_orientation_keeps_lowest_id_segment_and_makes_chain_consistent():
    assert _orient(_mixed_chain(), {}) == [(1, 2), (2, 3), (3, 4)]
    assert _orient(_mixed_chain(), {"wall": "LineBeam2D2N"}) == [(1, 2), (2, 3), (3, 4)]


def test_automatic_orientation_connects_records_with_different_physical_memberships():
    records = [
        ElemRecord(1, 0, (1, 2), (10,), entity_dim=1),
        ElemRecord(2, 0, (3, 2), (10, 11), entity_dim=1),
    ]

    assert _orient(records, {}) == [(1, 2), (2, 3)]


def test_automatic_orientation_uses_explicit_record_as_fixed_anchor():
    records = [
        ElemRecord(1, 0, (1, 2), (10, 11), entity_dim=1),
        ElemRecord(2, 0, (3, 2), (11,), entity_dim=1),
    ]
    explicit_up = {
        "wall": {"name": "Beam", "orientation": {"type": "reference_normal_direction", "value": [0, 1]}}
    }

    assert _orient(records, explicit_up) == [(1, 2), (2, 3)]


def test_conflicting_fixed_anchors_report_tag_and_record_ids():
    records = [
        ElemRecord(1, 0, (1, 2), (10, 11), entity_dim=1),
        ElemRecord(2, 0, (2, 3), (11,), entity_dim=1),
        ElemRecord(3, 0, (4, 3), (11, 12), entity_dim=1),
    ]
    physical_names = {10: (1, "wall"), 11: (1, "shared"), 12: (1, "other")}
    by_name = {
        "wall": {"name": "Beam", "orientation": {"type": "reference_normal_direction", "value": [0, 1]}},
        "other": {"name": "Beam", "orientation": {"type": "reference_normal_direction", "value": [0, -1]}},
    }

    with pytest.raises(
        ValueError,
        match=r"Fixed-orientation conflict.*node 3: records 2 and 3.*shared tags \[11\]",
    ):
        _orient(records, by_name, physical_names=physical_names)


def test_automatic_orientation_rejects_inconsistent_shared_tag_order():
    records = [
        ElemRecord(1, 0, (1, 2), (10, 12), entity_dim=1),
        ElemRecord(2, 0, (1, 3), (10, 11), entity_dim=1),
        ElemRecord(3, 0, (1, 4), (11, 12), entity_dim=1),
    ]
    physical_names = {
        10: (1, "group_a"),
        11: (1, "group_b"),
        12: (1, "group_c"),
    }

    with pytest.raises(ValueError, match="inconsistent node order at node 1"):
        _orient(records, {}, physical_names=physical_names)


def test_direction_orientation_flips_chain_against_requested_normal():
    # Normal of 1->2 is (-t_y, t_x) = (0, 1).
    down = {"wall": {"name": "B", "orientation": {"type": "reference_normal_direction", "value": [0, -1, 0]}}}
    up = {"wall": {"name": "B", "orientation": {"type": "reference_normal_direction", "value": [0, 1]}}}

    assert _orient(_mixed_chain(), up) == [(1, 2), (2, 3), (3, 4)]
    assert _orient(_mixed_chain(), down) == [(2, 1), (3, 2), (4, 3)]


def test_point_orientation_points_average_normal_towards_point():
    below = {"wall": {"name": "B", "orientation": {"type": "normal_guide_point", "value": [1.5, -5, 0]}}}
    above = {"wall": {"name": "B", "orientation": {"type": "normal_guide_point", "value": [1.5, 5, 0]}}}

    assert _orient(_mixed_chain(), above) == [(1, 2), (2, 3), (3, 4)]
    assert _orient(_mixed_chain(), below) == [(2, 1), (3, 2), (4, 3)]


def test_orientation_keeps_midside_node_last_for_three_node_lines():
    records = [ElemRecord(1, 0, (1, 2, 5), (10,), entity_dim=1)]
    down = {"wall": {"name": "B", "orientation": {"type": "reference_normal_direction", "value": [0, -1, 0]}}}

    assert _orient(records, down) == [(2, 1, 5)]


def test_disconnected_chains_in_one_group_are_oriented_independently():
    records = [
        ElemRecord(1, 0, (2, 1), (10,), entity_dim=1),
        ElemRecord(2, 0, (2, 3), (10,), entity_dim=1),
        ElemRecord(3, 0, (6, 7), (10,), entity_dim=1),
        ElemRecord(4, 0, (8, 7), (10,), entity_dim=1),
    ]

    assert _orient(records, {}) == [(2, 1), (3, 2), (6, 7), (7, 8)]


def test_orientation_ignores_domain_elements_and_other_groups():
    domain = ElemRecord(9, 0, (1, 2, 6), (12,), entity_dim=2)
    other = ElemRecord(4, 0, (7, 6), (11,), entity_dim=1)
    up = {"wall": {"name": "B", "orientation": {"type": "reference_normal_direction", "value": [0, 1, 0]}}}

    result = _orient([domain, *_mixed_chain(), other], up)

    assert result[0] == (1, 2, 6)
    assert result[-1] == (7, 6)


def test_explicit_orientation_is_rejected_in_3d():
    up = {"wall": {"name": "B", "orientation": {"type": "reference_normal_direction", "value": [0, 1, 0]}}}

    with pytest.raises(ValueError, match="only supported in 2D"):
        _orient(_mixed_chain(), up, model_dimension=3)
    assert _orient(_mixed_chain(), {}, model_dimension=3) == [(1, 2), (2, 3), (3, 4)]


def test_point_on_line_or_closed_loop_is_rejected():
    on_line = {"wall": {"name": "B", "orientation": {"type": "normal_guide_point", "value": [1.5, 0, 0]}}}
    with pytest.raises(ValueError, match="near-zero magnitude"):
        _orient(_mixed_chain(), on_line)

    loop = [
        ElemRecord(1, 0, (1, 2), (10,), entity_dim=1),
        ElemRecord(2, 0, (2, 7), (10,), entity_dim=1),
        ElemRecord(3, 0, (7, 6), (10,), entity_dim=1),
        ElemRecord(4, 0, (6, 1), (10,), entity_dim=1),
    ]
    up = {"wall": {"name": "B", "orientation": {"type": "reference_normal_direction", "value": [0, 1, 0]}}}
    with pytest.raises(ValueError, match="average normal is zero"):
        _orient(loop, up)


def test_conflicting_orientations_for_overlapping_groups_are_rejected():
    records = [ElemRecord(1, 0, (1, 2), (10, 11), entity_dim=1)]
    by_name = {
        "wall": {"name": "B", "orientation": {"type": "reference_normal_direction", "value": [0, 1, 0]}},
        "other": {"name": "B", "orientation": {"type": "reference_normal_direction", "value": [0, -1, 0]}},
    }

    with pytest.raises(ValueError, match="Conflicting orientations"):
        _orient(records, by_name)


# Excavation-like layout: wall at x=5 with water-load L-shapes at y=-2 (stage 1) and y=-5 (stage 2).
STAGE_NODES = {
    1: (5.0, 0.0, 0.0),
    2: (5.0, -2.0, 0.0),
    3: (5.0, -5.0, 0.0),
    4: (0.0, -2.0, 0.0),
    5: (0.0, -5.0, 0.0),
}
STAGE_NAMES = {1: (1, "Stage1"), 2: (1, "Stage2"), 3: (1, "Wall")}


def _stage_records():
    return [
        ElemRecord(1, 0, (2, 1), (1, 2, 3), entity_dim=1),
        ElemRecord(2, 0, (2, 4), (1,), entity_dim=1),
        ElemRecord(3, 0, (3, 2), (2, 3), entity_dim=1),
        ElemRecord(4, 0, (5, 3), (2,), entity_dim=1),
    ]


def _orient_stages(by_name):
    return [
        rec.conn
        for rec in _apply_line_orientations(
            _stage_records(), STAGE_NODES, STAGE_NAMES, by_name, "conditions", 2
        )
    ]


def test_overlapping_groups_are_oriented_over_whole_group_with_compatible_settings():
    # Each stage runs down the wall and then towards -x, so its normal points right/down.
    by_name = {
        "Stage1": {"name": "C", "orientation": {"type": "reference_normal_direction", "value": [1, -1, 0]}},
        "Stage2": {"name": "C", "orientation": {"type": "normal_guide_point", "value": [10, -15, 0]}},
    }

    assert _orient_stages(by_name) == [(1, 2), (2, 4), (2, 3), (3, 5)]


def test_overlapping_groups_with_different_results_are_rejected():
    by_name = {
        "Stage1": {"name": "C", "orientation": {"type": "reference_normal_direction", "value": [1, -1, 0]}},
        "Stage2": {"name": "C", "orientation": {"type": "reference_normal_direction", "value": [-1, 1, 0]}},
    }

    with pytest.raises(ValueError, match=r"'Stage1' and 'Stage2' disagree on conditions \[1\]"):
        _orient_stages(by_name)


def test_object_entry_name_is_used_for_name_override():
    record = ElemRecord(1, 0, (1, 2), (10,), entity_dim=1)
    by_name = {"wall": {"name": "LineBeam2D2N", "orientation": {"type": "automatic"}}}

    assert _pick_name_override(record, LINE_NAMES, by_name) == "LineBeam2D2N"


@pytest.mark.parametrize(
    ("entry", "message"),
    [
        ({"orientation": {"type": "automatic"}}, "string 'name'"),
        ({"name": "B", "orientation": "up"}, "must be an object"),
        ({"name": "B", "orientation": {"type": "normal"}}, "orientation.type"),
        ({"name": "B", "orientation": {"type": "normal_guide_point"}}, "orientation.value"),
        ({"name": "B", "orientation": {"type": "normal_guide_point", "value": [1]}}, "orientation.value"),
        ({"name": "B", "orientation": {"type": "reference_normal_direction", "value": [0, 0, 0]}}, "zero direction"),
    ],
)
def test_invalid_orientation_entries_are_rejected(entry, message):
    with pytest.raises(ValueError, match=message):
        _validate_config_physical_name_references(
            {"elements": {"by_physical_name": {"wall": entry}}}, LINE_NAMES, 2
        )


def test_explicit_orientation_conflicts_with_reverse_orientation():
    config = {
        "conditions": {
            "by_physical_name": {
                "wall": {"name": "C", "orientation": {"type": "reference_normal_direction", "value": [0, 1]}}
            },
            "reverse_orientation_by_physical_name": ["wall"],
        }
    }

    with pytest.raises(ValueError, match="explicit orientation"):
        _validate_config_physical_name_references(config, LINE_NAMES, 2)


def test_config_dimension_is_checked_before_orientation_validation(tmp_path):
    config_path = tmp_path / "wrong-dimension.json"
    config_path.write_text(
        json.dumps(
            {
                "dimension": 3,
                "elements": {
                    "by_physical_name": {
                        "boundary": {
                            "name": "LineBeam",
                            "orientation": {"type": "reference_normal_direction", "value": [1, 0, 1]},
                        }
                    }
                },
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match=r"does not match mesh domain element dimension \(2\)"):
        convert(write_mesh(tmp_path), tmp_path / "wrong-dimension.mdpa", config_path=config_path)


def test_convert_applies_configured_line_element_orientation(tmp_path):
    # The overlapping line is written 2 -> 1, i.e. its normal points -y.
    config_path = tmp_path / "orientation.json"
    config_path.write_text(
        json.dumps(
            {
                "elements": {
                    "by_physical_name": {
                        "sheetpile": {
                            "name": "LineBeam2D2N",
                            "orientation": {"type": "reference_normal_direction", "value": [0, 1, 0]},
                        }
                    }
                },
                "conditions": {"by_physical_name": {"wall_load": "LineLoadCondition"}},
            }
        ),
        encoding="utf-8",
    )
    output_path = tmp_path / "orientation.mdpa"

    convert(write_overlap_mesh(tmp_path), output_path, config_path=config_path)

    output = output_path.read_text(encoding="utf-8")
    element_block = output.split("Begin Elements LineBeam2D2N", 1)[1].split("End Elements", 1)[0]
    condition_block = output.split("Begin Conditions LineLoadCondition2D2N", 1)[1].split(
        "End Conditions", 1
    )[0]
    assert "  1 0 1 2" in element_block
    assert "  1 0 2 1" in condition_block
