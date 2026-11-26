#!/usr/bin/env python3
"""Create master-slave constraints from a JSON config.

Example:
  python insert_master_slave.py master_slave_constraints_input.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Dict, Iterable, List

_MODULE_DIR = Path(__file__).resolve().parent
if str(_MODULE_DIR) not in sys.path:
    sys.path.insert(0, str(_MODULE_DIR))
_SRC_DIR = _MODULE_DIR.parent / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))


def _as_list(value: Any) -> List[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [item.strip() for item in value.split(",") if item.strip()]
    return [str(item).strip() for item in value if str(item).strip()]


def _resolve_paths(base_dir: Path, paths: Iterable[str]) -> List[Path]:
    resolved = []
    for p in paths:
        path = Path(p)
        if not path.is_absolute():
            path = (base_dir / path).resolve()
        resolved.append(path)
    return resolved


def _retarget_import_mdpa_input_filenames(
    root: Any,
    new_input_filename: str,
) -> int:
    """Retarget ImportMDPAModeler input_filename values in project parameters."""
    updates = 0

    def _walk(node: Any) -> None:
        nonlocal updates

        if isinstance(node, dict):
            modeler_name = node.get("name")
            params = node.get("Parameters")
            if (
                isinstance(modeler_name, str)
                and "importmdpamodeler" in modeler_name.lower().replace("_", "")
                and isinstance(params, dict)
                and isinstance(params.get("input_filename"), str)
            ):
                if params["input_filename"] != new_input_filename:
                    params["input_filename"] = new_input_filename
                    updates += 1

            for value in node.values():
                _walk(value)
        elif isinstance(node, list):
            for item in node:
                _walk(item)

    _walk(root)
    return updates


def _parse_constraint_groups(cfg: Dict[str, Any]) -> List[Dict[str, List[str]]]:
    """Parse either legacy single-group config or new multi-group config."""
    groups_cfg = cfg.get("constraint_groups")
    if groups_cfg is not None:
        if not isinstance(groups_cfg, list) or not groups_cfg:
            raise ValueError("'constraint_groups' must be a non-empty list")

        parsed_groups: List[Dict[str, List[str]]] = []
        for i, raw_group in enumerate(groups_cfg, start=1):
            if not isinstance(raw_group, dict):
                raise ValueError(f"constraint_groups[{i}] must be an object")

            master_model_parts = _as_list(raw_group.get("master_model_parts"))
            slave_model_parts = _as_list(raw_group.get("slave_model_parts"))
            target_stages = _as_list(raw_group.get("stages"))

            if not master_model_parts:
                raise ValueError(
                    f"constraint_groups[{i}] must contain non-empty 'master_model_parts'"
                )
            if not slave_model_parts:
                raise ValueError(
                    f"constraint_groups[{i}] must contain non-empty 'slave_model_parts'"
                )

            parsed_groups.append(
                {
                    "master_model_parts": master_model_parts,
                    "slave_model_parts": slave_model_parts,
                    "stages": target_stages,
                }
            )
        return parsed_groups

    # Backward-compatible single group from top-level keys.
    master_model_parts = _as_list(cfg.get("master_model_parts"))
    slave_model_parts = _as_list(cfg.get("slave_model_parts"))
    target_stages = _as_list(cfg.get("stages"))

    if not master_model_parts:
        raise ValueError("Config must contain non-empty 'master_model_parts'")
    if not slave_model_parts:
        raise ValueError("Config must contain non-empty 'slave_model_parts'")

    return [
        {
            "master_model_parts": master_model_parts,
            "slave_model_parts": slave_model_parts,
            "stages": target_stages,
        }
    ]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Create master-slave constraints from JSON input"
    )
    parser.add_argument("config_json", help="Path to JSON config file")
    parser.add_argument(
        "--module-dir",
        help="Optional directory containing custom master_slave_inserter, mdpa_reader, and mdpa_writer modules",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Override JSON 'overwrite' and force writing to original file names",
    )
    args = parser.parse_args()

    config_path = Path(args.config_json).expanduser().resolve()
    if not config_path.exists():
        print(f"[ERROR] Config file not found: {config_path}")
        sys.exit(1)

    if args.module_dir:
        module_dir = Path(args.module_dir).expanduser().resolve()
        if not module_dir.is_dir():
            print(f"[ERROR] Module directory does not exist: {module_dir}")
            sys.exit(1)
        sys.path.insert(0, str(module_dir))
        from master_slave_inserter import MasterSlaveInserter
        from mdpa_reader import MdpaReader
        from mdpa_writer import MdpaWriter
    else:
        from master_slave_inserter import MasterSlaveInserter
        from kratos_visualization_tools.mdpa_reader import MdpaReader
        from kratos_visualization_tools.mdpa_writer import MdpaWriter

    cfg = json.loads(config_path.read_text(encoding="utf-8-sig"))
    base_dir = config_path.parent

    project_files = _as_list(cfg.get("project_files"))
    constraint_groups = _parse_constraint_groups(cfg)

    if not project_files:
        raise ValueError("Config must contain non-empty 'project_files'")

    mesh_file_value = cfg.get("mesh_file")
    if not mesh_file_value:
        raise ValueError("Config must contain 'mesh_file'")

    mesh_file = Path(mesh_file_value)
    if not mesh_file.is_absolute():
        mesh_file = (base_dir / mesh_file).resolve()

    resolved_project_files = _resolve_paths(base_dir, project_files)

    overwrite = bool(cfg.get("overwrite", False)) or args.overwrite
    search_radius = float(cfg.get("search_radius", 0.05))
    output_file_name_modifier = "" if overwrite else str(cfg.get("output_prefix", "out_"))

    if not mesh_file.exists():
        print(f"[ERROR] Mesh file not found: {mesh_file}")
        sys.exit(1)

    for stage_file in resolved_project_files:
        if not stage_file.exists():
            print(f"[ERROR] Project parameters file not found: {stage_file}")
            sys.exit(1)

    print("--------------------------------------------------------")
    print("Starting automatic insertion of master-slave constraints")
    print("--------------------------------------------------------")

    lines = mesh_file.read_text(encoding="utf-8").splitlines()
    mesh = MdpaReader().read_mesh(lines)

    inserters: List[MasterSlaveInserter] = []
    for i, group in enumerate(constraint_groups, start=1):
        print(
            f"Preparing constraint group {i}: "
            f"master={group['master_model_parts']}, "
            f"slave={group['slave_model_parts']}"
        )
        inserter = MasterSlaveInserter(search_radius)
        inserter.create_master_slave_model_parts(
            mesh,
            group["master_model_parts"],
            group["slave_model_parts"],
        )
        inserters.append(inserter)
        print(
            f"Prepared constraint group {i}: "
            f"{len(group['master_model_parts'])} master parts, "
            f"{len(group['slave_model_parts'])} slave parts"
        )

    output_lines = MdpaWriter().write_mesh(mesh)
    output_mesh_file = mesh_file.parent / f"{output_file_name_modifier}{mesh_file.name}"
    output_mesh_file.write_text("\n".join(output_lines) + "\n", encoding="utf-8")
    print(f"The modified mesh has been written to {output_mesh_file}")

    output_input_filename = output_mesh_file.stem

    for stage_file in resolved_project_files:
        print(f"\nProcessing project file: {stage_file.name}")
        data = json.loads(stage_file.read_text(encoding="utf-8-sig"))

        updated_mdpa_refs = _retarget_import_mdpa_input_filenames(
            data,
            output_input_filename,
        )
        if updated_mdpa_refs:
            print(
                f"  Updated {updated_mdpa_refs} ImportMDPAModeler input_filename "
                f"reference(s) to '{output_input_filename}'"
            )

        stages_value = data.get("stages")
        if isinstance(stages_value, dict):
            for i, (group, inserter) in enumerate(zip(constraint_groups, inserters), start=1):
                target_stages = group["stages"]
                stages_to_process = target_stages if target_stages else list(stages_value.keys())
                for stage_name in stages_to_process:
                    print(f"  Group {i}: processing stage '{stage_name}'")
                    if stage_name not in stages_value:
                        print(
                            f"[WARNING] Group {i}: stage '{stage_name}' "
                            f"not found in {stage_file.name} — skipping"
                        )
                        continue
                    stage_obj = stages_value[stage_name]
                    ss = (
                        stage_obj.get("stage_settings")
                        if isinstance(stage_obj, dict)
                        else None
                    )
                    if not isinstance(ss, dict):
                        print(
                            f"[WARNING] Group {i}: stage '{stage_name}' "
                            "has no stage_settings — skipping"
                        )
                        continue
                    ss.setdefault("processes", {})
                    ss["processes"].setdefault("constraints_process_list", [])
                    inserter.insert_constraints_into_parameters(ss)
                    print(f"  Group {i}: inserted constraints into stage '{stage_name}'")
        else:
            # Single-stage project parameters file — original behaviour.
            data.setdefault("processes", {})
            data["processes"].setdefault("constraints_process_list", [])
            for i, inserter in enumerate(inserters, start=1):
                inserter.insert_constraints_into_parameters(data)
                print(f"  Group {i}: inserted constraints into single-stage parameters")

        output_stage_file = stage_file.parent / f"{output_file_name_modifier}{stage_file.name}"
        output_stage_file.write_text(json.dumps(data, indent=4) + "\n", encoding="utf-8")
        print(f"The modified project parameters have been written to {output_stage_file}")

    print("Done!")


if __name__ == "__main__":
    main()
