#!/usr/bin/env python3
"""Export the Pioneer 3-AT Blender model to STL meshes for RViz.

Run this script through Blender, not plain Python:

  blender --background pioneer_files_CAD/pioneer3at.blend \
    --python pioneer_aria_slam/scripts/export_pioneer3at_blend.py -- \
    --output-dir pioneer_aria_slam/meshes
"""

import argparse
import os
import re
import sys

import bpy


def parse_args():
    argv = sys.argv
    user_args = argv[argv.index("--") + 1 :] if "--" in argv else []
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--combined-name", default="pioneer3at_all.stl")
    parser.add_argument(
        "--individual",
        action="store_true",
        help="Also export one STL per mesh object for inspection.",
    )
    return parser.parse_args(user_args)


def enable_stl_exporter():
    try:
        bpy.ops.preferences.addon_enable(module="io_mesh_stl")
    except Exception:
        # Some Blender installations enable the STL exporter by default.
        pass


def safe_name(name):
    name = re.sub(r"[^A-Za-z0-9_.-]+", "_", name.strip())
    return name.strip("_") or "mesh"


def select_only(objects):
    bpy.ops.object.select_all(action="DESELECT")
    for obj in objects:
        obj.select_set(True)
    bpy.context.view_layer.objects.active = objects[0]


def export_stl(filepath, objects):
    select_only(objects)
    bpy.ops.export_mesh.stl(
        filepath=filepath,
        use_selection=True,
        global_scale=1.0,
        ascii=False,
        use_mesh_modifiers=True,
    )


def main():
    args = parse_args()
    output_dir = os.path.abspath(args.output_dir)
    os.makedirs(output_dir, exist_ok=True)
    enable_stl_exporter()

    mesh_objects = [obj for obj in bpy.context.scene.objects if obj.type == "MESH"]
    if not mesh_objects:
        raise RuntimeError("No mesh objects were found in the Blender scene.")

    combined_path = os.path.join(output_dir, args.combined_name)
    export_stl(combined_path, mesh_objects)
    print(f"Exported combined robot mesh: {combined_path}")

    if args.individual:
        individual_dir = os.path.join(output_dir, "individual")
        os.makedirs(individual_dir, exist_ok=True)
        used_names = {}
        for obj in mesh_objects:
            base = safe_name(obj.name)
            count = used_names.get(base, 0)
            used_names[base] = count + 1
            suffix = "" if count == 0 else f"_{count + 1}"
            export_stl(os.path.join(individual_dir, f"{base}{suffix}.stl"), [obj])
        print(f"Exported individual meshes to: {individual_dir}")


if __name__ == "__main__":
    main()
