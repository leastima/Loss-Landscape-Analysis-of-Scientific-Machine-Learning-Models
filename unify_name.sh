#!/bin/bash
# filepath: rename_output_files.sh

output_dir="/scratch/kenzhong/nncg_runs/two_stage"

echo "Renaming files with seed 123 to include _phase1..."

# Find files with seed 123 that don't have _phase1 or _phase2 in the name
for file in "${output_dir}"/convection_b*_s123_nc*[0-9].out; do
    if [[ -f "$file" && "$file" != *"_phase1.out" && "$file" != *"_phase2.out" ]]; then
        # Extract the base name without .out extension
        base_name="${file%.out}"
        new_name="${base_name}_phase1.out"
        
        echo "Renaming: $(basename "$file") -> $(basename "$new_name")"
        mv "$file" "$new_name"
    fi
done

echo "Renaming complete!"