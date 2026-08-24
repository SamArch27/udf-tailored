#!/usr/bin/env bash

for file in ./ir_dumps/*.json; do
    echo $file
    python3 generate_graph.py $file --both
    mv dependency_graph.pdf ${file%.json}_ddg.pdf
    mv control_flow_graph.pdf ${file%.json}_cfg.pdf
done
