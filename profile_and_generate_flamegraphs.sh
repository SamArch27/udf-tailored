#!/usr/bin/env bash
for mode in unfused fused manual
do
    perf record -F 999 -o perf.data.${mode} -g --call-graph dwarf -e cpu_core/cycles/ -- ./cppbackend/build-profile/clean_bench ../../large.db ${mode}
    perf script -i perf.data.${mode} > out_${mode}.perf
    ../FlameGraph/stackcollapse-perf.pl out_${mode}.perf > out_${mode}.folded
    ../FlameGraph/flamegraph.pl out_${mode}.folded > ${mode}.svg
done