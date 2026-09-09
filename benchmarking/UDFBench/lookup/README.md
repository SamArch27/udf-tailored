## Run

From this directory:

```sh
make run                     # both UDF workloads, then the sweep
make run ARGS="--workload converttoeuro"      # just the smaller workload
make run ARGS="--workload sweep"              # just the synthetic sweep
make run DB=/path/to/large.db
```
