# Scheduler templates

These untested CPU examples request one task. Read local policies, set account and queue as required, and activate an environment with the package installed. Run from the repository root. Check the working directory and available Python inside the job. Neither script submits another job. Review cost and allocation before submission.

| Scheduler | Template | Submission after review |
|---|---|---|
| Slurm | [CPU](cpu.slurm) | `sbatch platforms/cpu.slurm` |
| PBS Professional | [CPU](cpu.pbs) | `qsub platforms/cpu.pbs` |

GPU requests are site-specific. Verify task binding and visibility before adapting these templates.
