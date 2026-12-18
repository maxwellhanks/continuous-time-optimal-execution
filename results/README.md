# Reading the results

The experiment normalises initial inventory, horizon and temporary impact coefficient to one. All cost fields are in units of the normalised objective. Relative losses use 10,000 times the excess divided by the named reference. They are unrelated to the monetary value of the initial position.

| File | Rows | Meaning |
|---|---:|---|
| `simulation.csv` | 2 | Theoretical and empirical moments, 95th percentile and mean of the worst 5% of shortfalls. |
| `mesh.csv` | 12 | Grid costs, difference from the continuous optimum and tangent-plane solver error for six grid sizes per exponent. |
| `training.csv` | 168 | Four models, three seeds and 14 checkpoints. The score uses initial risk four for constant coefficients and intensity one for switching. |
| `deterministic.csv` | 570 | Each model and seed has five table settings and 90 sweep settings. Filter by `panel` before aggregation. The quadratic schedule column evaluates the optimal quadratic grid schedule under the row's cost law. |
| `switching.csv` | 48 | Six switch intensities. The two neural policies use three seeds each. Seed zero flags the two non-neural comparisons. Costs average equally over initial states. |
| `schedules.csv` | 6 | Inventories at nodes 0 to 32 in integer units of 10⁻¹², at initial risk four. |
| `bounds.csv` | 6 | Outward-rounded integer bounds. Divide the lower and upper values by 10¹², the absolute loss by 10⁹ and the relative loss by 10⁴ to obtain basis points. |
| `*.pt` | 12 files | CPU state dictionaries. Names give the policy and seed. Use the matching architecture in `code/train.py`. |

The policy names are `lq` for quadratic cost, `power` for exponent 1.5, `nominal` for unit switching intensity and `mixture` for intensity sampled once per order from 0.1, 1 and 8. The switching controls `fixed` and `blind` use, respectively, the exact unit-intensity grid optimiser and the deterministic mean-risk optimiser.
