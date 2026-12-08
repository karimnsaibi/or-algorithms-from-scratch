# From course exercises to tested solvers

## The goal
In operations research courses we solve small problems by hand. I wanted to see what it takes to make
those methods work on any input, not only on the numbers of one exercise.

## What it solves
| Business question | Method |
|---|---|
| How much of each product should we make with limited resources? | Two-phase simplex |
| What is one more hour of a bottleneck worth, and how far can prices move before the plan changes? | Shadow prices and sensitivity ranges |
| Who should do which job? | Hungarian method |
| What should we decide when the future is uncertain, and what would better information be worth? | Decision criteria, decision trees, EVPI |

## Example
A furniture maker earns $70 per desk and $50 per chair. The best plan is 40 desks and 20 chairs, $3,800.
- An extra finishing hour is worth $30, an extra carpentry hour $20, extra oak nothing.
- The plan stays the same while the desk profit is between $50 and $100.

## What was hard
- **Constraints of type >= and =** need a starting point: phase I of the simplex finds one.
- **Cycling:** on degenerate problems the simplex can loop forever. Bland's rule prevents it.
- **Trusting the results:** a solver that runs is not a solver that is right. 493 tests compare the
  results with SciPy on random problems.

## Limits
Built for learning and small problems. It uses a dense tableau and has no integer programming;
for real workloads use a solver such as HiGHS or Gurobi.
