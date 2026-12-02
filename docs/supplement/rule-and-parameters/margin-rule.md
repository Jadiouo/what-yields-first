# The full margin rule (B.1, Table B1)

> Check of rule 4: rule 4 of Table B1 was compared with the code, `src/mrdc/controllers/cbf.py` class `M5`, lines 232-294. The code does what Table B1 says: when the report is present but the reported age is missing (`a_ji_rep is None`) it substitutes `A_cap` and then applies rule 1 or 2. Only the docstring wording ("j never heard i") differs from the table's wording ("j's last computation used no message from i"); the behaviour is the same, so no published number changes.

### B. The rule, its parameters and the variants

**B.1 The full rule.** For a pair of robots $i$, $j$ the distance $i$ keeps from $j$ is
$$
d_{ij} = d_s + \min\bigl\{\, v_{\max}\,(A_{ij} + A_{ji}),\; c \,\bigr\},
$$
where $A_{ij}$ is the age of the message from $j$ that $i$ is using, $c$ is the cap on the added distance ($c = \infty$ for the age-aware margin of the main text; 0.9 or 1.2 m for the capped variants), and $A_{ji}$, the estimate of how old $i$'s data is at $j$, follows the four rules of Table B1, with $a_{ji}$ the age that $j$ reported in its last message, $A_{\max} = 2T_c$ and $A_{\mathrm{cap}} = 5A_{\max}$. During an outage of $j$ the first term grows with the silence and, once the message is older than $A_{\max}$, so does the second, so the added distance grows at about $2v_{\max}$ per second of silence; after 0.3 s a warehouse robot adds $1.5 \cdot (0.3 + 0.3) = 0.9$ m plus $v_{\max}$ times the reported age. The sum is a heuristic, not a bound, because $a_{ji}$ describes $j$'s past. Rule 4 is stated in the code's documentation as "j never heard $i$"; the code applies it when $j$'s last computation used no message from $i$. The mechanism analysis reported that this difference did not affect the 20 contacts of the first ROS 2 batch.

**Table B1.** The four cases for the second age term.

<!-- BEGIN table B1 -->
| Rule | Condition | Second age term in the added distance |
|:---|:---|---:|
| 1 | A_ij <= A_max and j's report is present | a_ji (the age j reported) |
| 2 | A_ij > A_max (the message itself is stale) | a_ji + A_ij |
| 3 | j's report is missing from the message | A_ij |
| 4 | j's last computation used no message from i | a_ji replaced by A_cap, then rule 1 or 2 |

<!-- src: experiments/paper_tables.py::table_b3_rule_cases; inputs: src/mrdc/controllers/cbf.py lines 232-294 (class M5), hand-typed from the docstring and code -->
<!-- END table B1 -->

The three fallbacks act on the same problem. With $G_{ij}u = -2(p_i - \hat p_j)^{\top}u$ and right-hand side $\tfrac{\gamma}{2}h_{ij}$ as in Section 2, *equal relaxation* solves
$$
\min_{u,\; s \ge 0}\ \lVert u - u_i^{\mathrm{nom}} \rVert^2 + \rho \lVert s \rVert^2
\quad \text{s.t.} \quad G_{ij}u - s_j \le \tfrac{\gamma}{2}h_{ij}\ \ \text{for all } j,
$$
with the same speed bound; *margin-first relaxation* keeps the constraint with $d_s$ hard for every neighbour and gives the constraint with the enlarged $d_{ij} > d_s$ its own slack with the same weight $\rho$, falling back to equal relaxation only if the hard constraints alone have no solution; *stop* sets $u = 0$. The weight $\rho = 10^4$ is one fixed value, not tuned. The fallback to equal relaxation within margin-first relaxation was rare: about seven in a million solves with no feasible command in simulation, and none in 180 ROS 2 runs (Table B2).
