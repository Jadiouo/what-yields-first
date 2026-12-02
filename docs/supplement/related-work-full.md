# Related work, full version

> The main text (Section 8) condenses this text. Not every work listed here is cited in the paper.

## Related work

One line of work enlarges or tightens distance constraints to cover delay. Sampled-data barrier functions add a margin that grows with the sampling period [Breeden 2022; Taylor 2022]. Capelli et al. inflate measured distances by a delay-dependent amount to maintain connectivity [Capelli 2021]; Usevitch and Panagou derive a worst-case margin for asynchronous sampling and use a best-effort program when the constraints cannot all be met [Usevitch 2023]. Breeden et al. let the worst-case uncertainty grow between sporadic measurements and keep the program recursively feasible by bounding the interval between measurements [Breeden 2024]; Book and Bradley grow each neighbour's reachable set with the time since its last message, note that long staleness can make the problem infeasible, and bound the staleness by pre-emptive communication [Book 2026]. The failure we report arises when nothing bounds it. Prediction or learning can replace a larger margin [Molnar 2023; Jankovic 2018; Ballotta 2025]; Zhong et al. reduce infeasibility with slack variables but use no age-dependent margin [Zhong 2026]. A preprint reports that a constant wider safety margin makes collisions more frequent in a bottleneck; its margin does not grow with data age, all neighbours share one slack, and fallbacks are not compared [Mikołajczyk 2026]. These papers either prevent infeasibility or handle it with a fallback; none that we read compares fallbacks once a margin is enlarged for stale data.

A second line of work decides which constraint gives way when not all can hold. Lee et al. keep a high-priority barrier hard and relax a lower-priority one [Lee 2023]; Xie et al. and Srinivasan and Coogan likewise separate hard from soft constraints or minimise the violation of safety first [Xie 2024; Srinivasan 2021]; others weight the slack by threat or identify the conflicting interaction [Autenrieb 2026; Sah 2026]. Optimal-decay barrier functions keep a program with input limits feasible by optimising the decay rate [Zeng 2021], and backup barrier functions certify a backup policy online [Gurriet 2018; Chen 2021]; to our reading neither treats conflicting neighbour constraints under enlarged margins. Deadlock analyses concern controllers stalling at the safe-set boundary while the program is feasible [Grover 2020]; our failure arises when it is not. Stopping when communication is lost is an existing technique, which Mayya and Egerstedt cite and criticise for its jerky start-stop motion [Mayya 2017]. None of the papers we read in full involves margins that depend on data age. Our margin-first relaxation is, to our reading, the two-level relaxation of Lee et al. applied to a nested pair of constraints, with a cruder last resort than the least-violation step of Xie et al., so we claim no new method. We put the two lines together and measure the result.

## References

[Autenrieb 2026] J. Autenrieb and M. Spiller, "Decentralized CBF-based Safety Filters for Collision Avoidance of Cooperative Missile Systems with Input Constraints," American Control Conference (ACC), 2026. arXiv:2510.06846.

[Ballotta 2025] L. Ballotta and R. Talak, "Safe Distributed Control of Multi-Robot Systems With Communication Delays," IEEE Transactions on Vehicular Technology, 2025. arXiv:2402.09382.

[Book 2026] M. Book and J. Bradley, "Robust Multi-Agent Pursuit with Preemptive Communication via Reachability-Based Control Barrier Functions," IEEE Conference on Decision and Control (CDC), 2026. arXiv:2610.22198.

[Breeden 2022] J. Breeden, K. Garg, and D. Panagou, "Control Barrier Functions in Sampled-Data Systems," IEEE Control Systems Letters, 2022. arXiv:2103.03677.

[Breeden 2024] J. Breeden, L. Zaccarian, and D. Panagou, "Robust Safety-Critical Control for Systems with Sporadic Measurements and Dwell-Time Constraints," IEEE Control Systems Letters, 2024. doi:10.1109/LCSYS.2024.3410631. arXiv:2403.03663.

[Capelli 2021] B. Capelli, H. Fouad, G. Beltrame, and L. Sabattini, "Decentralized Connectivity Maintenance with Time Delays using Control Barrier Functions," IEEE International Conference on Robotics and Automation (ICRA), 2021, pp. 1586-1592. doi:10.1109/ICRA48506.2021.9561066. arXiv:2103.12614.

[Chen 2021] Y. Chen, M. Jankovic, M. Santillo, and A. D. Ames, "Backup Control Barrier Functions: Formulation and Comparative Study," arXiv:2104.11332, 2021.

[Grover 2020] J. S. Grover, C. Liu, and K. Sycara, "Deadlock Analysis and Resolution for Multi-Robot Systems," Algorithmic Foundations of Robotics XIV (WAFR 2020). arXiv:1911.09146.

[Gurriet 2018] T. Gurriet, M. Mote, A. D. Ames, and E. Feron, "An Online Approach to Active Set Invariance," IEEE Conference on Decision and Control (CDC), 2018, pp. 3592-3599. doi:10.1109/CDC.2018.8619139.

[Jankovic 2018] M. Jankovic, "Control Barrier Functions for Constrained Control of Linear Systems with Input Delay," American Control Conference (ACC), 2018, pp. 3316-3321.

[Lee 2023] J. Lee, J. Kim, and A. D. Ames, "Hierarchical Relaxation of Safety-critical Controllers: Mitigating Contradictory Safety Conditions with Application to Quadruped Robots," IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS), 2023. doi:10.1109/iros55552.2023.10342094. arXiv:2305.03929.

[Mayya 2017] S. Mayya and M. Egerstedt, "Safe Open-Loop Strategies for Handling Intermittent Communications in Multi-Robot Systems," IEEE International Conference on Robotics and Automation (ICRA), 2017, pp. 5818-5823. doi:10.1109/ICRA.2017.7989683. Longer version: arXiv:1702.03466.

[Mikołajczyk 2026] J. Mikołajczyk, I. Rostkowski, B. Ogórkiewicz, S. Skierski, S. Opat, W. Rybak, M. Sczogiel, R. Pałys, J. Gogulski, B. Kościołek, A. Pijanowski, S. Kowalski, and M. Misiewicz, "Where Delay Compensation Belongs in a Decentralized Mean-Field-Game Swarm with a Control-Barrier Safety Filter," arXiv:2611.27540, 2026 (preprint, not peer reviewed).

[Molnar 2023] T. G. Molnar, A. K. Kiss, A. D. Ames, and G. Orosz, "Safety-Critical Control with Input Delay in Dynamic Environment," IEEE Transactions on Control Systems Technology. arXiv:2112.08445.

[Sah 2026] C. K. Sah and J. Keshavan, "Exact Feasibility Certification and Optimal Responsibility Allocation for Multi-Robot CBF Safety Filters," arXiv:2609.14935, 2026 (preprint).

[Srinivasan 2021] M. Srinivasan and S. Coogan, "Control of Mobile Robots Using Barrier Functions Under Temporal Logic Specifications," IEEE Transactions on Robotics, 2021. arXiv:1908.04903.

[Taylor 2022] A. J. Taylor, V. D. Dorobantu, R. K. Cosner, Y. Yue, and A. D. Ames, "Safety of Sampled-Data Systems with Control Barrier Functions via Approximate Discrete Time Models," arXiv:2203.11470, 2022.

[Usevitch 2023] J. Usevitch and D. Panagou, "Adversarial Resilience for Sampled-Data Systems Under High-Relative-Degree Safety Constraints," IEEE Transactions on Automatic Control, vol. 68, no. 3, pp. 1537-1552, 2023. doi:10.1109/TAC.2022.3157791. arXiv:2102.05014.


[Xie 2024] J. Xie, L. Hu, J. Qin, J. Yang, and H. Gao, "Safety-critical Control with Control Barrier Functions: A Hierarchical Optimization Framework," arXiv:2410.15877, 2024. Published in revised form, with a different title and author list, as J. Xie, L. Hu, Y. Tan, and J. Yang, "CBF-Based Hierarchical Quadratic Programs With Guaranteed Feasibility for Safety-Critical Systems," IEEE Transactions on Automation Science and Engineering, vol. 22, pp. 23687-23699, 2025, doi:10.1109/TASE.2025.3629713 (the journal version was not read).

[Zeng 2021] J. Zeng, B. Zhang, Z. Li, and K. Sreenath, "Safety-Critical Control using Optimal-decay Control Barrier Function with Guaranteed Point-wise Feasibility," American Control Conference (ACC), 2021. arXiv:2103.12375.

[Zhong 2026] Q. Zhong et al., "A Feasibility-Enhanced Control Barrier Function Method for Multi-UAV Collision Avoidance," arXiv:2603.13103, 2026.
