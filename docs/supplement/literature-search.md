# Search scope for the literature claim (Appendix D, Table D1)

### D. Search scope for the literature claim

The claim that, to our knowledge, no study isolates what a fallback does once an age-enlarged margin without an upper limit has made the filter infeasible rests on the searches of Table D1 and a supplementary search described below: twenty queries in a general web search engine (summary-style results, limited to the United States) and six queries through the arXiv programming interface, followed by reading the papers that came up. The papers cited in Sections 1 and 5 were read in full, with these exceptions: Capelli et al. was checked against the original equation, Srinivasan and Coogan was read only in the section on prioritised barrier functions, Mayya and Egerstedt only where it bears on this work, and Xie et al. in the arXiv version (the journal version has a different author list and was not read); Wang et al. (2017) was read in Section IV, where the pairwise constraint is split between the two robots in proportion to their acceleration limits, α_i/(α_i+α_j), which gives half to each robot when the robots are identical; the same split is in the authors' open conference version (arXiv:1609.00651, Section III-B). Papers seen only as search summaries or abstracts were not relied on (for example a trust-based method, two input-delay methods, a relaxation-adaptive method and a recent communication-free navigation paper). A supplementary search added about ten Boolean queries on OpenAlex (titles and abstracts; age or delay with multi-robot barrier functions, infeasibility with slack, hierarchical or priority relaxation, fallback and backup, intermittent communication, deadlock, sporadic measurements) and web searches to check bibliographic data. It found the preprint of Mikołajczyk et al., which we cite, and no other study that combines an age-dependent margin, infeasibility and a fallback. Public code repositories were searched with five queries through the GitHub repository search interface, which returned only personal projects with at most 66 stars; Robotarium, cbfpy and CBFkit were looked up by name, and the code that was read is listed in Supplementary Material S4. Semantic Scholar's search endpoint was rate-limited and returned no result; Google Scholar and IEEE Xplore (paywalled) were not searched. The sampled-data, sporadic-measurement, input-delay, optimal-decay, deadlock and backup papers cited in Section 5 were read at the level of abstract, introduction and the passages bearing on this work, not their proofs; Jankovic (2018) and Gurriet et al. (2018) were seen only as bibliographic entries or abstracts and are cited without further description, and Mikołajczyk et al. was read in part. The search remains weakest for conference papers without an arXiv version or with no keyword in the abstract (CDC, ACC, IROS) and for languages other than English. Event-triggered barrier methods and the age-of-information literature were queried (searches b and d) but not read paper by paper. The result is therefore "not found within this scope", not "does not exist".

**Table D1.** The searches and what they returned.

<!-- BEGIN table D1 -->
| Search | Query (abbreviated) | What it returned |
|:---|:---|:---|
| web 1 | CBF stale neighbor information age-dependent safety margin multi-robot | Ballotta (prediction, not a margin) only |
| web 2 | delay-robust CBF infeasible QP fallback slack multi-agent communication delay | no paper combining age or delay, infeasibility and a fallback |
| web 3 | hierarchical relaxation CBF-QP multi-robot prioritized slack | Lee; Autenrieb |
| web 4 | communication outage packet loss decentralized CBF collisions experiments multi-robot | Mannucci; Mayya; Agarwal; no outage experiment on hardware with control barrier functions |
| web 5 | ROS 2 decentralized CBF multi-robot experiment latency DDS real robots | ROS 2 papers without delay measurements; middleware comparisons |
| web 6 | CBF safety filter soft buffer hard minimum distance two-tier | no direct hit; soft-minimum papers (a different concept) |
| web 7 | Mannucci Pallottino Pecora provably safe ... unreliable communication | centralised formulations |
| web 8 | lexicographic QP CBF infeasible priority hard soft multi-agent | Srinivasan and Coogan; Xie; a trust-based method (abstract only) |
| web 9 | CBF time-varying uncertainty bound grows with time since last update stale | single-robot robust methods with growing bounds; no multi-robot stale-data work |
| web 10 | decentralized multi-robot CBF Crazyflie OR TurtleBot hardware delay packet drop | Capelli; Ballotta; a hardware-prototyping framework (not a safety study) |
| web 11 | Conflict-Aware Safety Layer CASL CBF | only a re-hosted description with no authors or identifier; not used |
| web 12 | intermittent communication multi-robot safety CBF reachable set last received state | Book and Bradley (closest paper); Mayya and Egerstedt |
| web 13 | CBF communication delay multi-agent collision avoidance margin velocity times delay | Ballotta; Book and Bradley |
| web 14 | CBF-QP infeasible fallback stop emergency brake vs slack | Sah; Autenrieb; Zhong; no comparison of stopping against slack |
| web 15 | Mayya Egerstedt safe time horizon | Mayya and Egerstedt (long version) |
| web 16 | Molnar Kiss Ames Orosz input delay | Molnar et al., input delay (abstract level) |
| web 17 | Usevitch Panagou adversarial resilience ... TAC | bibliographic check of Usevitch and Panagou |
| web 18 | robust CBF tightened constraint infeasible relax back to nominal | Lee; a relaxation-adaptive method (search summary only, not read) |
| web 19 | multi-robot CBF packet loss neighbor dropout ghost obstacle last known position | Mannucci; Pan et al. (search summary only, not read) |
| web 20 | Lee Kim Ames hierarchical relaxation cited multi-robot extension | no multi-robot delay follow-up of Lee et al. |
| arXiv a | abs:"control barrier" AND abs:"communication delay" AND abs:"multi-robot" | 2 hits: Ballotta; Capelli |
| arXiv b | abs:"control barrier" AND (stale OR "age of information" OR outdated OR "information age") | 3 hits: Book and Bradley; Ballotta; one unrelated paper |
| arXiv c | abs:"control barrier" AND (infeasibility OR infeasible) AND (hierarchical OR priority OR prioritized OR lexicographic) | 6 hits: Maithani; Xie; Zhang; McQuinn; Lee; Srinivasan and Coogan |
| arXiv d | abs:barrier AND abs:"age of information" | 2 hits: Ballotta |
| arXiv e | abs:"control barrier" AND (packet loss/drop OR dropout OR intermittent communication) AND (multi-agent OR multi-robot OR swarm) | 1 hit: Book and Bradley |
| arXiv f | abs:"control barrier" AND (ROS2 OR "ROS 2") AND (multi-robot OR multi-agent OR swarm OR decentralized) | 2 hits: a centralised simulator and a sampling-based toolkit; neither measures communication degradation |

<!-- END table D1 -->
