| Level | Method | Seed | Test wins (256 games) | Steps to 90% wins | Reverse curriculum at the end |
|---|---|---|---|---|---|
| Cooperative level 1 | Shared PPO | 1 | 0% | never (20M) | 92% |
| Cooperative level 1 | Shared PPO | 2 | 100% | 16.1M | 100% |
| Cooperative level 1 | IPPO | 1 | 0% | never (20M) | 56% |
| Cooperative level 1 | IPPO | 2 | 0% | never (20M) | 85% |
| Cooperative level 1 | MAPPO | 1 | 0% | never (20M) | 88% |
| Cooperative level 1 | MAPPO | 2 | 0% | never (20M) | 100% |
| Solo level 1 | Shared PPO | 1 | 100% | 12.8M | 100% |
| Solo level 1 | Shared PPO | 2 | 100% | 3.4M | 100% |
| Solo level 1 | IPPO | 1 | 0% | never (20M) | 88% |
| Solo level 1 | IPPO | 2 | 0% | never (20M) | 94% |
| Solo level 1 | MAPPO | 1 | 100% | 3.4M | 100% |
| Solo level 1 | MAPPO | 2 | 100% | 2.8M | 100% |

Every run starts from the network its method had after lesson 37 and trains for 20M steps. "Reverse curriculum at the end" is how far the start positions had moved from the door back to the real start (100% = the real start).
