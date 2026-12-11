# Regenerative thyristor model (task 6)

`magnetiser.lib` models the CLA100E1200HB as a gate-controlled conductance: it conducts as soon as the gate
drive rises and needs that drive to keep conducting. With the example driver's anode-fired gate (RG = 1 kΩ
from the anode, through the VO4258H, to the gate) conduction collapses V_AK, the gate current stops at 33 mA
and both thyristors sit partly on (V_AK ≈ 34 V at 55 µs): I_pk = 1701 A and the bank keeps 126 V (10 µH /
60 mΩ test coil). All driver values are placeholders (see `README.md`).
A real thyristor fires after the gate-controlled delay and then latches regeneratively while I_A > I_H.

| file | content |
|---|---|
| `magnetiser_regen.lib` | same subcircuit names and pins; VO4258H and DCROWBAR unchanged; CLA100E1200HB rewritten as a latch |
| `magnetiser_regen_optodelay.lib` | as `magnetiser_regen.lib` plus a charge-control VO4258H turn-on delay |

Parameters (Littelfuse/IXYS CLA100E1200HB rev. 20210601d; page/table cited in the `.lib` comments):
I_GT = 40 mA (p.2, 25 °C), I_L = 150 mA, I_H = 100 mA (p.2), gate-controlled delay shaped on p.5 Fig. 5
(t_gd ≈ 1.0 µs + 3.3 µs·(45 mA/(I_G − I_GT))^1.55; 2.1 + 1.0 µs at I_G = 100 mA), on-state refitted to the p.2
table at 25 °C (1.37 V at 100 A, 1.78 V at 200 A; 3.83 mΩ slope, extrapolated to kA: an assumption), off-state
1e-8 S (p.2 leakage). No forward current flows until the latch state crosses its threshold, so V_AK stays high
while the gate charges.

Results (example driver + fixed 10 µH / 60 mΩ coil, 450 V; `tests/test_switching.py`, `tests/test_circuit.py`):

| model | RG | I_pk | bank after | note |
|---|---|---|---|---|
| original | 1 kΩ | 1701 A | 126.1 V | partly on, I_G max 33 mA |
| regenerative | 1 kΩ | 1959 A | 0.1 V | fires ~2 µs after GP16, V_AK ≈ 1.6 V at 15 µs |
| regenerative | 3.3 kΩ | 1959 A | 0.1 V | I_G max 68 mA |
| regenerative + opto delay | 1 kΩ | 1959 A | 0.1 V | fires ~21 µs later |

Minimum firing voltage (anode-fired): I_G = (V_AK − V_GK − V_triac)/RG − V_GK/RGK must exceed I_GT, i.e.
V_AK ≳ I_GT·RG + 1.1 V + 0.3 V + 2.4 V per thyristor. Before firing the two thyristors of a diagonal share
the bus through the snubbers, so the bus needs twice that: RG = 1 kΩ gives ≈ 88 V (simulated: 80 V does not
fire, 90 V does); RG = 3.3 kΩ gives ≈ 272 V (to fire inside the 200 µs gate pulse I_G must exceed ~44 mA:
270–280 V does not fire, 300 V fires after ~100 µs, 350 V after ~25 µs).

The user decides which model represents the real driver; reference scenarios default to `magnetiser_regen.lib`,
`scenarios/switch_r1_n52_foil_origlib.yaml` runs R1 with the original model.
