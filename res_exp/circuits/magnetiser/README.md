# Example pulse driver

Generic capacitor-discharge H-bridge used as the driver for the switching cases R1 and R2. The netlist
carries placeholder values, not those of any real board.

| file | content |
|---|---|
| `magnetiser.cir` | hand-written SPICE netlist: four CLA100E1200HB thyristors (`XQ1`-`XQ4`) in an H-bridge, VO4258H opto-triac gate drive (`XU1`-`XU4`), crowbar diodes (`D1`-`D4`), RC snubbers. Placeholder values: RG = 1 kΩ, RLED = 220 Ω, RGK = 10 kΩ, RS = 100 Ω, CS = 10 nF. Nets `/VBUS`, `/COIL_A`, `/COIL_B`, `GND`, `/GP16`, `/GP17`, `/PICO_GND`. GP16 fires Q1 + Q4 (current `/COIL_A` to `/COIL_B`), GP17 fires Q2 + Q3. |
| `magnetiser.lib` | behavioural models: CLA100E1200HB SCR, VO4258H phototriac and DCROWBAR diode. |
| `extra.yaml` | parts the netlist does not contain: 780 µF bank, ESR 70 mΩ, 450 V pre-charge, 3.3 V / 200 µs gate pulse on GP16, coil nets, `.tran`, `.ic`, `.options`, saved vectors and a fixed 10 µH / 60 mΩ coil for regression. |

Use: `magsim.circuit.load_circuit("res_exp/circuits/magnetiser")` then `build_deck(...)`; the coil subcircuit
goes between `/COIL_A` and `/COIL_B` (no connector element exists in the netlist, so nothing is removed).
`tests/test_circuit.py` runs the nominal case through this folder (gate S1b). Replace the netlist and the
gate-drive values with your own driver to simulate your hardware.
