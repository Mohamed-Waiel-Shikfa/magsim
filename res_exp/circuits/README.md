# Circuit snapshots

`magnetiser/` is a generic example pulse driver, the circuit the reference switching scenarios run. It is a
textbook capacitor-discharge H-bridge with placeholder component values. It is not the author's board.

- `magnetiser.cir`: the example netlist: four thyristors (SCR) in an H-bridge, opto-triac gate drive,
  RC snubbers and crowbar diodes. Gate resistors RG1-RG4 = 1 kΩ, LED resistors RLED1-RLED4 = 220 Ω,
  gate-cathode resistors 10 kΩ, snubbers 100 Ω + 10 nF. All values are placeholders.
- `magnetiser.lib`: behavioural device models (CLA100E1200HB thyristor, VO4258H opto-triac, VS-60EPS12
  diode), fitted to datasheet numbers.
- `magnetiser_regen.lib`, `magnetiser_regen_optodelay.lib`: the same models with a latching
  (regenerative) thyristor, and optionally a realistic opto turn-on delay. Why they exist and what they
  change is in `README_regen.md`.
- `extra.yaml`: the parts the netlist does not contain: the 780 µF bank with its ESR, the Pico gate
  pulse, the isolated ground. It also holds the coil nodes and a fixed reference coil for regression tests.
- `README.md`: what each file is.

To simulate your own driver, add a folder like this one with your netlist (any SPICE `.cir`, or export a
KiCad schematic with `kicad-cli`), or point a scenario straight at a schematic with
`circuit: {schematic: path.kicad_sch, ...}` (see the top-level README).
