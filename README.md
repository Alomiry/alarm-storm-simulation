# alarm-storm-simulation

Code for my paper "Network or Processor? Locating the Bottleneck in IoT Alarm Storms" (2026).

```
pip install -r requirements.txt
python alarm_storm_sim_simple.py
python figures.py
python simpy_check.py
```

Output files are named after the paper: `table3_tipping_points.csv`, `table4_welch.csv`, `table6_sensitivity.json`, `results.csv` (Tables IV and V), `fig2_delay.png`, `fig3_deadline.png`. Seeds: 2026, 11, 21.
