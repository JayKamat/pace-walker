"""Safety: limits no price can buy past (deck SAFETY, slides 58-60). Owners: both.

- hard keep-out zones: never routed through, whatever the cost
- unknown terrain (DBSCAN noise, lidar holes): flagged, never priced
- every result labelled "simulation only"
"""

SIM_ONLY_LABEL = "simulation only"
