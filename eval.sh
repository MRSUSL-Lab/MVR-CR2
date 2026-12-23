# Example: NewYork satellite
python zeroshot.py --config newyork_sat --checkpoint checkpoints/mcr2_slots_long_model_NewYork-mixed_1e-05_64_sat_a1.0_L32_s8_epoch34_51.33.pth

# Other experiments:
# python zeroshot.py --config newyork_osm --checkpoint checkpoints/mcr2_slots_long_model_NewYork-mixed_1e-05_16_osm_a0.3_epoch35_59.17.pth
# python zeroshot.py --config brisbane_sat --checkpoint checkpoints/mcr2_slots_long_model_Brisbane-mixed_1e-05_64_sat_a1.0_L32_s8_epoch38_45.83.pth
# python zeroshot.py --config brisbane_osm --checkpoint checkpoints/mcr2_slots_long_model_Brisbane-mixed_1e-05_16_osm_a0.1_epoch37_47.33.pth
# python zeroshot.py --config tokyo_sat --checkpoint checkpoints/mcr2_slots_long_model_Tokyo-mixed_1e-05_64_sat_a1.0_L32_s8_epoch35_36.92.pth
# python zeroshot.py --config tokyo_osm --checkpoint checkpoints/mcr2_slots_long_model_Tokyo-mixed_1e-05_16_osm_a0.1_epoch31_37.00.pth
