# Bundled demo data

| File | Source | License | Target |
|---|---|---|---|
| `cmapss_fd001.csv.gz` | NASA C-MAPSS turbofan engine degradation simulation, training file FD001 (Saxena et al., PHM 2008, doi:10.1109/PHM.2008.4711414) | public domain (NASA) | remaining useful life of at most 30 cycles |
| `occupancy.csv.gz` | UCI Occupancy Detection (Candanedo and Feldheim, Energy and Buildings 112, 2016, doi:10.1016/j.enbuild.2015.11.071; dataset doi:10.24432/C5X01N) | CC BY 4.0 | room occupied 15 minutes ahead (empty where not available) |

Both files were built by `tools/buat_data_demo.py` in the source repository.
