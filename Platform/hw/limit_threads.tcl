# Synthesis helper processes take ~1.5 GB each; more than two of them exhaust
# a 16 GB machine and get killed.
set_param general.maxThreads 2
