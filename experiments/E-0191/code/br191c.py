"""br191c.py: br191.py with the cue-mass mixer of cue191.py (step 1b)"""
import br191, cue191
br191.MX.Mixer = cue191.CueMixer
br191.main()
