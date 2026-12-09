"""Write level0.tlv (the two constant functions) for the recount.  usage: python3 mklevel0.py"""
import numpy as np
with open("level0.tlv", "wb") as f:
    f.write(b"TLV1"); np.array([0, 1], "<i4").tofile(f); np.array([2], "<i8").tofile(f)
    np.array([0, 1], "<u8").tofile(f); np.array([1, 0], "<i8").tofile(f)
print("level0.tlv written")
