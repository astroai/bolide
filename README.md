# bolide

Astronomical data at the speed of the hardware.

bolide plans which bytes of a file to read and which pixels to decode, and hands the work to the fastest kernel that is
proven correct. Archive files stay as they are, and every pixel equals CFITSIO's bit for bit. It does not depend on
PyTorch. torchfits, torchhdf5 and torchvisibility build on it.

This is phase 0: the contract, the core, and the gate that decides which engines are good.
