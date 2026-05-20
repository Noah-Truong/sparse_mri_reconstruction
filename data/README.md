# Data

## phantom_data.mat

Multi-coil k-space data of a numerical phantom.

**Source:** Prof. Justin Haldar, Signal and Image Processing Institute,
University of Southern California — released as open educational MRI data.

**Format:** MATLAB `.mat` file containing variable `kData` of shape
`(Ny, Nx, Ncoils)` with complex k-space samples. The notebooks reduce coils
by sum-of-squares before reconstruction.

**Loading:**
```python
from scipy.io import loadmat
kdata = loadmat("data/phantom_data.mat")["kData"]
```
