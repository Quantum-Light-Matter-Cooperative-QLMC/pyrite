# PyRITE Ferrite

Ferrite provides native CPU kernels for [PyRITE](https://pypi.org/project/pyrite-mc/).
Install the compatible wheel through the PyRITE extra:

```sh
python -m pip install --only-binary=pyrite-ferrite "pyrite-mc[ferrite]"
pyrite doctor
```

PyRITE selects native kernels according to the backend and workload. See the
[PyRITE installation guide](https://pyrite.readthedocs.io/en/latest/guides/getting-started.html#add-ferrite-cpu-acceleration)
for wheel coverage and troubleshooting.
