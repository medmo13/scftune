# Installation

Requires Python `>= 3.10`, `numpy>=1.23`, `hyperopt>=0.2.7`, and `future>=0.18.3`.

=== "Standard Install"

    ```bash
    pip install "git+https://github.com/medmo13/scftune.git"
    ```

=== "With PySCF Support"

    ```bash
    pip install "git+https://github.com/medmo13/scftune.git#egg=scftune[pyscf]"
    ```

=== "Editable Development"

    ```bash
    git clone https://github.com/medmo13/scftune.git
    cd scftune
    pip install -e ".[dev,pyscf]"
    ```

Check available DFT solvers on `PATH`:

```bash
scftune backends
```
