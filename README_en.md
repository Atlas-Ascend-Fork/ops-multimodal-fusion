# ops-multimodal-fusion

English | [简体中文](./README.md)

ops-multimodal-fusion is a PyTorch custom operator library built on AscendC. It implements high-performance NPU operators using fast kernel launch (`<<<>>>` direct invocation) and compiles into a Python wheel package for direct installation and use.

## Version Compatibility

The CANN version verified against this repository is as follows:

| CANN Version | Release Date | Branch |
| --- | --- | --- |
| [CANN 9.0.0](https://www.hiascend.com/developer/download/community/result?module=cann&cann=9.0.0) | `2026/04/30` | master |

Select the corresponding `.run` installation packages from the link above based on your CPU architecture and product model. Both the **Toolkit package** and the **Ops package** must be installed for this repository.

The installation package naming format is as follows:

- Toolkit package:
  - `Ascend-cann-toolkit_${cann_version}_linux-aarch64.run`
  - `Ascend-cann-toolkit_${cann_version}_linux-x86_64.run`
- Ops package:
  - `Ascend-cann-${soc_name}-ops_${cann_version}_linux-aarch64.run`
  - `Ascend-cann-${soc_name}-ops_${cann_version}_linux-x86_64.run`

1. **Install the CANN Toolkit Package**

    ```bash
    # Ensure that the installation package has execute permission.
    chmod +x Ascend-cann-toolkit_${cann_version}_linux-${arch}.run
    # Run the installation command.
    ./Ascend-cann-toolkit_${cann_version}_linux-${arch}.run --install --force --install-path=${install_path}
    ```

    - `${cann_version}`: Installation package version, which is `9.0.0` here.
    - `${arch}`: CPU architecture, such as `aarch64` or `x86_64`.
    - `${install_path}`: Target installation path, which is `/usr/local/Ascend` by default.

2. **Install the CANN Ops Package**

    Install the Ops package into the same directory as the Toolkit package, and select the Ops package matching your product model.

    ```bash
    # Ensure that the installation package has execute permission.
    chmod +x Ascend-cann-${soc_name}-ops_${cann_version}_linux-${arch}.run
    # Run the installation command.
    ./Ascend-cann-${soc_name}-ops_${cann_version}_linux-${arch}.run --install --force --install-path=${install_path}
    ```

    - `${soc_name}`: NPU product model name selected based on your actual hardware, such as `950` or `910b`.

3. **Configure Environment Variables**

   After installation completes, run:

    ```bash
    source ${install_path}/cann/set_env.sh
    ```

   Replace `${install_path}` with the actual installation directory of the Toolkit package, for example `/usr/local/Ascend` or `${HOME}/Ascend`.

## Building and Installing the Repository

### Environment Deployment

For details, refer to [Environment Deployment](docs/zh/install/quick_install.md).

### Building

```bash
bash build.sh
```

This script runs the following steps in sequence: install build dependencies → clean previous builds → build the wheel package. **It neither installs the package nor runs tests automatically.** At completion, it prints the absolute path to the wheel package along with ready-to-copy installation and test commands.

To specify the SoC type (`ascend950` by default):

Visit the [CANN Download Center](https://www.hiascend.com/cann/download), copy the hardware query command as prompted on the page, and run it in your current environment to obtain the chip ID. Enter the chip ID on the official page and press Enter to obtain the product name. Pass the corresponding `${soc_version}` value based on your actual product as follows.

- Atlas A2 training products/Atlas A2 inference products: `ascend910b`
- Atlas A3 training products/Atlas A3 inference products: `ascend910_93`
- 950 products: `ascend950`

```bash
bash build.sh --soc=${soc_version}
```

The build artifact is `dist/ops_multimodal_fusion-1.0.0+<soc_version>-cp<python_version>-cp<python_version>-linux_*.whl` (for example, `ops_multimodal_fusion-1.0.0+ascend950-cp310-cp310-linux_aarch64.whl`).

### Installation

> **Precautions**: Do not run pip install inside the source directory; otherwise, uninstallation issues may occur.

```bash
(cd /tmp && pip install /path/to/dist/ops_multimodal_fusion-*.whl --force-reinstall --no-deps)
```

## Testing

```bash
pytest tests/ -v
```

## API Usage

Using the abs operator as an example:

```python
import torch
import torch_npu
import ops_multimodal_fusion

x = torch.randn(32, 64).npu()
result = torch.ops.ops_multimodal_fusion.abs(x)
```

## Supported APIs

For details, refer to [Supported APIs](docs/zh/op_support_list.md).

## Development Guide

For details, refer to [Development Guide](docs/development.md).

## Related Information

- [Quick Start](docs/QUICKSTART.md)
- [Directory Structure](docs/dir_structure.md)
- [API List](docs/zh/api_list.md)
- [Contribution Guide](CONTRIBUTING.md)
- [Security Statement](SECURITY.md)
- [License](LICENSE)
- [SIG](https://gitcode.com/cann/community/tree/master/CANN/sigs/ops-basic)

-----

- **Issue Feedback**: Submit issues on GitCode [Issues](https://gitcode.com/cann/ops-multimodal-fusion/issues).
- **Community Discussion**: Join discussions on GitCode [Discussions](https://gitcode.com/cann/ops-multimodal-fusion/discussions).
