# vLLM Project Context

## Project Overview

vLLM is a fast and easy-to-use library for Large Language Model (LLM) inference and serving, originally developed at UC Berkeley's Sky Computing Lab. The project is now a community-driven initiative under the PyTorch Foundation.

**Key Features:**
- **PagedAttention**: Efficient management of attention key and value memory
- **Continuous Batching**: Optimized request processing
- **High Performance**: CUDA/HIP graph execution, FlashAttention integration
- **Multi-Platform Support**: NVIDIA GPUs, AMD GPUs/CPUs, Intel CPUs/TPUs, AWS Neuron
- **Quantization Support**: GPTQ, AWQ, FP8, INT4/INT8, AutoRound
- **OpenAI-Compatible API**: Drop-in replacement for OpenAI API
- **Distributed Inference**: Tensor, pipeline, data, and expert parallelism
- **Multi-Modal Support**: Vision-language models, embedding models
- **LoRA Support**: Multiple LoRA adapters simultaneously

## Architecture

**Mixed Python/C++ Project:**
- **Python Core**: High-level orchestration, model management, API serving
- **C++/CUDA**: Performance-critical kernels, memory management, GPU operations
- **Build System**: setuptools + cmake + ninja for Python wheels
- **Python Support**: 3.9-3.12

## Building and Running

### Installation
```bash
# Install from PyPI
pip install vllm

# Install from source
pip install -r requirements/build.txt
pip install -e .
```

### Development Setup
```bash
# Install development dependencies
pip install -r requirements/lint.txt
pip install -r requirements/test.txt

# Install pre-commit hooks
pre-commit install

# Build extension modules (if modifying C++/CUDA)
python setup.py build_ext --inplace
```

### Key Commands
```bash
# Run LLM inference (CLI)
vllm serve MODEL_NAME

# Run API server
python -m vllm.entrypoints.openai.api_server --model MODEL_NAME

# Run tests
pytest tests/

# Type checking
tools/mypy.sh 0 "local"

# Code formatting (handled by pre-commit)
pre-commit run --all-files
```

## Development Conventions

### Code Quality Tools
- **Formatting**: yapf (Python), clang-format (C++/CUDA)
- **Linting**: ruff (Python), shellcheck (shell scripts)
- **Type Checking**: mypy across Python 3.9-3.12
- **Import Sorting**: isort
- **Spelling**: typos
- **Documentation**: markdownlint

### Pre-commit Workflow
All commits automatically run:
1. Code formatting and linting
2. Type checking (local Python version only)
3. SPDX header verification
4. Import restrictions (no direct `import triton`, no `pickle` imports)
5. Lazy imports validation
6. Git commit sign-off enforcement

### Testing Strategy
- **Unit Tests**: pytest with markers for different test categories
- **Model Tests**: Comprehensive model support validation
- **Integration Tests**: API server and distributed execution
- **Hardware Tests**: CPU, GPU, TPU, Neuron-specific testing

### Contribution Requirements
- All code must include SPDX headers
- Commits require sign-off (`Signed-off-by: ...`)
- New features need comprehensive tests
- Documentation updates required for API changes
- Follow existing code style and naming conventions

## Project Structure

### Core Components
- `vllm/engine/` - Main inference engine orchestration
- `vllm/core/` - Core data structures and interfaces
- `vllm/executor/` - Execution backends (GPU, CPU, distributed)
- `vllm/worker/` - Worker process management
- `vllm/attention/` - Attention mechanisms and PagedAttention
- `vllm/model_executor/` - Model loading and execution

### Platform Support
- `vllm/platforms/` - Hardware abstraction layer
- `vllm/csrc/` - C++/CUDA source code
- `vllm/triton_utils/` - Triton kernel utilities

### Features & Extensions
- `vllm/lora/` - LoRA adapter support
- `vllm/multimodal/` - Multi-modal model support
- `vllm/distributed/` - Multi-GPU/cluster execution
- `vllm/entrypoints/` - CLI tools and API servers
- `vllm/plugins/` - Plugin system for extensions

### Development & Tools
- `tools/` - Development scripts and utilities
- `tests/` - Test suite with comprehensive coverage
- `examples/` - Usage examples and templates
- `docs/` - Documentation source
- `benchmarks/` - Performance benchmarks

### Configuration
- `vllm/config.py` - Central configuration management
- `requirements/` - Dependency specifications by platform
- `pyproject.toml` - Project metadata and tool configuration

## Performance Considerations

### Memory Optimization
- PagedAttention for KV cache management
- Continuous batching to maximize GPU utilization
- Prefix caching for repeated prefixes
- Memory-efficient quantization methods

### Execution Optimization
- CUDA/HIP graphs for kernel fusion
- Speculative decoding for faster inference
- Chunked prefill for long prompts
- Custom CUDA kernels for attention operations

## Hardware Support Matrix

**Primary**: NVIDIA GPUs (CUDA)
**Secondary**: AMD GPUs/CPUs (ROCm/HIP)
**Experimental**: Intel CPUs/TPUs, AWS Neuron, PowerPC

## Key Design Patterns

1. **Lazy Imports**: Heavy dependencies imported only when needed
2. **Plugin Architecture**: Extensible system for custom operators
3. **Async Processing**: Non-blocking request handling
4. **Memory Pooling**: Efficient GPU memory management
5. **Configuration-Driven**: Centralized configuration system

## Testing Guidelines

- Use appropriate pytest markers (`cpu_model`, `distributed`, etc.)
- Include both functional and performance tests
- Test across multiple hardware backends when applicable
- Validate against reference implementations
- Include integration tests for API endpoints

## Documentation Standards

- API docs use Google-style docstrings
- Include examples in docstrings
- Update README.md for user-facing changes
- Use type hints consistently
- Document configuration options with defaults