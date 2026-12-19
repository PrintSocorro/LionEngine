# Fundação da LionEngine

Use um prompt x64 do Visual Studio Build Tools com Git, CMake 3.24 ou superior e Ninja no PATH. Para os presets CUDA, use também um CUDA Toolkit com NVCC e acesso à GPU SM 8.6.

A partir da raiz do projeto, substitua `cpu-debug` por `cpu-release`, `cuda-debug` ou `cuda-release` para executar as demais configurações.

```powershell
cmake --preset cpu-debug
cmake --build --preset cpu-debug
ctest --preset cpu-debug --verbose
.\out\cpu-debug\lion_cli.exe --help
.\out\cpu-debug\lion_cli.exe --self-test
.\scripts\diagnostic.ps1 -OutputPath .\out\hardware.json -MeasureDisk
```

Os binários e diagnósticos ficam em `out/`. A opção `-MeasureDisk` grava e lê um arquivo descartável de 32 MiB no diretório do projeto, na unidade D:. O relatório diferencia a escrita com flush da leitura sujeita ao cache.
