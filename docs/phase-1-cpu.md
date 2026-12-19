# Operadores CPU FP32

A biblioteca `lion_cpu_ops` contém soma elemento a elemento, multiplicação matricial em ordem de linhas RMSNorm com escala, SiLU e softmax estável. Os cabeçalhos públicos ficam em `engine/include/lion/`.

O código informa dimensões inválidas, valores não finitos ou estouro de FP32. Soma e RMSNorm aceitam os casos em memória compartilhada documentados no cabeçalho. Os diagnósticos numéricos medem o erro de arredondamento da acumulação em dupla precisão para a saída FP32. Os testes usam referências calculadas separadamente.

Os presets CPU usam GoogleTest 1.14.0. Se um pacote compatível estiver instalado, o CMake o reutiliza. Caso contrário, obtém a revisão fixada para executar os testes. Para usar uma cópia local da revisão fixada e rodar sem rede:

```powershell
cmake --preset cpu-debug -DFETCHCONTENT_SOURCE_DIR_GOOGLETEST="<caminho local do fonte>"
cmake --build --preset cpu-debug
ctest --preset cpu-debug
```

Use `cpu-release` para executar as mesmas verificações com otimização. Com `-DBUILD_TESTING=OFF`, a biblioteca é compilada sem GoogleTest.
