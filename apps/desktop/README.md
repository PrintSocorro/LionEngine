# LionEngine Desktop

Base opcional do desktop Windows em Qt 6 e QML. O CPU e a CUDA continuam independentes do Qt.

## Modos

- **Simulação**, padrão: respostas, carga e telemetria são fixtures explicitamente identificadas na interface.
- **Runtime real**: use `LION_DESKTOP_MODE=runtime`, `LION_TOKENIZER_DIR=<pasta com vocab.json e merges.txt>` e, opcionalmente, `LION_DESKTOP_BACKEND=cuda`.

O runtime real exige o commit LE-004-A e um GGUF Qwen3 local. A pasta do tokenizer precisa conter `vocab.json` e `merges.txt`.

## Build

O aplicativo só é incluído quando o CMake encontra Qt 6.5 ou mais novo com QML:

```powershell
cmake -S . -B out/desktop -G Ninja -DCMAKE_CXX_COMPILER=cl -DCMAKE_BUILD_TYPE=Release -DLION_ENABLE_DESKTOP=ON
cmake --build out/desktop --target lion_desktop lion_desktop_ui_tests
ctest --test-dir out/desktop -R desktop_ui_tests --output-on-failure
```

O teste de UI usa a plataforma `offscreen` e não abre uma janela visível.

## Limites desta entrega

- A UI não implementa inferência.
- O adaptador real encapsula `lion::runtime::GenerationSession` em um worker dedicado.
- O parser GGUF definitivo, a telemetria física de RAM/VRAM e as telas de Dashboard, Hardware, Configurações, Benchmark, API e Memória pertencem às entregas seguintes.
