# handoff-linux — Contexto de retomada Linux/GitHub da LionEngine (LE-005)

Este diretório contém o contexto mínimo e suficiente para retomar o trabalho da fase 5 (LE-005 · Modelos maiores) da LionEngine em uma máquina Linux e/ou no GitHub, sem depender do ambiente Windows original nem dos agentes OpenBot locais.

**NÃO copie** para aqui: `%USERPROFILE%\OpenBot` (configurações/secrets dos agentes), credenciais, chaves, tokens, pesos GGUF (arquivos `.gguf`), diretórios de build (`out/`, `build/`), logs volumosos (`%LOCAL_LOG_ROOT%\*`, `%OPENBOT_AGENT_LOG_ROOT%\*`) nem binários. Estes itens ficam fora do Git por decisão do README do projeto.

**Não altere a `main` nem os 8 itens sujos locais da raiz Windows.** Este handoff é entregável para revisão: worktree + commit, sem push e sem avançar de fase.

---

## 1. Estado atual (main)

- **Commit HEAD:** `708b325` `docs(LE-005): registrar piloto diagnóstico 128-in/12-out na main 0d5005d`
- **Parentes diretos:** `0d5005d` → `c644069` → `c69f6ec` → `5c7bf52` → `0954916` → `a9f30ce`
- **Branch:** `main` (worktree `le-005-handoff-linux` criada a partir de `708b325`, detached HEAD)
- **Fase:** 5 (`Modelos maiores`) — `IN_PROGRESS`. Fase 6 **não aberta**. Push **proibido** sem autorização.
- **8 itens locais preservados na raiz Windows** (não estão nesta worktree e não devem ser tocados):
  - `M .team/tasks/LE-003.md`
  - `?? .team/handoffs/LE-003-F.md`
  - `?? .team/handoffs/LE-005-D-G1-integration-verification.md`
  - `?? .team/handoffs/LE-005-E0.md`
  - `?? .team/handoffs/LE-005-Q6-numeric.json`
  - `?? .team/handoffs/LE-005-Q6-numeric.md`
  - `?? .team/tasks/tasks.md`
  - `?? build_cpu_release.bat`

## 2. Fase 5 — o que está PASS e o que está pendente

### PASS (concluído e verificado)
- E0 · Cabeçalho MoE — commit `8ef8344` (contrato `qwen3moe`, 48 blocos, 128 especialistas/top-8, Q4_K/Q6_K).
- E1 · Router MoE puro — integrado (commits `3017217`, `729a645`); CTest focal pendente de evidência reconfigurada.
- E2 · Parser/layout compacto 3 eixos — integrado; CTest CPU 197/197 Debug e Release; smoke real limitado (até 2 tokens).
- E3 · Forward CPU MoE sintético — integrado (`0a870b6`); CTest 198/198 Debug e Release; teste `qwen3_moe_forward_synthetic` 6/6.
- Teste sintético multistep MoE (5 passos) — integrado (`cd5c700`); 1/1 PASS Debug e Release.
- Geração MoE / runtime / CLI — integrado (`2724523`); logger `--token-ids-stderr` (`3df9a1f`); CTest CPU 199/199 Debug e Release.
- LE-005-D geração (4B) — CPU Release 201/201, CUDA Release 242/242, 13/13 logits byte-idênticos com oráculo.
- G1 CUDA (projeção de saída Q6_K) — integrado na main (`d472f4f`); CPU 198/198, CUDA 248/248, oráculo 8/8 max_abs=0 RMSE=0.
- Q6_K decoder/parser — integrado; CTest CPU Release 196/196, CUDA 237/237.
- Parecer QA confirmado — captura CPU real (`5c7bf52`): 759.680 FP32 finitos, `max_abs=RMSE=0`, IDs `[73,11793,916,279,15678]`, Job 14 GiB, exit 0. Limitado a estes 5 vetores/prompt/config CPU.
- Piloto diagnóstico 128-in/12-out (pós-fix telemetry, QA PASS): load 412ms; prefill 571,17s (0,224 tok/s); decode 55,76s (0,197 tok/s, 11 decodes); 12/12 IDs; Job14 e guardrails abaixo limites. **Diagnóstico apenas, não benchmark oficial.**
- Revalidação pós-correção numérica E-CUDA-output (commit `0d5005d`): CPU=CUDA=oracle bit a bit nos 759.680 logits, 5 passos, IDs de referência, zero não-finitos, VRAM delta zero.

### Pendentes / NOT_RUN / gate aberto
- **Gate F (final da fase 5):** revisão independente QA + Manager, regressões, estabilidade e benchmarks documentados; aprovação antes da fase 6. **ABERTO.**
- Paridade numérica Engine-vs-oráculo no caso estreito (5 vetores, prompt fox/config CPU, GGUF `642a1eda…7790d`): PASS — `max_abs=RMSE=0`, IDs `[73,11793,916,279,15678]`, replay CPU/CUDA/oráculo no `output.weight`. Generalização para prompts/contextos/configurações mais amplos continua pendente (o exportador opt-in `--logits-f32` existe, mas a comparação RMSE/erro max ampliada ainda não foi realizada).
- Prompt e contexto maiores que o piloto 128-in/12-out (este já valida geração >5 tokens e contexto efetivo de 128; o 4096 configurado é o n_ctx do perfil, não um contexto realmente exercido).
- Offload CUDA completo (router/especialistas/atenção/KV continuam CPU; apenas `output.weight` offloadado neste corte).
- Benchmark oficial isolado (p128/128 estimado ~1220s, acima do timeout 900s; p512/2048 e 3 repetições incompletos).
- Contexto 4085-in timeout (sem 1º token em 900s).
- Determinismo repetido no 30B (apenas 1 corrida por configuração até agora).
- Pesos MoE (Qwen3-30B-A3B Q4_K_M, 18,55 GB, SHA-256 `642a1eda…7790d`) baixados e verificados em `F:`; vários runs reais estreitos ocorreram, mas ampla validação, contextos e benchmark seguem pendentes.
- Pesos 4B (Qwen3-4B Q4_K_M, 2,50 GB, SHA-256 `7485fe6f…fdf5`) em `out/model-cache/`.
- O teto de 4 GiB em `generation.cpp` (perfil denso) é uma proteção a preservar, não uma tarefa de remoção.

## 3. Commits isolados relevantes (para reaplicar/consultar no Linux)

| Commit | Descrição | Escopo |
|--------|-----------|--------|
| `8a0785c` | Add session-owned Q8_K GEMV worker pool | **NÃO integrado na main.** Candidato Q8 threading isolado: `CMakeLists.txt`, `apps/cli/*`, `architectures/qwen3/forward.cpp`, `benchmarks/qwen3/q8_k_row_parallel_bench.cpp`, `engine/include/lion/q8_k_row_parallel.hpp`, `engine/runtime/generation.cpp`, testes CLI/runtime/qwen3. 15 arquivos, +585/-164. Verificar ancestry no Linux antes de reaplicar; não forçar integração se houver conflito ou base divergente. |
| `ed2de4a` | Distinguish benchmark metrics from phase markers | Telemetry: `.team/handoffs/LE-005-benchmark-telemetry.md`, `tests/benchmark/harness-telemetry.test.ps1`, `tools/benchmark/moe-smoke-harness.ps1`. Corrigiu falso positivo `PhaseMarkerAvailability` do piloto 128-in/12-out. Não afirmar marcadores temporais internos. |

Esses commits **não estão** na `main` (`708b325`). Verificar ancestry no Linux antes de cherry-pick/fast-forward; não forçar integração se houver conflito ou base divergente.

## 4. Artefatos atuais (Windows) e o que localizar no Linux

### Artefatos Windows (referência; não copiar)
- Pesos 4B: `%PROJECT_ROOT%\out\model-cache\Qwen3-4B-Q4_K_M.gguf` (2.497.280.256 B, SHA-256 `7485fe6f11af29433bc51cab58009521f205840f5b4ae3a32fa7f92e8534fdf5`)
- Pesos MoE: armazenados em `F:` (18.556.686.240 B, SHA-256 `642a1eda167db5f55de673cbd19fd8b4aac69c766d01bdbeaf5820f457c7790d`)
- Logs smoke MoE: `%LOCAL_LOG_ROOT%\moe-smoke-run1-20261218-004934`, `%LOCAL_LOG_ROOT%\moe-smoke-run2-20261218-005021`
- Logs E-CUDA-output: `%LOCAL_LOG_ROOT%\le005-e-cuda-output-20261218-01-*` e `%LOCAL_LOG_ROOT%\le005-e-cuda-post-math-20261218-185912-*`
- Evidência oráculo: `le-005-e4-moe-oracle-method/out/moe-oracle-ctx4096-repeat/evidence.json` (worktree `le-005-e4-moe-oracle-method`, commit `63ec10e`)
- Logs brutos: `%OPENBOT_AGENT_LOG_ROOT%\moe-smoke-20261217-rerun` (**não copiar** — dentro de `%USERPROFILE%\OpenBot`)

### O que localizar/produzir no Linux
- O repositório GitHub ainda será criado pelo usuário; não assumir que já existe. Ao criá-lo, usar o commit `708b325` da `main` como base.
- Toolchain: GCC/Clang C++20, CMake ≥ 3.24, Ninja, CUDA Toolkit (se houver GPU NVIDIA compatível), GoogleTest/CTest.
- Pesos GGUF baixados localmente (4B e/ou MoE) com verificação de SHA-256; armazenar em disco rápido (SSD), caminho livre de escolha — não commitar pesos no Git.
- Diretório de builds fora da árvore (ex.: `out/`, `build/`), fora do Git via `.gitignore`.
- Scripts de benchmark/telemetry em `tools/benchmark/` e `tests/benchmark/` (adaptar do PowerShell `.ps1` para shell/bash no Linux).
- Handoffs em `.team/handoffs/LE-005-*.md` e tarefas em `.team/tasks/LE-005.md` (já no repositório).
- **Pastas, logs e modelos permanecem em disco externo:** mover/clonar o repositório Git não move `%LOCAL_LOG_ROOT%\*`, `out/model-cache\*` nem os pesos em `%MODEL_ROOT%\`. Esses dados ficam no disco original e não acompanham o clone.

## 5. Comandos e setup (conforme README.md do projeto; CMake mínimo 3.24)

No Linux, não herdar o compilador MSVC `cl` do Windows; usar GCC/Clang explicitamente. Inspecionar `CMakePresets.json` antes de usar presets.

Build base (sem CUDA; comandos explícitos, sem herdar toolchain Windows):
```
CC=gcc CXX=g++ cmake -S . -B out/linux-debug -G Ninja -DCMAKE_BUILD_TYPE=Debug -DBUILD_TESTING=ON
cmake --build out/linux-debug
ctest --test-dir out/linux-debug
```

Build com CUDA (SM 8.6, apenas se houver GPU NVIDIA compatível):
```
CC=gcc CXX=g++ cmake -S . -B out/linux-cuda-release -G Ninja -DCMAKE_BUILD_TYPE=Release -DLION_ENABLE_CUDA=ON -DBUILD_TESTING=ON
cmake --build out/linux-cuda-release
ctest --test-dir out/linux-cuda-release
```

Focados LE-005 (exemplo, ajustar nomes de teste no Linux):
```
ctest --test-dir out/linux-debug -R "qwen3_moe_forward_synthetic|qwen3_moe_router_synthetic|qwen3_forward_synthetic"
```

Build CPU primeiro; CUDA somente após profiling dos gargalos medidos (README seção 4 e 10). Houve execuções reais estreitas de 4B e 30B (carregamento/inferência limitadas a prompts/config curtos, com IDs e logits verificados no caso estreito); faltam validação ampla, contexto/geração longa, benchmark oficial e offload completo (router/especialistas/atenção/KV continuam CPU; apenas `output.weight` offloadado neste corte). Esses casos seguem `NOT_RUN` até aquisição aprovada e execução no hardware alvo.

Regras do projeto (README):
- Não usar Ollama, llama.cpp, GGML ou PyTorch como motor (apenas referência/oráculo externo).
- Primeira versão exclusivamente desktop; sem Android/Mali/Vulkan mobile/NPU.
- C++20, CMake + Ninja + MSVC (Windows) / GCC-Clang (Linux), CUDA SM 8.6 quando aplicável.
- GGUF como formato de distribuição inicial; parser próprio com validação.
- Testes: GoogleTest/CTest; Python/Transformers somente para referência offline de desenvolvimento.
- Sem push sem autorização; worktrees isoladas; nenhum merge na `main` sem revisão e testes.

## 6. Instruções de restrição (guardrails)

- **Não fazer push** para o GitHub remoto sem autorização explícita.
- **Não avançar para a fase 6** (Qwen4). Fase 6 não está aberta.
- **Não mexer nos guardrails:** limite de Job Object 14 GiB, preflight de memória, teto de 4 GiB para perfil denso, tolerâncias já documentadas (`|Δ| ≤ 2e-4 + 1e-5 × |ref|`, RMSE ≤ 5e-5), não alterar limites de memória nem timeout fixo de 900s.
- **Não integrar código de produção** sem revisão e testes; alterações futuras usam worktrees isoladas.
- **Não copiar** `%USERPROFILE%\OpenBot`, credenciais, GGUF, builds ou logs volumosos.

## 7. Estado recente — pilotos e métricas (diagnóstico, não benchmark oficial)

| Piloto | Config | Resultado | Observação |
|--------|--------|-----------|------------|
| Serial fox128/12 | QA PASS | prefill 571,17s (0,224 tok/s) | Diagnóstico apenas |
| 6-thread candidato 128/12 | QA PASS limitado | prefill 133,453s / decode 13,768s; 12 IDs iguais ao serial | Apenas IDs, sem comparação de logits |
| Warmup 128/128 6-thread | concluído | 291,92s | Sucesso; usado como baseline de warmup |
| Repeat preflight (repeat1) | falhou | 20,14 GiB de RAM livre no baseline; déficit calculado ~1,15 GiB da reserva do loader; série parada | Medir RAM/commit livre antes de cada carga real |
| Contexto 4085-in | timeout | sem 1º token em 900s | Contexto longo NOT_RUN |
| Benchmark oficial repetição | incompleto | p128/128 ~1220s é projeção serial baseada no piloto (acima do timeout 900s); warmup 6-thread p128/128 concluiu 291,92s; repeat1 bloqueado por memória | Próxima tentativa condicionada a memória suficiente; não afirmar impossibilidade geral por timeout |

**IDs de referência (fox, GGUF `642a1eda…7790d`, 5 passos):** `[73, 11793, 916, 279, 15678]`. Igualdade de IDs **não prova** paridade de logits com llama.cpp nem correção geral.

## 8. Riscos

- **Memória:** o GGUF MoE tem ~17,28 GiB mapeado; o preflight pode recusar conforme RAM/commit livres no momento. A medição anterior de 17,99 GiB de RAM livre (estado antigo da sessão Windows) frente aos 17,28 GiB do arquivo não permite presumir uma cópia privada integral segura com KV e buffers no Linux; medir a memória atual antes de qualquer carga real. Planejar mapeamento e offload antes de teste real.
- **Preflight margin:** repeat preflight falhou por falta de ~1,15 GiB de margem (guard do loader). Medir RAM livre e commit livre novamente antes de qualquer carga real; preflight é momentâneo.
- **Paridade numérica:** CPU=CUDA bit a bit no caso estreito (`output.weight` apenas), com `max_abs=RMSE=0` nos 5 vetores/prompt fox/config CPU (IDs `[73,11793,916,279,15678]`). Fora do caso estreito, comparação numérica Engine-vs-oracle não foi executada (o exportador opt-in `--logits-f32` existe, mas a comparação ampliada ainda não foi realizada); não declarar paridade numérica com llama.cpp nem correção geral.
- **Determinismo MoE não provado:** apenas 1 corrida por configuração; kernel/threads não configuráveis.
- **Events.json:** retém só o último evento e não guarda exe/model paths; correlação vem de hash/binário e relato DevOps.
- **Prompt tem CRLF:** usar bytes exatos em comparação (`efbbbf54686520717569636b2062726f776e20666f780d0a`).
- **Job 20 GiB:** falhou em preflight (sem carregar modelo); QA não aprova mudar o limite de 14 GiB.
- **Segurança:** MoE GGUF não varrido por antivírus/VirusTotal no host (informativo, baixa severidade — PAIT-GGUF-100: template Jinja no tokenizer, sem padrões maliciosos conhecidos). Confiar na origem e renderizar em sandbox.
- **OpenBot agents settings não migram via git:** as configurações dos agentes (GPTs atribuídos, chaves de API, conexões MCP, vault de logins/cards) ficam no OpenBot da máquina original e **não são versionadas** no repositório Git. Ao retomar no Linux/GitHub, reconfigurar agentes/OpenBot localmente; não assumir que settings, inbox ou memorias persistentes acompanham o clone do repositório.

## 9. Próximos passos verificáveis (para quem retomar)

1. Confirmar `git log --oneline -3` mostra `708b325` como HEAD.
2. Restaurar/verificar pesos GGUF (SHA-256) e medir RAM/VRAM livres.
3. Reconfigurar build CMake no Linux (CPU primeiro, CUDA se houver GPU).
4. Rodar CTest focal: `qwen3_moe_forward_synthetic`, `qwen3_moe_router_synthetic`, `qwen3_forward_synthetic`.
5. (Não repetir o piloto diagnóstico 128-in/12-out: já concluído com 12 IDs iguais ao serial.) Se precisar revalidar, apenas se hardware disponível; marcar `NOT_RUN` caso contrário.
6. Implementar dump opt-in de logits e comparação numérica com tolerâncias vigentes.
7. Repetir benchmark p128/128 somente se houver memória atual suficiente: 4 runs sequenciais, stop em falha, medir RAM/commit antes de cada run. Só então considerar p512/2048.
8. Executar QA, CUDA/offload, contexto/geração longa, benchmark e gate F (revisão independente QA + Manager).
9. Apenas após aprovação do gate F, considerar fase 6 (não agora).

---

**Entregável:** worktree `.worktrees/le-005-handoff-linux` (commit em `handoff-linux/README.md`), base `708b325`, sem push, sem fase 6, main e 8 itens locais intocados. Aguardar revisão do Documentation agent / Manager antes de qualquer ação adicional.
