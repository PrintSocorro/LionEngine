# Testes do núcleo BPE, LE-001-C1

## Escopo implementado

- Leitura de `vocab.json` e `merges.txt` no formato byte-level BPE versão 0.2, sem bibliotecas externas no runtime.
- Seletor explícito `BpeVariant::qwen2` e `BpeVariant::qwen3`. Nesta etapa as duas variantes usam o mesmo núcleo, sem declarar paridade de texto completo.
- `encode_segment`: UTF-8 para bytes, alfabeto byte-to-Unicode, escolha do merge de menor rank e aplicação simultânea da esquerda para a direita.
- `encode_special`: consulta exata de especiais, sem procurar especiais dentro de texto comum.
- `decode`: junção dos bytes antes da validação UTF-8, inclusive quando uma sequência multibyte está dividida entre IDs.
- Erros explícitos com `TokenizerError` em Debug e Release para UTF-8 inválido, IDs desconhecidos, dados truncados, duplicidades, merges inconsistentes e colisões de especiais.

Não há tolerância numérica: todos os resultados são inteiros e exatos.

## Fronteira da subetapa

```text
texto completo
    |
    | NFC, regex Qwen e separação de especiais: ainda não implementados
    v
segmentos já separados --> encode_segment --> IDs --> decode --> UTF-8
                              ^
especial exato --> encode_special
```

A API não executa normalização NFC, regex de pré-tokenização, template de conversa, detecção automática de especiais nem inserção de BOS/EOS. `decode` rejeita bytes UTF-8 inválidos; a política `errors="replace"` da referência Python ainda não foi reproduzida.

**A paridade com Qwen3 não foi medida em C1.** Os IDs da fixture são sintéticos e não são IDs do modelo Qwen3. C2 deve carregar os arquivos oficiais completos, implementar ou delimitar a segmentação real e comparar tokens, IDs e decode com um oráculo Transformers fixado. Também deve cobrir NFC, contrações, números, espaços, quebras de linha, especiais e textos reais.

## Fixture sintética reproduzível

- `fixtures/vocab.json`: 269 entradas. Os IDs 0 a 255 representam bytes e os IDs 256 a 268 representam merges.
- `fixtures/merges.txt`: 13 regras, incluindo pares repetidos, sobreposição e múltiplas rodadas.
- `fixtures/vectors.tsv`: 17 vetores com entrada em hexadecimal e IDs esperados explícitos. Inclui vazio, NUL, `aaa`, `aaaa`, `ababc`, espaços, acento composto e decomposto, emoji e quebras de linha.
- `generate_synthetic_fixture.py`: gerador offline somente com a biblioteca padrão do Python. Ele recalcula os vetores com um BPE independente do código C++ e falha se os IDs explícitos divergirem.
- `fixtures/SHA256SUMS.txt`: hashes dos três arquivos de dados.

Para regenerar sem downloads:

```powershell
python tests/tokenizer/generate_synthetic_fixture.py
```

Hashes desta revisão da fixture:

```text
9bfad6dcde725ca479bf99fe2058aba16e2546b1c067d476912a49d707c8ed7d  vocab.json
b632e628904f766851902a772af2121863a50cb08544ea8d8a1fc373ca9eb6a0  merges.txt
eb4e728e20057714efdffd9f6efd49142d508b8276585472f3bd194c920a71b2  vectors.tsv
```

A fixture é original do LionEngine e não contém dados copiados do Qwen. O alfabeto byte-to-Unicode segue o algoritmo GPT-2/Qwen2, licenciado sob Apache License 2.0.

## Build standalone MSVC x64

Executar na raiz da worktree. Os comandos usam somente MSVC e o código desta pasta, sem GoogleTest ou CMake. O executável de teste não usa `assert`, portanto as mesmas 151 verificações permanecem ativas com `NDEBUG`.

### Debug

```powershell
New-Item -ItemType Directory -Force -Path "out/tokenizer/debug" | Out-Null
$compile = '"C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\Common7\Tools\VsDevCmd.bat" -arch=x64 -host_arch=x64 && cl /nologo /std:c++20 /EHsc /W4 /WX /utf-8 /Od /Zi /MTd /Iengine/include engine/tokenizer/tokenizer.cpp tests/tokenizer/test_tokenizer.cpp /Foout/tokenizer/debug/ /Feout/tokenizer/debug/test_tokenizer.exe'
cmd.exe /d /s /c $compile
out/tokenizer/debug/test_tokenizer.exe tests/tokenizer/fixtures
```

### Release

```powershell
New-Item -ItemType Directory -Force -Path "out/tokenizer/release" | Out-Null
$compile = '"C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\Common7\Tools\VsDevCmd.bat" -arch=x64 -host_arch=x64 && cl /nologo /std:c++20 /EHsc /W4 /WX /utf-8 /O2 /DNDEBUG /MT /Iengine/include engine/tokenizer/tokenizer.cpp tests/tokenizer/test_tokenizer.cpp /Foout/tokenizer/release/ /Feout/tokenizer/release/test_tokenizer.exe'
cmd.exe /d /s /c $compile
out/tokenizer/release/test_tokenizer.exe tests/tokenizer/fixtures
```

## Referências oficiais para C2

Consultadas antes da restrição offline de C1, sem pesos baixados:

- [Qwen3-0.6B, revisão fixada `c1899de289a04d12100db370d81485cdf75e47ca`](https://huggingface.co/Qwen/Qwen3-0.6B/tree/c1899de289a04d12100db370d81485cdf75e47ca). O repositório contém `vocab.json`, `merges.txt`, `tokenizer.json` e `tokenizer_config.json`.
- [`Qwen2Tokenizer` no Transformers 4.51.3](https://github.com/huggingface/transformers/blob/v4.51.3/src/transformers/models/qwen2/tokenization_qwen2.py), incluindo o alfabeto de bytes, BPE e a fronteira de pré-tokenização.
- [Licença Apache 2.0 do Qwen3-0.6B na revisão fixada](https://huggingface.co/Qwen/Qwen3-0.6B/blob/c1899de289a04d12100db370d81485cdf75e47ca/LICENSE).

Nenhuma dependência Python, Transformers ou Hugging Face entra no código de produção. Não há telemetria de tokens, latência ou custo exposta nesta subetapa: `N/A`.


## Referência oficial Qwen3-0.6B

O gerador generate_qwen3_reference.py verifica o SHA-256 dos quatro arquivos oficiais na revisão c1899de289a04d12100db370d81485cdf75e47ca e usa Hugging Face Tokenizers 0.21.1. O ambiente de desenvolvimento pode instalar esse pacote em um venv local. Execute o gerador com --offline para usar o cache existente em out/tokenizer-qwen3-c2a/cache. A execução sem essa opção pode obter os quatro arquivos de tokenizer, todos sem pesos.

Para comparar com a engine, execute test_tokenizer com dois argumentos. O primeiro é tests/tokenizer/fixtures e o segundo é o diretório do cache que contém vocab.json e merges.txt. Os dois modos de teste usam o mesmo executável. O teste com um único argumento usa a fixture sintética.

Os 21 vetores registram entrada original, texto em NFC e IDs oficiais. O teste C++ chama encode_text diretamente e também verifica 85 segmentos do oráculo. Configure o CMake com -DLION_QWEN3_TOKENIZER_CACHE=<caminho absoluto para o cache> para rodar essa comparação no CTest em Windows. A compilação comum continua offline sem o cache. Os arquivos versionados qwen3_* contêm casos pequenos e seus hashes. Os arquivos oficiais completos ficam em out/.

O caminho de texto bruto aplica NFC com a API nativa do Windows e deriva as classes de letras e números do regex do pacote fixado, usando generate_qwen3_unicode_tables.py. A versão do Windows determina a implementação de NFC. A comparação cobre os vetores publicados e casos adicionais de auditoria. A API reconhece os tokens adicionados configurados por correspondência literal e rejeita UTF-8 inválido. Não insere BOS/EOS automaticamente e não aplica template de conversa. A decodificação continua estrita.
