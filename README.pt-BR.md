# LionEngine

**Uma engine experimental em C++ para rodar modelos de linguagem localmente em hardware pessoal.**

[English](README.md) · [Português (Brasil)](README.pt-BR.md) · [简体中文](README.zh-CN.md) · [Español](README.es.md) · [日本語](README.ja.md)

A LionEngine é um projeto pessoal que explora até onde uma engine de inferência própria pode chegar em um PC comum. A ideia é executar modelos localmente e tornar a inferência mais rápida e confiável com engenharia cuidadosa.

## Estado do projeto

Este é um experimento em andamento, não um produto final com suporte amplo. O código inclui componentes de inferência em C++20, leitura de modelos GGUF, código para CPU e um caminho experimental para GPUs NVIDIA com CUDA. O foco atual são modelos da família Qwen.

A validação feita até agora é limitada e específica ao hardware. Testes com contexto longo, perfis de benchmark repetíveis, offload completo para GPU e inferência ponta a ponta no Linux ainda precisam de trabalho. A portabilidade para Linux é uma meta, mas ainda não foi validada de ponta a ponta. Os pesos dos modelos não estão incluídos.

O criador observou resultados próximos aos do Llama em alguns benchmarks pessoais. Ainda faltam condições reproduzíveis e um relatório completo; portanto, trate isso como um relato pessoal, não como uma promessa geral de desempenho.

## Em resumo

- **Linguagem e build:** C++20 e CMake 3.24 ou mais recente.
- **Alvo atual:** Windows x64; a portabilidade para Linux está em andamento.
- **GPU-alvo:** NVIDIA GeForce RTX 3060 com 12 GB de VRAM.
- **Formato de modelo:** GGUF, com experimentos na família Qwen.
- **Modelos:** obtenha seus próprios pesos e respeite a licença de cada modelo.

## Como contribuir

Ideias, relatos de erros, documentação e código são bem-vindos.

- [Contribuição humana](CONTRIBUTING.md)
- [Instruções para agentes de programação com IA](AI_CONTRIBUTING.md)

O código original da LionEngine está sob a licença Apache-2.0. Consulte a [licença](LICENSE) e os [avisos de terceiros](THIRD_PARTY_NOTICES.md). Componentes reutilizados e pesos de modelos continuam sujeitos às próprias licenças.

## Uma mensagem do criador

> Olá, sou eu novamente, o PrintSocorro. Esse projeto nasceu com o único intuito de rodar LLMs no meu PC e otimizar o máximo possível, pois eu já estava ficando irritado das engines comuns travarem no meu PC. Talvez isso ocorra porquê eu não sei configurar? Talvez, afinal eu sou meio burro.
>
> Esse projeto é completamente vibecodado e eu não faço ideia do que cada componente faz, mas em alguns benchmarks ele chegou perto do Llama, também não gastei dinheiro no projeto já que usei API's grátis e um teste de 6 meses que ganhei do Codex Business.
>
> Minha GPU é uma RTX 3060 12GB aliás.
>
> Se você quiser contribuir, fique a vontade, vai ajudar bastante.
>
> Jesus Cristo é o Senhor.
