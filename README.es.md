# LionEngine

**Un motor experimental en C++ para ejecutar modelos de lenguaje localmente en hardware personal.**

[English](README.md) · [Português (Brasil)](README.pt-BR.md) · [简体中文](README.zh-CN.md) · [Español](README.es.md) · [日本語](README.ja.md)

LionEngine es un proyecto personal que explora hasta dónde puede llegar un motor de inferencia propio en un PC corriente. El objetivo es ejecutar modelos localmente y hacer que la inferencia sea más rápida y fiable mediante ingeniería cuidadosa.

## Estado del proyecto

Es un experimento en curso, no un producto terminado con soporte amplio. El código incluye componentes de inferencia en C++20, lectura de modelos GGUF, código para CPU y una ruta experimental de NVIDIA CUDA. El foco actual está en modelos de la familia Qwen.

La validación realizada hasta ahora es limitada y específica del hardware. Aún hacen falta pruebas de contexto largo, perfiles de benchmark repetibles, descarga completa de trabajo a la GPU e inferencia de extremo a extremo en Linux. La portabilidad a Linux es un objetivo, pero todavía no se ha verificado de extremo a extremo. El repositorio no incluye pesos de modelos.

El creador observó resultados cercanos a Llama en algunos benchmarks personales. Todavía faltan condiciones reproducibles y un informe completo; considéralo una experiencia personal, no una promesa general de rendimiento.

## En pocas palabras

- **Lenguaje y compilación:** C++20 y CMake 3.24 o posterior.
- **Objetivo actual:** Windows x64; la portabilidad a Linux está en curso.
- **GPU objetivo:** NVIDIA GeForce RTX 3060 con 12 GB de VRAM.
- **Formato de modelo:** GGUF, con experimentos de la familia Qwen.
- **Modelos:** aporta tus propios pesos y respeta la licencia de cada modelo.

## Contribuir

Se agradecen las ideas, los informes de errores, la documentación y el código.

- [Guía para contribuir como persona](CONTRIBUTING.md)
- [Instrucciones para agentes de programación con IA](AI_CONTRIBUTING.md)

El código original de LionEngine está bajo la licencia Apache-2.0. Consulta la [licencia](LICENSE) y los [avisos de terceros](THIRD_PARTY_NOTICES.md). Los componentes reutilizados y los pesos de modelos conservan sus propias licencias.

## Un mensaje del creador

> Hola, soy yo otra vez, PrintSocorro. Este proyecto nació con el único propósito de ejecutar LLMs en mi PC y optimizarlo todo lo posible, porque ya me estaba irritando que los motores comunes se bloquearan en mi PC. ¿Quizá pasa porque no sé configurarlos? Puede ser; al fin y al cabo, soy un poco burro.
>
> Este proyecto está completamente hecho con vibe coding y no tengo ni idea de qué hace cada componente, pero en algunos benchmarks llegó a estar cerca de Llama. Tampoco gasté dinero en el proyecto, ya que usé API gratuitas y una prueba de seis meses que recibí de Codex Business.
>
> Por cierto, mi GPU es una RTX 3060 de 12 GB.
>
> Si quieres contribuir, adelante; ayudaría mucho.
>
> Jesucristo es el Señor.
