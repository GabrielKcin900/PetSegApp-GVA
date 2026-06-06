

Execução de Modelos de IA no Android com
TensorFlow Lite e Kotlin
André dos Santos
Mestrado em Informática - PPGI/UFAL
## September 5, 2025
André dos Santos  (Mestrado em Mestrado em Informática - PPGI/UFAL
 - PPGI/UFAL) execução de Modelos de IA no Android com TensorFlow Lite e Kotlin September 5, 20251 / 11

## Introdução
IA Embarcada
A Inteligência  Artificial  embarcada pode  ser  aplicada  em  dispositivos
Android, utilizando a combinação de TensorFlow Lite e Kotlin.  A proposta
́e  apresentar  o caminho  completo,  desde  a conversão  de  modelos  para
o  formato .tflite,  até  sua integração  e  execução  em  um  aplicativo
## Android.
Dessa forma, será possível compreender:
Entender  o  papel  do TensorFlow  Lite,  responsável  pela  execução
otimizada dos modelos de IA no Android;
Compreender como o Kotlin ́e utilizado para desenvolver o aplicativo,
capturar dados (ex.:  imagens) e interagir com o modelo;
Construir  um aplicativo  de  classificação  de  imagens,  integrando
captura, pré-processamento e inferência local com TFLite.
André dos Santos  (Mestrado em Informática - PPGI/UFAL) Execução de Modelos de IA no Android com TensorFlow Lite e Kotlin September 5, 20252 / 11

## Motivação
IA Embarcada
Execução de modelos de Inteligência Artificial diretamente em dispositivos
locais, sem depender da nuvem.
Dispositivos t ́ıpicos:
Tiny:  microcontroladores, sensores inteligentes, wearables.
Edge:  smartphones, Raspberry Pi, Jetson, câmeras inteligentes.
Fog:  gateways, servidores locais próximos à borda da rede.
Benefícios principais:
Baixa latência – Processamento em tempo real
Privacidade – Dados permanecem no dispositivo
Redução de custos – Menos necessidade de infraestrutura em nuvem.
Disponibilidade offline – Independência de conexão com a internet.
André dos Santos  (Mestrado em Informática - PPGI/UFAL) Execução de Modelos de IA no Android com TensorFlow Lite e Kotlin September 5, 20253 / 11

Kotlin e TensorFlow Lite
## Kotlin
Surgimento: começou a ser desenvolvido em 2010 pela JetBrains; a
versão estável 1.0 foi lançada em 15 de fevereiro de 2016.
Mantenedora:desenvolvido e mantido pela empresa JetBrains, com
apoio da comunidade open-source.
Objetivo:oferecer uma linguagem moderna, concisa, com total inter-
operabilidade  com Java,  visando  melhorar  a  produtividade  e  reduzir
boilerplate.
TensorFlow Lite
Quando surgiu:Preview em 14 de novembro de 2017.
Mantenedora: Sob responsabilidade da equipe TensorFlow/Google.
Objetivo: Runtime leve e otimizado para executar modelos de IAon-
device,  proporcionando  baixa  latência ,  tamanho  reduzido  e  suporte à
aceleração de hardware.
André dos Santos  (Mestrado em Informática - PPGI/UFAL) Execução de Modelos de IA no Android com TensorFlow Lite e KotlinSeptember 5, 20254 / 11

Fluxo de Implementação
## Modelo
TensorFlow / keras
## Modelo
TensorFlow Lite
## Integração Android
## Kotlin
## Gato
## Classificação
on-device
André dos Santos  (Mestrado em Informática - PPGI/UFAL)Execução de Modelos de IA no Android com TensorFlow Lite e KotlinSeptember 5, 20255 / 11

Construção do Modelo com TensorFlow/Keras
Abrir no Google Colab
André dos Santos  (Mestrado em Informática - PPGI/UFAL)Execução de Modelos de IA no Android com TensorFlow Lite e KotlinSeptember 5, 20256 / 11

conversão do Modelo para TensorFlow Lite
Formato  otimizado:conversão  para TensorFlow Lite visando  dis-
positivos móveis e embarcados.
Eficiência: menor  tamanho  do  arquivo  e  Execução  mais  rápida  em
comparação ao modelo original.
Quantização:suporte  a  diferentes  estratégias  (float32→int8,
float16).
Execução:API principal Interpreterpara carregamento e inferência.
aceleração:uso de delegates(CPU, GPU, NNAPI).
André dos Santos  (Mestrado em Informática - PPGI/UFAL)Execução de Modelos de IA no Android com TensorFlow Lite e Kotlin September 5, 20257 / 11

Estrutura do Projeto Android
Colocar o modelo em:
app/src/main/assets/model.tflite
app/src/main/assets/modelint8.tflite
Interação com a Interface:
com.andre.tflite.classification.MainActivity
Execução do Modelo:
com.andre.tflite.classification.Classifier
André dos Santos  (Mestrado em Informática - PPGI/UFAL)Execução de Modelos de IA no Android com TensorFlow Lite e KotlinSeptember 5, 20258 / 11

## Resultado Final
Usuário tira ou escolhe uma foto.
App processa a imagem.
Modelo TFLite roda no dispositivo.
Resultado exibido na tela (ex.:  Cat, Dog, Snake).
André dos Santos  (Mestrado em Informática - PPGI/UFAL) Execução de Modelos de IA no Android com TensorFlow Lite e Kotlin September 5, 20259 / 11

## Reposit ́orio Tflite Exemplos
classificação de Imagens:  Exemplo que mostra como identificar objetos
em fotos, classificando-os em diferentes categorias.
Segmentação  de  Imagens:  Segmentação  em  visão  computacional   ́e  o
processo  de  dividir  uma  imagem  em  regiões  ou  objetos,  simplificando
sua representação para facilitar a análise e permitir a classificação em
nível de pixel.
Reconhecimento  de  Caracteres:   Aplicação  de  OCR  para  detectar  e
reconhecer  texto  em  imagens,  transformando  letras  ou  palavras  em
texto digital.
André dos Santos  (Mestrado em Informática - PPGI/UFAL) Execução de Modelos de IA no Android com TensorFlow Lite e KotlinSeptember 5, 202510 / 11

## Agradecimentos
## Obrigado!
André dos Santos  (Mestrado em Informática - PPGI/UFAL) Execução de Modelos de IA no Android com TensorFlow Lite e KotlinSeptember 5, 202511 / 11