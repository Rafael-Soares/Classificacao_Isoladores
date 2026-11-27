# Fine-tuning do YOLO26 para classificação de defeitos em isoladores elétricos

Desenvolvi este projeto como trabalho final da disciplina de **Visão Computacional do PPgTI**. Preparei os recortes dos isoladores, treinei o classificador em duas resoluções e criei uma aplicação em Gradio para testar o modelo.

## Introdução

Uma fotografia de uma rede de distribuição pode mostrar vários isoladores, em ângulos e escalas diferentes. A pergunta que orienta o projeto é: **dado o recorte de um isolador, o modelo consegue distinguir um componente com defeito de um componente normal?**

Na aplicação, o usuário envia uma imagem com **um isolador enquadrado**. O Gradio exibe a classe prevista, os escores de **Com defeito** e **Normal** e a imagem que a rede recebeu após o redimensionamento. A versão escolhida para a entrega utiliza entrada de **320 × 320 pixels**. No teste reservado, ela acertou **89 de 100 recortes**, incluindo **51 dos 57 defeituosos**.

## Desenvolvimento e técnicas utilizadas

### Base de dados e divisão experimental

Utilizei a versão 3 da base disponibilizada pelo perfil **guilhermeveiga** no Kaggle. Ela contém 239 fotografias, sendo 119 da pasta `Defective` e 120 da pasta `Normal`. Para cada foto, um arquivo JSON fornece os vértices dos polígonos anotados e a classe de cada região. Uma região delimitada corresponde a uma amostra. Em algumas cadeias de isoladores, cada disco recebeu sua própria anotação. [Electrical Isolators Image Dataset no Kaggle](https://www.kaggle.com/datasets/guilhermeveiga/electricalisolators)

Antes de extrair os recortes, separei as **fotografias** em treino, validação e teste, com estratificação por classe e semente 42. Dessa forma, os discos de uma cadeia fotografada juntos permanecem na mesma partição. Como cada foto pode conter várias regiões, a proporção de classes entre os recortes varia em cada conjunto.

| Conjunto | Fotografias | Recortes com defeito | Recortes normais | Total de recortes |
|---|---:|---:|---:|---:|
| Treino | 167 | 173 | 286 | 459 |
| Validação | 36 | 50 | 68 | 118 |
| Teste | 36 | 57 | 43 | 100 |
| **Total** | **239** | **280** | **397** | **677** |

Os manifestos `divisao_por_foto.csv` e `manifesto_recortes.csv`, gerados pelos notebooks, permitem rastrear uma previsão até o JPG, a região anotada e a divisão experimental.

### Preparação das imagens

1. **Extração da região.** Para cada polígono, calculei o retângulo que contém seus vértices e acrescentei 5% de margem em cada lado, respeitando as bordas da foto. O recorte mantém o fundo presente nesse retângulo.
2. **Conferência das coordenadas.** O código compara as dimensões do JPG com as registradas no JSON. Quando elas divergem, verifica a imagem incorporada à anotação e a orientação EXIF para encontrar uma imagem compatível antes de recortar.
3. **Redimensionamento.** A inspeção visual mostrou que um corte quadrado central podia remover as extremidades de isoladores alongados. Adotei o *letterboxing* para preservar o formato do isolador. A técnica usa redimensionamento proporcional com interpolação Lanczos e preenchimento centralizado em cinza `RGB(114, 114, 114)`. As entradas de 224 × 224 e 320 × 320 foram geradas separadamente a partir dos recortes em resolução original.
4. **Entrada da rede.** A imagem RGB foi convertida em tensor com valores entre 0 e 1. O carregador de classificação utilizou essa transformação sobre as imagens já preparadas, preservando o enquadramento durante o treino.

### Fine-tuning do YOLO26n-cls

Cada experimento partiu do checkpoint `yolo26n-cls.pt`, pré-treinado no ImageNet. A saída foi adaptada de 1.000 para duas classes. Na execução de 320 × 320, o log registrou a transferência de 234 dos 236 itens de pesos pré-treinados. Os 459 recortes rotulados orientaram a atualização dos parâmetros, sem congelamento explícito de camadas.

| Configuração | Valor |
|---|---|
| Ambiente | Google Colaboratory, GPU Tesla T4 |
| Implementação | Ultralytics 8.4.220 e PyTorch |
| Experimentos | 224 × 224 e 320 × 320 pixels |
| Tamanho do lote | 16 recortes |
| Limite de treinamento | 30 épocas |
| Parada antecipada | Paciência de 8 épocas |
| Semente | 42 |
| Otimização do modelo final de 320 | AdamW selecionado automaticamente, taxa de aprendizagem inicial de 0,001667 |

Ao final de cada época, registrei a acurácia *top-1* e o recall da classe `Defective` nos mesmos 118 recortes de validação. Nos dois treinamentos, a biblioteca selecionou o checkpoint da **época 3** e encerrou o treino na **época 11**. Para o teste, carreguei o respectivo `best.pt` e atribuí a cada recorte a classe de maior escore. A matriz de confusão e as métricas por classe foram calculadas com scikit-learn.

## Resultados

### Comparação entre resoluções

A classe positiva é **Defective**. Um falso negativo (FN) é um defeito classificado como normal. Um falso positivo (FP) é um isolador normal que gerou alerta de defeito.

| Conjunto | Entrada | Acertos | Recall de defeitos | FN | FP |
|---|---|---:|---:|---:|---:|
| Validação | 224 × 224 | 117/118 (99,15%) | 49/50 (98,0%) | 1 | 0 |
| Validação | 320 × 320 | 117/118 (99,15%) | 50/50 (100%) | 0 | 1 |
| Teste | 224 × 224 | 88/100 (88,0%) | 51/57 (89,5%) | 6 | 6 |
| **Teste** | **320 × 320** | **89/100 (89,0%)** | **51/57 (89,5%)** | **6** | **5** |

Na validação, as resoluções tiveram a mesma acurácia e erraram em direções diferentes. No teste, a diferença líquida a favor de 320 × 320 foi **um falso alarme a menos**. Ambas identificaram a mesma quantidade de recortes defeituosos.

### Matriz de confusão do modelo final no teste

| Classe real | Previsão: com defeito | Previsão: normal |
|---|---:|---:|
| Com defeito | 51 | 6 |
| Normal | 5 | 38 |

O modelo emitiu 56 alertas de defeito, dos quais 51 estavam corretos. Isso corresponde a **91,1% de precisão**, **89,5% de recall** e **90,3% de F1** para a classe defeituosa. Entre os 43 recortes normais, reconheceu 38 corretamente, com **88,4% de especificidade**.

### Análise crítica e conclusão

Os 11 erros ocorreram em **5 das 36 fotografias de teste**. Cinco dos seis falsos negativos vieram da foto `A_F (24).JPG`, com 21 regiões avaliadas. Na foto `A_G (2).JPG`, os três recortes normais geraram falsos alarmes. Ao calcular primeiro a fração de acertos em cada foto e depois tirar a média por classe, o resultado foi de **93,1% para Defective** e **83,3% para Normal**. Essa leitura complementa a avaliação por recorte porque dá o mesmo peso a cada cena.

O tamanho dos recortes também diferiu entre as classes. No treino, o menor lado teve mediana de 854 pixels para `Defective` e 252 pixels para `Normal`. Todos os 48 recortes com menor lado abaixo de 64 pixels pertenciam à classe normal. A associação entre resolução de origem e rótulo levanta a hipótese de que características de captura influenciem a classificação. O experimento não isolou esse efeito.

Escolhi o modelo de **320 × 320** para a aplicação. O desempenho medido descreve a classificação de regiões previamente enquadradas em **fotografias reservadas da mesma base**. A diferença de um acerto entre resoluções é pequena. Para avaliar o uso em novas instalações, o próximo experimento exigiria imagens externas rotuladas e separação por equipamento ou instalação. Na interface, os percentuais representam escores do modelo. Sua calibração como probabilidade de defeito em campo ainda precisa ser avaliada.

## Como executar a aplicação Gradio

Abra no VS Code a pasta que contém `app.py` e `requirements.txt`. Coloque nela os pesos da execução de **320 × 320**, renomeando o arquivo `weights/best.pt` para **`best_320.pt`**. O caminho carregado pelo aplicativo deve apontar para esse arquivo, e a função de preparo deve usar o tamanho 320.

No terminal PowerShell do Windows:

```powershell
py -m venv ambiente_virtual
.\ambiente_virtual\Scripts\python.exe -m pip install -r requirements.txt
.\ambiente_virtual\Scripts\python.exe app.py
```

Abra o endereço local exibido no terminal. Envie o recorte de um único isolador, com pequena margem ao redor, e clique em **Classificar imagem**. Para conferir se a aplicação reproduz o notebook, envie um JPG da pasta de recortes de teste e compare o escore **Com defeito** com a coluna `prob_defeito` de `predicoes_teste.csv` da execução de **320 × 320**.

## Como reproduzir os experimentos no Colab

Abra o notebook correspondente à resolução desejada, selecione uma GPU e execute as células em ordem. Cada notebook recupera os dados, prepara os recortes, treina o classificador e gera as curvas de acurácia e recall por época. No notebook de 320 × 320, use `AVALIAR_TESTE = True` para executar a avaliação final do checkpoint selecionado. Guarde juntos os pesos `weights/best.pt`, o histórico `metricas_validacao_por_epoca.csv` e as previsões `predicoes_teste.csv` de cada execução.
