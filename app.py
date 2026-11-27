from pathlib import Path

import gradio as gr
import torch
from PIL import Image, ImageOps
from torchvision.transforms.functional import to_tensor
from ultralytics import YOLO


CLASSES = {"Defective": "Com defeito", "Normal": "Normal"}
TAMANHO_ENTRADA = 320

def preparar_entrada(imagem):
    return ImageOps.pad(
        imagem.convert("RGB"), (TAMANHO_ENTRADA, TAMANHO_ENTRADA), method=Image.Resampling.LANCZOS,
        color=(114, 114, 114), centering=(0.5, 0.5),
    )


def criar_interface():
    caminho = Path(__file__).with_name(f"best_{TAMANHO_ENTRADA}.pt")
    if not caminho.is_file():
        raise FileNotFoundError(f"Copie o best.pt do Colab para {caminho}")

    modelo = YOLO(str(caminho))
    nomes = modelo.names
    if modelo.task != "classify" or set(nomes.values()) != set(CLASSES):
        raise ValueError(f"Confira o checkpoint de classificação. Classes lidas: {nomes}")

    rede = modelo.model.cpu().float().eval()

    @torch.inference_mode()
    def classificar(imagem):
        if imagem is None:
            raise gr.Error("Envie o recorte de um isolador.")
        entrada = preparar_entrada(imagem)
        saida = rede(to_tensor(entrada).unsqueeze(0))
        probs = saida[0] if isinstance(saida, tuple) else saida
        escores = {CLASSES[nomes[i]]: valor for i, valor in enumerate(probs[0].tolist())}
        return escores, entrada

    css = """
    body {
        background: #f1f5f6 !important;
    }
    .gradio-container {
        background: #f1f5f6 !important;
        color: #18343a !important;
        max-width: 1180px !important;
        margin: 0 auto !important;
        padding: 28px 24px 40px !important;
    }
    .app-header {
        padding: 34px 38px;
        margin-bottom: 24px;
        border: 1px solid #dce7e5;
        border-radius: 20px;
        background: linear-gradient(125deg, #f4faf8 0%, #ffffff 68%, #eaf5f2 100%);
        box-shadow: 0 12px 32px rgba(20, 48, 51, .06);
    }
    .app-eyebrow {
        color: #087e70;
        font-size: 12px;
        font-weight: 700;
        letter-spacing: .12em;
        text-transform: uppercase;
    }
    .app-title {
        margin: 10px 0 8px;
        color: #122b32;
        font-size: clamp(28px, 4vw, 40px);
        line-height: 1.12;
        letter-spacing: -.04em;
    }
    .app-subtitle {
        max-width: 680px;
        margin: 0;
        color: #52676d;
        font-size: 16px;
        line-height: 1.65;
    }
    .panel {
        box-sizing: border-box;
        min-height: 100%;
        padding: 22px;
        border: 1px solid #dfe8e7;
        border-radius: 18px;
        background: #ffffff !important;
        box-shadow: 0 10px 30px rgba(20, 48, 51, .055);
        color: #18343a !important;
    }
    .panel .section-heading {
        color: #18343a !important;
    }
    .panel .section-copy {
        color: #64777b !important;
    }
    .panel .image-container,
    .panel .label,
    .panel .block {
        border-radius: 12px;
    }
    .panel .image-container {
        overflow: hidden;
        border: 1px solid #e3ebea;
        background: #f8faf9 !important;
    }
    #source-image .image-container,
    #prepared-image .image-container {
        height: 310px !important;
        min-height: 310px !important;
    }
    .panel .label {
        border: 1px solid #e3ebea;
        background: #f8faf9 !important;
    }
    .section-heading {
        margin: 0 0 5px;
        color: #18343a;
        font-size: 18px;
        font-weight: 700;
    }
    .section-copy {
        margin: 0 0 16px;
        color: #64777b;
        font-size: 13px;
        line-height: 1.55;
    }
    #classify-btn {
        min-height: 48px;
        border-radius: 11px;
        font-weight: 700;
        box-shadow: 0 5px 12px rgba(8, 126, 112, .16);
        transition: transform .18s ease, box-shadow .18s ease;
    }
    #classify-btn:hover {
        transform: translateY(-1px);
        box-shadow: 0 8px 16px rgba(8, 126, 112, .22);
    }
    #clear-btn {
        min-height: 48px;
        border-radius: 11px;
        font-weight: 700;
        border: 1px solid #d9e3e3;
    }
    .action-row {
        margin-bottom: 18px;
    }
    .model-note {
        padding: 13px 16px;
        border: 1px solid #e1ebea;
        border-radius: 12px;
        background: #f7faf9;
        color: #52676d;
        font-size: 13px;
        line-height: 1.55;
    }
    @media (max-width: 700px) {
        .gradio-container { padding: 16px 12px 28px !important; }
        .app-header { padding: 25px 22px; border-radius: 16px; }
        .panel { min-height: 0; padding: 17px; }
    }
    """

    with gr.Blocks(
        theme=gr.themes.Soft(primary_hue="teal", neutral_hue="slate"),
        css=css,
        title="Inspeção de isoladores",
    ) as demo:
        gr.HTML(
            """
            <header class="app-header">
                <div class="app-eyebrow">Visão Computacional &nbsp;·&nbsp; Inspeção visual</div>
                <h1 class="app-title">Classificação de isoladores elétricos</h1>
                <p class="app-subtitle">
                    Envie uma imagem do isolador para verificar a classificação do modelo.
                    A análise apresenta os escores para as categorias com defeito e normal.
                </p>
            </header>
            """
        )

        with gr.Row(equal_height=True, elem_classes="action-row"):
            with gr.Column(scale=1, min_width=320):
                classificar_btn = gr.Button(
                    "Classificar imagem",
                    variant="primary",
                    elem_id="classify-btn",
                )
            with gr.Column(scale=1, min_width=320):
                limpar_btn = gr.Button(
                    "Limpar análise",
                    variant="secondary",
                    elem_id="clear-btn",
                )

        with gr.Row(equal_height=True):
            with gr.Column(scale=1, min_width=320, elem_classes="panel"):
                gr.HTML(
                    """
                    <h2 class="section-heading">1. Imagem para análise</h2>
                    <p class="section-copy">
                        Enquadre um isolador e mantenha uma pequena margem ao redor.
                    </p>
                    """
                )
                imagem = gr.Image(
                    type="pil",
                    sources=["upload"],
                    label="Recorte do isolador",
                    height=310,
                    elem_id="source-image",
                )
            with gr.Column(scale=1, min_width=320, elem_classes="panel"):
                gr.HTML(
                    """
                    <h2 class="section-heading">2. Imagem preparada</h2>
                    <p class="section-copy">
                        Pré-visualização da imagem ajustada para a entrada do modelo.
                    </p>
                    """
                )
                entrada_modelo = gr.Image(
                    label=f"Imagem preparada para o modelo · {TAMANHO_ENTRADA} × {TAMANHO_ENTRADA} px",
                    format="png",
                    height=310,
                    elem_id="prepared-image",
                )

        with gr.Row():
            with gr.Column(elem_classes="panel"):
                gr.HTML(
                    """
                    <h2 class="section-heading">3. Resultado da classificação</h2>
                    <p class="section-copy">
                        Confira os escores calculados para cada categoria.
                    </p>
                    """
                )
                resultados = gr.Label(
                    num_top_classes=2,
                    label="Escores por categoria",
                )

        classificar_btn.click(
            fn=classificar,
            inputs=imagem,
            outputs=[resultados, entrada_modelo],
        )
        limpar_btn.click(
            fn=lambda: (None, None, None),
            outputs=[imagem, resultados, entrada_modelo],
        )

    return demo


if __name__ == "__main__":
    criar_interface().launch(inbrowser=True, share=False)
